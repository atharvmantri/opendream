"""Apples-to-apples Claude Sonnet 5.5 reader + exact Mem0/LongMemEval judge over saved contexts.

Matches Supermemory Appendix A (Claude Sonnet 5.5 as the answering model).
Reads any JSON containing `records` with `question`, `gold`, `context`, and `retrieved_tokens`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opendream.cost import estimate_tokens
from opendream.llm_client import LLMClient
from scripts.eval_locomo import (
    MEM0_ACCURACY_PROMPT,
    READER_SYSTEM_PROMPT as LOCOMO_READER_PROMPT,
    extract_final_answer,
    parse_judge_label,
)
from scripts.eval_longmemeval import (
    READER_SYSTEM_PROMPT as LME_READER_PROMPT,
    get_anscheck_prompt,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSON file with records[].context")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", choices=["locomo", "longmemeval"], required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:4876/v1")
    ap.add_argument("--answer-model", default="claude-sonnet-5-5-low")
    ap.add_argument("--judge-model", default="claude-sonnet-5-5-low")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--resume", action="store_true", help="Resume from <out>.jsonl checkpoint")
    ap.add_argument("--write-cost-usd", type=float, default=0.0, help="Optional amortized write cost total for $/task reporting")
    args = ap.parse_args()

    src = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if isinstance(src, dict) and "locomo" in src and "lme" in src:
        recs = src["locomo"] if args.bench == "locomo" else src["lme"]
    else:
        recs = src.get("records", src) if isinstance(src, dict) else src
    if args.limit > 0:
        recs = recs[: args.limit]

    ans_client = LLMClient(args.base_url, args.answer_model, timeout=120.0, max_retries=6)
    judge_client = LLMClient(args.base_url, args.judge_model, timeout=120.0, max_retries=6)

    locomo_sys_v5 = LOCOMO_READER_PROMPT + '\n- For "Would X ...?" or open-domain inference questions, include both the clear stance and a 1-sentence reason inside the final line: Answer: <Likely yes/Likely no/answer>; <brief reason grounded in excerpts>.'
    lme_sys_v5 = LME_READER_PROMPT + "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. If a fact, number, or location changed across dates, report ONLY the LATEST date's value as the current answer — never lead with the outdated value."

    ckpt_path = Path(str(args.out) + ".jsonl")
    done_by_idx: dict[int, dict] = {}
    if args.resume and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if "idx" in obj and not str(obj.get("prediction", "")).startswith("ERROR:") and not str(obj.get("judge_raw", "")).startswith("JUDGE_ERROR:"):
                    done_by_idx[int(obj["idx"])] = obj
            except Exception:
                continue
        print(f"[resume] Loaded {len(done_by_idx)}/{len(recs)} completed items from {ckpt_path}", flush=True)

    lock = threading.Lock()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    def _call_with_backoff(fn):
        last_err = None
        for attempt in range(5):
            try:
                return fn()
            except Exception as e:
                last_err = e
                msg = str(e)
                wait = min(30.0, 2.0 ** (attempt + 1)) if ("429" in msg or "50" in msg or "timeout" in msg.lower()) else 1.5
                time.sleep(wait)
        raise last_err

    def _run_one(pair: tuple[int, dict]) -> dict:
        idx, it = pair
        q = it["question"]
        gold = str(it["gold"])
        ctx = it.get("context", "") or ""
        if args.bench == "locomo":
            sys_p = locomo_sys_v5
            usr_p = f"MEMORIES:\n{ctx or '(none)'}\n\nQUESTION: {q}"
            max_tok = 220
        else:
            sys_p = lme_sys_v5
            q_date = it.get("question_date", "")
            usr_p = f"CURRENT_DATE: {q_date}\nMEMORIES:\n{ctx or '(none)'}\n\nQUESTION: {q}"
            max_tok = 320

        try:
            a_res = _call_with_backoff(lambda: ans_client.chat(
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                temperature=0.0,
                max_tokens=max_tok,
            ))
            pred = extract_final_answer(a_res.content) if args.bench == "locomo" else a_res.content.strip()
            a_in = a_res.input_tokens or estimate_tokens(sys_p + usr_p)
            a_out = a_res.output_tokens or estimate_tokens(a_res.content)
        except Exception as e:
            pred = f"ERROR: {e}"
            a_in = estimate_tokens(sys_p + usr_p)
            a_out = 0

        try:
            if args.bench == "locomo":
                j_prompt = MEM0_ACCURACY_PROMPT.format(question=q, gold_answer=gold, generated_answer=pred)
                j_res = _call_with_backoff(lambda: judge_client.chat(
                    messages=[{"role": "user", "content": j_prompt}],
                    temperature=0.0,
                    max_tokens=128,
                    json_mode=True,
                ))
                correct = parse_judge_label(j_res.content)
            else:
                qtype = it.get("question_type", "single-session-user")
                qid = it.get("question_id", "")
                j_prompt = get_anscheck_prompt(qtype, q, gold, pred, abstention="_abs" in qid)
                j_res = _call_with_backoff(lambda: judge_client.chat(
                    messages=[{"role": "user", "content": j_prompt}],
                    temperature=0.0,
                    max_tokens=16,
                ))
                correct = 1 if "yes" in j_res.content.lower() else 0
            j_raw = j_res.content
        except Exception as e:
            correct = 0
            j_raw = f"JUDGE_ERROR: {e}"

        out = dict(it)
        out["idx"] = idx
        out["prediction"] = pred
        out["correct"] = correct
        out["judge_raw"] = j_raw
        out["ans_in_tok"] = a_in
        out["ans_out_tok"] = a_out
        if args.resume:
            with lock:
                with open(ckpt_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(out) + "\n")
        return out

    t0 = time.time()
    out_recs: list[dict] = list(done_by_idx.values())
    todo = [(i, it) for i, it in enumerate(recs) if i not in done_by_idx]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, pair) for pair in todo]
        for fut in concurrent.futures.as_completed(futs):
            out_recs.append(fut.result())
            cnt = len(out_recs)
            if cnt % 25 == 0 or cnt == len(recs):
                ok = sum(r["correct"] for r in out_recs)
                print(f"[{args.bench}] {cnt}/{len(recs)} running={100*ok/cnt:.2f}% ({ok}/{cnt}) elapsed={time.time()-t0:.0f}s", flush=True)
    out_recs.sort(key=lambda r: r.get("idx", 0))

    n = len(out_recs)
    ok = sum(r["correct"] for r in out_recs)
    key = "category_name" if args.bench == "locomo" else "question_type"
    by_cat = {}
    for k in sorted(set(r.get(key, "unknown") for r in out_recs)):
        sub = [r for r in out_recs if r.get(key, "unknown") == k]
        by_cat[k] = {"correct": sum(r["correct"] for r in sub), "total": len(sub), "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4)}

    tot_in = sum(r["ans_in_tok"] for r in out_recs)
    tot_out = sum(r["ans_out_tok"] for r in out_recs)
    ans_cost = (tot_in / 1e6) * 3.00 + (tot_out / 1e6) * 15.00
    avg_ret = sum(r.get("retrieved_tokens", estimate_tokens(r.get("context", ""))) for r in out_recs) / max(1, n)

    summary = {
        "benchmark": args.bench,
        "input": args.input,
        "answer_model": args.answer_model,
        "judge_model": args.judge_model,
        "total_questions": n,
        "total_correct": ok,
        "overall_accuracy": round(ok / max(1, n), 4),
        "by_category": by_cat,
        "avg_retrieved_tokens_per_q": round(avg_ret, 1),
        "answer_input_tokens": tot_in,
        "answer_output_tokens": tot_out,
        "cost_per_task_sonnet_total_usd": round((args.write_cost_usd + ans_cost) / max(1, n), 5),
        "cost_per_task_answer_only_usd": round(ans_cost / max(1, n), 5),
        "elapsed_sec": round(time.time() - t0, 1),
        "records": out_recs,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== {args.bench.upper()} ({args.answer_model}) ===", flush=True)
    print(f"Overall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | avg_ret_tok={avg_ret:.0f} | $/task(total)=${summary['cost_per_task_sonnet_total_usd']:.5f} | $/task(ans)=${summary['cost_per_task_answer_only_usd']:.5f}", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
