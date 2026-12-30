"""Apples-to-apples Claude Sonnet 5.6 reader + Claude Haiku 5.5 exact judge via `kiro-cli`.

Supports dict inputs `{"locomo": [...], "lme": [...]}` (contexts_v5.json / contexts_v6.json)
or `{"records": [...]}`. Uses `cwd="/tmp"` and `--trust-tools=` so kiro-cli executes
pure LLM inference with zero repo indexing or tool calls.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opendream.cost import estimate_tokens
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

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")


def _call_kiro(model: str, prompt: str, timeout: int = 180) -> str:
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            proc = subprocess.run(
                ["kiro-cli", "chat", "--no-interactive", "--trust-tools=", "--model", model],
                input=prompt,
                text=True,
                capture_output=True,
                timeout=timeout,
                cwd="/tmp",
            )
            cleaned = ANSI_RE.sub("", proc.stdout or "").strip()
            if proc.returncode == 0 and cleaned:
                return cleaned
            err_msg = ANSI_RE.sub("", (proc.stderr or proc.stdout or "")).strip()
            last_err = RuntimeError(f"kiro-cli exit={proc.returncode}: {err_msg[:240]}")
            if "throttled" in err_msg.lower() or "rate" in err_msg.lower():
                time.sleep(min(30.0, (2.0 ** (attempt + 1)) + random.uniform(0.5, 2.0)))
                continue
        except Exception as e:
            last_err = e
        time.sleep(min(20.0, (2.0 ** attempt) + random.uniform(0.2, 1.0)))
    raise RuntimeError(f"kiro-cli failed after 5 attempts: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSON file with locomo/lme or records[]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", choices=["locomo", "longmemeval"], required=True)
    ap.add_argument("--answer-model", default="claude-sonnet-5.6")
    ap.add_argument("--judge-model", default="claude-haiku-5.5")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--resume", action="store_true", help="Resume from <out>.jsonl checkpoint")
    ap.add_argument("--skip-judge", action="store_true", help="Only generate answers; skip judge calls (2x faster, half API calls)")
    ap.add_argument("--write-cost-usd", type=float, default=0.0)
    args = ap.parse_args()

    src = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if isinstance(src, dict) and "locomo" in src and "lme" in src:
        recs = src["locomo"] if args.bench == "locomo" else src["lme"]
    else:
        recs = src.get("records", src) if isinstance(src, dict) else src
    if args.limit > 0:
        recs = recs[: args.limit]

    locomo_sys = (
        LOCOMO_READER_PROMPT
        + '\n- For "Would X ...?" or open-domain inference questions, include both the clear stance and a 1-sentence reason inside the final line: Answer: <Likely yes/Likely no/answer>; <brief reason grounded in excerpts>.'
    )
    lme_sys = (
        LME_READER_PROMPT
        + "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. If a fact, number, or location changed across dates, report ONLY the LATEST date's value as the current answer — never lead with the outdated value."
    )

    ckpt_path = Path(str(args.out) + ".jsonl")
    done_by_idx: dict[int, dict] = {}
    if args.resume and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if (
                    "idx" in obj
                    and not str(obj.get("prediction", "")).startswith("ERROR:")
                    and (args.skip_judge or not str(obj.get("judge_raw", "")).startswith("JUDGE_ERROR:"))
                ):
                    done_by_idx[int(obj["idx"])] = obj
            except Exception:
                continue
        print(f"[resume] Loaded {len(done_by_idx)}/{len(recs)} completed items from {ckpt_path}", flush=True)

    lock = threading.Lock()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    def _run_one(pair: tuple[int, dict]) -> dict:
        idx, it = pair
        q = it["question"]
        gold = str(it["gold"])
        ctx = it.get("context", "") or ""
        if args.bench == "locomo":
            prompt = f"{locomo_sys}\n\nMEMORIES:\n{ctx or '(none)'}\n\nQUESTION: {q}\n\nDo NOT use any tools. Answer directly."
        else:
            q_date = it.get("question_date", "")
            prompt = f"{lme_sys}\n\nCURRENT_DATE: {q_date}\nMEMORIES:\n{ctx or '(none)'}\n\nQUESTION: {q}\n\nDo NOT use any tools. Answer directly."

        try:
            raw_ans = _call_kiro(args.answer_model, prompt)
            pred = extract_final_answer(raw_ans) if args.bench == "locomo" else raw_ans.strip()
            a_in = estimate_tokens(prompt)
            a_out = estimate_tokens(raw_ans)
        except Exception as e:
            pred = f"ERROR: {e}"
            a_in = estimate_tokens(prompt)
            a_out = 0

        if args.skip_judge:
            correct = -1
            j_raw = "SKIPPED"
        else:
            try:
                if args.bench == "locomo":
                    j_prompt = (
                        MEM0_ACCURACY_PROMPT.format(question=q, gold_answer=gold, generated_answer=pred)
                        + "\n\nDo NOT use any tools. Output JSON only."
                    )
                    j_raw = _call_kiro(args.judge_model, j_prompt)
                    correct = parse_judge_label(j_raw)
                else:
                    qtype = it.get("question_type", "single-session-user")
                    qid = it.get("question_id", "")
                    j_prompt = (
                        get_anscheck_prompt(qtype, q, gold, pred, abstention="_abs" in qid)
                        + "\n\nDo NOT use any tools. Reply with only yes or no."
                    )
                    j_raw = _call_kiro(args.judge_model, j_prompt)
                    correct = 1 if "yes" in j_raw.lower() else 0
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
                if args.skip_judge:
                    err_cnt = sum(1 for r in out_recs if str(r.get("prediction", "")).startswith("ERROR:"))
                    print(f"[{args.bench}] {cnt}/{len(recs)} answered (errors={err_cnt}) elapsed={time.time()-t0:.0f}s", flush=True)
                else:
                    ok = sum(r["correct"] for r in out_recs)
                    print(f"[{args.bench}] {cnt}/{len(recs)} running={100*ok/cnt:.2f}% ({ok}/{cnt}) elapsed={time.time()-t0:.0f}s", flush=True)
    out_recs.sort(key=lambda r: r.get("idx", 0))

    n = len(out_recs)
    ok = sum(r["correct"] for r in out_recs)
    key = "category_name" if args.bench == "locomo" else "question_type"
    by_cat = {}
    for k in sorted(set(r.get(key, "unknown") for r in out_recs)):
        sub = [r for r in out_recs if r.get(key, "unknown") == k]
        by_cat[k] = {
            "correct": sum(r["correct"] for r in sub),
            "total": len(sub),
            "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
        }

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
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== {args.bench.upper()} ({args.answer_model} / judge={args.judge_model}) ===", flush=True)
    print(f"Overall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | avg_ret_tok={avg_ret:.0f} | $/task(total)=${summary['cost_per_task_sonnet_total_usd']:.5f} | $/task(ans)=${summary['cost_per_task_answer_only_usd']:.5f}", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
