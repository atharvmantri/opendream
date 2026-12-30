"""OpenDream v9: Tiered Reader Routing (Haiku 5.5 -> Sonnet 5.6) + Dense (bge-large) + BM25 Exhaustive Hop 2.

Zero benchmark leakage:
  - Routes simple Hop-1 queries to `claude-haiku-5.5` ($0.80/$4.00 per 1M) over compact 1,500-tok contexts.
  - Escalates uncertain Haiku responses OR complex counting/temporal/preference queries to `claude-sonnet-5.6`
    ($3.00/$15.00 per 1M) with Exhaustive Hop 2 combining:
      1. `dense_pool` (top bge-large-en-v1.5 + bge-reranker-v2-m3 ranked turns from Modal L40S)
      2. Full BM25 over ALL anchored raw turns (with ±2 turn expansion around top-3 seeds)
  - Judges with `claude-sonnet-5.6` using verbatim upstream LongMemEval `evaluate_qa.py` prompts.
  - Reports exact Tiered API $/task (Haiku + Sonnet + amortized Dreamer-1-7B v3 write cost) and Self-Hosted $/task.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opendream.cost import estimate_tokens
from opendream.temporal import parse_session_date
from scripts.eval_2hop_kiro import NEED_MORE_RE, _index_raw_turns_lme, _retrieve_hop2_extra
from scripts.eval_contexts_kiro import _call_kiro
from scripts.eval_longmemeval import get_anscheck_prompt
from scripts.eval_opendream_v4_2hop import FINAL_LME_SYS, HOP1_LME_SYS

COMPLEX_RE = re.compile(
    r"\b(how many|total|sum|spent|order|earliest|latest|all|every|list|number of|times|weeks|months|days ago|before|after|compare|suggest|recommend|advice|tips|prefer)\b",
    re.I,
)
UNCERTAIN_RE = re.compile(
    r"(doesn't say|does not say|not mentioned|isn't mentioned|is not mentioned|can't tell|cannot determine|cannot tell|unclear|no record|not specified|need_more)",
    re.I,
)


def _merge_dense_and_bm25(dense_pool: str, bm25_extra: str, existing_ctx: str, max_tokens: int = 3600) -> str:
    existing_low = existing_ctx.lower()
    seen_heads: set[str] = set()
    kept_blocks: list[str] = []
    used = 0
    for src in (dense_pool, bm25_extra):
        if not src:
            continue
        for block in src.split("\n---\n"):
            b = block.strip()
            if not b:
                continue
            head = b[:160].lower()
            if head in seen_heads or (head and head in existing_low):
                continue
            seen_heads.add(head)
            t = estimate_tokens(b)
            if used + t > max_tokens:
                continue
            kept_blocks.append(b)
            used += t
            if used >= max_tokens:
                break
    return "\n---\n".join(kept_blocks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", required=True, help="JSON from eval_v9_lme_l40s with lme[].context & dense_pool")
    ap.add_argument("--raw-data", default="external/data/longmemeval_s_cleaned.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--simple-model", default="claude-haiku-5.5")
    ap.add_argument("--complex-model", default="claude-sonnet-5.6")
    ap.add_argument("--judge-model", default="claude-sonnet-5.6")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hop2-max-tokens", type=int, default=3600)
    ap.add_argument("--write-cost-per-q", type=float, default=0.0029, help="Amortized hosted Dreamer-1-7B v3 write cost per Q")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    src = json.loads(Path(args.contexts).read_text(encoding="utf-8"))
    recs = src.get("lme", src.get("records", src)) if isinstance(src, dict) else src
    if args.limit > 0:
        recs = recs[: args.limit]
    raw_index = _index_raw_turns_lme(args.raw_data)
    print(f"[v9 tiered] Loaded {len(recs)} LME-S items, raw_index keys={len(raw_index)}", flush=True)

    lme_rules = (
        "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. "
        "If a fact, number, or location changed across dates, report ONLY the LATEST date's value as the current answer — never lead with the outdated value."
    )
    hop1_sys = (
        HOP1_LME_SYS
        + lme_rules
        + "\n- CRITICAL: If ANY fact, session, item to count, preference detail, or continuation of a cut-off list/response is missing from the excerpts, "
        'do NOT guess or say "I can\'t tell" — instead output ONLY one line: `NEED_MORE: <query 1> | <query 2> | <query 3>` (concise keywords only).'
        "\n- EXHAUSTIVE CHECK: For ANY counting/total/sum/order/all/every/how-many/recommendation/have-I-ever/where-is-my-X question, "
        "even if you already found 2-5 items, output `NEED_MORE: <broad topic keywords>` if there is ANY chance another session exists."
    )
    final_sys = FINAL_LME_SYS + lme_rules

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
        print(f"[resume] Loaded {len(done_by_idx)}/{len(recs)} completed items", flush=True)

    lock = threading.Lock()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    def _run_one(pair: tuple[int, dict]) -> dict:
        idx, it = pair
        q = it["question"]
        gold = str(it["gold"])
        ctx1 = it.get("context", "") or ""
        dense_pool = it.get("dense_pool", "") or ""
        q_date = it.get("question_date", "")
        q_iso = it.get("question_date_iso")
        if not q_iso and q_date:
            iso_obj = parse_session_date(q_date)
            q_iso = iso_obj.isoformat() if iso_obj else None

        is_complex = bool(COMPLEX_RE.search(q))
        h1_model = args.complex_model if is_complex else args.simple_model
        p1 = f"{hop1_sys}\n\nCURRENT_DATE: {q_date}\nEXCERPTS:\n{ctx1 or '(none)'}\n\nQUESTION: {q}\n\nDo NOT use any tools. Answer directly OR output NEED_MORE: ..."

        h_in = h_out = s_in = s_out = 0
        hop2_used = False
        escalated = is_complex
        merged_ctx = ctx1

        try:
            r1 = _call_kiro(h1_model, p1)
            if h1_model == args.simple_model:
                h_in += estimate_tokens(p1)
                h_out += estimate_tokens(r1)
            else:
                s_in += estimate_tokens(p1)
                s_out += estimate_tokens(r1)

            need_hop2 = ("NEED_MORE:" in r1.upper()) or (not is_complex and bool(UNCERTAIN_RE.search(r1)))
            if need_hop2:
                hop2_used = True
                escalated = True
                m = NEED_MORE_RE.search(r1)
                hop2_queries = [s.strip() for s in (m.group(1) if m else q).split("|") if s.strip()][:3]
                bm25_extra = _retrieve_hop2_extra(
                    raw_index.get(it["question_id"], []),
                    hop2_queries or [q],
                    ctx1,
                    q_iso,
                    max_tokens=args.hop2_max_tokens,
                    exhaustive=True,
                    question=q,
                )
                extra = _merge_dense_and_bm25(dense_pool, bm25_extra, ctx1, max_tokens=args.hop2_max_tokens)
                merged_ctx = f"{ctx1}\n\n## Additional Retrieved Excerpts (Dense + BM25 Hop 2)\n{extra}" if extra else ctx1
                p2 = f"{final_sys}\n\nCURRENT_DATE: {q_date}\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {q}\n\nDo NOT use any tools. Answer directly."
                s_in += estimate_tokens(p2)
                r2 = _call_kiro(args.complex_model, p2)
                s_out += estimate_tokens(r2)
                pred = r2.strip()
            else:
                pred = r1.strip()
        except Exception as e:
            pred = f"ERROR: {e}"

        try:
            qtype = it.get("question_type", "single-session-user")
            qid = it.get("question_id", "")
            jp = get_anscheck_prompt(qtype, q, gold, pred, abstention="_abs" in qid) + "\n\nDo NOT use any tools. Reply with only yes or no."
            j_raw = _call_kiro(args.judge_model, jp)
            correct = 1 if "yes" in j_raw.lower() else 0
        except Exception as e:
            correct = 0
            j_raw = f"JUDGE_ERROR: {e}"

        out = dict(it)
        out.pop("dense_pool", None)
        out["idx"] = idx
        out["prediction"] = pred
        out["correct"] = correct
        out["judge_raw"] = j_raw
        out["hop2_used"] = hop2_used
        out["escalated_sonnet"] = escalated
        out["haiku_in_tok"] = h_in
        out["haiku_out_tok"] = h_out
        out["sonnet_in_tok"] = s_in
        out["sonnet_out_tok"] = s_out
        out["retrieved_tokens"] = estimate_tokens(merged_ctx)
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
                h2 = sum(1 for r in out_recs if r.get("hop2_used"))
                esc = sum(1 for r in out_recs if r.get("escalated_sonnet"))
                print(f"[v9 tiered] {cnt}/{len(recs)} acc={100*ok/cnt:.2f}% ({ok}/{cnt}) hop2={100*h2/cnt:.1f}% sonnet={100*esc/cnt:.1f}% elapsed={time.time()-t0:.0f}s", flush=True)
    out_recs.sort(key=lambda r: r.get("idx", 0))

    n = len(out_recs)
    ok = sum(r["correct"] for r in out_recs)
    h2_cnt = sum(1 for r in out_recs if r.get("hop2_used"))
    esc_cnt = sum(1 for r in out_recs if r.get("escalated_sonnet"))
    hi = sum(r["haiku_in_tok"] for r in out_recs)
    ho = sum(r["haiku_out_tok"] for r in out_recs)
    si = sum(r["sonnet_in_tok"] for r in out_recs)
    so = sum(r["sonnet_out_tok"] for r in out_recs)
    reader_cost = (hi / 1e6) * 0.80 + (ho / 1e6) * 4.00 + (si / 1e6) * 3.00 + (so / 1e6) * 15.00
    reader_per_q = reader_cost / max(1, n)
    full_hosted_per_q = reader_per_q + args.write_cost_per_q

    key = "question_type"
    by_cat = {}
    for k in sorted(set(r.get(key, "unknown") for r in out_recs)):
        sub = [r for r in out_recs if r.get(key, "unknown") == k]
        by_cat[k] = {
            "correct": sum(r["correct"] for r in sub),
            "total": len(sub),
            "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
            "hop2_rate": round(sum(1 for r in sub if r.get("hop2_used")) / len(sub), 4),
        }

    summary = {
        "benchmark": "longmemeval_v9_tiered_dense_2hop",
        "contexts": args.contexts,
        "simple_model": args.simple_model,
        "complex_model": args.complex_model,
        "judge_model": args.judge_model,
        "total_questions": n,
        "total_correct": ok,
        "overall_accuracy": round(ok / max(1, n), 4),
        "hop2_rate": round(h2_cnt / max(1, n), 4),
        "sonnet_escalation_rate": round(esc_cnt / max(1, n), 4),
        "by_category": by_cat,
        "haiku_input_tokens": hi,
        "haiku_output_tokens": ho,
        "sonnet_input_tokens": si,
        "sonnet_output_tokens": so,
        "cost_per_task_reader_only_usd": round(reader_per_q, 5),
        "cost_per_task_full_hosted_usd": round(full_hosted_per_q, 5),
        "elapsed_sec": round(time.time() - t0, 1),
        "records": out_recs,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== V9 TIERED LONGMEMEVAL-S (Haiku 5.5 -> Sonnet 5.6, Dense+BM25 Hop 2) ===", flush=True)
    print(f"Overall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*h2_cnt/max(1,n):.1f}% | sonnet={100*esc_cnt/max(1,n):.1f}% | $/task(reader)=${reader_per_q:.5f} | $/task(full)=${full_hosted_per_q:.5f}", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%, hop2={100*v['hop2_rate']:.0f}%)", flush=True)


if __name__ == "__main__":
    main()
