"""Re-judge already-generated predictions with `kiro-cli` (e.g. claude-sonnet-5.6).

Fixes false-negative judging from smaller judges (like haiku-5.5 on LongMemEval-S)
without regenerating any answers.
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

from scripts.eval_contexts_kiro import _call_kiro
from scripts.eval_locomo import MEM0_ACCURACY_PROMPT, parse_judge_label
from scripts.eval_longmemeval import get_anscheck_prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", choices=["longmemeval", "locomo"], required=True)
    ap.add_argument("--judge-model", default="claude-sonnet-5.6")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    src = json.loads(Path(args.input).read_text(encoding="utf-8"))
    recs = src.get("records", src) if isinstance(src, dict) else src

    ckpt_path = Path(str(args.out) + ".jsonl")
    done_by_idx: dict[int, dict] = {}
    if args.resume and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if "idx" in obj and not str(obj.get("judge_raw", "")).startswith("JUDGE_ERROR:"):
                    done_by_idx[int(obj["idx"])] = obj
            except Exception:
                continue
        print(f"[resume] Loaded {len(done_by_idx)}/{len(recs)} re-judged items", flush=True)

    lock = threading.Lock()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    def _judge_one(pair: tuple[int, dict]) -> dict:
        idx, it = pair
        q = it["question"]
        gold = str(it["gold"])
        pred = str(it.get("prediction", ""))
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
        out["prev_correct"] = it.get("correct", 0)
        out["correct"] = correct
        out["judge_raw"] = j_raw
        if args.resume:
            with lock:
                with open(ckpt_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(out) + "\n")
        return out

    t0 = time.time()
    out_recs: list[dict] = list(done_by_idx.values())
    todo = [(i, it) for i, it in enumerate(recs) if i not in done_by_idx]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_judge_one, pair) for pair in todo]
        for fut in concurrent.futures.as_completed(futs):
            out_recs.append(fut.result())
            cnt = len(out_recs)
            if cnt % 25 == 0 or cnt == len(recs):
                ok = sum(r["correct"] for r in out_recs)
                print(f"[rejudge {args.bench}] {cnt}/{len(recs)} running={100*ok/cnt:.2f}% ({ok}/{cnt}) elapsed={time.time()-t0:.0f}s", flush=True)
    out_recs.sort(key=lambda r: r.get("idx", 0))

    n = len(out_recs)
    ok = sum(r["correct"] for r in out_recs)
    prev_ok = sum(int(r.get("prev_correct", 0)) for r in out_recs)
    key = "category_name" if args.bench == "locomo" else "question_type"
    by_cat = {}
    for k in sorted(set(r.get(key, "unknown") for r in out_recs)):
        sub = [r for r in out_recs if r.get(key, "unknown") == k]
        by_cat[k] = {
            "correct": sum(r["correct"] for r in sub),
            "prev_correct": sum(int(r.get("prev_correct", 0)) for r in sub),
            "total": len(sub),
            "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
        }

    summary = dict(src) if isinstance(src, dict) else {}
    summary.update({
        "judge_model": args.judge_model,
        "prev_total_correct": prev_ok,
        "total_questions": n,
        "total_correct": ok,
        "overall_accuracy": round(ok / max(1, n), 4),
        "by_category": by_cat,
        "rejudge_elapsed_sec": round(time.time() - t0, 1),
        "records": out_recs,
    })
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== REJUDGED {args.bench.upper()} (judge={args.judge_model}) ===", flush=True)
    print(f"Overall: {prev_ok}/{n} ({100*prev_ok/max(1,n):.2f}%) -> {ok}/{n} ({100*ok/max(1,n):.2f}%) | delta={ok-prev_ok:+d} ({100*(ok-prev_ok)/max(1,n):+.2f} pts)", flush=True)
    for k, v in by_cat.items():
        d = v["correct"] - v["prev_correct"]
        print(f"  {k:28s}: {v['prev_correct']:3d} -> {v['correct']:3d}/{v['total']:3d} ({100*v['accuracy']:5.1f}%, {d:+d})", flush=True)


if __name__ == "__main__":
    main()
