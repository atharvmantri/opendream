"""Quick error bucket analyzer for LoCoMo / LongMemEval eval JSON outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result_json")
    ap.add_argument("--show", type=int, default=20)
    args = ap.parse_args()

    d = json.load(open(args.result_json, encoding="utf-8"))
    recs = d.get("records", [])
    wrong = [r for r in recs if not r.get("correct")]
    print(f"File: {args.result_json}")
    print(f"Overall: {len(recs)-len(wrong)}/{len(recs)} ({100*(len(recs)-len(wrong))/max(1,len(recs)):.2f}%) | Wrong: {len(wrong)}")
    cats = Counter(r.get("category_name") or r.get("question_type") for r in wrong)
    print("Wrong by category:", dict(cats.most_common()))

    avg_tok_ok = sum(r.get("retrieved_tokens", 0) for r in recs if r.get("correct")) / max(1, len(recs) - len(wrong))
    avg_tok_bad = sum(r.get("retrieved_tokens", 0) for r in wrong) / max(1, len(wrong))
    print(f"Avg retrieved tokens: correct={avg_tok_ok:.0f} | wrong={avg_tok_bad:.0f}")

    print(f"\n--- Sample {min(args.show, len(wrong))} failures ---")
    for r in wrong[: args.show]:
        cat = r.get("category_name") or r.get("question_type")
        print(f"[{cat}] Q: {r['question']}")
        print(f"   GOLD: {r['gold']}")
        print(f"   PRED: {r['prediction']}")
        print(f"   facts={r.get('retrieved_facts')} dossiers={r.get('retrieved_dossiers')} tok={r.get('retrieved_tokens')}")


if __name__ == "__main__":
    main()
