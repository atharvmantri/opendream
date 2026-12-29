"""LoCoMo benchmark harness for OpenDream (exact Mem0 LLM-judge protocol).

Matches Supermemory's memorybench protocol:
- Dataset: snap-research/locomo data/locomo10.json (10 convs, 1,540 cat 1-4 Qs)
- Judge prompt: Mem0 ACCURACY_PROMPT (exact verbatim text)
- Categories: 1=multi-hop, 2=temporal, 3=open-domain, 4=single-hop (5 skipped)
- Tracks exact write, dream, read (retrieved), and answer token counts & $/task.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path
from typing import Optional

from opendream.cost import CostTracker, estimate_tokens
from opendream.dreamer import OpenDreamPipeline
from opendream.llm_client import LLMClient
from opendream.retriever import HybridRetriever
from opendream.schema import SessionTurn
from opendream.store import OpenDreamStore

READER_SYSTEM_PROMPT = """You are an accurate memory assistant answering questions about a conversation between two speakers based ONLY on the provided dossiers, atomic memories, and dated conversation excerpts.
Rules:
- Read ALL provided excerpts carefully, including [shared photo: ...] descriptions.
- Pay close attention to timestamps like [2023-06-09 | session_5] and [event:YYYY-MM-DD].
- Carefully resolve relative dates ("yesterday", "last week", "two weeks ago", "last year") using the session date shown in brackets. Convert them into concrete dates, months, or years.
- Carefully distinguish who did what (do NOT mix up the two speakers or friends/family mentioned).
- For temporal questions, give BOTH the resolved ISO date/range AND the session-relative phrasing if helpful (e.g. `2023-06-02 (the week before 9 June 2023)`).
- For list/multi-hop questions ("What books...", "Where has X camped...", "What events..."), include ALL distinct items found across different dated excerpts.
- For "Would X ...?" open-domain questions, give a clear Likely yes / Likely no / specific answer grounded in X's stated traits, values, and preferences.
- Show at most 1 brief sentence of reasoning if needed, then end with exactly ONE line starting with `Answer:` containing only the concise final answer."""

MEM0_ACCURACY_PROMPT = """
Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
    (1) a question (posed by one user to another user), 
    (2) a 'gold' (ground truth) answer, 
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT. 

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. 
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""

CAT_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}


def extract_final_answer(text: str) -> str:
    matches = re.findall(r"(?im)^answer:\s*(.+)$", text.strip())
    if matches:
        return matches[-1].strip()
    return text.strip()


def parse_judge_label(text: str) -> int:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
        return 1 if str(obj.get("label", "")).upper().strip() == "CORRECT" else 0
    except Exception:
        m = re.search(r'"label"\s*:\s*"(CORRECT|WRONG)"', t, re.I)
        if m:
            return 1 if m.group(1).upper() == "CORRECT" else 0
        # Fallback if judge ignored JSON format
        has_c = bool(re.search(r"\bCORRECT\b", t, re.I))
        has_w = bool(re.search(r"\bWRONG\b", t, re.I))
        if has_c and not has_w:
            return 1
        return 0


def load_sessions(conv: dict) -> list[tuple[str, str, list[SessionTurn], list[str]]]:
    c = conv["conversation"]
    sp_a = c.get("speaker_a", "Speaker A")
    sp_b = c.get("speaker_b", "Speaker B")
    speakers = [sp_a, sp_b]

    # Collect session_N keys in numeric order
    indices = sorted(
        int(k.split("_")[1])
        for k in c.keys()
        if re.fullmatch(r"session_\d+", k)
    )
    sessions = []
    for idx in indices:
        dt = c.get(f"session_{idx}_date_time", "")
        raw_turns = c.get(f"session_{idx}", [])
        turns = [
            SessionTurn(
                speaker=t.get("speaker", ""),
                text=t.get("text", ""),
                dia_id=t.get("dia_id"),
                caption=t.get("blip_caption"),
            )
            for t in raw_turns
        ]
        sessions.append((f"session_{idx}", dt, turns, speakers))
    return sessions


def make_embed_fn(embed_url: Optional[str], embed_model: Optional[str]):
    if not embed_url or not embed_model:
        return None
    client = LLMClient(base_url=embed_url, model=embed_model, timeout=60.0)
    return lambda texts: client.embed(texts)


def evaluate_conversation(
    conv_idx: int,
    conv: dict,
    writer_client: LLMClient,
    answer_client: LLMClient,
    judge_client: LLMClient,
    store_dir: Path,
    embed_fn=None,
    skip_ingest: bool = False,
    skip_dream: bool = False,
    top_k_facts: int = 8,
    top_k_dossiers: int = 2,
    max_tokens: int = 1200,
    max_qa: Optional[int] = None,
    qa_workers: int = 6,
) -> dict:
    sample_id = conv.get("sample_id", f"conv-{conv_idx}")
    store_path = store_dir / f"{sample_id}.json"
    ct = CostTracker(
        writer_model=writer_client.model,
        dreamer_model=writer_client.model,
        answer_model=answer_client.model,
        judge_model=judge_client.model,
    )

    t0 = time.time()
    if skip_ingest and store_path.exists():
        store = OpenDreamStore.load(store_path)
    else:
        store = OpenDreamStore(namespace=sample_id)
        pipeline = OpenDreamPipeline(
            store=store,
            writer_client=writer_client,
            dreamer_client=writer_client,
            cost_tracker=ct,
            use_tier0_gate=True,
        )
        sessions = load_sessions(conv)
        for sid, dt, turns, speakers in sessions:
            pipeline.ingest_session(turns, session_id=sid, session_date_raw=dt, speakers=speakers)
        if not skip_dream:
            pipeline.dream_compile_dossiers(min_facts=3, max_entities=15)
        store.save(store_path)
    ingest_sec = round(time.time() - t0, 1)

    retriever = HybridRetriever(store, embed_fn=embed_fn)
    if len(store.facts) > 0:
        retriever.rebuild_index()

    qas = [qa for qa in conv["qa"] if qa.get("category") in (1, 2, 3, 4)]
    if max_qa is not None:
        qas = qas[:max_qa]

    def _run_one(qa: dict) -> dict:
        q = qa["question"]
        gold = str(qa["answer"])
        cat = int(qa["category"])
        mem = retriever.retrieve(
            q,
            top_k_facts=top_k_facts,
            top_k_dossiers=top_k_dossiers,
            max_tokens=max_tokens,
        )
        user_msg = f"MEMORIES:\n{mem.context_text or '(no relevant memories)'}\n\nQUESTION: {q}"
        ans_res = answer_client.chat(
            messages=[
                {"role": "system", "content": READER_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=256,
        )
        final_ans = extract_final_answer(ans_res.content)

        j_res = judge_client.chat(
            messages=[
                {
                    "role": "user",
                    "content": MEM0_ACCURACY_PROMPT.format(
                        question=q, gold_answer=gold, generated_answer=final_ans
                    ),
                }
            ],
            temperature=0.0,
            max_tokens=128,
            json_mode=True,
        )
        correct = parse_judge_label(j_res.content)
        return {
            "sample_id": sample_id,
            "category": cat,
            "category_name": CAT_NAMES[cat],
            "question": q,
            "gold": gold,
            "prediction": final_ans,
            "correct": correct,
            "retrieved_tokens": mem.estimated_tokens,
            "retrieved_facts": len(mem.facts),
            "retrieved_dossiers": len(mem.dossiers),
            "ans_in_tok": ans_res.input_tokens or estimate_tokens(READER_SYSTEM_PROMPT + user_msg),
            "ans_out_tok": ans_res.output_tokens or estimate_tokens(ans_res.content),
            "judge_raw": j_res.content,
            "evidence": qa.get("evidence", []),
        }

    records: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=qa_workers) as pool:
        futs = [pool.submit(_run_one, qa) for qa in qas]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            records.append(rec)
            ct.total_retrieved_tokens += rec["retrieved_tokens"]
            ct.answer_bucket.add(rec["ans_in_tok"], rec["ans_out_tok"])
            ct.num_questions += 1

    n = len(records)
    n_correct = sum(r["correct"] for r in records)
    print(
        f"[{sample_id}] {n_correct}/{n} ({100*n_correct/max(1,n):.1f}%) | "
        f"facts={len(store.facts)} (active={store.active_fact_count()}) | "
        f"dossiers={len(store.dossiers)} | ingest={ingest_sec}s | "
        f"avg_ret_tok={ct.total_retrieved_tokens/max(1,n):.0f}",
        flush=True,
    )
    return {
        "sample_id": sample_id,
        "num_questions": n,
        "num_correct": n_correct,
        "accuracy": n_correct / max(1, n),
        "facts_total": len(store.facts),
        "facts_active": store.active_fact_count(),
        "dossiers": len(store.dossiers),
        "ingest_sec": ingest_sec,
        "cost": ct.summary(writer_self_hosted=False),
        "cost_self_hosted": ct.summary(writer_self_hosted=True),
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="external/data/locomo10.json")
    ap.add_argument("--out", default="results/locomo_run.json")
    ap.add_argument("--store-dir", default="artifacts/stores/locomo")
    ap.add_argument("--writer-url", required=True)
    ap.add_argument("--writer-model", required=True)
    ap.add_argument("--answer-url", default=None)
    ap.add_argument("--answer-model", default=None)
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--embed-url", default=None)
    ap.add_argument("--embed-model", default=None)
    ap.add_argument("--convs", default="0", help="Comma-separated conv indices or 'all'")
    ap.add_argument("--max-qa", type=int, default=None)
    ap.add_argument("--top-k-facts", type=int, default=8)
    ap.add_argument("--top-k-dossiers", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--qa-workers", type=int, default=6)
    ap.add_argument("--conv-workers", type=int, default=1)
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--skip-dream", action="store_true")
    args = ap.parse_args()

    data = json.load(open(args.data, encoding="utf-8"))
    if args.convs.strip().lower() == "all":
        conv_indices = list(range(len(data)))
    else:
        conv_indices = [int(x.strip()) for x in args.convs.split(",") if x.strip()]

    writer_client = LLMClient(args.writer_url, args.writer_model, timeout=180.0)
    answer_client = LLMClient(
        args.answer_url or args.writer_url,
        args.answer_model or args.writer_model,
        timeout=120.0,
    )
    judge_client = LLMClient(
        args.judge_url or args.answer_url or args.writer_url,
        args.judge_model or args.answer_model or args.writer_model,
        timeout=120.0,
    )
    embed_fn = make_embed_fn(args.embed_url, args.embed_model)
    store_dir = Path(args.store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)

    conv_results = []
    if args.conv_workers > 1 and len(conv_indices) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.conv_workers) as pool:
            futs = [
                pool.submit(
                    evaluate_conversation,
                    i, data[i], writer_client, answer_client, judge_client,
                    store_dir, embed_fn, args.skip_ingest, args.skip_dream,
                    args.top_k_facts, args.top_k_dossiers, args.max_tokens,
                    args.max_qa, args.qa_workers,
                )
                for i in conv_indices
            ]
            for fut in futs:
                conv_results.append(fut.result())
    else:
        for i in conv_indices:
            conv_results.append(
                evaluate_conversation(
                    i, data[i], writer_client, answer_client, judge_client,
                    store_dir, embed_fn, args.skip_ingest, args.skip_dream,
                    args.top_k_facts, args.top_k_dossiers, args.max_tokens,
                    args.max_qa, args.qa_workers,
                )
            )

    all_records = [r for cr in conv_results for r in cr["records"]]
    total_q = len(all_records)
    total_ok = sum(r["correct"] for r in all_records)
    by_cat = {}
    for cat_id in (1, 2, 3, 4):
        sub = [r for r in all_records if r["category"] == cat_id]
        if sub:
            by_cat[CAT_NAMES[cat_id]] = {
                "correct": sum(r["correct"] for r in sub),
                "total": len(sub),
                "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
            }

    total_write_cost = sum(cr["cost"]["write_cost_usd_total"] for cr in conv_results)
    total_ans_cost = sum(cr["cost"]["answer_cost_usd_total"] for cr in conv_results)
    avg_ret_tok = sum(r["retrieved_tokens"] for r in all_records) / max(1, total_q)

    summary = {
        "benchmark": "LoCoMo (cat 1-4, Mem0 LLM judge)",
        "writer_model": writer_client.model,
        "answer_model": answer_client.model,
        "judge_model": judge_client.model,
        "convs": conv_indices,
        "total_questions": total_q,
        "total_correct": total_ok,
        "overall_accuracy": round(total_ok / max(1, total_q), 4),
        "by_category": by_cat,
        "avg_retrieved_tokens_per_q": round(avg_ret_tok, 1),
        "total_write_cost_usd": round(total_write_cost, 5),
        "total_answer_cost_usd": round(total_ans_cost, 5),
        "cost_per_task_cloud_usd": round((total_write_cost + total_ans_cost) / max(1, total_q), 5),
        "cost_per_task_self_hosted_write_usd": round(total_ans_cost / max(1, total_q), 5),
        "settings": {
            "top_k_facts": args.top_k_facts,
            "top_k_dossiers": args.top_k_dossiers,
            "max_tokens": args.max_tokens,
            "embed_model": args.embed_model,
        },
        "conversations": [
            {k: v for k, v in cr.items() if k != "records"} for cr in conv_results
        ],
        "records": all_records,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== LOCOMO SUMMARY ===", flush=True)
    print(f"Overall: {total_ok}/{total_q} ({100*total_ok/max(1,total_q):.2f}%) | avg_ret_tok={avg_ret_tok:.0f}", flush=True)
    print(f"Cost/task (cloud writer + Sonnet): ${summary['cost_per_task_cloud_usd']:.5f} | (self-hosted writer): ${summary['cost_per_task_self_hosted_write_usd']:.5f}", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:12s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
