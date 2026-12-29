"""LongMemEval-S benchmark harness for OpenDream (exact upstream judge prompts).

Matches Supermemory's memorybench protocol:
- Dataset: xiaowu0162/longmemeval-cleaned longmemeval_s_cleaned.json (500 Qs)
- Judge prompt: exact LongMemEval evaluate_qa.py templates (including _abs abstention)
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

READER_SYSTEM_PROMPT = """You are an accurate, helpful memory assistant answering questions about a user's past chat sessions based ONLY on the provided memories and dated conversation excerpts.
Rules:
- Read ALL provided dossiers, atomic memories, and dated conversation excerpts carefully.
- Pay close attention to [event:YYYY-MM-DD, said:YYYY-MM-DD] and [YYYY-MM-DD | session_id] timestamps.
- For knowledge-update questions (preferences/facts that changed over time), clearly give the LATEST active state.
- For temporal-reasoning or counting questions, list each relevant dated instance briefly first, calculate any date/day/week differences carefully against CURRENT_DATE, and then state the final answer.
- For recommendation/advice/preference questions, personalize your response thoroughly using the user's stated preferences, habits, constraints, and past interests.
- If the provided excerpts truly do NOT contain the requested information, explicitly state that it was not mentioned / cannot be answered from the history.
- Be thorough yet direct, preserving exact names, dates, numbers, brands, and details."""


def get_anscheck_prompt(task: str, question: str, answer: str, response: str, abstention: bool = False) -> str:
    """Exact verbatim prompt templates from xiaowu0162/LongMemEval evaluate_qa.py."""
    if not abstention:
        if task in ("single-session-user", "single-session-assistant", "multi-session"):
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, "
                "you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. "
                "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
        elif task == "temporal-reasoning":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, "
                "you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. "
                "In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
                "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. "
                "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
        elif task == "knowledge-update":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response contains some previous information along with an updated answer, "
                "the response should be considered as correct as long as the updated answer is the required answer."
                "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
        elif task == "single-session-preference":
            template = (
                "I will give you a question, a rubric for desired personalized response, and a response from a model. "
                "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
                "The model does not need to reflect all the points in the rubric. "
                "The response is correct as long as it recalls and utilizes the user's personal information correctly."
                "\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
        else:
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no."
                "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
    else:
        template = (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable. "
            "The model could say that the information is incomplete, or some other information is given but the asked information is not."
            "\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
        )
    return template.format(question, answer, response)


def extract_final_answer(text: str) -> str:
    matches = re.findall(r"(?im)^answer:\s*(.+)$", text.strip())
    if matches:
        return matches[-1].strip()
    return text.strip()


def evaluate_one(
    entry: dict,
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
) -> dict:
    qid = entry["question_id"]
    qtype = entry["question_type"]
    q = entry["question"]
    gold = str(entry["answer"])
    q_date = entry.get("question_date", "")
    store_path = store_dir / f"{qid}.json"

    ct = CostTracker(
        writer_model=writer_client.model,
        dreamer_model=writer_client.model,
        answer_model=answer_client.model,
        judge_model=judge_client.model,
    )

    if skip_ingest and store_path.exists():
        store = OpenDreamStore.load(store_path)
    else:
        store = OpenDreamStore(namespace=qid)
        pipeline = OpenDreamPipeline(
            store=store,
            writer_client=writer_client,
            dreamer_client=writer_client,
            cost_tracker=ct,
            use_tier0_gate=True,
        )
        sessions = entry.get("haystack_sessions", [])
        dates = entry.get("haystack_dates", [""] * len(sessions))
        ids = entry.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
        for s_turns, s_date, s_id in zip(sessions, dates, ids):
            turns = [
                SessionTurn(speaker=t.get("role", "user"), text=t.get("content", ""))
                for t in s_turns
            ]
            pipeline.ingest_session(turns, session_id=s_id, session_date_raw=s_date, speakers=["user"])
        if not skip_dream:
            pipeline.dream_compile_dossiers(min_facts=3, max_entities=6)
        store.save(store_path)

    retriever = HybridRetriever(store, embed_fn=embed_fn)
    if len(store.facts) > 0:
        retriever.rebuild_index()

    mem = retriever.retrieve(q, top_k_facts=top_k_facts, top_k_dossiers=top_k_dossiers, max_tokens=max_tokens)
    user_msg = (
        f"CURRENT_DATE: {q_date}\n"
        f"MEMORIES:\n{mem.context_text or '(no relevant memories)'}\n\n"
        f"QUESTION: {q}"
    )
    ans_res = answer_client.chat(
        messages=[
            {"role": "system", "content": READER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=256,
    )
    final_ans = extract_final_answer(ans_res.content)
    ct.total_retrieved_tokens += mem.estimated_tokens
    ct.answer_bucket.add(
        ans_res.input_tokens or estimate_tokens(READER_SYSTEM_PROMPT + user_msg),
        ans_res.output_tokens or estimate_tokens(ans_res.content),
    )
    ct.num_questions = 1

    j_prompt = get_anscheck_prompt(qtype, q, gold, final_ans, abstention="_abs" in qid)
    j_res = judge_client.chat(
        messages=[{"role": "user", "content": j_prompt}],
        temperature=0.0,
        max_tokens=16,
    )
    correct = 1 if "yes" in j_res.content.lower() else 0

    return {
        "question_id": qid,
        "question_type": qtype,
        "question": q,
        "gold": gold,
        "prediction": final_ans,
        "correct": correct,
        "retrieved_tokens": mem.estimated_tokens,
        "facts_total": len(store.facts),
        "cost": ct.summary(writer_self_hosted=False),
        "judge_raw": j_res.content,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="external/data/longmemeval_s_cleaned.json")
    ap.add_argument("--out", default="results/longmemeval_run.json")
    ap.add_argument("--store-dir", default="artifacts/stores/longmemeval")
    ap.add_argument("--writer-url", required=True)
    ap.add_argument("--writer-model", required=True)
    ap.add_argument("--answer-url", default=None)
    ap.add_argument("--answer-model", default=None)
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--embed-url", default=None)
    ap.add_argument("--embed-model", default=None)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--top-k-facts", type=int, default=8)
    ap.add_argument("--top-k-dossiers", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--skip-dream", action="store_true")
    args = ap.parse_args()

    data = json.load(open(args.data, encoding="utf-8"))
    subset = data[args.offset : args.offset + args.limit]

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
    embed_fn = None
    if args.embed_url and args.embed_model:
        ec = LLMClient(args.embed_url, args.embed_model, timeout=60.0)
        embed_fn = lambda texts: ec.embed(texts)

    store_dir = Path(args.store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    records: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(
                evaluate_one, e, writer_client, answer_client, judge_client,
                store_dir, embed_fn, args.skip_ingest, args.skip_dream,
                args.top_k_facts, args.top_k_dossiers, args.max_tokens,
            )
            for e in subset
        ]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            if idx % 10 == 0 or idx == len(subset):
                ok = sum(r["correct"] for r in records)
                print(f"[{idx}/{len(subset)}] running acc={100*ok/idx:.1f}% ({ok}/{idx}) elapsed={time.time()-t0:.0f}s", flush=True)

    total_q = len(records)
    total_ok = sum(r["correct"] for r in records)
    by_type = {}
    for t in sorted(set(r["question_type"] for r in records)):
        sub = [r for r in records if r["question_type"] == t]
        by_type[t] = {
            "correct": sum(r["correct"] for r in sub),
            "total": len(sub),
            "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
        }

    total_write_cost = sum(r["cost"]["write_cost_usd_total"] for r in records)
    total_ans_cost = sum(r["cost"]["answer_cost_usd_total"] for r in records)
    avg_ret_tok = sum(r["retrieved_tokens"] for r in records) / max(1, total_q)

    summary = {
        "benchmark": "LongMemEval-S",
        "writer_model": writer_client.model,
        "answer_model": answer_client.model,
        "judge_model": judge_client.model,
        "total_questions": total_q,
        "total_correct": total_ok,
        "overall_accuracy": round(total_ok / max(1, total_q), 4),
        "by_type": by_type,
        "avg_retrieved_tokens_per_q": round(avg_ret_tok, 1),
        "cost_per_task_cloud_usd": round((total_write_cost + total_ans_cost) / max(1, total_q), 5),
        "cost_per_task_self_hosted_write_usd": round(total_ans_cost / max(1, total_q), 5),
        "records": records,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== LONGMEMEVAL-S SUMMARY ===", flush=True)
    print(f"Overall: {total_ok}/{total_q} ({100*total_ok/max(1,total_q):.2f}%) | avg_ret_tok={avg_ret_tok:.0f}", flush=True)
    for k, v in by_type.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
