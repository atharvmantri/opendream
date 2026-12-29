"""Full A100 end-to-end eval of OUR OWN trained Dreamer-1-7B v2 (LoCoMo 1,540 Qs + LongMemEval-S 500 Qs).

Phase 1: vLLM ingest using /content/checkpoints/dreamer1-7b-v2-merged (Tier-1 AtomicFacts + Tier-2 EntityDossiers).
Phase 2: Fixed v3 sort-after-pack dual-tier retrieval (`bge-large-en-v1.5` global cache + `bge-reranker-v2-m3`).
         - LoCoMo: window_size=4, stride=2
         - LongMemEval-S: window_size=1 (un-diluted user turns + paired short assistant replies)
Phase 3: vLLM Qwen2.5-32B-Instruct-AWQ (or 72B-AWQ on 80GB) answering + exact Mem0 / LongMemEval judges.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from vllm import LLM, SamplingParams

from opendream.dreamer import DOSSIER_SYSTEM_PROMPT, EXTRACTOR_SYSTEM_PROMPT, _extract_json_obj, parse_delta_ops
from opendream.gate import filter_turns
from opendream.retriever import HybridRetriever
from opendream.schema import DeltaOp, EntityDossier, SessionTurn
from opendream.store import OpenDreamStore
from opendream.temporal import anchor_relative_dates, parse_session_date
from scripts.eval_locomo import (
    CAT_NAMES,
    MEM0_ACCURACY_PROMPT,
    READER_SYSTEM_PROMPT as LOCOMO_READER_PROMPT,
    extract_final_answer,
    load_sessions,
    parse_judge_label,
)
from scripts.eval_longmemeval import (
    READER_SYSTEM_PROMPT as LME_READER_PROMPT,
    get_anscheck_prompt,
)


def _chunk_turns(turns: list[SessionTurn], iso_date: str | None, max_chars: int = 3400):
    lines = []
    for t in turns:
        text, _ = anchor_relative_dates(t.text, iso_date)
        if len(text) > max_chars:
            for s in range(0, len(text), max_chars):
                lines.append(f"{t.speaker}: {text[s:s+max_chars]}")
            continue
        line = f"{t.speaker}: {text}"
        if t.caption:
            line += f" [shared photo: {t.caption}]"
        lines.append(line)
    chunks, cur, cur_len = [], [], 0
    for line in lines:
        if cur and cur_len + len(line) > max_chars:
            chunks.append("\n".join(cur))
            cur, cur_len = [line], len(line)
        else:
            cur.append(line)
            cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return lines, chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer-model", default="/content/checkpoints/dreamer1-7b-v2-merged")
    ap.add_argument("--reader-model", default="Qwen/Qwen2.5-32B-Instruct-AWQ")
    ap.add_argument("--locomo-data", default="/content/opendream/external/data/locomo10.json")
    ap.add_argument("--lme-data", default="/content/opendream/external/data/longmemeval_s_cleaned.json")
    ap.add_argument("--store-dir", default="/content/stores_v2")
    ap.add_argument("--out-dir", default="/content/results_v2")
    ap.add_argument("--max-tokens", type=int, default=2400)
    ap.add_argument("--lme-limit", type=int, default=500)
    ap.add_argument("--skip-ingest", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    locomo_store_dir = Path(args.store_dir) / "locomo"
    lme_store_dir = Path(args.store_dir) / "lme"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    locomo_store_dir.mkdir(parents=True, exist_ok=True)
    lme_store_dir.mkdir(parents=True, exist_ok=True)

    locomo_data = json.load(open(args.locomo_data, encoding="utf-8"))
    lme_data = json.load(open(args.lme_data, encoding="utf-8"))[: args.lme_limit]
    write_stats = {"locomo_in": 0, "locomo_out": 0, "lme_in": 0, "lme_out": 0}

    # ---------- PHASE 1: vLLM Ingestion with OUR OWN Dreamer-1-7B v2 ----------
    if not args.skip_ingest:
        print(f"=== PHASE 1: Ingest with {args.writer_model} ===", flush=True)
        w_llm = LLM(model=args.writer_model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, trust_remote_code=True)
        w_tok = w_llm.get_tokenizer()
        w_sp = SamplingParams(temperature=0.0, max_tokens=512)
        d_sp = SamplingParams(temperature=0.0, max_tokens=400)

        def _fmt(sp: str, up: str) -> str:
            return w_tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)

        # LoCoMo: step session-by-session across all 10 convs batched
        stores = [OpenDreamStore(namespace=c.get("sample_id", f"conv-{i}")) for i, c in enumerate(locomo_data)]
        sess_lists = [load_sessions(c) for c in locomo_data]
        for s_idx in range(max(len(s) for s in sess_lists)):
            bp, bm = [], []
            for ci, s_list in enumerate(sess_lists):
                if s_idx >= len(s_list):
                    continue
                sess_id, dt, turns, speakers = s_list[s_idx]
                iso_obj = parse_session_date(dt)
                iso = iso_obj.isoformat() if iso_obj else dt
                kept, _, _ = filter_turns(turns)
                if not kept:
                    stores[ci].sessions_ingested += 1
                    continue
                lines, chunks = _chunk_turns(kept, iso)
                for line in lines:
                    stores[ci].turns.append({"session_id": sess_id, "date": iso or "", "speaker": line.split(":", 1)[0], "text": line})
                for ch_idx, ch in enumerate(chunks):
                    ex = stores[ci].find_related_existing(ch, entities=speakers, limit=10)
                    ex_str = "\n".join(f"{f.id} | {f.render_compact()}" for f in ex) if ex else "(none)"
                    bp.append(_fmt(EXTRACTOR_SYSTEM_PROMPT, f"SESSION_DATE: {iso or 'unknown'}\nEXISTING_MEMORIES:\n{ex_str}\n\nSESSION_TRANSCRIPT:\n{ch}"))
                    bm.append((ci, sess_id, ch_idx, iso, speakers))
                stores[ci].sessions_ingested += 1
            if bp:
                outs = w_llm.generate(bp, w_sp, use_tqdm=False)
                for (ci, sess_id, ch_idx, iso, speakers), o in zip(bm, outs):
                    write_stats["locomo_in"] += len(o.prompt_token_ids)
                    write_stats["locomo_out"] += len(o.outputs[0].token_ids)
                    stores[ci].apply_ops(parse_delta_ops(o.outputs[0].text), source_id=f"{sess_id}#c{ch_idx}", session_date=iso, speakers=speakers)

        # Tier-2 Entity Dossiers
        dp, dm = [], []
        for ci, st in enumerate(stores):
            for ent in st.dirty_entities(min_facts=3)[:12]:
                facts = st.get_entity_facts(ent, include_inactive=True, limit=60)
                if len(facts) >= 3:
                    dp.append(_fmt(DOSSIER_SYSTEM_PROMPT, f"ENTITY: {ent}\nATOMIC_FACTS (chronological):\n" + "\n".join(f"- {f.render_compact()}" for f in facts)))
                    dm.append((ci, ent, facts))
        if dp:
            douts = w_llm.generate(dp, d_sp, use_tqdm=False)
            for (ci, ent, facts), o in zip(dm, douts):
                write_stats["locomo_in"] += len(o.prompt_token_ids)
                write_stats["locomo_out"] += len(o.outputs[0].token_ids)
                dj = _extract_json_obj(o.outputs[0].text)
                if dj.get("summary"):
                    stores[ci].set_dossier(EntityDossier(
                        entity=ent,
                        summary=str(dj.get("summary", "")).strip(),
                        timeline=[str(x) for x in (dj.get("timeline") or [])][:12],
                        preferences=[str(x) for x in (dj.get("preferences") or [])][:10],
                        relationships=[str(x) for x in (dj.get("relationships") or [])][:8],
                        updated_at=facts[-1].session_date,
                        fact_count=len(facts),
                        dirty=False,
                    ))
        for st in stores:
            st.save(locomo_store_dir / f"{st.namespace}.json")
        print(f"LoCoMo ingest done ({time.time()-t0:.1f}s) | total_facts={sum(len(s.facts) for s in stores)}", flush=True)

        # LongMemEval-S: deduplicated user-centric extraction + un-diluted paired turns
        t_lme = time.time()
        unique_jobs, seen_ck, entry_meta = [], set(), []
        for e in lme_data:
            sessions = e.get("haystack_sessions", [])
            dates = e.get("haystack_dates", [""] * len(sessions))
            ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
            per_e = []
            for s_turns, s_date, s_id in zip(sessions, dates, ids):
                iso_obj = parse_session_date(s_date)
                iso = iso_obj.isoformat() if iso_obj else s_date
                all_turns = [SessionTurn(speaker=t.get("role", "user"), text=t.get("content", "")) for t in s_turns]
                kept, _, _ = filter_turns(all_turns)
                if not kept:
                    continue
                lines = []
                for ti, t in enumerate(kept):
                    if t.speaker.lower() == "user":
                        txt, _ = anchor_relative_dates(t.text[:1000], iso)
                        paired = f"user: {txt}"
                        if ti + 1 < len(kept) and kept[ti + 1].speaker.lower() == "assistant" and 0 < len(kept[ti + 1].text) <= 400:
                            paired += f"\nassistant: {kept[ti+1].text}"
                        lines.append(paired)
                    else:
                        lines.append(f"assistant: {t.text[:800]}")
                ext_turns = [SessionTurn(speaker=t.speaker, text=t.text[:1200]) for t in kept if t.speaker.lower() == "user" or len(t.text) <= 500]
                _, chunks = _chunk_turns(ext_turns, iso, max_chars=3600)
                keys = []
                for ch in chunks:
                    ck = hashlib.sha256(f"{iso}||{ch}".encode()).hexdigest()[:16]
                    keys.append(ck)
                    if ck not in seen_ck:
                        seen_ck.add(ck)
                        unique_jobs.append((ck, iso or "unknown", ch))
                per_e.append((s_id, iso or "", lines, keys))
            entry_meta.append((e, per_e))

        print(f"LongMemEval-S: {len(lme_data)} Qs -> {len(unique_jobs)} unique chunks", flush=True)
        lp = []
        for _, dt, ch in unique_jobs:
            p = _fmt(EXTRACTOR_SYSTEM_PROMPT, f"SESSION_DATE: {dt}\nEXISTING_MEMORIES:\n(none)\n\nSESSION_TRANSCRIPT:\n{ch}")
            ids = w_tok.encode(p)
            if len(ids) > 7600:
                p = w_tok.decode(ids[:7600])
            lp.append(p)
        lme_cache = {}
        louts = w_llm.generate(lp, SamplingParams(temperature=0.0, max_tokens=360), use_tqdm=False)
        for (ck, _, _), o in zip(unique_jobs, louts):
            write_stats["lme_in"] += len(o.prompt_token_ids)
            write_stats["lme_out"] += len(o.outputs[0].token_ids)
            lme_cache[ck] = [op.model_dump() for op in parse_delta_ops(o.outputs[0].text)]

        for e, per_e in entry_meta:
            qid = e["question_id"]
            st = OpenDreamStore(namespace=qid)
            for s_id, iso, lines, keys in per_e:
                for line in lines:
                    st.turns.append({"session_id": s_id, "date": iso, "speaker": line.split(":", 1)[0], "text": line})
                for ci, ck in enumerate(keys):
                    ops = [DeltaOp(**d) for d in lme_cache.get(ck, [])]
                    if ops:
                        st.apply_ops(ops, source_id=f"{s_id}#c{ci}", session_date=iso, speakers=["user"])
                st.sessions_ingested += 1
            st.save(lme_store_dir / f"{qid}.json")

        (out_dir / "write_stats.json").write_text(json.dumps(write_stats, indent=2), encoding="utf-8")
        print(f"LongMemEval-S ingest done ({time.time()-t_lme:.1f}s)", flush=True)
        del w_llm
        gc.collect()
        torch.cuda.empty_cache()
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel
            destroy_model_parallel()
        except Exception:
            pass
    else:
        ws = out_dir / "write_stats.json"
        if ws.exists():
            write_stats = json.loads(ws.read_text(encoding="utf-8"))

    # ---------- PHASE 2: Fixed v3 Sort-After-Pack Dual-Tier Retrieval ----------
    print("=== PHASE 2: Dual-Tier Retrieval (bge-large + bge-reranker-v2-m3, FP16, cached) ===", flush=True)
    t_ret = time.time()
    embedder = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cuda")
    embedder.half()
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda", max_length=384)
    reranker.model.half()
    cache = {}

    def embed_fn(texts: list[str]) -> list[list[float]]:
        miss, seen = [], set()
        for t in texts:
            if t not in cache and t not in seen:
                seen.add(t)
                miss.append(t)
        if miss:
            vecs = embedder.encode(miss, batch_size=512, normalize_embeddings=True, show_progress_bar=False)
            for t, v in zip(miss, vecs):
                cache[t] = v.tolist()
        return [cache[t] for t in texts]

    def rerank_fn(q: str, docs: list[str]) -> list[float]:
        return [float(s) for s in reranker.predict([(q, d) for d in docs], batch_size=128, show_progress_bar=False)]

    locomo_items = []
    for ci, c in enumerate(locomo_data):
        sid = c.get("sample_id", "conv")
        st = OpenDreamStore.load(locomo_store_dir / f"{sid}.json")
        retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=4)
        retr.rebuild_index()
        for qa in c["qa"]:
            if qa.get("category") not in (1, 2, 3, 4):
                continue
            mem = retr.retrieve(qa["question"], top_k_facts=15, top_k_dossiers=2, top_k_turns=12, max_tokens=args.max_tokens, max_per_session=3)
            locomo_items.append({"sample_id": sid, "category": int(qa["category"]), "category_name": CAT_NAMES[int(qa["category"])], "question": qa["question"], "gold": str(qa["answer"]), "context": mem.context_text, "retrieved_tokens": mem.estimated_tokens})
        print(f"  [ret locomo] {ci+1}/{len(locomo_data)} cache={len(cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

    lme_items = []
    for ei, e in enumerate(lme_data):
        qid = e["question_id"]
        st = OpenDreamStore.load(lme_store_dir / f"{qid}.json")
        retr = HybridRetriever(st, embed_fn=embed_fn, rerank_fn=rerank_fn, window_size=1)
        retr.rebuild_index()
        mem = retr.retrieve(e["question"], top_k_facts=15, top_k_dossiers=2, top_k_turns=15, max_tokens=args.max_tokens, max_per_session=3)
        lme_items.append({"question_id": qid, "question_type": e["question_type"], "question_date": e.get("question_date", ""), "question": e["question"], "gold": str(e["answer"]), "context": mem.context_text, "retrieved_tokens": mem.estimated_tokens})
        if (ei + 1) % 50 == 0 or (ei + 1) == len(lme_data):
            print(f"  [ret lme] {ei+1}/{len(lme_data)} cache={len(cache)} elapsed={time.time()-t_ret:.1f}s", flush=True)

    del embedder, reranker
    gc.collect()
    torch.cuda.empty_cache()

    # ---------- PHASE 3: Batched Answering & Exact Upstream Judging ----------
    print(f"=== PHASE 3: vLLM Reader/Judge ({args.reader_model}) ===", flush=True)
    r_llm = LLM(model=args.reader_model, dtype="float16", quantization="awq" if "awq" in args.reader_model.lower() else None, gpu_memory_utilization=0.92, max_model_len=6144, trust_remote_code=True)
    r_tok = r_llm.get_tokenizer()

    def _rf(sp, up):
        msgs = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": up}]
        return r_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # LoCoMo
    l_ans = r_llm.generate([_rf(LOCOMO_READER_PROMPT, f"MEMORIES:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in locomo_items], SamplingParams(temperature=0.0, max_tokens=220), use_tqdm=False)
    l_in = l_out = 0
    for it, o in zip(locomo_items, l_ans):
        l_in += len(o.prompt_token_ids)
        l_out += len(o.outputs[0].token_ids)
        it["prediction"] = extract_final_answer(o.outputs[0].text)
    l_jdg = r_llm.generate([_rf(None, MEM0_ACCURACY_PROMPT.format(question=it["question"], gold_answer=it["gold"], generated_answer=it["prediction"])) for it in locomo_items], SamplingParams(temperature=0.0, max_tokens=120), use_tqdm=False)
    for it, o in zip(locomo_items, l_jdg):
        it["correct"] = parse_judge_label(o.outputs[0].text)
        it["judge_raw"] = o.outputs[0].text

    # LongMemEval-S
    m_ans = r_llm.generate([_rf(LME_READER_PROMPT, f"CURRENT_DATE: {it['question_date']}\nMEMORIES:\n{it['context'] or '(none)'}\n\nQUESTION: {it['question']}") for it in lme_items], SamplingParams(temperature=0.0, max_tokens=320), use_tqdm=False)
    m_in = m_out = 0
    for it, o in zip(lme_items, m_ans):
        m_in += len(o.prompt_token_ids)
        m_out += len(o.outputs[0].token_ids)
        it["prediction"] = o.outputs[0].text.strip()
    m_jdg = r_llm.generate([_rf(None, get_anscheck_prompt(it["question_type"], it["question"], it["gold"], it["prediction"], abstention="_abs" in it["question_id"])) for it in lme_items], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    for it, o in zip(lme_items, m_jdg):
        it["correct"] = 1 if "yes" in o.outputs[0].text.lower() else 0
        it["judge_raw"] = o.outputs[0].text

    def _save(items, key, ain, aout, win, wout, name, fname):
        n = len(items)
        ok = sum(x["correct"] for x in items)
        by_cat = {}
        for k in sorted(set(x[key] for x in items)):
            sub = [x for x in items if x[key] == k]
            by_cat[k] = {"correct": sum(x["correct"] for x in sub), "total": len(sub), "accuracy": round(sum(x["correct"] for x in sub) / len(sub), 4)}
        w_cost = (win / 1e6) * 0.05 + (wout / 1e6) * 0.10
        a_sonnet = (ain / 1e6) * 3.00 + (aout / 1e6) * 15.00
        a_32b = (ain / 1e6) * 0.15 + (aout / 1e6) * 0.40
        res = {
            "benchmark": name,
            "writer_model": args.writer_model,
            "reader_model": args.reader_model,
            "total_questions": n,
            "total_correct": ok,
            "overall_accuracy": round(ok / max(1, n), 4),
            "by_category": by_cat,
            "avg_retrieved_tokens_per_q": round(sum(x["retrieved_tokens"] for x in items) / max(1, n), 1),
            "write_input_tokens": win,
            "write_output_tokens": wout,
            "answer_input_tokens": ain,
            "answer_output_tokens": aout,
            "cost_per_task_sonnet_usd": round((w_cost + a_sonnet) / max(1, n), 5),
            "cost_per_task_32b_api_usd": round((w_cost + a_32b) / max(1, n), 5),
            "cost_per_task_self_hosted_usd": 0.0,
            "records": items,
        }
        (out_dir / fname).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\n=== {name} ===\nOverall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | avg_ret={res['avg_retrieved_tokens_per_q']} | $/q(sonnet)=${res['cost_per_task_sonnet_usd']:.5f} | $/q(32b)=${res['cost_per_task_32b_api_usd']:.5f}", flush=True)
        for k, v in by_cat.items():
            print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)

    _save(locomo_items, "category_name", l_in, l_out, write_stats["locomo_in"], write_stats["locomo_out"], "LoCoMo (Dreamer-1-7B v2)", "final_locomo_dreamer1_v2.json")
    _save(lme_items, "question_type", m_in, m_out, write_stats["lme_in"], write_stats["lme_out"], "LongMemEval-S (Dreamer-1-7B v2)", "final_longmemeval_dreamer1_v2.json")


if __name__ == "__main__":
    main()
