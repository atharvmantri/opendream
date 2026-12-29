"""OpenDream v4: 2-Hop Agentic Dual-Granularity Retrieval Benchmark Harness.

Designed to shatter Supermemory Learner-1 (93.0% LoCoMo / 94.0% LongMemEval-S @ $0.028/task):
- Deterministic relative-date anchoring (zero LLM cost).
- Dual-granularity indexing:
  * LoCoMo: 4-turn overlapping anchored windows (stride=2, preserves [shared photo: ...]).
  * LongMemEval-S: un-diluted window_size=1 anchored user turns (+ short adjacent reply <=450 chars)
    and separate concise assistant turns (<=900 chars).
- Global text-hash embedding cache (batched calls to `databricks-qwen3-embedding-0-6b`).
- Hybrid `0.70 * dense + 0.30 * BM25` with per-session diversity caps + sort-AFTER-pack.
- Conditional 2-Hop Agentic Retrieval:
  * Hop 1 reads top excerpts (<=1,600 tokens). If fully supported, answers immediately (~70-75% of Qs).
  * Only if missing a link/entity/date/multi-hop item, emits `NEED_MORE: <q1> | <q2>`.
  * Hop 2 searches those targeted queries, merges up to 1,000 extra non-duplicate tokens chronologically,
    and produces the final answer.
- Exact upstream judging:
  * LoCoMo: verbatim Mem0 ACCURACY_PROMPT.
  * LongMemEval-S: verbatim evaluate_qa.py templates (including _abs abstention).

Security: reads DATABRICKS_TOKEN from environment only (never hardcoded).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opendream.cost import estimate_tokens
from opendream.temporal import anchor_relative_dates, parse_session_date
from scripts.eval_locomo import (
    CAT_NAMES,
    MEM0_ACCURACY_PROMPT,
    extract_final_answer,
    parse_judge_label,
)
from scripts.eval_longmemeval import get_anscheck_prompt

_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "about", "what", "which", "who", "whom",
    "where", "when", "why", "how", "and", "or", "but", "if", "then", "that",
    "this", "these", "those", "it", "its", "they", "them", "their", "she",
    "her", "he", "him", "his", "we", "our", "you", "your", "i", "me", "my",
}

HOP1_LOCOMO_SYS = """You are an ultra-accurate memory assistant answering questions about a conversation between two speakers based ONLY on the provided dated excerpts.
Rules:
- Read ALL provided excerpts carefully, including [shared photo: ...] descriptions.
- Resolve relative dates ("yesterday", "last week", "two weeks ago", "last year") using the session date in brackets `[YYYY-MM-DD | session_X]`. Convert them to concrete dates/months/years AND keep the phrasing clear.
- Distinguish carefully who did what (never mix up the two speakers or people mentioned).
- If the excerpts ALREADY clearly answer the question, write at most 1 short reasoning line and end with exactly ONE line: `Answer: <concise final answer>`.
- ONLY if a crucial fact, country/name, date, or additional item for a multi-hop/list question is MISSING from the excerpts, output ONLY: `NEED_MORE: <search query 1> | <search query 2>` (concise keywords only, no extra text)."""

FINAL_LOCOMO_SYS = """You are an ultra-accurate memory assistant answering questions about a conversation between two speakers based ONLY on the provided dated excerpts.
Rules:
- Read ALL provided excerpts carefully, including [shared photo: ...] descriptions.
- Resolve relative dates against the session date in brackets `[YYYY-MM-DD | session_X]` into concrete dates/months/years.
- For list/multi-hop questions, include ALL distinct items found across different dated excerpts.
- For "Would X ...?" open-domain questions, answer clearly (Likely yes / Likely no / specific) grounded in X's stated values, traits, and preferences.
- Write at most 1 short reasoning line and end with exactly ONE line: `Answer: <concise final answer>`."""

HOP1_LME_SYS = """You are an ultra-accurate, helpful memory assistant answering questions about a user's past chat sessions based ONLY on the provided dated excerpts.
Rules:
- Pay close attention to `[YYYY-MM-DD | session_id]` timestamps and CURRENT_DATE.
- For knowledge-update questions (facts/preferences that changed), report the LATEST active state.
- For temporal/counting questions, list each dated instance briefly and calculate day/week/month differences carefully against CURRENT_DATE.
- For recommendation/preference questions, personalize thoroughly using the user's stated preferences, habits, and constraints.
- If the excerpts ALREADY contain the information needed (or the question is clearly asking about something never discussed anywhere), answer directly and thoroughly.
- ONLY if a specific fact/session/date/entity is likely in another session not shown here (or you need more instances to count/compare accurately), output ONLY: `NEED_MORE: <search query 1> | <search query 2>`."""

FINAL_LME_SYS = """You are an ultra-accurate, helpful memory assistant answering questions about a user's past chat sessions based ONLY on the provided dated excerpts.
Rules:
- Pay close attention to `[YYYY-MM-DD | session_id]` timestamps and CURRENT_DATE.
- For knowledge-update questions, report the LATEST active state clearly.
- For temporal/counting questions, list each dated instance briefly, calculate differences carefully against CURRENT_DATE, and state the final answer.
- For recommendation/preference questions, personalize thoroughly using the user's stated preferences, habits, and past context.
- If the excerpts truly do NOT contain the requested information, state clearly that it was not mentioned / cannot be answered from the history."""


def tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 1 and w not in _STOP]


def build_bm25(docs: list[list[str]]) -> tuple[dict[str, float], float]:
    n = len(docs)
    if n == 0:
        return {}, 1.0
    df: Counter[str] = Counter()
    tot = 0
    for d in docs:
        tot += len(d)
        for t in set(d):
            df[t] += 1
    avgdl = max(1.0, tot / n)
    idf = {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    return idf, avgdl


def score_bm25(docs: list[list[str]], idf: dict[str, float], avgdl: float, q_toks: list[str]) -> np.ndarray:
    n = len(docs)
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or not q_toks:
        return out
    qu = list(dict.fromkeys(q_toks))
    for i, d in enumerate(docs):
        if not d:
            continue
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for t in qu:
            f = tf.get(t)
            if f:
                s += idf.get(t, 0.0) * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl / avgdl))
        out[i] = s
    return out


class DatabricksClient:
    def __init__(self, base_url: str, token: str, chat_model: str, embed_model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.chat_model = chat_model
        self.embed_model = embed_model
        self._embed_cache: dict[str, np.ndarray] = {}

    def _post(self, endpoint: str, payload: dict[str, Any], timeout: float = 90.0, retries: int = 6) -> dict:
        url = f"{self.base_url}/serving-endpoints/{endpoint}/invocations"
        body = json.dumps(payload).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        last_err: Exception | None = None
        for attempt in range(retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last_err = e
                code = getattr(e, "code", None)
                wait = min(20.0, (2.0 ** attempt) * (1.8 if code == 429 else 1.0))
                if attempt < retries - 1:
                    time.sleep(wait)
        raise RuntimeError(f"Databricks call failed ({endpoint}): {last_err}")

    def chat(self, model: str, messages: list[dict[str, str]], max_tokens: int = 300, temperature: float = 0.0) -> tuple[str, int, int]:
        res = self._post(model, {"messages": messages, "max_tokens": max_tokens, "temperature": temperature})
        choice = res["choices"][0]
        msg = choice.get("message", {})
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif isinstance(p, str):
                    parts.append(p)
            content = "\n".join(parts)
        text = str(content or "").strip()
        # Strip <think>...</think> blocks if a reasoning model emits them
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        usage = res.get("usage") or {}
        return text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)

    def embed_many(self, texts: list[str], batch_size: int = 64, workers: int = 8) -> np.ndarray:
        missing: list[tuple[str, str]] = []
        seen_h: set[str] = set()
        hashes = [hashlib.sha1(t.encode("utf-8")).hexdigest()[:20] for t in texts]
        for h, t in zip(hashes, texts):
            if h not in self._embed_cache and h not in seen_h:
                seen_h.add(h)
                missing.append((h, t))

        if missing:
            batches = [missing[i : i + batch_size] for i in range(0, len(missing), batch_size)]

            def _do_batch(b: list[tuple[str, str]]) -> list[tuple[str, np.ndarray]]:
                payload_texts = [t[:2000] if len(t) > 2000 else t for _, t in b]
                res = self._post(self.embed_model, {"input": payload_texts}, timeout=90.0)
                items = sorted(res["data"], key=lambda x: x["index"])
                out = []
                for (h, _), item in zip(b, items):
                    v = np.asarray(item["embedding"], dtype=np.float32)
                    norm = float(np.linalg.norm(v))
                    if norm > 1e-8:
                        v = v / norm
                    out.append((h, v.astype(np.float16)))
                return out

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for chunk in pool.map(_do_batch, batches):
                    for h, v in chunk:
                        self._embed_cache[h] = v

        return np.stack([self._embed_cache[h] for h in hashes], axis=0).astype(np.float32)


def pack_windows(items: list[dict], max_tokens: int) -> tuple[list[dict], str, int]:
    """Pack highest-ranked items FIRST, THEN sort kept items chronologically."""
    kept: list[dict] = []
    used = 0
    for it in items:
        entry = f"[{it['date']} | {it['session_id']}]\n{it['text']}"
        t = estimate_tokens(entry)
        if used + t <= max_tokens:
            kept.append(it)
            used += t
    ordered = sorted(kept, key=lambda x: (x["date"] or "9999", x["session_id"], x.get("idx", 0)))
    blocks = [f"[{x['date']} | {x['session_id']}]\n{x['text']}" for x in ordered]
    ctx = "\n---\n".join(blocks)
    return kept, ctx, estimate_tokens(ctx)


def hybrid_rank(
    q_embs: np.ndarray,
    queries: list[str],
    doc_embs: np.ndarray,
    docs_tok: list[list[str]],
    idf: dict[str, float],
    avgdl: float,
    alpha_dense: float = 0.70,
) -> np.ndarray:
    n = len(doc_embs)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    dense = (doc_embs @ q_embs.T).max(axis=1)
    if dense.max() > dense.min():
        dense = (dense - dense.min()) / (dense.max() - dense.min())
    bm25 = np.zeros(n, dtype=np.float32)
    for q in queries:
        s = score_bm25(docs_tok, idf, avgdl, tok(q))
        if s.max() > 0:
            s = s / s.max()
        bm25 = np.maximum(bm25, s)
    return alpha_dense * dense + (1.0 - alpha_dense) * bm25


def run_locomo(client: DatabricksClient, args: argparse.Namespace) -> dict:
    t0 = time.time()
    data = json.load(open(args.locomo_data, encoding="utf-8"))
    # Pre-build & embed all 10 conversations
    conv_indexes = []
    q_jobs = []
    for ci, conv in enumerate(data):
        sid_name = conv.get("sample_id", f"conv-{ci}")
        c = conv["conversation"]
        indices = sorted(int(k.split("_")[1]) for k in c.keys() if re.fullmatch(r"session_\d+", k))
        windows = []
        for idx in indices:
            dt_raw = c.get(f"session_{idx}_date_time", "")
            dt_obj = parse_session_date(dt_raw)
            iso = dt_obj.isoformat() if dt_obj else dt_raw
            lines = []
            for t in c.get(f"session_{idx}", []):
                txt, _ = anchor_relative_dates(t.get("text", ""), iso)
                line = f"{t.get('speaker', '')}: {txt}"
                if t.get("blip_caption"):
                    line += f" [shared photo: {t['blip_caption']}]"
                lines.append(line)
            if len(lines) <= 4:
                windows.append({"session_id": f"session_{idx}", "date": iso, "idx": 0, "text": "\n".join(lines)})
            else:
                for start in range(0, len(lines) - 3, 2):
                    windows.append({"session_id": f"session_{idx}", "date": iso, "idx": start, "text": "\n".join(lines[start : start + 4])})
                if (len(lines) - 4) % 2 != 0:
                    windows.append({"session_id": f"session_{idx}", "date": iso, "idx": len(lines) - 4, "text": "\n".join(lines[-4:])})

        w_texts = [f"[{w['date']}] {w['text']}" for w in windows]
        w_docs = [tok(x) for x in w_texts]
        idf, avgdl = build_bm25(w_docs)
        conv_indexes.append({"sid": sid_name, "windows": windows, "w_texts": w_texts, "w_docs": w_docs, "idf": idf, "avgdl": avgdl, "embs": None})
        for qa in conv["qa"]:
            if qa.get("category") in (1, 2, 3, 4):
                q_jobs.append((ci, qa))

    all_w_texts = [t for ci_d in conv_indexes for t in ci_d["w_texts"]]
    all_q_texts = [qa["question"] for _, qa in q_jobs]
    print(f"[locomo v4] embedding {len(all_w_texts)} windows + {len(all_q_texts)} Qs via {client.embed_model}...", flush=True)
    w_all_emb = client.embed_many(all_w_texts, batch_size=64, workers=10)
    q_all_emb = client.embed_many(all_q_texts, batch_size=64, workers=10)

    offset = 0
    for ci_d in conv_indexes:
        n_w = len(ci_d["w_texts"])
        ci_d["embs"] = w_all_emb[offset : offset + n_w]
        offset += n_w
    print(f"[locomo v4] embeddings ready in {time.time()-t0:.1f}s (cache={len(client._embed_cache)})", flush=True)

    def _solve_one(job_idx: int) -> dict:
        ci, qa = q_jobs[job_idx]
        idx = conv_indexes[ci]
        q = qa["question"]
        gold = str(qa["answer"])
        cat = int(qa["category"])
        q_emb = q_all_emb[job_idx : job_idx + 1]

        scores = hybrid_rank(q_emb, [q], idx["embs"], idx["w_docs"], idx["idf"], idx["avgdl"])
        order = [int(i) for i in np.argsort(scores)[::-1][:40]]
        cands = [idx["windows"][i] for i in order]
        # Per-session diversity cap = 4
        diversified = []
        sc: Counter[str] = Counter()
        for w in cands:
            if sc[w["session_id"]] >= 4:
                continue
            sc[w["session_id"]] += 1
            diversified.append(w)
            if len(diversified) >= 16:
                break

        kept1, ctx1, rtok1 = pack_windows(diversified, args.max_tokens_hop1)
        ans_in = 0
        ans_out = 0
        used_hop2 = 0
        final_ctx = ctx1
        final_rtok = rtok1

        raw1, i1, o1 = client.chat(
            client.chat_model,
            [
                {"role": "system", "content": HOP1_LOCOMO_SYS},
                {"role": "user", "content": f"EXCERPTS:\n{ctx1}\n\nQUESTION: {q}"},
            ],
            max_tokens=260,
        )
        ans_in += i1
        ans_out += o1

        if "NEED_MORE:" in raw1.upper():
            used_hop2 = 1
            m = re.search(r"NEED_MORE:\s*(.+)", raw1, re.I)
            sub_qs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            if sub_qs:
                sq_emb = client.embed_many(sub_qs, batch_size=16, workers=2)
                s2 = hybrid_rank(sq_emb, sub_qs, idx["embs"], idx["w_docs"], idx["idf"], idx["avgdl"])
                kept_keys = {(w["session_id"], w["idx"]) for w in kept1}
                extra = []
                for i in np.argsort(s2)[::-1][:30]:
                    w = idx["windows"][int(i)]
                    if (w["session_id"], w["idx"]) in kept_keys:
                        continue
                    extra.append(w)
                    if len(extra) >= 10:
                        break
                kept2, _, rtok2 = pack_windows(extra, args.max_tokens_hop2)
                merged = kept1 + kept2
                merged.sort(key=lambda x: (x["date"] or "9999", x["session_id"], x.get("idx", 0)))
                final_ctx = "\n---\n".join(f"[{x['date']} | {x['session_id']}]\n{x['text']}" for x in merged)
                final_rtok = estimate_tokens(final_ctx)

            raw2, i2, o2 = client.chat(
                client.chat_model,
                [
                    {"role": "system", "content": FINAL_LOCOMO_SYS},
                    {"role": "user", "content": f"EXCERPTS:\n{final_ctx}\n\nQUESTION: {q}"},
                ],
                max_tokens=260,
            )
            ans_in += i2
            ans_out += o2
            pred = extract_final_answer(raw2)
        else:
            pred = extract_final_answer(raw1)

        j_raw, _, _ = client.chat(
            args.judge_model or client.chat_model,
            [{"role": "user", "content": MEM0_ACCURACY_PROMPT.format(question=q, gold_answer=gold, generated_answer=pred)}],
            max_tokens=140,
        )
        correct = parse_judge_label(j_raw)
        return {
            "sample_id": idx["sid"],
            "category": cat,
            "category_name": CAT_NAMES[cat],
            "question": q,
            "gold": gold,
            "prediction": pred,
            "correct": correct,
            "used_hop2": used_hop2,
            "retrieved_tokens": final_rtok,
            "ans_in_tok": ans_in,
            "ans_out_tok": ans_out,
            "judge_raw": j_raw,
        }

    recs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_solve_one, j) for j in range(len(q_jobs))]
        for k, f in enumerate(concurrent.futures.as_completed(futs), 1):
            recs.append(f.result())
            if k % 100 == 0 or k == len(q_jobs):
                ok = sum(r["correct"] for r in recs)
                h2 = sum(r["used_hop2"] for r in recs)
                print(f"[locomo v4] {k}/{len(q_jobs)} acc={100*ok/k:.2f}% ({ok}/{k}) hop2={100*h2/k:.1f}% elapsed={time.time()-t0:.0f}s", flush=True)

    return _write_summary("LoCoMo (1,540 Qs, Mem0 judge, v4 2-hop)", recs, "category_name", client.chat_model, args.out_locomo, time.time() - t0)


def run_longmemeval(client: DatabricksClient, args: argparse.Namespace) -> dict:
    t0 = time.time()
    data = json.load(open(args.lme_data, encoding="utf-8"))[: args.lme_limit]

    # Build un-diluted per-turn items globally so shared sessions embed ONCE!
    entries_items = []
    unique_texts = []
    seen_t = set()
    for e in data:
        sessions = e.get("haystack_sessions", [])
        dates = e.get("haystack_dates", [""] * len(sessions))
        ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
        items = []
        for s_turns, s_date, s_id in zip(sessions, dates, ids):
            dt_obj = parse_session_date(s_date)
            iso = dt_obj.isoformat() if dt_obj else s_date
            for ti, t in enumerate(s_turns):
                role = t.get("role", "user")
                raw = (t.get("content") or "").strip()
                if not raw:
                    continue
                if role == "user":
                    txt, _ = anchor_relative_dates(raw[:1000], iso)
                    paired = f"user: {txt}"
                    if ti + 1 < len(s_turns):
                        nxt = s_turns[ti + 1]
                        ntxt = (nxt.get("content") or "").strip()
                        if nxt.get("role") == "assistant" and 0 < len(ntxt) <= 450:
                            paired += f"\nassistant: {ntxt}"
                    full = f"[{iso}] {paired}"
                    items.append({"session_id": s_id, "date": iso, "idx": ti, "role": role, "text": paired, "embed_text": full})
                else:
                    full = f"[{iso}] assistant: {raw[:900]}"
                    items.append({"session_id": s_id, "date": iso, "idx": ti, "role": role, "text": f"assistant: {raw[:900]}", "embed_text": full})
                if full not in seen_t:
                    seen_t.add(full)
                    unique_texts.append(full)
        entries_items.append(items)

    q_texts = [e["question"] for e in data]
    print(f"[lme v4] embedding {len(unique_texts)} unique turns + {len(q_texts)} Qs via {client.embed_model}...", flush=True)
    client.embed_many(unique_texts, batch_size=64, workers=16)
    q_embs = client.embed_many(q_texts, batch_size=64, workers=8)
    print(f"[lme v4] embeddings ready in {time.time()-t0:.1f}s (cache={len(client._embed_cache)})", flush=True)

    def _solve_one(ei: int) -> dict:
        e = data[ei]
        qid = e["question_id"]
        qtype = e["question_type"]
        q_date = e.get("question_date", "")
        q = e["question"]
        gold = str(e["answer"])
        items = entries_items[ei]
        if not items:
            return {"question_id": qid, "question_type": qtype, "question": q, "gold": gold, "prediction": "", "correct": 0, "used_hop2": 0, "retrieved_tokens": 0, "ans_in_tok": 0, "ans_out_tok": 0}

        hashes = [hashlib.sha1(it["embed_text"].encode("utf-8")).hexdigest()[:20] for it in items]
        i_embs = np.stack([client._embed_cache[h] for h in hashes], axis=0).astype(np.float32)
        i_docs = [tok(it["embed_text"]) for it in items]
        idf, avgdl = build_bm25(i_docs)

        scores = hybrid_rank(q_embs[ei : ei + 1], [q], i_embs, i_docs, idf, avgdl)
        order = [int(i) for i in np.argsort(scores)[::-1][:48]]
        diversified = []
        sc: Counter[str] = Counter()
        for i in order:
            it = items[i]
            if sc[it["session_id"]] >= 3:
                continue
            sc[it["session_id"]] += 1
            diversified.append(it)
            if len(diversified) >= 18:
                break

        kept1, ctx1, rtok1 = pack_windows(diversified, args.max_tokens_hop1)
        ans_in = 0
        ans_out = 0
        used_hop2 = 0
        final_ctx = ctx1
        final_rtok = rtok1

        raw1, i1, o1 = client.chat(
            client.chat_model,
            [
                {"role": "system", "content": HOP1_LME_SYS},
                {"role": "user", "content": f"CURRENT_DATE: {q_date}\nEXCERPTS:\n{ctx1}\n\nQUESTION: {q}"},
            ],
            max_tokens=360,
        )
        ans_in += i1
        ans_out += o1

        if "NEED_MORE:" in raw1.upper():
            used_hop2 = 1
            m = re.search(r"NEED_MORE:\s*(.+)", raw1, re.I)
            sub_qs = [s.strip() for s in (m.group(1) if m else "").split("|") if s.strip()][:3]
            if sub_qs:
                sq_emb = client.embed_many(sub_qs, batch_size=16, workers=2)
                s2 = hybrid_rank(sq_emb, sub_qs, i_embs, i_docs, idf, avgdl)
                kept_keys = {(it["session_id"], it["idx"]) for it in kept1}
                extra = []
                for i in np.argsort(s2)[::-1][:36]:
                    it = items[int(i)]
                    if (it["session_id"], it["idx"]) in kept_keys:
                        continue
                    extra.append(it)
                    if len(extra) >= 12:
                        break
                kept2, _, _ = pack_windows(extra, args.max_tokens_hop2)
                merged = kept1 + kept2
                merged.sort(key=lambda x: (x["date"] or "9999", x["session_id"], x.get("idx", 0)))
                final_ctx = "\n---\n".join(f"[{x['date']} | {x['session_id']}]\n{x['text']}" for x in merged)
                final_rtok = estimate_tokens(final_ctx)

            raw2, i2, o2 = client.chat(
                client.chat_model,
                [
                    {"role": "system", "content": FINAL_LME_SYS},
                    {"role": "user", "content": f"CURRENT_DATE: {q_date}\nEXCERPTS:\n{final_ctx}\n\nQUESTION: {q}"},
                ],
                max_tokens=360,
            )
            ans_in += i2
            ans_out += o2
            pred = raw2.strip()
        else:
            pred = raw1.strip()

        j_prompt = get_anscheck_prompt(qtype, q, gold, pred, abstention="_abs" in qid)
        j_raw, _, _ = client.chat(args.judge_model or client.chat_model, [{"role": "user", "content": j_prompt}], max_tokens=16)
        correct = 1 if "yes" in j_raw.lower() else 0
        return {
            "question_id": qid,
            "question_type": qtype,
            "question": q,
            "gold": gold,
            "prediction": pred,
            "correct": correct,
            "used_hop2": used_hop2,
            "retrieved_tokens": final_rtok,
            "ans_in_tok": ans_in,
            "ans_out_tok": ans_out,
            "judge_raw": j_raw,
        }

    recs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_solve_one, ei) for ei in range(len(data))]
        for k, f in enumerate(concurrent.futures.as_completed(futs), 1):
            recs.append(f.result())
            if k % 50 == 0 or k == len(data):
                ok = sum(r["correct"] for r in recs)
                h2 = sum(r["used_hop2"] for r in recs)
                print(f"[lme v4] {k}/{len(data)} acc={100*ok/k:.2f}% ({ok}/{k}) hop2={100*h2/k:.1f}% elapsed={time.time()-t0:.0f}s", flush=True)

    return _write_summary("LongMemEval-S (500 Qs, v4 2-hop)", recs, "question_type", client.chat_model, args.out_lme, time.time() - t0)


def _write_summary(name: str, recs: list[dict], cat_key: str, model: str, out_path: str, elapsed: float) -> dict:
    n = len(recs)
    ok = sum(r["correct"] for r in recs)
    h2 = sum(r.get("used_hop2", 0) for r in recs)
    by_cat = {}
    for k in sorted(set(r[cat_key] for r in recs)):
        sub = [r for r in recs if r[cat_key] == k]
        by_cat[k] = {"correct": sum(r["correct"] for r in sub), "total": len(sub), "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4)}
    tot_in = sum(r["ans_in_tok"] for r in recs)
    tot_out = sum(r["ans_out_tok"] for r in recs)
    avg_ret = sum(r["retrieved_tokens"] for r in recs) / max(1, n)
    cost_sonnet = ((tot_in / 1e6) * 3.00 + (tot_out / 1e6) * 15.00) / max(1, n)
    cost_moe = ((tot_in / 1e6) * 0.15 + (tot_out / 1e6) * 0.45) / max(1, n)

    summary = {
        "benchmark": name,
        "reader_model": model,
        "total_questions": n,
        "total_correct": ok,
        "overall_accuracy": round(ok / max(1, n), 4),
        "hop2_rate": round(h2 / max(1, n), 4),
        "by_category": by_cat,
        "avg_retrieved_tokens_per_q": round(avg_ret, 1),
        "answer_input_tokens": tot_in,
        "answer_output_tokens": tot_out,
        "cost_per_task_sonnet_usd": round(cost_sonnet, 5),
        "cost_per_task_moe_api_usd": round(cost_moe, 5),
        "cost_per_task_self_hosted_usd": 0.0,
        "elapsed_sec": round(elapsed, 1),
        "records": recs,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== {name} ===", flush=True)
    print(f"Overall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*h2/max(1,n):.1f}% | avg_ret={avg_ret:.0f} | $/q(sonnet)=${cost_sonnet:.5f} | $/q(moe)=${cost_moe:.5f}", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%)", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["locomo", "longmemeval", "both"], default="both")
    ap.add_argument("--base-url", default="https://dbc-a83b7e49-a786.cloud.databricks.com")
    ap.add_argument("--chat-model", default="databricks-qwen35-122b-a10b")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--embed-model", default="databricks-qwen3-embedding-0-6b")
    ap.add_argument("--locomo-data", default="external/data/locomo10.json")
    ap.add_argument("--lme-data", default="external/data/longmemeval_s_cleaned.json")
    ap.add_argument("--out-locomo", default="results/final_locomo_v4_2hop.json")
    ap.add_argument("--out-lme", default="results/final_longmemeval_v4_2hop.json")
    ap.add_argument("--lme-limit", type=int, default=500)
    ap.add_argument("--max-tokens-hop1", type=int, default=1600)
    ap.add_argument("--max-tokens-hop2", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    token = os.environ.get("DATABRICKS_TOKEN", "")
    if not token:
        raise SystemExit("DATABRICKS_TOKEN env var is required")

    client = DatabricksClient(args.base_url, token, args.chat_model, args.embed_model)
    if args.bench in ("locomo", "both"):
        run_locomo(client, args)
    if args.bench in ("longmemeval", "both"):
        run_longmemeval(client, args)


if __name__ == "__main__":
    main()
