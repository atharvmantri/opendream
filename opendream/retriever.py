"""Hybrid BM25 + Dense + 1-hop Graph + Cross-Encoder Reranked Dialogue Windows Retriever.

Dual-tier retrieval architecture:
  1. Tier-2 Entity Dossiers (contradiction-resolved summaries + timelines)
  2. Tier-1 AtomicFacts (BM25 + Dense + 1-hop supersession graph + temporal filter + reranker)
  3. Overlapping Anchored Dialogue Windows (2-turn windows from store.turns, ALSO indexed with
     BM25 + Dense + Cross-Encoder reranker + per-session diversity cap + chronological sort!)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Optional

import numpy as np

from opendream.cost import estimate_tokens
from opendream.schema import AtomicFact, EntityDossier, MemoryQueryResult
from opendream.store import OpenDreamStore, _norm_entity
from opendream.temporal import format_relative_offset, parse_temporal_intent

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "about", "what", "which", "who", "whom",
    "where", "when", "why", "how", "and", "or", "but", "if", "then", "that",
    "this", "these", "those", "it", "its", "they", "them", "their", "she",
    "her", "he", "him", "his", "we", "our", "you", "your", "i", "me", "my",
    "has", "have", "been", "any", "did", "does", "some", "there", "here",
}


def _tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if len(t) > 1 and t not in _STOPWORDS]


def _build_bm25_index(docs: list[list[str]]) -> tuple[dict[str, float], float]:
    n = len(docs)
    if n == 0:
        return {}, 1.0
    df: Counter[str] = Counter()
    total_len = 0
    for doc in docs:
        total_len += len(doc)
        for term in set(doc):
            df[term] += 1
    avgdl = max(1.0, total_len / n)
    idf = {
        term: math.log(1.0 + (n - count + 0.5) / (count + 0.5))
        for term, count in df.items()
    }
    return idf, avgdl


def _score_bm25(
    docs: list[list[str]],
    idf: dict[str, float],
    avgdl: float,
    query_tokens: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    n = len(docs)
    scores = np.zeros(n, dtype=np.float32)
    if n == 0 or not query_tokens:
        return scores
    q_unique = list(dict.fromkeys(query_tokens))
    for i, doc in enumerate(docs):
        if not doc:
            continue
        tf = Counter(doc)
        dl = len(doc)
        s = 0.0
        for t in q_unique:
            if t not in tf:
                continue
            f = tf[t]
            s += idf.get(t, 0.0) * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        scores[i] = s
    return scores


def _build_dialogue_windows(turns: list[dict], window_size: int = 2, stride: int = 1) -> list[dict]:
    """Group consecutive turns within the same session into compact overlapping windows."""
    if not turns:
        return []
    by_sess: dict[str, list[dict]] = {}
    sess_order: list[str] = []
    for tr in turns:
        sid = tr.get("session_id") or "s0"
        if sid not in by_sess:
            by_sess[sid] = []
            sess_order.append(sid)
        by_sess[sid].append(tr)

    windows: list[dict] = []
    for sid in sess_order:
        s_turns = by_sess[sid]
        date = s_turns[0].get("date") or ""
        if len(s_turns) <= window_size:
            text = "\n".join(t.get("text", "") for t in s_turns if t.get("text"))
            if text:
                windows.append({"session_id": sid, "date": date, "text": text})
            continue
        for start in range(0, len(s_turns) - window_size + 1, stride):
            chunk = s_turns[start : start + window_size]
            text = "\n".join(t.get("text", "") for t in chunk if t.get("text"))
            if text:
                windows.append({"session_id": sid, "date": date, "text": text})
    return windows


class HybridRetriever:
    """BM25 + Dense + 1-hop Graph + Cross-Encoder Reranker across Facts AND Dialogue Windows."""

    def __init__(
        self,
        store: OpenDreamStore,
        embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        rerank_fn: Optional[Callable[[str, list[str]], list[float]]] = None,
        window_size: int = 2,
    ) -> None:
        self.store = store
        self.embed_fn = embed_fn
        self.rerank_fn = rerank_fn
        self.window_size = window_size

        # Tier-1 AtomicFacts index
        self._fact_ids: list[str] = []
        self._docs: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0
        self._embeddings: Optional[np.ndarray] = None

        # Anchored Dialogue Windows index
        self._windows: list[dict] = []
        self._win_docs: list[list[str]] = []
        self._win_idf: dict[str, float] = {}
        self._win_avgdl: float = 1.0
        self._win_embeddings: Optional[np.ndarray] = None

        self._indexed_fact_count: int = -1
        self._indexed_turn_count: int = -1

    def _embed_matrix(self, texts: list[str], batch: int = 128) -> Optional[np.ndarray]:
        if self.embed_fn is None or not texts:
            return None
        vecs = []
        for i in range(0, len(texts), batch):
            vecs.extend(self.embed_fn(texts[i : i + batch]))
        arr = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-8, None)

    def rebuild_index(self) -> None:
        # Index Tier-1 AtomicFacts
        facts = list(self.store.facts.values())
        self._fact_ids = [f.id for f in facts]
        raw_texts = [
            f"{f.entity} {f.predicate} {f.event_date or ''} {f.session_date or ''} {f.fact}"
            for f in facts
        ]
        self._docs = [_tokenize(t) for t in raw_texts]
        self._idf, self._avgdl = _build_bm25_index(self._docs)
        self._embeddings = self._embed_matrix(raw_texts)

        # Index anchored dialogue windows from store.turns (overlapping stride=window_size//2 for multi-turn windows)
        self._windows = _build_dialogue_windows(
            self.store.turns,
            window_size=self.window_size,
            stride=max(1, self.window_size // 2),
        )
        win_texts = [f"[{w['date']}] {w['text']}" if w["date"] else w["text"] for w in self._windows]
        self._win_docs = [_tokenize(t) for t in win_texts]
        self._win_idf, self._win_avgdl = _build_bm25_index(self._win_docs)
        self._win_embeddings = self._embed_matrix(win_texts)

        self._indexed_fact_count = len(facts)
        self._indexed_turn_count = len(self.store.turns)

    def retrieve(
        self,
        question: str,
        top_k_facts: int = 10,
        top_k_dossiers: int = 2,
        top_k_turns: int = 10,
        max_tokens: int = 2200,
        max_per_session: int = 2,
        extra_queries: Optional[list[str]] = None,
        always_include_dossiers: bool = False,
        reference_date: Optional[str] = None,
    ) -> MemoryQueryResult:
        if (
            self._indexed_fact_count != len(self.store.facts)
            or self._indexed_turn_count != len(self.store.turns)
        ):
            self.rebuild_index()

        intent = parse_temporal_intent(question)
        all_queries = [question] + [q for q in (extra_queries or []) if q and q.strip() and q.strip() != question]
        q_tokens = _tokenize(" ".join(all_queries))
        q_lower = question.lower()

        # Precompute query embeddings once (for all sub-queries)
        q_embs: Optional[np.ndarray] = None
        if self.embed_fn is not None and (self._embeddings is not None or self._win_embeddings is not None):
            q_embs = self._embed_matrix(all_queries)

        # 1. Select relevant Tier-2 Entity Dossiers
        dossier_scores: list[tuple[float, EntityDossier]] = []
        for key, d in self.store.dossiers.items():
            if not d.summary:
                continue
            score = 0.0
            ent_words = [w for w in re.findall(r"[a-z0-9]+", key) if len(w) > 1]
            if key and key in q_lower:
                score += 5.0
            else:
                for w in ent_words:
                    if w in q_tokens:
                        score += 2.5
            d_toks = set(_tokenize(d.summary + " " + " ".join(d.timeline)))
            score += 0.15 * len(set(q_tokens) & d_toks)
            if score > 0:
                dossier_scores.append((score, d))
        dossier_scores.sort(key=lambda x: x[0], reverse=True)
        selected_dossiers = [d for _, d in dossier_scores[:top_k_dossiers]]
        if always_include_dossiers and len(selected_dossiers) < top_k_dossiers:
            selected_keys = {_norm_entity(d.entity) for d in selected_dossiers}
            # Prefer "user" dossier first when filling unconditionally
            ordered_items = sorted(
                self.store.dossiers.items(),
                key=lambda kv: (0 if kv[0] == "user" else 1, kv[0]),
            )
            for key, d in ordered_items:
                if len(selected_dossiers) >= top_k_dossiers:
                    break
                if d.summary and key not in selected_keys:
                    selected_dossiers.append(d)
                    selected_keys.add(key)

        # 2. Score Tier-1 AtomicFacts (max over original + sub-queries)
        expanded: list[str] = []
        n_f = len(self._fact_ids)
        if n_f > 0:
            bm25 = np.zeros(n_f, dtype=np.float32)
            for q in all_queries:
                s = _score_bm25(self._docs, self._idf, self._avgdl, _tokenize(q))
                if s.max() > 0:
                    s = s / s.max()
                bm25 = np.maximum(bm25, s)

            combined = bm25.copy()
            if self._embeddings is not None and q_embs is not None:
                dense_mat = self._embeddings @ q_embs.T  # (n_f, n_q)
                dense = dense_mat.max(axis=1)
                if dense.max() > dense.min():
                    dense_norm = (dense - dense.min()) / (dense.max() - dense.min())
                else:
                    dense_norm = np.zeros_like(dense)
                combined = 0.60 * dense_norm + 0.40 * bm25

            for i, fid in enumerate(self._fact_ids):
                f = self.store.facts[fid]
                if not f.active:
                    if intent.mode == "latest":
                        combined[i] *= 0.15
                    elif intent.mode == "any":
                        combined[i] *= 0.65
                if intent.start_date and f.event_date and f.event_date < intent.start_date:
                    combined[i] *= 0.5
                if intent.end_date and f.event_date and f.event_date > intent.end_date:
                    combined[i] *= 0.5
                if _norm_entity(f.entity) in q_lower:
                    combined[i] += 0.10

            cand_k = min(n_f, max(top_k_facts * 3, 32))
            cand_idx = np.argsort(combined)[::-1][:cand_k]
            cand_ids = [self._fact_ids[i] for i in cand_idx if combined[i] > 0.01]

            # 1-hop graph expansion (supersession + derived links)
            seen_ids: set[str] = set()
            for fid in cand_ids:
                if fid not in seen_ids:
                    expanded.append(fid)
                    seen_ids.add(fid)
                if len(expanded) <= top_k_facts * 2:
                    f = self.store.facts[fid]
                    rels = f.related_ids[:3] + ([f.supersedes] if f.supersedes else []) + ([f.superseded_by] if f.superseded_by else [])
                    for rel in rels:
                        if rel and rel in self.store.facts and rel not in seen_ids:
                            if intent.mode == "latest" and not self.store.facts[rel].active:
                                continue
                            expanded.append(rel)
                            seen_ids.add(rel)

            if self.rerank_fn is not None and expanded:
                texts = [self.store.facts[fid].render_compact() for fid in expanded]
                r_scores = self.rerank_fn(question, texts)
                ranked = sorted(zip(expanded, r_scores), key=lambda x: x[1], reverse=True)
                expanded = [fid for rank, (fid, sc) in enumerate(ranked) if rank < 3 or sc > -2.0]

        # 3. Score Anchored Dialogue Windows (Dense + BM25 + Cross-Encoder + Session Diversity!)
        selected_windows: list[dict] = []
        n_w = len(self._windows)
        if n_w > 0 and top_k_turns > 0:
            w_bm25 = np.zeros(n_w, dtype=np.float32)
            for q in all_queries:
                s = _score_bm25(self._win_docs, self._win_idf, self._win_avgdl, _tokenize(q))
                if s.max() > 0:
                    s = s / s.max()
                w_bm25 = np.maximum(w_bm25, s)

            w_combined = w_bm25.copy()
            if self._win_embeddings is not None and q_embs is not None:
                wd_mat = self._win_embeddings @ q_embs.T
                wd = wd_mat.max(axis=1)
                if wd.max() > wd.min():
                    wd_norm = (wd - wd.min()) / (wd.max() - wd.min())
                else:
                    wd_norm = np.zeros_like(wd)
                w_combined = 0.65 * wd_norm + 0.35 * w_bm25

            w_cand_k = min(n_w, max(top_k_turns * 4, 40))
            w_cand_idx = [int(i) for i in np.argsort(w_combined)[::-1][:w_cand_k]]

            if self.rerank_fn is not None and w_cand_idx:
                w_texts = [
                    f"[{self._windows[i]['date']}] {self._windows[i]['text']}"
                    if self._windows[i]["date"] else self._windows[i]["text"]
                    for i in w_cand_idx
                ]
                wr_scores = self.rerank_fn(question, w_texts)
                w_cand_idx = [i for i, _ in sorted(zip(w_cand_idx, wr_scores), key=lambda x: x[1], reverse=True)]

            # Apply per-session diversity cap while PRESERVING descending reranker score order!
            sess_counts: Counter[str] = Counter()
            for i in w_cand_idx:
                if len(selected_windows) >= top_k_turns:
                    break
                w = self._windows[i]
                sid = w["session_id"]
                if sess_counts[sid] >= max_per_session:
                    continue
                sess_counts[sid] += 1
                selected_windows.append(w)

        # 4. Pack inside max_tokens budget (Dossiers + AtomicFacts + highest-ranked Windows first!)
        # Sort-AFTER-pack bug fix: NEVER sort windows chronologically before checking max_tokens!
        has_windows = len(selected_windows) > 0
        win_reserve = int(max_tokens * 0.65) if has_windows else 0
        mem_budget = max_tokens - win_reserve

        blocks: list[str] = []
        used_tokens = 0
        kept_dossiers: list[EntityDossier] = []
        for d in selected_dossiers:
            rendered = d.render_compact()
            t = estimate_tokens(rendered)
            if used_tokens + t <= mem_budget:
                blocks.append(rendered)
                used_tokens += t
                kept_dossiers.append(d)
            elif always_include_dossiers:
                target_tokens = min(320, max(80, mem_budget - used_tokens))
                truncated = rendered[: target_tokens * 4].rstrip() + "..."
                blocks.append(truncated)
                used_tokens += estimate_tokens(truncated)
                kept_dossiers.append(d)

        kept_facts: list[AtomicFact] = []
        fact_lines: list[str] = []

        def _fmt_fact_line(f: AtomicFact) -> str:
            offset = format_relative_offset(f.event_date or f.session_date, reference_date) if reference_date else ""
            return f"- {f.render_compact()}{offset}"

        for fid in expanded:
            if len(kept_facts) >= top_k_facts:
                break
            f = self.store.facts[fid]
            line = _fmt_fact_line(f)
            t = estimate_tokens(line)
            if used_tokens + t > mem_budget:
                continue
            fact_lines.append(line)
            used_tokens += t
            kept_facts.append(f)
            f.access_count += 1

        if intent.asks_when or intent.asks_order:
            kept_facts.sort(key=lambda f: (f.event_date or f.session_date or "9999", f.id))
            fact_lines = [_fmt_fact_line(f) for f in kept_facts]

        if fact_lines:
            blocks.append("## Relevant Memories\n" + "\n".join(fact_lines))

        if selected_windows:
            def _fmt_win(w: dict) -> str:
                dt = w.get("date") or ""
                offset = format_relative_offset(dt, reference_date) if (reference_date and dt) else ""
                header = f"[{dt}{offset} | {w.get('session_id', '')}]" if dt else f"[{w.get('session_id', '')}]"
                return f"{header}\n{w['text']}"

            # Pack highest-ranked windows first (uses any leftover budget from dossiers/facts up to max_tokens!)
            kept_windows: list[dict] = []
            for w in selected_windows:
                entry = _fmt_win(w)
                t = estimate_tokens(entry)
                if used_tokens + t <= max_tokens:
                    kept_windows.append(w)
                    used_tokens += t

            # NOW sort ONLY the kept windows chronologically for counting & temporal ordering
            kept_windows.sort(key=lambda w: (w.get("date") or "9999", w.get("session_id") or ""))
            win_lines = [_fmt_win(w) for w in kept_windows]
            if win_lines:
                blocks.append("## Exact Conversation Excerpts (chronological)\n" + "\n---\n".join(win_lines))

        context_text = "\n\n".join(blocks)
        return MemoryQueryResult(
            dossiers=kept_dossiers,
            facts=kept_facts,
            context_text=context_text,
            estimated_tokens=estimate_tokens(context_text),
            temporal_intent=intent,
        )
