"""Hybrid BM25 + Dense + 1-hop Graph + Temporal Retriever with tight token budget."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Optional

import numpy as np

from opendream.cost import estimate_tokens
from opendream.schema import AtomicFact, EntityDossier, MemoryQueryResult
from opendream.store import OpenDreamStore, _norm_entity
from opendream.temporal import parse_temporal_intent

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "about", "what", "which", "who", "whom",
    "where", "when", "why", "how", "and", "or", "but", "if", "then", "that",
    "this", "these", "those", "it", "its", "they", "them", "their", "she",
    "her", "he", "him", "his", "we", "our", "you", "your", "i", "me", "my",
}


def _tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if len(t) > 1 and t not in _STOPWORDS]


class HybridRetriever:
    """BM25 + optional dense embeddings + 1-hop supersession/entity graph + temporal filter."""

    def __init__(
        self,
        store: OpenDreamStore,
        embed_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
        rerank_fn: Optional[Callable[[str, list[str]], list[float]]] = None,
    ) -> None:
        self.store = store
        self.embed_fn = embed_fn
        self.rerank_fn = rerank_fn
        self._fact_ids: list[str] = []
        self._docs: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0
        self._embeddings: Optional[np.ndarray] = None
        self._indexed_count: int = -1

    def rebuild_index(self) -> None:
        facts = list(self.store.facts.values())
        self._fact_ids = [f.id for f in facts]
        raw_texts = [
            f"{f.entity} {f.predicate} {f.event_date or ''} {f.session_date or ''} {f.fact}"
            for f in facts
        ]
        self._docs = [_tokenize(t) for t in raw_texts]
        n = len(self._docs)
        if n == 0:
            self._idf = {}
            self._avgdl = 1.0
            self._embeddings = None
            self._indexed_count = 0
            return

        df: Counter[str] = Counter()
        total_len = 0
        for doc in self._docs:
            total_len += len(doc)
            for term in set(doc):
                df[term] += 1
        self._avgdl = max(1.0, total_len / n)
        self._idf = {
            term: math.log(1.0 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

        if self.embed_fn is not None and raw_texts:
            vecs = []
            batch = 64
            for i in range(0, len(raw_texts), batch):
                vecs.extend(self.embed_fn(raw_texts[i : i + batch]))
            arr = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.clip(norms, 1e-8, None)
            self._embeddings = arr
        else:
            self._embeddings = None

        self._indexed_count = n

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n = len(self._docs)
        scores = np.zeros(n, dtype=np.float32)
        if n == 0 or not query_tokens:
            return scores
        for i, doc in enumerate(self._docs):
            if not doc:
                continue
            tf = Counter(doc)
            dl = len(doc)
            s = 0.0
            for t in query_tokens:
                if t not in tf:
                    continue
                f = tf[t]
                idf = self._idf.get(t, 0.0)
                s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avgdl))
            scores[i] = s
        return scores

    def retrieve(
        self,
        question: str,
        top_k_facts: int = 8,
        top_k_dossiers: int = 2,
        top_k_turns: int = 3,
        max_tokens: int = 1400,
    ) -> MemoryQueryResult:
        if self._indexed_count != len(self.store.facts):
            self.rebuild_index()

        intent = parse_temporal_intent(question)
        q_tokens = _tokenize(question)
        q_lower = question.lower()

        # Reserve token budget for surgical verbatim turn fallback (if store has turns)
        turn_reserve = min(350, max_tokens // 4) if (self.store.turns and top_k_turns > 0) else 0
        mem_budget = max_tokens - turn_reserve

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
            # Overlap with dossier content
            d_toks = set(_tokenize(d.summary + " " + " ".join(d.timeline)))
            score += 0.15 * len(set(q_tokens) & d_toks)
            if score > 0:
                dossier_scores.append((score, d))

        dossier_scores.sort(key=lambda x: x[0], reverse=True)
        selected_dossiers = [d for _, d in dossier_scores[:top_k_dossiers]]

        # 2. Score Tier-1 AtomicFacts (Hybrid BM25 + Dense + Recency/Active boost)
        n = len(self._fact_ids)
        expanded: list[str] = []
        if n > 0:
            bm25 = self._bm25_scores(q_tokens)
            if bm25.max() > 0:
                bm25 = bm25 / bm25.max()

            combined = bm25.copy()
            if self._embeddings is not None and self.embed_fn is not None:
                qv = np.asarray(self.embed_fn([question])[0], dtype=np.float32)
                qv = qv / max(1e-8, float(np.linalg.norm(qv)))
                dense = self._embeddings @ qv
                if dense.max() > dense.min():
                    dense_norm = (dense - dense.min()) / (dense.max() - dense.min())
                else:
                    dense_norm = np.zeros_like(dense)
                combined = 0.55 * dense_norm + 0.45 * bm25

            # Temporal filter & active-state preference
            for i, fid in enumerate(self._fact_ids):
                f = self.store.facts[fid]
                if not f.active:
                    if intent.mode == "latest":
                        combined[i] *= 0.15  # Suppress superseded facts on "current/latest" queries
                    elif intent.mode == "any":
                        combined[i] *= 0.65
                    # On "history" / "when" / "order" queries keep full score
                if intent.start_date and f.event_date and f.event_date < intent.start_date:
                    combined[i] *= 0.5
                if intent.end_date and f.event_date and f.event_date > intent.end_date:
                    combined[i] *= 0.5
                # Entity exact-match boost
                if _norm_entity(f.entity) in q_lower:
                    combined[i] += 0.12

            # 3. Take top candidates for optional cross-encoder reranking & 1-hop graph expansion
            cand_k = min(n, max(top_k_facts * 4, 32))
            cand_idx = np.argsort(combined)[::-1][:cand_k]
            cand_ids = [self._fact_ids[i] for i in cand_idx if combined[i] > 0.01]

            # 1-hop graph expansion (pull supersession & derived links for top seeds)
            seen_ids: set[str] = set()
            for fid in cand_ids:
                if fid not in seen_ids:
                    expanded.append(fid)
                    seen_ids.add(fid)
                if len(expanded) <= top_k_facts * 2:
                    f = self.store.facts[fid]
                    for rel in (f.related_ids[:3] + ([f.supersedes] if f.supersedes else []) + ([f.superseded_by] if f.superseded_by else [])):
                        if rel and rel in self.store.facts and rel not in seen_ids:
                            if intent.mode == "latest" and not self.store.facts[rel].active:
                                continue
                            expanded.append(rel)
                            seen_ids.add(rel)

            # Optional cross-encoder reranking
            if self.rerank_fn is not None and expanded:
                texts = [self.store.facts[fid].render_compact() for fid in expanded]
                r_scores = self.rerank_fn(question, texts)
                paired = sorted(zip(expanded, r_scores), key=lambda x: x[1], reverse=True)
                expanded = [fid for fid, _ in paired]

        # 4. Pack within strict token budget (dossiers first, then highest-ranked atomic facts)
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

        kept_facts: list[AtomicFact] = []
        fact_lines: list[str] = []
        for fid in expanded:
            if len(kept_facts) >= top_k_facts:
                break
            f = self.store.facts[fid]
            line = f"- {f.render_compact()}"
            t = estimate_tokens(line)
            if used_tokens + t > mem_budget:
                continue
            fact_lines.append(line)
            used_tokens += t
            kept_facts.append(f)
            f.access_count += 1

        # Sort kept facts chronologically if query asks about time or order
        if intent.asks_when or intent.asks_order:
            kept_facts.sort(key=lambda f: (f.event_date or f.session_date or "9999", f.id))
            fact_lines = [f"- {f.render_compact()}" for f in kept_facts]

        if fact_lines:
            blocks.append("## Relevant Memories\n" + "\n".join(fact_lines))

        # 5. Surgical verbatim anchored-turn fallback (rare nouns, photo captions, exact quotes)
        if self.store.turns and top_k_turns > 0 and q_tokens and used_tokens < max_tokens:
            q_set = set(q_tokens)
            turn_scores: list[tuple[float, dict]] = []
            for tr in self.store.turns:
                tt = _tokenize(tr.get("text", ""))
                if not tt:
                    continue
                t_set = set(tt)
                ov = q_set & t_set
                if not ov:
                    continue
                # IDF-weighted overlap normalized gently for turn length
                score = sum(self._idf.get(w, 1.5) for w in ov) / math.sqrt(len(tt) + 4.0)
                turn_scores.append((score, tr))
            turn_scores.sort(key=lambda x: x[0], reverse=True)
            turn_lines: list[str] = []
            for _, tr in turn_scores[:top_k_turns]:
                dt = tr.get("date") or ""
                prefix = f"[{dt}] " if dt else ""
                line = f"- {prefix}{tr.get('text', '')}"
                t = estimate_tokens(line)
                if used_tokens + t <= max_tokens:
                    turn_lines.append(line)
                    used_tokens += t
            if turn_lines:
                blocks.append("## Exact Source Excerpts\n" + "\n".join(turn_lines))

        context_text = "\n\n".join(blocks)
        return MemoryQueryResult(
            dossiers=kept_dossiers,
            facts=kept_facts,
            context_text=context_text,
            estimated_tokens=estimate_tokens(context_text),
            temporal_intent=intent,
        )
