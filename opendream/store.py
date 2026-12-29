"""Dual-tier bitemporal memory store (Tier-1 AtomicFacts + Tier-2 EntityDossiers)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from opendream.gate import jaccard_similarity
from opendream.schema import AtomicFact, DeltaOp, EntityDossier, MemoryKind, OpType


def _norm_entity(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip()).lower()


class OpenDreamStore:
    """In-memory + JSON-persistent bitemporal knowledge store."""

    def __init__(self, namespace: str = "default") -> None:
        self.namespace = namespace
        self.facts: dict[str, AtomicFact] = {}
        self.dossiers: dict[str, EntityDossier] = {}
        self._entity_to_facts: dict[str, list[str]] = {}
        self._next_seq: int = 1
        # Optional raw session buffer (fallback/provenance only, never stuffed blindly)
        self.sessions_ingested: int = 0
        # Relative-date-anchored, Tier-0-filtered verbatim turns for surgical fallback
        self.turns: list[dict] = []

    def _new_id(self) -> str:
        fid = f"m_{self._next_seq:05d}"
        self._next_seq += 1
        return fid

    def _index_entity(self, entity: str, fact_id: str) -> None:
        key = _norm_entity(entity)
        if not key:
            return
        bucket = self._entity_to_facts.setdefault(key, [])
        if fact_id not in bucket:
            bucket.append(fact_id)

    def _mark_dirty(self, entities: list[str]) -> None:
        for ent in entities:
            key = _norm_entity(ent)
            if not key:
                continue
            if key in self.dossiers:
                self.dossiers[key].dirty = True
            else:
                self.dossiers[key] = EntityDossier(entity=ent.strip(), summary="", dirty=True)

    def apply_ops(
        self,
        ops: list[DeltaOp],
        source_id: str = "",
        session_date: Optional[str] = None,
        speakers: Optional[list[str]] = None,
    ) -> list[AtomicFact]:
        """Apply structured DeltaOps to the bitemporal store."""
        written: list[AtomicFact] = []
        speakers = speakers or []

        for op in ops:
            ent = op.entity.strip() or "General"
            all_entities = list(dict.fromkeys([ent] + [e.strip() for e in op.entities if e.strip()]))

            if op.op == OpType.FORGET:
                target = op.target_id
                if target and target in self.facts:
                    self.facts[target].active = False
                    self.facts[target].valid_to = op.valid_to or session_date
                    self._mark_dirty(self.facts[target].entities or [self.facts[target].entity])
                continue

            fact_text = op.fact.strip()
            if not fact_text:
                continue

            # Near-duplicate guard for pure ADDs (prevents bloat)
            if op.op == OpType.ADD and self._is_duplicate(ent, fact_text, op.event_date):
                continue

            fid = self._new_id()
            fact = AtomicFact(
                id=fid,
                entity=ent,
                predicate=op.predicate.strip() or "general",
                fact=fact_text,
                kind=op.kind,
                source_id=source_id,
                session_date=session_date,
                event_date=op.event_date or session_date,
                valid_from=op.event_date or session_date,
                valid_to=op.valid_to,
                entities=all_entities,
                speakers=speakers,
                active=True,
            )

            if op.op == OpType.UPDATE:
                target = self._resolve_target(op.target_id, ent, op.predicate)
                if target and target in self.facts:
                    old = self.facts[target]
                    old.active = False
                    old.valid_to = op.event_date or session_date
                    old.superseded_by = fid
                    fact.supersedes = target
                    fact.related_ids.append(target)

            elif op.op == OpType.EXTEND:
                target = self._resolve_target(op.target_id, ent, op.predicate)
                if target and target in self.facts:
                    fact.related_ids.append(target)
                    self.facts[target].related_ids.append(fid)

            elif op.op == OpType.DERIVE:
                fact.kind = MemoryKind.INFERRED
                for sid in op.source_ids:
                    if sid in self.facts:
                        fact.related_ids.append(sid)
                        self.facts[sid].related_ids.append(fid)

            self.facts[fid] = fact
            for e in all_entities:
                self._index_entity(e, fid)
            self._mark_dirty(all_entities)
            written.append(fact)

        return written

    def _is_duplicate(self, entity: str, fact_text: str, event_date: Optional[str]) -> bool:
        key = _norm_entity(entity)
        for fid in self._entity_to_facts.get(key, [])[-30:]:
            existing = self.facts.get(fid)
            if not existing or not existing.active:
                continue
            if jaccard_similarity(existing.fact, fact_text) >= 0.88:
                if existing.event_date == event_date or not event_date:
                    return True
        return False

    def _resolve_target(
        self, target_id: Optional[str], entity: str, predicate: str
    ) -> Optional[str]:
        if target_id and target_id in self.facts:
            return target_id
        # Fallback: latest active fact for same entity + predicate (if non-general)
        pred_norm = predicate.strip().lower()
        if not pred_norm or pred_norm == "general":
            return None
        key = _norm_entity(entity)
        for fid in reversed(self._entity_to_facts.get(key, [])):
            f = self.facts[fid]
            if f.active and f.predicate.strip().lower() == pred_norm:
                return fid
        return None

    def get_entity_facts(
        self, entity: str, include_inactive: bool = True, limit: int = 80
    ) -> list[AtomicFact]:
        key = _norm_entity(entity)
        fids = self._entity_to_facts.get(key, [])
        facts = [self.facts[fid] for fid in fids if fid in self.facts]
        if not include_inactive:
            facts = [f for f in facts if f.active]
        # Sort chronologically by event_date then session_date then id
        facts.sort(key=lambda f: (f.event_date or f.session_date or "9999", f.session_date or "", f.id))
        return facts[-limit:]

    def find_related_existing(self, text: str, entities: list[str] | None = None, limit: int = 12) -> list[AtomicFact]:
        """Fast pre-write lookup of existing active facts relevant to an incoming session."""
        seen: dict[str, float] = {}
        tokens = set(re.findall(r"[a-z0-9]{3,}", text.lower()))
        if entities:
            for e in entities:
                for fid in self._entity_to_facts.get(_norm_entity(e), [])[-25:]:
                    if fid in self.facts and self.facts[fid].active:
                        seen[fid] = seen.get(fid, 0.0) + 1.0

        for fid, f in self.facts.items():
            if not f.active:
                continue
            ft = set(re.findall(r"[a-z0-9]{3,}", f.fact.lower()))
            if not ft:
                continue
            overlap = len(tokens & ft)
            if overlap >= 2:
                seen[fid] = seen.get(fid, 0.0) + overlap / max(1, len(ft))

        ranked = sorted(seen.items(), key=lambda x: x[1], reverse=True)[:limit]
        return [self.facts[fid] for fid, _ in ranked]

    def set_dossier(self, dossier: EntityDossier) -> None:
        key = _norm_entity(dossier.entity)
        dossier.dirty = False
        self.dossiers[key] = dossier

    def dirty_entities(self, min_facts: int = 2) -> list[str]:
        out = []
        for key, d in self.dossiers.items():
            if d.dirty and len(self._entity_to_facts.get(key, [])) >= min_facts:
                out.append(d.entity)
        return out

    def active_fact_count(self) -> int:
        return sum(1 for f in self.facts.values() if f.active)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "namespace": self.namespace,
            "next_seq": self._next_seq,
            "sessions_ingested": self.sessions_ingested,
            "facts": [f.model_dump() for f in self.facts.values()],
            "dossiers": [d.model_dump() for d in self.dossiers.values()],
            "turns": self.turns,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "OpenDreamStore":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        store = cls(namespace=data.get("namespace", "default"))
        store._next_seq = data.get("next_seq", 1)
        store.sessions_ingested = data.get("sessions_ingested", 0)
        store.turns = data.get("turns", [])
        for fd in data.get("facts", []):
            f = AtomicFact(**fd)
            store.facts[f.id] = f
            for e in (f.entities or [f.entity]):
                store._index_entity(e, f.id)
        for dd in data.get("dossiers", []):
            d = EntityDossier(**dd)
            store.dossiers[_norm_entity(d.entity)] = d
        return store
