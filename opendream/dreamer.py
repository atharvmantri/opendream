"""3-tier memory write pipeline: Tier-0 Gate -> Tier-1 Compact Extractor -> Tier-2 Batch Dreamer."""

from __future__ import annotations

import json
import re
from typing import Optional

from opendream.cost import CostTracker
from opendream.gate import filter_turns
from opendream.llm_client import LLMClient
from opendream.schema import (
    AtomicFact,
    DeltaOp,
    EntityDossier,
    MemoryKind,
    OpType,
    SessionTurn,
)
from opendream.store import OpenDreamStore
from opendream.temporal import anchor_relative_dates, parse_session_date

EXTRACTOR_SYSTEM_PROMPT = """You are Dreamer-1, an ultra-concise memory extraction model.
Given a dated conversation session (with relative dates already annotated in parentheses) and relevant existing memories, output ONLY a JSON object with key "ops": a list of atomic memory operations.

Rules:
- NO reasoning prose, NO filler, ONLY compact JSON.
- Output {"ops": []} if the session has no new durable facts, preferences, events, plans, or relationships.
- Preserve exact names, numbers, dates, locations, books/shows/hobbies, pets, jobs, and concrete details.
- For relative dates, use the ISO date shown in parentheses (YYYY-MM-DD or YYYY-MM or YYYY) in "event_date".
- When a fact changes an existing memory (e.g., moved city, changed job, adopted pet, updated plan), use op="UPDATE" with "target_id" pointing to the existing memory ID.
- When a fact adds detail to an existing memory without replacing it, use op="EXTEND" with "target_id".
- When combining multiple facts into a non-obvious preference/pattern/inference, use op="DERIVE" with "source_ids".
- Every fact must be a crisp, self-contained third-person sentence naming the subject explicitly (never use bare "he/she/they/I/user").

Schema per item in "ops":
{"op":"ADD|UPDATE|EXTEND|DERIVE|FORGET","entity":"PrimaryName","predicate":"short_key","fact":"Crisp self-contained sentence","kind":"fact|preference|event|relationship|inferred|plan","event_date":"YYYY-MM-DD|YYYY-MM|YYYY|null","target_id":"m_00001|null","source_ids":[],"entities":["OtherName"]}"""

DOSSIER_SYSTEM_PROMPT = """You are OpenDream's offline batch dreamer.
Compile the provided bitemporal atomic facts for one entity into a compact, contradiction-resolved JSON dossier (~200-320 tokens max).
Prioritize the latest active state for changing attributes, while keeping key dated historical transitions in "timeline".
Preserve exact names, dates, numbers, locations, and specific nouns. Never invent facts.

Output ONLY JSON:
{"summary":"2-4 dense factual sentences covering current identity, job, location, key traits, and active plans","timeline":["YYYY-MM-DD: key event","..."],"preferences":["..."],"relationships":["..."]}"""


def _extract_json_obj(text: str) -> dict:
    t = text.strip()
    # Strip markdown code fences if present
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}
    return {}


def parse_delta_ops(raw_text: str) -> list[DeltaOp]:
    """Parse JSON delta ops robustly; drops malformed items instead of crashing."""
    data = _extract_json_obj(raw_text)
    raw_ops = data.get("ops", [])
    if not isinstance(raw_ops, list):
        return []
    out: list[DeltaOp] = []
    for item in raw_ops:
        if not isinstance(item, dict):
            continue
        op_str = str(item.get("op", "ADD")).upper().strip()
        if op_str not in OpType.__members__:
            op_str = "ADD"
        kind_str = str(item.get("kind", "fact")).lower().strip()
        if kind_str not in {k.value for k in MemoryKind}:
            kind_str = "fact"
        try:
            out.append(
                DeltaOp(
                    op=OpType(op_str),
                    entity=str(item.get("entity") or "General"),
                    predicate=str(item.get("predicate") or "general"),
                    fact=str(item.get("fact") or "").strip(),
                    kind=MemoryKind(kind_str),
                    event_date=item.get("event_date") if item.get("event_date") not in (None, "null", "") else None,
                    valid_to=item.get("valid_to") if item.get("valid_to") not in (None, "null", "") else None,
                    target_id=item.get("target_id") if item.get("target_id") not in (None, "null", "") else None,
                    source_ids=[str(x) for x in (item.get("source_ids") or []) if x],
                    entities=[str(x) for x in (item.get("entities") or []) if x],
                )
            )
        except Exception:
            continue
    return out


class OpenDreamPipeline:
    def __init__(
        self,
        store: OpenDreamStore,
        writer_client: LLMClient,
        dreamer_client: Optional[LLMClient] = None,
        cost_tracker: Optional[CostTracker] = None,
        use_tier0_gate: bool = True,
        chunk_max_chars: int = 3200,
    ) -> None:
        self.store = store
        self.writer_client = writer_client
        self.dreamer_client = dreamer_client or writer_client
        self.cost_tracker = cost_tracker
        self.use_tier0_gate = use_tier0_gate
        self.chunk_max_chars = chunk_max_chars

    def ingest_session(
        self,
        turns: list[SessionTurn],
        session_id: str,
        session_date_raw: Optional[str] = None,
        speakers: Optional[list[str]] = None,
    ) -> list[AtomicFact]:
        """Run Tier-0 gate -> deterministic temporal anchor -> Tier-1 compact extraction."""
        iso_date_obj = parse_session_date(session_date_raw)
        iso_date = iso_date_obj.isoformat() if iso_date_obj else session_date_raw

        if self.use_tier0_gate:
            kept, skipped, total = filter_turns(turns)
        else:
            kept, skipped, total = turns, 0, len(turns)

        if self.cost_tracker:
            self.cost_tracker.gate_skipped_turns += skipped
            self.cost_tracker.gate_total_turns += total

        if not kept:
            self.store.sessions_ingested += 1
            return []

        # Format turns with deterministic relative-date anchoring
        lines: list[str] = []
        for t in kept:
            text, _ = anchor_relative_dates(t.text, iso_date)
            line = f"{t.speaker}: {text}"
            if t.caption:
                line += f" [shared photo: {t.caption}]"
            lines.append(line)
            self.store.turns.append({
                "session_id": session_id,
                "date": iso_date or "",
                "speaker": t.speaker,
                "text": line,
            })

        # Chunk long sessions so small local models maintain high recall
        chunks: list[str] = []
        cur: list[str] = []
        cur_len = 0
        for line in lines:
            if cur and cur_len + len(line) > self.chunk_max_chars:
                chunks.append("\n".join(cur))
                cur = [line]
                cur_len = len(line)
            else:
                cur.append(line)
                cur_len += len(line) + 1
        if cur:
            chunks.append("\n".join(cur))

        written_all: list[AtomicFact] = []
        for idx, chunk in enumerate(chunks):
            existing = self.store.find_related_existing(chunk, entities=speakers, limit=10)
            existing_str = (
                "\n".join(f"{f.id} | {f.render_compact()}" for f in existing)
                if existing
                else "(none)"
            )
            user_prompt = (
                f"SESSION_DATE: {iso_date or 'unknown'}\n"
                f"EXISTING_MEMORIES:\n{existing_str}\n\n"
                f"SESSION_TRANSCRIPT:\n{chunk}"
            )
            res = self.writer_client.chat(
                messages=[
                    {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=768,
                json_mode=True,
            )
            if self.cost_tracker:
                self.cost_tracker.write_bucket.add(
                    res.input_tokens, res.output_tokens, res.cached_input_tokens
                )
            ops = parse_delta_ops(res.content)
            written = self.store.apply_ops(
                ops,
                source_id=f"{session_id}#c{idx}",
                session_date=iso_date,
                speakers=speakers,
            )
            written_all.extend(written)

        self.store.sessions_ingested += 1
        return written_all

    def dream_compile_dossiers(self, min_facts: int = 3, max_entities: int = 20) -> int:
        """Tier-2 offline batch dreamer: compile dirty entities into Tier-2 EntityDossiers."""
        targets = self.store.dirty_entities(min_facts=min_facts)[:max_entities]
        compiled = 0
        for ent in targets:
            facts = self.store.get_entity_facts(ent, include_inactive=True, limit=60)
            if len(facts) < min_facts:
                continue
            facts_str = "\n".join(f"- {f.render_compact()}" for f in facts)
            user_prompt = f"ENTITY: {ent}\nATOMIC_FACTS (chronological):\n{facts_str}"
            res = self.dreamer_client.chat(
                messages=[
                    {"role": "system", "content": DOSSIER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=450,
                json_mode=True,
            )
            if self.cost_tracker:
                self.cost_tracker.dream_bucket.add(
                    res.input_tokens, res.output_tokens, res.cached_input_tokens
                )
            data = _extract_json_obj(res.content)
            if data.get("summary"):
                dossier = EntityDossier(
                    entity=ent,
                    summary=str(data.get("summary", "")).strip(),
                    timeline=[str(x) for x in (data.get("timeline") or [])][:12],
                    preferences=[str(x) for x in (data.get("preferences") or [])][:10],
                    relationships=[str(x) for x in (data.get("relationships") or [])][:8],
                    updated_at=facts[-1].session_date,
                    fact_count=len(facts),
                    dirty=False,
                )
                self.store.set_dossier(dossier)
                compiled += 1
        return compiled
