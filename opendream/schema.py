"""Data models for OpenDream dual-tier bitemporal memory."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class OpType(str, Enum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    EXTEND = "EXTEND"
    DERIVE = "DERIVE"
    FORGET = "FORGET"


class MemoryKind(str, Enum):
    FACT = "fact"
    PREFERENCE = "preference"
    EVENT = "event"
    RELATIONSHIP = "relationship"
    INFERRED = "inferred"
    PLAN = "plan"


class SessionTurn(BaseModel):
    speaker: str
    text: str
    dia_id: Optional[str] = None
    caption: Optional[str] = None


class AtomicFact(BaseModel):
    """Tier-1 bitemporal atomic fact."""

    id: str
    entity: str
    predicate: str
    fact: str
    kind: MemoryKind = MemoryKind.FACT
    source_id: str = ""
    session_date: Optional[str] = None  # ISO-8601 date of the conversation session
    event_date: Optional[str] = None  # ISO-8601 anchored date when the event happened
    valid_from: Optional[str] = None  # ISO-8601 start of validity
    valid_to: Optional[str] = None  # ISO-8601 end of validity (None = still active)
    supersedes: Optional[str] = None  # ID of previous fact this updates
    superseded_by: Optional[str] = None  # ID of newer fact that replaced this
    related_ids: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    speakers: list[str] = Field(default_factory=list)
    active: bool = True
    confidence: float = 1.0
    access_count: int = 0

    def render_compact(self) -> str:
        """Compact single-line representation for answering LLM context."""
        date_parts = []
        if self.event_date:
            date_parts.append(f"event:{self.event_date}")
        if self.session_date and self.session_date != self.event_date:
            date_parts.append(f"said:{self.session_date}")
        date_str = f"[{', '.join(date_parts)}] " if date_parts else ""
        status = " (PREVIOUS)" if not self.active else ""
        return f"{date_str}{self.fact}{status}"


class EntityDossier(BaseModel):
    """Tier-2 compiled contradiction-resolved dossier for a person/topic."""

    entity: str
    summary: str
    timeline: list[str] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)
    updated_at: Optional[str] = None
    fact_count: int = 0
    dirty: bool = True  # Needs recompilation on next offline dream pass

    def render_compact(self) -> str:
        parts = [f"## {self.entity} (dossier)"]
        if self.summary:
            parts.append(self.summary.strip())
        if self.timeline:
            parts.append("Timeline: " + "; ".join(self.timeline))
        if self.preferences:
            parts.append("Preferences/Traits: " + "; ".join(self.preferences))
        if self.relationships:
            parts.append("Relationships: " + "; ".join(self.relationships))
        return "\n".join(parts)


class DeltaOp(BaseModel):
    """Structured delta operation emitted by Tier-1 Dreamer-1."""

    op: OpType
    entity: str
    predicate: str = "general"
    fact: str = ""
    kind: MemoryKind = MemoryKind.FACT
    event_date: Optional[str] = None
    valid_to: Optional[str] = None
    target_id: Optional[str] = None  # For UPDATE/EXTEND/FORGET
    source_ids: list[str] = Field(default_factory=list)  # For DERIVE
    entities: list[str] = Field(default_factory=list)


class TemporalIntent(BaseModel):
    mode: Literal["latest", "history", "range", "any"] = "latest"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    asks_when: bool = False
    asks_order: bool = False


class MemoryQueryResult(BaseModel):
    dossiers: list[EntityDossier] = Field(default_factory=list)
    facts: list[AtomicFact] = Field(default_factory=list)
    context_text: str = ""
    estimated_tokens: int = 0
    temporal_intent: TemporalIntent = Field(default_factory=TemporalIntent)


class UsageStats(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    calls: int = 0
    model: str = ""
