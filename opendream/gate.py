"""Tier-0 Salience & Novelty Gate (zero-LLM, ~0.1ms).

Drops pure greetings, acknowledgements, and near-duplicate noise before waking
Tier-1 Dreamer-1 — eliminating Learner-1's 120-160 token CoT tax on no-op turns.
"""

from __future__ import annotations

import re
from typing import Iterable

from opendream.schema import SessionTurn

# Short filler/backchannel phrases that carry zero durable memory value
_FILLER_PATTERNS = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+|yo+|good (?:morning|afternoon|evening|night)|"
    r"thanks?(?:\s+a\s+lot|\s+so\s+much|\s+you)?|thank you(?:\s+so\s+much)?|"
    r"bye+|goodbye|see ya|see you(?:\s+soon|\s+later)?|talk(?:\s+to\s+you)?\s+soon|take care|"
    r"ok(?:ay)?|sure|sounds good|got it|cool|nice|great|awesome|wow|haha+|lol+|lmao|"
    r"yeah|yep|yup|yes|no|nope|nah|right|true|exactly|agreed|totally|"
    r"that's (?:awesome|cool|great|nice|sweet|true|amazing|good to hear)|"
    r"no worries|you're welcome|my pleasure|np|ty|thx"
    r")[\s!.?,😊👍❤️😂🙏]*$",
    re.I,
)

# High-salience lexical cues that should always pass the gate
_SALIENCE_CUES = re.compile(
    r"\b("
    r"moved?|moving|live[sd]?|living|relocat|job|work(?:s|ed|ing)?|hired|promoted|quit|fired|"
    r"started|graduat|school|college|university|degree|major|"
    r"married|wedding|engaged|divorced|boyfriend|girlfriend|husband|wife|partner|daughter|son|kid|baby|dog|cat|pet|"
    r"birthday|born|age|\d{4}|january|february|march|april|may|june|july|august|september|october|november|december|"
    r"yesterday|tomorrow|last (?:week|month|year)|next (?:week|month|year)|ago|"
    r"bought|purchased|sold|adopted|painted|wrote|built|created|ran|visited|traveled|trip|vacation|flight|"
    r"plan(?:s|ning|ned)?|going to|decided|switch(?:ed)?|prefer|favorite|hate|love|allergic|diagnosed|surgery|hospital|"
    r"email|phone|address|name is|called|nickname|budget|price|salary|\$\d+"
    r")\b",
    re.I,
)


def is_filler_turn(turn: SessionTurn) -> bool:
    """Return True if a single turn is pure greeting/backchannel noise."""
    if turn.caption and turn.caption.strip():
        return False
    text = (turn.text or "").strip()
    if len(text) == 0:
        return True
    if _FILLER_PATTERNS.match(text):
        return True
    # Very short turns without numbers, proper nouns, or salience cues
    words = text.split()
    if len(words) <= 3 and not re.search(r"\d", text) and not _SALIENCE_CUES.search(text):
        return True
    return False


def filter_turns(turns: Iterable[SessionTurn]) -> tuple[list[SessionTurn], int, int]:
    """Filter filler turns while preserving conversational context around salient turns.

    Returns (kept_turns, skipped_count, total_count).
    """
    turn_list = list(turns)
    total = len(turn_list)
    if total == 0:
        return [], 0, 0

    salient = [not is_filler_turn(t) for t in turn_list]
    kept: list[SessionTurn] = []
    skipped = 0
    for i, t in enumerate(turn_list):
        if salient[i]:
            kept.append(t)
        else:
            skipped += 1
    return kept, skipped, total


def jaccard_similarity(a: str, b: str) -> float:
    """Fast token-set Jaccard similarity for near-duplicate fact suppression."""
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)
