"""Deterministic temporal anchoring and query temporal intent parsing.

Resolves relative dates ('yesterday', 'last week', 'two months ago', 'last year',
'next Friday', etc.) against a session's wall-clock date WITHOUT calling an LLM.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta
from typing import Optional

from opendream.schema import TemporalIntent

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

WEEKDAY_MAP = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}

WORD_NUMS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "couple": 2, "few": 3, "several": 3, "half a": 0.5,
}


def parse_session_date(raw: Optional[str]) -> Optional[date]:
    """Parse LoCoMo / LongMemEval / ISO session date strings into a date object."""
    if not raw:
        return None
    s = raw.strip()

    # ISO-8601: 2023-05-08 or 2023-05-08T13:56:00Z
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass

    # LongMemEval: 2023/05/20 (Sat) 02:21
    m = re.search(r"(\d{4})/(\d{1,2})/(\d{1,2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass

    # LoCoMo: "1:56 pm on 8 May, 2023" or "8 May 2023"
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", s)
    if m and m.group(2).lower() in MONTH_MAP:
        try:
            return date(int(m.group(3)), MONTH_MAP[m.group(2).lower()], int(m.group(1)))
        except ValueError:
            pass

    # US format: "May 8, 2023" or "May 8th 2023"
    m = re.search(r"([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", s)
    if m and m.group(1).lower() in MONTH_MAP:
        try:
            return date(int(m.group(3)), MONTH_MAP[m.group(1).lower()], int(m.group(2)))
        except ValueError:
            pass

    # Try strptime fallbacks
    for fmt in ("%Y-%m-%d", "%d %B %Y", "%B %d %Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _add_months(d: date, delta: int) -> date:
    month_idx = d.month - 1 + delta
    year = d.year + month_idx // 12
    month = month_idx % 12 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _parse_num(token: str) -> Optional[float]:
    t = token.strip().lower()
    if t.isdigit():
        return float(int(t))
    return WORD_NUMS.get(t)


def anchor_relative_dates(text: str, session_date: Optional[str]) -> tuple[str, Optional[str]]:
    """Annotate relative time phrases with ISO dates anchored to session_date.

    Returns (annotated_text, primary_event_date_iso_or_None).
    """
    ref = parse_session_date(session_date)
    if not ref or not text:
        return text, None

    found_dates: list[str] = []
    annotated = text

    def _record(iso_str: str) -> str:
        if iso_str not in found_dates:
            found_dates.append(iso_str)
        return iso_str

    # Direct explicit dates inside text (e.g., "May 7, 2023" or "7 May 2023")
    for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", text):
        _record(m.group(1))
    for m in re.finditer(r"\b(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\b", text):
        mo = MONTH_MAP.get(m.group(2).lower())
        if mo:
            try:
                _record(date(int(m.group(3)), mo, int(m.group(1))).isoformat())
            except ValueError:
                pass
    for m in re.finditer(r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", text):
        mo = MONTH_MAP.get(m.group(1).lower())
        if mo:
            try:
                _record(date(int(m.group(3)), mo, int(m.group(2))).isoformat())
            except ValueError:
                pass

    # "day before yesterday" / "yesterday" / "today" / "tomorrow"
    replacements: list[tuple[str, str]] = []
    if re.search(r"\bday before yesterday\b", text, re.I):
        d = (ref - timedelta(days=2)).isoformat()
        replacements.append((r"\b(day before yesterday)\b", f"\\1 ({_record(d)})"))
    elif re.search(r"\byesterday\b", text, re.I):
        d = (ref - timedelta(days=1)).isoformat()
        replacements.append((r"\b(yesterday)\b", f"\\1 ({_record(d)})"))
    if re.search(r"\btomorrow\b", text, re.I):
        d = (ref + timedelta(days=1)).isoformat()
        replacements.append((r"\b(tomorrow)\b", f"\\1 ({_record(d)})"))
    if re.search(r"\b(?:last night)\b", text, re.I):
        d = (ref - timedelta(days=1)).isoformat()
        replacements.append((r"\b(last night)\b", f"\\1 ({_record(d)})"))

    # "N days/weeks/months/years ago"
    num_pat = r"(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple(?:\s+of)?|few)"
    for m in re.finditer(rf"\b({num_pat})\s+(day|week|month|year)s?\s+ago\b", text, re.I):
        raw_n = re.sub(r"\s+of$", "", m.group(1).lower())
        n = _parse_num(raw_n)
        unit = m.group(2).lower()
        if n is None:
            continue
        if unit == "day":
            d_str = (ref - timedelta(days=int(round(n)))).isoformat()
        elif unit == "week":
            d_str = (ref - timedelta(weeks=int(round(n)))).isoformat()
        elif unit == "month":
            d_str = _add_months(ref, -int(round(n))).strftime("%Y-%m")
        else:
            d_str = str(ref.year - int(round(n)))
        _record(d_str)
        replacements.append((re.escape(m.group(0)), f"{m.group(0)} ({d_str})"))

    # "in N days/weeks/months"
    for m in re.finditer(rf"\bin\s+({num_pat})\s+(day|week|month|year)s?\b", text, re.I):
        raw_n = re.sub(r"\s+of$", "", m.group(1).lower())
        n = _parse_num(raw_n)
        unit = m.group(2).lower()
        if n is None:
            continue
        if unit == "day":
            d_str = (ref + timedelta(days=int(round(n)))).isoformat()
        elif unit == "week":
            d_str = (ref + timedelta(weeks=int(round(n)))).isoformat()
        elif unit == "month":
            d_str = _add_months(ref, int(round(n))).strftime("%Y-%m")
        else:
            d_str = str(ref.year + int(round(n)))
        _record(d_str)
        replacements.append((re.escape(m.group(0)), f"{m.group(0)} ({d_str})"))

    # "last/next week", "last/next month", "last/next year", "last/this weekend"
    if re.search(r"\blast week\b", text, re.I):
        start = (ref - timedelta(days=ref.weekday() + 7)).isoformat()
        end = (ref - timedelta(days=ref.weekday() + 1)).isoformat()
        _record(start)
        replacements.append((r"\b(last week)\b", f"\\1 ({start} to {end})"))
    if re.search(r"\bnext week\b", text, re.I):
        start = (ref + timedelta(days=7 - ref.weekday())).isoformat()
        _record(start)
        replacements.append((r"\b(next week)\b", f"\\1 (week of {start})"))
    if re.search(r"\blast month\b", text, re.I):
        d_str = _add_months(ref, -1).strftime("%Y-%m")
        _record(d_str)
        replacements.append((r"\b(last month)\b", f"\\1 ({d_str})"))
    if re.search(r"\bnext month\b", text, re.I):
        d_str = _add_months(ref, 1).strftime("%Y-%m")
        _record(d_str)
        replacements.append((r"\b(next month)\b", f"\\1 ({d_str})"))
    if re.search(r"\blast year\b", text, re.I):
        d_str = str(ref.year - 1)
        _record(d_str)
        replacements.append((r"\b(last year)\b", f"\\1 ({d_str})"))
    if re.search(r"\bnext year\b", text, re.I):
        d_str = str(ref.year + 1)
        _record(d_str)
        replacements.append((r"\b(next year)\b", f"\\1 ({d_str})"))
    if re.search(r"\bthis year\b", text, re.I):
        d_str = str(ref.year)
        replacements.append((r"\b(this year)\b", f"\\1 ({d_str})"))

    # "last/next <weekday>"
    wd_pat = "|".join(WEEKDAY_MAP.keys())
    for m in re.finditer(rf"\b(last|next|this)\s+({wd_pat})\b", text, re.I):
        direction = m.group(1).lower()
        target_wd = WEEKDAY_MAP[m.group(2).lower()]
        diff = target_wd - ref.weekday()
        if direction == "last":
            if diff >= 0:
                diff -= 7
            d_str = (ref + timedelta(days=diff)).isoformat()
        elif direction == "next":
            if diff <= 0:
                diff += 7
            d_str = (ref + timedelta(days=diff)).isoformat()
        else:
            d_str = (ref + timedelta(days=diff)).isoformat()
        _record(d_str)
        replacements.append((re.escape(m.group(0)), f"{m.group(0)} ({d_str})"))

    # Apply replacements safely (avoid double-annotating if already in parens)
    for pat, repl in replacements:
        annotated = re.sub(pat + r"(?!\s*\()", repl, annotated, count=1, flags=re.I)

    primary = found_dates[0] if found_dates else None
    return annotated, primary


def parse_temporal_intent(question: str) -> TemporalIntent:
    """Detect whether a query needs latest-only state, historical state, or date bounds."""
    q = question.lower()

    asks_when = bool(
        re.search(r"\b(when|what date|what day|what month|what year|how long ago|how many days|how many weeks|how many months)\b", q)
    )
    asks_order = bool(
        re.search(r"\b(first|last|before|after|order|earliest|latest|most recent|chronolog)\b", q)
    )

    history_triggers = (
        r"\b(used to|previously|before|earlier|former|original|originally|"
        r"old |first |changed from|switch(?:ed)? from|moved from|history|"
        r"ever |both |all the|how many times|timeline|back in|when did)\b"
    )
    if re.search(history_triggers, q) or asks_when or asks_order:
        mode = "history"
    else:
        latest_triggers = r"\b(current|currently|now|latest|today|newest|present)\b"
        mode = "latest" if re.search(latest_triggers, q) else "any"

    # Extract explicit year bounds if present
    years = sorted(set(re.findall(r"\b(20\d{2})\b", q)))
    start_date = f"{years[0]}-01-01" if years else None
    end_date = f"{years[-1]}-12-31" if years else None

    return TemporalIntent(
        mode=mode,
        start_date=start_date,
        end_date=end_date,
        asks_when=asks_when,
        asks_order=asks_order,
    )


def format_relative_offset(event_iso: Optional[str], ref_iso: Optional[str]) -> str:
    """Return a deterministic human-readable offset between event_iso and ref_iso.

    Returns "" if either date is missing or unparseable.
    """
    ev = parse_session_date(event_iso)
    ref = parse_session_date(ref_iso)
    if ev is None or ref is None:
        return ""
    delta = (ref - ev).days
    if delta == 0:
        return " (same day as CURRENT_DATE)"
    if delta > 0:
        return f" ({delta} days / {delta/7:.1f} weeks / {delta/30.44:.1f} months before CURRENT_DATE)"
    return f" ({-delta} days after CURRENT_DATE)"
