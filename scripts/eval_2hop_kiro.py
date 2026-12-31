"""Adaptive 2-Hop Agentic Retrieval over OpenDream contexts + full anchored turns via `kiro-cli`.

Hop 1 reads the compact Dreamer-1-7B v2 context (contexts_v4.json).
ONLY if Hop 1 emits `NEED_MORE: <q1> | <q2> | <q3>` (never peeking at gold answers!),
Hop 2 searches ALL full anchored turns of that conversation with BM25, expands top-3
matches with ±2 adjacent turns (recovering cut-off lists/games/multi-session details),
and produces the final answer using the merged chronological context.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opendream.cost import estimate_tokens
from opendream.retriever import _build_bm25_index, _score_bm25, _tokenize
from opendream.temporal import anchor_relative_dates, format_relative_offset, parse_session_date
from scripts.eval_contexts_kiro import _call_kiro
from scripts.eval_locomo import (
    MEM0_ACCURACY_PROMPT,
    extract_final_answer,
    load_sessions,
    parse_judge_label,
)
from scripts.eval_longmemeval import get_anscheck_prompt
from scripts.eval_opendream_v4_2hop import (
    FINAL_LME_SYS,
    FINAL_LOCOMO_SYS,
    HOP1_LME_SYS,
    HOP1_LOCOMO_SYS,
)

NEED_MORE_RE = re.compile(r"NEED_MORE:\s*(.+)", re.I)
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")


def _call_opencode(model: str, prompt: str, timeout: int = 180) -> str:
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            proc = subprocess.run(
                ["opencode", "run", "--archived", "-m", model],
                input=prompt,
                text=True,
                capture_output=True,
                timeout=timeout,
                cwd="/tmp",
            )
            raw = ANSI_RE.sub("", proc.stdout or "").strip()
            lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("> build ·")]
            cleaned = "\n".join(lines).strip()
            if proc.returncode == 0 and cleaned:
                return cleaned
            err_msg = ANSI_RE.sub("", (proc.stderr or proc.stdout or "")).strip()
            last_err = RuntimeError(f"opencode exit={proc.returncode}: {err_msg[:240]}")
        except Exception as e:
            last_err = e
        time.sleep(min(20.0, (2.0 ** attempt) + random.uniform(0.3, 1.2)))
    raise RuntimeError(f"opencode failed after 5 attempts: {last_err}")


def _index_raw_turns_lme(raw_path: str) -> dict[str, list[dict]]:
    raw = json.load(open(raw_path, encoding="utf-8"))
    by_qid: dict[str, list[dict]] = {}
    for e in raw:
        qid = e["question_id"]
        turns: list[dict] = []
        sessions = e.get("haystack_sessions", [])
        dates = e.get("haystack_dates", [""] * len(sessions))
        ids = e.get("haystack_session_ids", [f"s{i}" for i in range(len(sessions))])
        for s_turns, s_date, s_id in zip(sessions, dates, ids):
            iso_obj = parse_session_date(s_date)
            iso = iso_obj.isoformat() if iso_obj else (s_date or "")
            for t_idx, t in enumerate(s_turns):
                role = t.get("role", "user")
                content = t.get("content", "")
                if not content:
                    continue
                if role.lower() == "user":
                    content, _ = anchor_relative_dates(content, iso)
                turns.append({
                    "session_id": s_id,
                    "turn_idx": t_idx,
                    "date": iso,
                    "role": role,
                    "text": f"{role}: {content}",
                })
        by_qid[qid] = turns
    return by_qid


def _index_raw_turns_locomo(raw_path: str) -> dict[str, list[dict]]:
    raw = json.load(open(raw_path, encoding="utf-8"))
    by_sid: dict[str, list[dict]] = {}
    for c in raw:
        sid_conv = c.get("sample_id", "conv")
        turns: list[dict] = []
        for sess_id, dt, s_turns, _ in load_sessions(c):
            iso_obj = parse_session_date(dt)
            iso = iso_obj.isoformat() if iso_obj else (dt or "")
            for t_idx, t in enumerate(s_turns):
                txt, _ = anchor_relative_dates(t.text, iso)
                line = f"{t.speaker}: {txt}"
                if t.caption:
                    line += f" [shared photo: {t.caption}]"
                turns.append({
                    "session_id": sess_id,
                    "turn_idx": t_idx,
                    "date": iso,
                    "role": t.speaker,
                    "text": line,
                })
        by_sid[sid_conv] = turns
    return by_sid


COUNT_ORDER_RE = re.compile(
    r"\b(how many|how much|total|sum|spent|order|earliest|latest|all|every|list|number of|times|weeks|months|most|least|both|compare|higher|lower)\b",
    re.I,
)


def _build_user_history_text(
    turns: list[dict],
    ref_date_iso: str | None,
    max_turn_chars: int = 1200,
) -> str:
    """Concatenate all non-assistant conversation turns chronologically with date/offset headers for full-history scanning."""
    user_turns = [t for t in turns if (t.get("role") or "").lower() != "assistant" and (t.get("text") or "").strip()]
    user_turns.sort(key=lambda x: (x.get("date") or "9999", x["session_id"], x["turn_idx"]))
    lines: list[str] = []
    for t in user_turns:
        dt = t.get("date") or ""
        off = format_relative_offset(dt, ref_date_iso) if (ref_date_iso and dt) else ""
        header = f"[{dt}{off} | {t['session_id']}]" if dt else f"[{t['session_id']}]"
        txt = t["text"].strip()
        if len(txt) > max_turn_chars:
            txt = txt[:max_turn_chars] + "..."
        lines.append(f"{header} {txt}")
    return "\n".join(lines)


def _run_ember_scanner(
    turns: list[dict],
    question: str,
    q_date: str,
    q_iso: str | None,
    scanner_model: str,
    scanner_backend: str = "opencode",
) -> tuple[str, int, int]:
    """Scan ALL user turns across all sessions with a cheap fast model to extract verbatim evidence."""
    hist = _build_user_history_text(turns, q_iso)
    if not hist:
        return ("", 0, 0)
    date_line = f"CURRENT_DATE: {q_date}\n" if q_date else ""
    prompt = (
        "You are an exhaustive verbatim evidence extractor.\n"
        "Below is the ENTIRE chronological conversation history across all sessions (user messages / named speakers).\n"
        "Extract EVERY message/turn (copy its `[date | session_id]` header and exact key sentence/numbers verbatim) "
        "that could possibly be relevant to answering the QUESTION.\n"
        "- Include ALL concrete examples, hyponyms, and synonyms! "
        "(e.g. for 'musical instruments' include guitar/piano/violin/drum/ukulele; "
        "for 'jewelry' include ring/necklace/bracelet/earrings/watch; "
        "for 'bike expenses' include helmet/chain/tire/tune-up/lights/repair; "
        "for 'doctor appointments' include checkup/specialist/clinic/follow-up; "
        "for 'kitchen items' include any appliance/utensil/shelf/cookware).\n"
        "- Include dates, prices, counts, updates, and corrections verbatim.\n"
        "- Do NOT answer the question or add commentary. Output ONLY the matching lines, or `NONE` if zero match.\n\n"
        f"{date_line}"
        f"QUESTION: {question}\n\n"
        f"FULL_CONVERSATION_HISTORY:\n{hist}\n\n"
        "Do NOT use any tools. Output ONLY the verbatim matching lines (with headers) or NONE."
    )
    in_tok = estimate_tokens(prompt)
    if scanner_backend == "kiro":
        raw = _call_kiro(scanner_model, prompt, timeout=180).strip()
    else:
        raw = _call_opencode(scanner_model, prompt, timeout=180).strip()
    out_tok = estimate_tokens(raw)
    if not raw or raw.upper() == "NONE":
        return ("", in_tok, out_tok)
    return (raw, in_tok, out_tok)

# Pure question-text heuristic for Tier 2 zero-leakage routing (never touches question_type/gold).
HARD_QUERY_RE = re.compile(
    r"\b(how many|total|sum|spent|order|earliest|latest|first|last|before|after|"
    r"how long|how much time|days?|weeks?|months?|years?|ago|since|between|"
    r"recommend|suggest|advice|tips|all|every|list|both|compare|difference|"
    r"changed|still|currently|update|favorite|prefer)\b",
    re.I,
)


def _model_rates(model_name: str) -> tuple[float, float]:
    """Return (input_usd_per_1m, output_usd_per_1m) for a reader model."""
    m = (model_name or "").lower()
    if "muse-ember" in m:
        return (0.07, 0.35)
    if "deepseek" in m:
        return (0.14, 0.28)
    if "minimax" in m:
        return (0.15, 0.60)
    if "opus" in m:
        return (5.00, 25.00)
    if "haiku" in m:
        return (1.00, 5.00)
    return (3.00, 15.00)


def is_hard_query(question: str) -> bool:
    """Zero-leakage regex check: True if question text looks multi-session, temporal, counting, or preference."""
    return bool(HARD_QUERY_RE.search(question or ""))


def _retrieve_hop2_extra(
    turns: list[dict],
    sub_qs: list[str],
    existing_ctx: str,
    ref_date_iso: str | None,
    max_tokens: int = 2400,
    exhaustive: bool = False,
    question: str = "",
) -> str:
    if not turns or not sub_qs:
        return ""
    docs = [_tokenize(t["text"]) for t in turns]
    idf, avgdl = _build_bm25_index(docs)
    scores = np.zeros(len(turns), dtype=np.float32)
    for q in sub_qs:
        s = _score_bm25(docs, idf, avgdl, _tokenize(q))
        if s.max() > 0:
            s = s / s.max()
        scores = np.maximum(scores, s)

    ranked = [int(i) for i in np.argsort(scores)[::-1] if scores[int(i)] > 0]
    if not ranked:
        return ""

    # Pick top-K highest-scoring turns across distinct sessions, and expand top-3 with ±2 neighboring turns
    max_seeds = 28 if exhaustive else 12
    is_count_order = bool(COUNT_ORDER_RE.search(question))
    per_sess_cap = 1 if (exhaustive and is_count_order) else 2
    by_sess_idx: dict[tuple[str, int], dict] = {(t["session_id"], t["turn_idx"]): t for t in turns}
    selected_keys: list[tuple[str, int]] = []
    seen_keys: set[tuple[str, int]] = set()
    sess_counts: dict[str, int] = {}

    def _add(t_obj: dict) -> None:
        k = (t_obj["session_id"], t_obj["turn_idx"])
        if k not in seen_keys:
            seen_keys.add(k)
            selected_keys.append(k)

    top_seeds: list[dict] = []
    for i in ranked:
        if len(top_seeds) >= max_seeds:
            break
        t_obj = turns[i]
        sid = t_obj["session_id"]
        if sess_counts.get(sid, 0) >= per_sess_cap and (is_count_order or len(top_seeds) < 8):
            continue
        sess_counts[sid] = sess_counts.get(sid, 0) + 1
        top_seeds.append(t_obj)

    for rank, t_obj in enumerate(top_seeds):
        if rank < 3:
            for d in range(-2, 3):
                nb = by_sess_idx.get((t_obj["session_id"], t_obj["turn_idx"] + d))
                if nb is not None:
                    _add(nb)
        else:
            _add(t_obj)

    # Deduplicate against Hop 1 context and pack within max_tokens
    existing_low = existing_ctx.lower()
    kept: list[dict] = []
    used = 0
    for k in selected_keys:
        t_obj = by_sess_idx[k]
        snippet = t_obj["text"][:180].lower()
        if snippet and snippet in existing_low:
            continue
        # Truncate single gigantic turns only if they exceed remaining budget
        txt = t_obj["text"]
        t_est = estimate_tokens(txt) + 16
        if used + t_est > max_tokens:
            rem_chars = max(0, (max_tokens - used - 20) * 4)
            if rem_chars < 200:
                continue
            txt = txt[:rem_chars] + "... [truncated]"
            t_est = estimate_tokens(txt) + 16
        kept.append({**t_obj, "text": txt})
        used += t_est
        if used >= max_tokens:
            break

    kept.sort(key=lambda x: (x.get("date") or "9999", x["session_id"], x["turn_idx"]))
    blocks = []
    for t_obj in kept:
        dt = t_obj.get("date") or ""
        off = format_relative_offset(dt, ref_date_iso) if (ref_date_iso and dt) else ""
        header = f"[{dt}{off} | {t_obj['session_id']}]" if dt else f"[{t_obj['session_id']}]"
        blocks.append(f"{header}\n{t_obj['text']}")
    return "\n---\n".join(blocks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--raw-data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", choices=["longmemeval", "locomo"], required=True)
    ap.add_argument("--answer-backend", choices=["kiro", "opencode"], default="kiro")
    ap.add_argument("--answer-model", default="claude-sonnet-5.6")
    ap.add_argument("--hop2-backend", choices=["", "kiro", "opencode"], default="")
    ap.add_argument("--hop2-model", default="")
    ap.add_argument("--smart-router", action="store_true", help="Route hard question-text queries and Hop-2 escalations to hop2-backend/hop2-model")
    ap.add_argument("--judge-model", default="claude-sonnet-5.6")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hop2-max-tokens", type=int, default=2400)
    ap.add_argument("--exhaustive-hop2", action="store_true", help="Scan up to 28 distinct sessions in Hop 2 + stricter counting/order/pref recall")
    ap.add_argument("--ember-scanner", action="store_true", help="On Hop 2, scan ALL user turns across all sessions via scanner-model for exhaustive verbatim recall")
    ap.add_argument("--scanner-backend", choices=["opencode", "kiro"], default="opencode")
    ap.add_argument("--scanner-model", default="opencode-go/muse-ember-1.1")
    ap.add_argument("--force-hop2-counting", action="store_true", help="Force Hop-2 verification whenever question text matches COUNT_ORDER_RE (zero leakage)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    hop2_backend = args.hop2_backend or args.answer_backend
    hop2_model = args.hop2_model or args.answer_model

    src = json.loads(Path(args.contexts).read_text(encoding="utf-8"))
    write_in_tot = int(src.get("write_in", 0)) if isinstance(src, dict) else 0
    write_out_tot = int(src.get("write_out", 0)) if isinstance(src, dict) else 0
    if isinstance(src, dict) and "locomo" in src and args.bench == "locomo":
        recs = src["locomo"]
    elif isinstance(src, dict) and "lme" in src and args.bench == "longmemeval":
        recs = src["lme"]
    else:
        recs = src.get("records", src) if isinstance(src, dict) else src
    if args.limit > 0:
        recs = recs[: args.limit]

    raw_index = _index_raw_turns_lme(args.raw_data) if args.bench == "longmemeval" else _index_raw_turns_locomo(args.raw_data)
    print(f"[init] Loaded {len(recs)} items, raw_index keys={len(raw_index)}", flush=True)

    hop1_extra = (
        "\n- CRITICAL: If ANY fact, session, item to count, preference detail, or continuation of a cut-off list/response is missing from the excerpts, "
        'do NOT guess or say "I can\'t tell" — instead output ONLY one line: `NEED_MORE: <query 1> | <query 2> | <query 3>` (concise keywords only).'
    )
    if args.exhaustive_hop2:
        hop1_extra += (
            "\n- EXHAUSTIVE CHECK: For ANY counting/total/sum/order/all/every/how-many/recommendation/have-I-ever/where-is-my-X question, "
            "even if you already found 2-5 items, output `NEED_MORE: <broad topic keywords>` if there is ANY chance another session exists that you haven't seen yet."
        )
    if args.bench == "longmemeval":
        hop1_sys = (
            HOP1_LME_SYS
            + "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. "
            "If a fact, number, or location changed across dates, report ONLY the LATEST date's value as the current answer — never lead with the outdated value."
            + hop1_extra
        )
        final_sys = (
            FINAL_LME_SYS
            + "\n- IMPORTANT: Trust the pre-computed (X days / Y weeks / Z months before CURRENT_DATE) annotations for all date math. "
            "If a fact, number, or location changed across dates, report ONLY the LATEST date's value as the current answer — never lead with the outdated value."
        )
    else:
        hop1_sys = (
            HOP1_LOCOMO_SYS
            + '\n- For "Would X ...?" or open-domain inference questions, include stance + 1-sentence reason: `Answer: <Likely yes/Likely no/answer>; <brief reason>`.'
            + hop1_extra
        )
        final_sys = (
            FINAL_LOCOMO_SYS
            + '\n- For "Would X ...?" or open-domain inference questions, include stance + 1-sentence reason: `Answer: <Likely yes/Likely no/answer>; <brief reason>`.'
        )

    ckpt_path = Path(str(args.out) + ".jsonl")
    done_by_idx: dict[int, dict] = {}
    if args.resume and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if (
                    "idx" in obj
                    and not str(obj.get("prediction", "")).startswith("ERROR:")
                    and (args.skip_judge or not str(obj.get("judge_raw", "")).startswith("JUDGE_ERROR:"))
                ):
                    done_by_idx[int(obj["idx"])] = obj
            except Exception:
                continue
        print(f"[resume] Loaded {len(done_by_idx)}/{len(recs)} completed items from {ckpt_path}", flush=True)

    lock = threading.Lock()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    def _run_one(pair: tuple[int, dict]) -> dict:
        idx, it = pair
        q = it["question"]
        gold = str(it["gold"])
        ctx1 = it.get("context", "") or ""
        q_date = it.get("question_date", "")
        q_iso = it.get("question_date_iso")
        if not q_iso and q_date:
            iso_obj = parse_session_date(q_date)
            q_iso = iso_obj.isoformat() if iso_obj else None

        if args.bench == "longmemeval":
            p1 = f"{hop1_sys}\n\nCURRENT_DATE: {q_date}\nEXCERPTS:\n{ctx1 or '(none)'}\n\nQUESTION: {q}\n\nDo NOT use any tools. Answer directly OR output NEED_MORE: ..."
        else:
            p1 = f"{hop1_sys}\n\nEXCERPTS:\n{ctx1 or '(none)'}\n\nQUESTION: {q}\n\nDo NOT use any tools. Answer directly OR output NEED_MORE: ..."

        hop2_used = False
        hop2_queries: list[str] = []
        merged_ctx = ctx1
        in_tok = estimate_tokens(p1)
        out_tok = 0
        tok_by_model: dict[str, list[int]] = {}

        def _add_tok(model_id: str, itok: int, otok: int) -> None:
            pair_t = tok_by_model.setdefault(model_id, [0, 0])
            pair_t[0] += itok
            pair_t[1] += otok

        routed_hard = bool(args.smart_router and is_hard_query(q))
        h1_backend = hop2_backend if routed_hard else args.answer_backend
        h1_model = hop2_model if routed_hard else args.answer_model
        _call_h1 = _call_opencode if h1_backend == "opencode" else _call_kiro
        _call_h2 = _call_opencode if hop2_backend == "opencode" else _call_kiro

        try:
            r1 = _call_h1(h1_model, p1)
            r1_out = estimate_tokens(r1)
            out_tok += r1_out
            _add_tok(h1_model, estimate_tokens(p1), r1_out)
            need_more = "NEED_MORE:" in r1.upper()
            forced_count = bool(args.force_hop2_counting and COUNT_ORDER_RE.search(q))
            if need_more or forced_count:
                hop2_used = True
                m = NEED_MORE_RE.search(r1) if need_more else None
                hop2_queries = [s.strip() for s in (m.group(1) if m else q).split("|") if s.strip()][:3]
                conv_key = it["question_id"] if args.bench == "longmemeval" else it["sample_id"]
                conv_turns = raw_index.get(conv_key, [])

                scanner_hits = ""
                if args.ember_scanner:
                    scanner_hits, sc_in, sc_out = _run_ember_scanner(
                        conv_turns, q, q_date, q_iso, args.scanner_model, args.scanner_backend
                    )
                    in_tok += sc_in
                    out_tok += sc_out
                    _add_tok(args.scanner_model, sc_in, sc_out)

                bm25_budget = min(args.hop2_max_tokens, 1000) if args.ember_scanner else args.hop2_max_tokens
                extra_bm25 = _retrieve_hop2_extra(
                    conv_turns,
                    hop2_queries or [q],
                    ctx1,
                    q_iso,
                    bm25_budget,
                    exhaustive=args.exhaustive_hop2,
                    question=q,
                )
                dense_pool = (it.get("dense_pool") or "").strip()
                extra_parts: list[str] = []
                used_extra_tok = 0
                if extra_bm25:
                    extra_parts.append(extra_bm25)
                    used_extra_tok += estimate_tokens(extra_bm25)
                if dense_pool and not args.ember_scanner and used_extra_tok < args.hop2_max_tokens:
                    ctx1_low = ctx1.lower()
                    bm25_low = extra_bm25.lower()
                    dense_kept: list[str] = []
                    for blk in dense_pool.split("\n---\n"):
                        b = blk.strip()
                        if not b:
                            continue
                        sig = b[:140].lower()
                        if sig in ctx1_low or sig in bm25_low:
                            continue
                        bt = estimate_tokens(b) + 4
                        if used_extra_tok + bt > args.hop2_max_tokens:
                            continue
                        dense_kept.append(b)
                        used_extra_tok += bt
                    if dense_kept:
                        extra_parts.append("\n---\n".join(dense_kept))

                sections = [ctx1]
                if scanner_hits:
                    sections.append(f"## Exhaustive Full-History User Matches (Ember Scanner)\n{scanner_hits}")
                bm25_merged = "\n---\n".join(extra_parts)
                if bm25_merged:
                    sections.append(f"## Additional Retrieved Excerpts (BM25)\n{bm25_merged}")
                merged_ctx = "\n\n".join(s for s in sections if s)
                if args.bench == "longmemeval":
                    p2 = f"{final_sys}\n\nCURRENT_DATE: {q_date}\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {q}\n\nDo NOT use any tools. Answer directly."
                else:
                    p2 = f"{final_sys}\n\nEXCERPTS:\n{merged_ctx}\n\nQUESTION: {q}\n\nDo NOT use any tools. Answer directly."
                p2_in = estimate_tokens(p2)
                in_tok += p2_in
                r2 = _call_h2(hop2_model, p2)
                r2_out = estimate_tokens(r2)
                out_tok += r2_out
                _add_tok(hop2_model, p2_in, r2_out)
                pred = r2.strip() if args.bench == "longmemeval" else extract_final_answer(r2)
            else:
                pred = r1.strip() if args.bench == "longmemeval" else extract_final_answer(r1)
        except Exception as e:
            pred = f"ERROR: {e}"

        if args.skip_judge:
            correct = -1
            j_raw = "SKIPPED"
        else:
            try:
                if args.bench == "locomo":
                    jp = MEM0_ACCURACY_PROMPT.format(question=q, gold_answer=gold, generated_answer=pred) + "\n\nDo NOT use any tools. Output JSON only."
                    j_raw = _call_kiro(args.judge_model, jp)
                    correct = parse_judge_label(j_raw)
                else:
                    qtype = it.get("question_type", "single-session-user")
                    qid = it.get("question_id", "")
                    jp = get_anscheck_prompt(qtype, q, gold, pred, abstention="_abs" in qid) + "\n\nDo NOT use any tools. Reply with only yes or no."
                    j_raw = _call_kiro(args.judge_model, jp)
                    correct = 1 if "yes" in j_raw.lower() else 0
            except Exception as e:
                correct = 0
                j_raw = f"JUDGE_ERROR: {e}"

        out = dict(it)
        out.pop("dense_pool", None)
        out["idx"] = idx
        out["prediction"] = pred
        out["correct"] = correct
        out["judge_raw"] = j_raw
        out["hop2_used"] = hop2_used
        out["hop2_queries"] = hop2_queries
        out["routed_to_pro"] = bool(routed_hard or (hop2_used and hop2_model != args.answer_model))
        out["hop1_model"] = h1_model
        out["hop2_model"] = hop2_model if hop2_used else ""
        out["tok_by_model"] = tok_by_model
        out["ans_in_tok"] = in_tok
        out["ans_out_tok"] = out_tok
        out["retrieved_tokens"] = estimate_tokens(merged_ctx)
        if args.resume:
            with lock:
                with open(ckpt_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(out) + "\n")
        return out

    t0 = time.time()
    out_recs: list[dict] = list(done_by_idx.values())
    todo = [(i, it) for i, it in enumerate(recs) if i not in done_by_idx]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, pair) for pair in todo]
        for fut in concurrent.futures.as_completed(futs):
            out_recs.append(fut.result())
            cnt = len(out_recs)
            if cnt % 25 == 0 or cnt == len(recs):
                h2 = sum(1 for r in out_recs if r.get("hop2_used"))
                if args.skip_judge:
                    errs = sum(1 for r in out_recs if str(r.get("prediction", "")).startswith("ERROR:"))
                    print(f"[2hop {args.bench}] {cnt}/{len(recs)} hop2={100*h2/cnt:.1f}% errs={errs} elapsed={time.time()-t0:.0f}s", flush=True)
                else:
                    ok = sum(r["correct"] for r in out_recs)
                    print(f"[2hop {args.bench}] {cnt}/{len(recs)} acc={100*ok/cnt:.2f}% ({ok}/{cnt}) hop2={100*h2/cnt:.1f}% elapsed={time.time()-t0:.0f}s", flush=True)
    out_recs.sort(key=lambda r: r.get("idx", 0))

    n = len(out_recs)
    ok = sum(r["correct"] for r in out_recs)
    h2_cnt = sum(1 for r in out_recs if r.get("hop2_used"))
    key = "category_name" if args.bench == "locomo" else "question_type"
    by_cat = {}
    for k in sorted(set(r.get(key, "unknown") for r in out_recs)):
        sub = [r for r in out_recs if r.get(key, "unknown") == k]
        by_cat[k] = {
            "correct": sum(r["correct"] for r in sub),
            "total": len(sub),
            "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
            "hop2_rate": round(sum(1 for r in sub if r.get("hop2_used")) / len(sub), 4),
        }

    tot_in = sum(r["ans_in_tok"] for r in out_recs)
    tot_out = sum(r["ans_out_tok"] for r in out_recs)
    ans_cost = 0.0
    tok_totals_by_model: dict[str, list[int]] = {}
    hop1_counts: dict[str, int] = {}
    hop2_counts: dict[str, int] = {}
    routed_pro = 0
    for r in out_recs:
        if r.get("routed_to_pro"):
            routed_pro += 1
        h1m = r.get("hop1_model") or args.answer_model
        hop1_counts[h1m] = hop1_counts.get(h1m, 0) + 1
        if r.get("hop2_used"):
            h2m = r.get("hop2_model") or hop2_model
            hop2_counts[h2m] = hop2_counts.get(h2m, 0) + 1
        tbm = r.get("tok_by_model")
        if isinstance(tbm, dict) and tbm:
            for mid, vals in tbm.items():
                mi, mo = int(vals[0]), int(vals[1])
                ir, or_ = _model_rates(mid)
                ans_cost += (mi / 1e6) * ir + (mo / 1e6) * or_
                agg = tok_totals_by_model.setdefault(mid, [0, 0])
                agg[0] += mi
                agg[1] += mo
        else:
            ir, or_ = _model_rates(args.answer_model)
            ans_cost += (r["ans_in_tok"] / 1e6) * ir + (r["ans_out_tok"] / 1e6) * or_

    if write_in_tot > 0 or write_out_tot > 0:
        write_per_q = (((write_in_tot / 1e6) * 0.05) + ((write_out_tot / 1e6) * 0.10)) / max(1, n)
    else:
        write_per_q = 0.0029 if args.bench == "longmemeval" else 0.0002
    avg_ret = sum(r["retrieved_tokens"] for r in out_recs) / max(1, n)
    reader_per_q = ans_cost / max(1, n)

    summary = {
        "benchmark": args.bench,
        "contexts": args.contexts,
        "answer_backend": args.answer_backend,
        "answer_model": args.answer_model,
        "hop2_backend": hop2_backend,
        "hop2_model": hop2_model,
        "smart_router": bool(args.smart_router),
        "judge_model": args.judge_model,
        "total_questions": n,
        "total_correct": ok,
        "overall_accuracy": round(ok / max(1, n), 4),
        "hop2_rate": round(h2_cnt / max(1, n), 4),
        "routed_to_pro_rate": round(routed_pro / max(1, n), 4),
        "hop1_model_counts": hop1_counts,
        "hop2_model_counts": hop2_counts,
        "tokens_by_model": tok_totals_by_model,
        "by_category": by_cat,
        "avg_retrieved_tokens_per_q": round(avg_ret, 1),
        "answer_input_tokens": tot_in,
        "answer_output_tokens": tot_out,
        "reader_cost_per_task_usd": round(reader_per_q, 5),
        "write_cost_per_task_usd": round(write_per_q, 5),
        "cost_per_task_reader_usd": round(reader_per_q, 5),
        "cost_per_task_full_hosted_usd": round(reader_per_q + write_per_q, 5),
        "elapsed_sec": round(time.time() - t0, 1),
        "records": out_recs,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== 2-HOP {args.bench.upper()} ({args.answer_model} / judge={args.judge_model}) ===", flush=True)
    print(f"Overall: {ok}/{n} ({100*ok/max(1,n):.2f}%) | hop2={100*h2_cnt/max(1,n):.1f}% | avg_ret={avg_ret:.0f} | $/task(reader)=${summary['cost_per_task_reader_usd']:.5f} | $/task(full)=${summary['cost_per_task_full_hosted_usd']:.5f}", flush=True)
    for k, v in by_cat.items():
        print(f"  {k:28s}: {v['correct']}/{v['total']} ({100*v['accuracy']:.1f}%, hop2={100*v['hop2_rate']:.0f}%)", flush=True)


if __name__ == "__main__":
    main()
