"""OpenDojo: Rich, messy, non-template synthetic world + teacher DeltaOp flywheel.

Uses `databricks-qwen3-next-80b-a3b-instruct` as an offline training-data teacher
(same role as Supermemory's Dojo!) to generate realistic multi-session conversations
covering:
- Implicit preferences, tastes, habits, values, dietary/work constraints
- Exact concrete details: brands, numbers, specs, prices, names, places, book/show titles
- Relative time expressions anchored to session dates
- Knowledge updates & contradictions (UPDATE supersession)
- Multi-session derivations & cumulative events (DERIVE / EXTEND)
- Photo captions & assistant advice turns
- Pure chitchat / filler no-op sessions (teaches restraint: {"ops": []})

STRICTLY disjoint from LoCoMo and LongMemEval.
Security: reads DATABRICKS_TOKEN from environment only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opendream.dreamer import EXTRACTOR_SYSTEM_PROMPT, _extract_json_obj
from opendream.temporal import anchor_relative_dates

DOMAINS = [
    "personal finance, budgeting, rent changes, credit cards, and subscription swaps",
    "home renovation, IKEA/furniture assembly, internet plans, smart home devices, and appliances",
    "fitness routine, marathon training, gym schedule, injuries, diet changes, and supplements",
    "pet ownership, vet visits, dog breeds, training milestones, pet food brands, and boarding",
    "software engineering work, laptop upgrades, RAM/storage specs, tooling switches, and deployments",
    "travel planning, flights, hotels, packing counts, countries visited, and travel companions",
    "cooking, favorite restaurants, food allergies, coffee brands, recipes, and grocery coupons",
    "career transitions, job offers, relocations, promotions, salary expectations, and team dynamics",
    "arts, hobbies, musical instruments, pottery/painting classes, books read, and concerts attended",
    "health and wellness, sleep habits, yoga studios, therapy, dental appointments, and eye exams",
    "family life, kids' interests, birthdays, school events, parenting routines, and sibling visits",
    "volunteering, community events, charity races, mentoring programs, and local clubs",
    "media & entertainment, streaming services, podcasts, movies, video games, and board games",
    "education, degrees, certifications, online courses, study schedules, and language learning",
    "shopping, clothing brands, running shoes, skincare/shampoo brands, gadgets, and warranties",
]

WORLD_GEN_SYS = """You are OpenDojo, a synthetic data generator creating realistic multi-session chat histories for training an AI memory model.
Create ONE coherent, messy, natural 4-session personal conversation between two people with realistic invented names.
Include:
- Concrete specific nouns: exact brands, store names, numbers, prices, speeds, specs, book/movie/play titles, pet breeds, degree names, studio names.
- Natural casual phrasing with relative dates ("yesterday", "last week", "two weeks ago", "last month", "last year").
- At least 1 knowledge update in session 3 or 4 that changes a fact stated in session 1 or 2 (city, job, plan, brand, preference, or schedule).
- At least 1 implicit preference, value, or habit.
- Occasional [shared photo: ...] descriptions.
- Keep session 2 OR session 4 partly casual/noisy (and optionally include 1 pure chitchat session!).
Output ONLY valid JSON:
{"speakers":["NameA","NameB"],"sessions":[{"gap_days":0,"is_noop":false,"turns":[{"speaker":"NameA","text":"..."}]}, ...]}"""

TEACHER_EXTRACT_SYS = EXTRACTOR_SYSTEM_PROMPT + """

IMPORTANT HIGH-RECALL INSTRUCTION (for training data quality):
- Do NOT miss subtle concrete facts! Extract EVERY durable specific detail: brand names, store names, dollar amounts, RAM/speed/specs, book/show/play titles, pet names & breeds, degrees & schools, frequencies/durations, allergies, hobbies, relationship status, home country/origin, and implicit preferences/values.
- Keep each fact ultra-concise (1 short sentence), self-contained, and anchored to its ISO date.
- When session has NO durable facts at all (pure greeting/chitchat), output {"ops": []}."""


def db_chat(base_url: str, token: str, model: str, messages: list[dict[str, str]], max_tokens: int = 900, temperature: float = 0.7) -> str:
    url = f"{base_url.rstrip('/')}/serving-endpoints/{model}/invocations"
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": temperature}).encode("utf-8")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(6):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=90.0) as r:
                data = json.loads(r.read().decode("utf-8"))
            txt = data["choices"][0]["message"]["content"]
            return str(txt or "").strip()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last_err = e
            code = getattr(e, "code", None)
            time.sleep(min(20.0, (1.8 ** attempt) * (2.0 if code == 429 else 1.0)))
    raise RuntimeError(f"OpenDojo teacher call failed: {last_err}")


def build_one_world(world_idx: int, domain: str, base_url: str, token: str, model: str, seed: int) -> list[dict]:
    rng = random.Random(seed + world_idx)
    start_dt = date(rng.randint(2022, 2025), rng.randint(1, 9), rng.randint(1, 20))

    raw_w = db_chat(
        base_url, token, model,
        [
            {"role": "system", "content": WORLD_GEN_SYS},
            {"role": "user", "content": f"World #{world_idx}. Focus domain: {domain}. Make the names completely unique and realistic."},
        ],
        max_tokens=1100,
        temperature=0.85,
    )
    world = _extract_json_obj(raw_w)
    sessions = world.get("sessions", [])
    if not isinstance(sessions, list) or len(sessions) < 2:
        return []

    existing_mem: list[dict] = []
    next_id = 1
    cur_dt = start_dt
    examples: list[dict] = []

    for si, sess in enumerate(sessions[:4]):
        gap = int(sess.get("gap_days") or rng.randint(5, 28))
        if si > 0:
            cur_dt = cur_dt + timedelta(days=max(1, min(60, gap)))
        iso_date = cur_dt.isoformat()
        turns = sess.get("turns", [])
        if not turns:
            continue

        tx_lines = []
        for t in turns:
            sp = str(t.get("speaker", "User"))
            txt, _ = anchor_relative_dates(str(t.get("text", "")), iso_date)
            tx_lines.append(f"{sp}: {txt}")
        transcript = "\n".join(tx_lines)

        ex_str = "\n".join(f"{m['id']} | [event:{m['event_date']}] {m['fact']}" for m in existing_mem[-12:]) if existing_mem else "(none)"
        user_prompt = (
            f"SESSION_DATE: {iso_date}\n"
            f"EXISTING_MEMORIES:\n{ex_str}\n\n"
            f"SESSION_TRANSCRIPT:\n{transcript}"
        )

        # Call teacher for high-recall compact DeltaOps
        if sess.get("is_noop"):
            ops_json = '{"ops": []}'
            ops_list = []
        else:
            raw_ops = db_chat(
                base_url, token, model,
                [
                    {"role": "system", "content": TEACHER_EXTRACT_SYS},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=700,
                temperature=0.0,
            )
            parsed = _extract_json_obj(raw_ops)
            ops_list = parsed.get("ops", []) if isinstance(parsed.get("ops"), list) else []
            ops_json = json.dumps({"ops": ops_list}, ensure_ascii=False)

        examples.append({
            "world_id": f"dojo_{world_idx:04d}",
            "session_idx": si,
            "messages": [
                {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": ops_json},
            ],
        })

        for op in ops_list:
            if isinstance(op, dict) and op.get("fact"):
                existing_mem.append({
                    "id": f"m_{next_id:05d}",
                    "event_date": op.get("event_date") or iso_date,
                    "fact": str(op["fact"]),
                })
                next_id += 1

    return examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-worlds", type=int, default=110)
    ap.add_argument("--val-worlds", type=int, default=15)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--base-url", default="https://dbc-a83b7e49-a786.cloud.databricks.com")
    ap.add_argument("--model", default="databricks-qwen3-next-80b-a3b-instruct")
    ap.add_argument("--out-dir", default="artifacts/opendojo")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    token = os.environ.get("DATABRICKS_TOKEN", "")
    if not token:
        raise SystemExit("DATABRICKS_TOKEN env var required")

    total = args.n_worlds + args.val_worlds
    t0 = time.time()
    all_worlds: list[tuple[int, list[dict]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                build_one_world, i, DOMAINS[i % len(DOMAINS)], args.base_url, token, args.model, args.seed
            ): i
            for i in range(total)
        }
        done = 0
        for f in concurrent.futures.as_completed(futs):
            wi = futs[f]
            done += 1
            try:
                exs = f.result()
                if exs:
                    all_worlds.append((wi, exs))
            except Exception as e:
                print(f"[warn] world {wi} failed: {e}", flush=True)
            if done % 10 == 0 or done == total:
                tot_ex = sum(len(x) for _, x in all_worlds)
                print(f"[opendojo] worlds {done}/{total} | ok={len(all_worlds)} | examples={tot_ex} | elapsed={time.time()-t0:.0f}s", flush=True)

    all_worlds.sort(key=lambda x: x[0])
    train_exs = [e for wi, exs in all_worlds if wi < args.n_worlds for e in exs]
    val_exs = [e for wi, exs in all_worlds if wi >= args.n_worlds for e in exs]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "train_sft.jsonl", "w", encoding="utf-8") as f:
        for e in train_exs:
            f.write(json.dumps({"messages": e["messages"]}) + "\n")
    with open(out_dir / "val_sft.jsonl", "w", encoding="utf-8") as f:
        for e in val_exs:
            f.write(json.dumps({"messages": e["messages"]}) + "\n")
    print(f"OPENDOJO_DONE: train={len(train_exs)} val={len(val_exs)} in {time.time()-t0:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
