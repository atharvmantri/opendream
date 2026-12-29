"""Synthetic coherent multi-session world generator (ZERO benchmark leakage).

Generates strictly disjoint, realistic multi-session personal conversations with:
- Ground-truth bitemporal DeltaOps (ADD, UPDATE, EXTEND, DERIVE, no-op)
- Ground-truth QA pairs across all 5 hard categories:
  1. single-hop
  2. temporal (relative dates anchored to session_date)
  3. knowledge-update / supersession (latest vs historical state)
  4. multi-hop (combining facts across sessions)
  5. abstention / no-op restraint

Every world uses freshly randomized fictional people, cities, jobs, hobbies,
pets, restaurants, books, and dates — completely disjoint from LoCoMo/LongMemEval.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from opendream.temporal import anchor_relative_dates

FIRST_NAMES = [
    "Priya", "Daniel", "Mei", "Tomas", "Nadia", "Kieran", "Sora", "Rafael",
    "Hannah", "Arjun", "Elena", "Marcus", "Yuki", "David", "Fatima", "Owen",
    "Chloe", "Vikram", "Amara", "Lucas", "Zoe", "Tariq", "Mina", "Noah",
    "Layla", "Ethan", "Rina", "Mateo", "Ingrid", "Samir", "Tessa", "Kenji",
    "Nora", "Dev", "Beatrice", "Caleb", "Anika", "Hugo", "Sienna", "Felix",
]

CITIES = [
    "Seattle", "Austin", "Denver", "Boston", "Portland", "Chicago",
    "Vancouver", "Toronto", "Dublin", "Lisbon", "Amsterdam", "Melbourne",
    "Minneapolis", "San Diego", "Atlanta", "Edinburgh", "Zurich", "Kyoto",
    "Montreal", "Copenhagen", "Brisbane", "Bristol", "Munich", "Wellington",
]

JOBS = [
    ("software engineer", "Stripe"),
    ("product designer", "Figma"),
    ("data scientist", "Datadog"),
    ("architect", "Studio North"),
    ("pediatric nurse", "Mercy Hospital"),
    ("high school physics teacher", "Oakridge High"),
    ("mechanical engineer", "Rivian"),
    ("bakery owner", "Hearth & Rye"),
    ("UX researcher", "Linear"),
    ("marine biologist", "Pacific Lab"),
    ("financial analyst", "Vanguard"),
    ("vet technician", "Greenwood Clinic"),
    ("music producer", "Echo Room"),
    ("civil engineer", "CivicWorks"),
    ("physical therapist", "CoreMotion"),
    ("frontend developer", "Vercel"),
]

PETS = [
    ("dog", "Milo", "golden retriever"),
    ("dog", "Pepper", "beagle"),
    ("cat", "Mochi", "calico cat"),
    ("cat", "Jasper", "tabby cat"),
    ("dog", "Biscuit", "corgi"),
    ("cat", "Olive", "black cat"),
    ("dog", "Atlas", "border collie"),
    ("rabbit", "Clover", "holland lop rabbit"),
]

HOBBIES = [
    "pottery", "rock climbing", "sourdough baking", "birdwatching", "trail running",
    "watercolor painting", "chess", "kayaking", "photography", "gardening",
    "woodworking", "playing cello", "cycling", "bouldering", "origami", "surfing",
]

BOOKS_MOVIES = [
    ("book", "Pachinko"),
    ("book", "Project Hail Mary"),
    ("book", "The Left Hand of Darkness"),
    ("book", "Atomic Habits"),
    ("movie", "Arrival"),
    ("movie", "Past Lives"),
    ("show", "Severance"),
    ("show", "Andor"),
]

FOODS = [
    "Thai green curry", "ramen", "wood-fired pizza", "falafel wraps",
    "tacos al pastor", "mushroom risotto", "dosas", "bibimbap",
    "sushi", "Ethiopian injera", "lemon ricotta pasta", "pho",
]

NOOP_CHATS = [
    [("A", "Hey! How's your morning?"), ("B", "Pretty good, just grabbing coffee."), ("A", "Nice, hope you have a great day!")],
    [("A", "haha that meme was hilarious"), ("B", "Right?? I couldn't stop laughing"), ("A", "Talk later!")],
    [("A", "Thanks for sending that link!"), ("B", "No worries at all!"), ("A", "Awesome, appreciate it.")],
    [("A", "Weather is kinda weird today."), ("B", "Yeah super cloudy here too."), ("A", "Hopefully clears up soon.")],
]


def _pick_distinct(rng: random.Random, pool: list, k: int) -> list:
    return rng.sample(pool, k)


def generate_world(world_id: int, rng: random.Random) -> dict:
    """Generate one coherent multi-session synthetic world with ground-truth ops + QA."""
    sp_a, sp_b = _pick_distinct(rng, FIRST_NAMES, 2)
    city1, city2, trip_city = _pick_distinct(rng, CITIES, 3)
    (job1, comp1), (job2, comp2) = _pick_distinct(rng, JOBS, 2)
    pet_type, pet_name, pet_breed = rng.choice(PETS)
    hobby1, hobby2 = _pick_distinct(rng, HOBBIES, 2)
    media_kind, media_title = rng.choice(BOOKS_MOVIES)
    food_fav, food_allergy = rng.choice(FOODS), rng.choice(["peanuts", "shellfish", "dairy", "gluten"])
    rel_friend = rng.choice([n for n in FIRST_NAMES if n not in (sp_a, sp_b)])
    budget = rng.choice(["$1,200", "$1,800", "$2,400", "$950", "$3,100"])

    base_date = date(rng.randint(2022, 2025), rng.randint(1, 6), rng.randint(1, 20))
    d1 = base_date
    d2 = d1 + timedelta(days=rng.randint(10, 25))
    d3 = d2 + timedelta(days=rng.randint(14, 35))
    d4 = d3 + timedelta(days=rng.randint(10, 28))
    d5 = d4 + timedelta(days=rng.randint(14, 40))
    d6 = d5 + timedelta(days=rng.randint(7, 20))

    sessions = []
    qas = []

    # --- Session 1: Initial profile, city, job, hobby, food ---
    s1_turns = [
        {"speaker": sp_a, "text": f"Hey {sp_b}! I've been settling into my routine in {city1} lately."},
        {"speaker": sp_b, "text": f"Nice! I really miss {city1}. How is work going as a {job1} at {comp1}?"},
        {"speaker": sp_a, "text": f"Pretty busy, honestly. On weekends I unwind with {hobby1} and cooking {food_fav}."},
        {"speaker": sp_b, "text": f"That sounds great. I actually started {hobby2} yesterday to stay sane!"},
    ]
    s1_ops = [
        {"op": "ADD", "entity": sp_a, "predicate": "city", "fact": f"{sp_a} lives in {city1}.", "kind": "fact", "event_date": d1.isoformat()},
        {"op": "ADD", "entity": sp_a, "predicate": "job", "fact": f"{sp_a} works as a {job1} at {comp1}.", "kind": "fact", "event_date": d1.isoformat()},
        {"op": "ADD", "entity": sp_a, "predicate": "hobby", "fact": f"{sp_a} enjoys {hobby1} on weekends.", "kind": "preference", "event_date": d1.isoformat()},
        {"op": "ADD", "entity": sp_a, "predicate": "favorite_food", "fact": f"{sp_a} enjoys cooking {food_fav}.", "kind": "preference", "event_date": d1.isoformat()},
        {"op": "ADD", "entity": sp_b, "predicate": "hobby", "fact": f"{sp_b} started {hobby2}.", "kind": "event", "event_date": (d1 - timedelta(days=1)).isoformat()},
    ]
    sessions.append({"session_id": f"w{world_id}_s1", "date": d1.isoformat(), "turns": s1_turns, "gold_ops": s1_ops, "is_noop": False})

    # --- Session 2: Pure noise/chitchat (teaches restraint: {"ops": []}) ---
    noop = rng.choice(NOOP_CHATS)
    s2_turns = [{"speaker": sp_a if s == "A" else sp_b, "text": t} for s, t in noop]
    sessions.append({"session_id": f"w{world_id}_s2", "date": d2.isoformat(), "turns": s2_turns, "gold_ops": [], "is_noop": True})

    # --- Session 3: Pet adoption + relative-date trip + allergy + media rec ---
    pet_date = d3 - timedelta(days=7)
    trip_date = d3 + timedelta(days=14)
    s3_turns = [
        {"speaker": sp_a, "text": f"Big news! I adopted a {pet_breed} named {pet_name} last week."},
        {"speaker": sp_b, "text": f"No way, congrats! I'm planning a trip to {trip_city} in 2 weeks with my sister {rel_friend}."},
        {"speaker": sp_a, "text": f"Awesome! Just don't bring anything with {food_allergy} if you visit — I'm severely allergic."},
        {"speaker": sp_b, "text": f"Noted! Also I just finished the {media_kind} '{media_title}' and loved it. My travel budget is {budget}."},
    ]
    s3_ops = [
        {"op": "ADD", "entity": sp_a, "predicate": "pet", "fact": f"{sp_a} adopted a {pet_breed} named {pet_name}.", "kind": "event", "event_date": pet_date.isoformat()},
        {"op": "ADD", "entity": sp_b, "predicate": "trip", "fact": f"{sp_b} plans to trip to {trip_city} with sister {rel_friend}.", "kind": "plan", "event_date": trip_date.isoformat(), "entities": [rel_friend]},
        {"op": "ADD", "entity": sp_a, "predicate": "allergy", "fact": f"{sp_a} is severely allergic to {food_allergy}.", "kind": "fact", "event_date": d3.isoformat()},
        {"op": "ADD", "entity": sp_b, "predicate": f"favorite_{media_kind}", "fact": f"{sp_b} finished and loved the {media_kind} '{media_title}'.", "kind": "preference", "event_date": d3.isoformat()},
        {"op": "ADD", "entity": sp_b, "predicate": "travel_budget", "fact": f"{sp_b}'s travel budget for the {trip_city} trip is {budget}.", "kind": "fact", "event_date": d3.isoformat()},
    ]
    sessions.append({"session_id": f"w{world_id}_s3", "date": d3.isoformat(), "turns": s3_turns, "gold_ops": s3_ops, "is_noop": False})

    # --- Session 4: Knowledge update (city change!) ---
    s4_turns = [
        {"speaker": sp_a, "text": f"Life update: I officially moved from {city1} to {city2} yesterday!"},
        {"speaker": sp_b, "text": f"Whoa that's huge! How is {pet_name} liking {city2}?"},
        {"speaker": sp_a, "text": f"{pet_name} loves the bigger backyard in {city2}."},
    ]
    s4_ops = [
        {"op": "UPDATE", "entity": sp_a, "predicate": "city", "fact": f"{sp_a} moved from {city1} to {city2}.", "kind": "event", "event_date": (d4 - timedelta(days=1)).isoformat(), "replaces_predicate": "city"},
        {"op": "EXTEND", "entity": sp_a, "predicate": "pet", "fact": f"{sp_a}'s {pet_type} {pet_name} loves the bigger backyard in {city2}.", "kind": "fact", "event_date": d4.isoformat(), "extends_predicate": "pet"},
    ]
    sessions.append({"session_id": f"w{world_id}_s4", "date": d4.isoformat(), "turns": s4_turns, "gold_ops": s4_ops, "is_noop": False})

    # --- Session 5: Second knowledge update (job change!) + multi-hop derivation ---
    job_date = d5 - timedelta(days=2)
    s5_turns = [
        {"speaker": sp_a, "text": f"Another update — I left {comp1} and started as a {job2} at {comp2} two days ago."},
        {"speaker": sp_b, "text": f"Congrats on {comp2}! Sounds like the move to {city2} really lined up with the new job."},
        {"speaker": sp_a, "text": f"Yeah, totally! I can even bike to the {comp2} office in {city2} now."},
    ]
    s5_ops = [
        {"op": "UPDATE", "entity": sp_a, "predicate": "job", "fact": f"{sp_a} left {comp1} and started working as a {job2} at {comp2}.", "kind": "event", "event_date": job_date.isoformat(), "replaces_predicate": "job"},
        {"op": "DERIVE", "entity": sp_a, "predicate": "commute", "fact": f"{sp_a} lives in {city2} and can bike to the {comp2} office.", "kind": "inferred", "event_date": d5.isoformat()},
    ]
    sessions.append({"session_id": f"w{world_id}_s5", "date": d5.isoformat(), "turns": s5_turns, "gold_ops": s5_ops, "is_noop": False})

    # --- Session 6: Reflection / trip outcome + photo caption + preference ---
    s6_turns = [
        {"speaker": sp_b, "text": f"Just got back from {trip_city} with {rel_friend} yesterday — best trip ever!", "caption": f"two people smiling at a scenic overlook in {trip_city}"},
        {"speaker": sp_a, "text": f"Can't wait to hear about it! Let's grab {food_fav} soon."},
        {"speaker": sp_b, "text": f"Definitely! I've also been volunteering at the local animal shelter every Saturday morning because I really care about animal welfare."},
    ]
    s6_ops = [
        {"op": "EXTEND", "entity": sp_b, "predicate": "trip", "fact": f"{sp_b} returned from the trip to {trip_city} with sister {rel_friend}.", "kind": "event", "event_date": (d6 - timedelta(days=1)).isoformat(), "extends_predicate": "trip"},
        {"op": "ADD", "entity": sp_b, "predicate": "photo", "fact": f"{sp_b} shared a photo with {rel_friend} at a scenic overlook in {trip_city}.", "kind": "event", "event_date": (d6 - timedelta(days=1)).isoformat()},
        {"op": "ADD", "entity": sp_b, "predicate": "volunteering", "fact": f"{sp_b} volunteers at the local animal shelter every Saturday morning due to caring about animal welfare.", "kind": "preference", "event_date": d6.isoformat()},
    ]
    sessions.append({"session_id": f"w{world_id}_s6", "date": d6.isoformat(), "turns": s6_turns, "gold_ops": s6_ops, "is_noop": False})

    # --- Session 7: Relative-date past memory + explicit plan update ---
    d7 = d6 + timedelta(days=rng.randint(10, 25))
    trip2_city = rng.choice([c for c in CITIES if c not in (city1, city2, trip_city)])
    s7_turns = [
        {"speaker": sp_a, "text": f"Oh, I forgot to mention — I visited {trip2_city} last year and took a ton of photos."},
        {"speaker": sp_b, "text": f"No way! I actually decided to switch from {hobby2} to {hobby1} next month."},
    ]
    s7_ops = [
        {"op": "ADD", "entity": sp_a, "predicate": "past_trip", "fact": f"{sp_a} visited {trip2_city} and took many photos.", "kind": "event", "event_date": str(d7.year - 1)},
        {"op": "UPDATE", "entity": sp_b, "predicate": "hobby", "fact": f"{sp_b} decided to switch from {hobby2} to {hobby1}.", "kind": "plan", "event_date": (d7 + timedelta(days=30)).strftime("%Y-%m"), "replaces_predicate": "hobby"},
    ]
    sessions.append({"session_id": f"w{world_id}_s7", "date": d7.isoformat(), "turns": s7_turns, "gold_ops": s7_ops, "is_noop": False})

    # --- Held-out QA pairs covering all 5 hard categories ---
    qas.extend([
        {"category": "single-hop", "question": f"What is {sp_a}'s pet's name and breed?", "answer": f"{pet_name}, a {pet_breed}"},
        {"category": "single-hop", "question": f"What is {sp_a} severely allergic to?", "answer": food_allergy},
        {"category": "single-hop", "question": f"What {media_kind} did {sp_b} finish and love?", "answer": media_title},
        {"category": "temporal", "question": f"When did {sp_b} start {hobby2}?", "answer": (d1 - timedelta(days=1)).isoformat()},
        {"category": "temporal", "question": f"When did {sp_a} move to {city2}?", "answer": (d4 - timedelta(days=1)).isoformat()},
        {"category": "temporal", "question": f"When did {sp_a} start working at {comp2}?", "answer": job_date.isoformat()},
        {"category": "knowledge-update", "question": f"Where does {sp_a} currently live?", "answer": city2},
        {"category": "knowledge-update", "question": f"Where did {sp_a} used to live before moving?", "answer": city1},
        {"category": "knowledge-update", "question": f"What is {sp_a}'s current job and company?", "answer": f"{job2} at {comp2}"},
        {"category": "multi-hop", "question": f"Who did {sp_b} travel to {trip_city} with, and what was the travel budget?", "answer": f"sister {rel_friend}, budget {budget}"},
        {"category": "multi-hop", "question": f"How can {sp_a} commute to the new job at {comp2} in {city2}?", "answer": f"by biking to the {comp2} office in {city2}"},
        {"category": "abstention", "question": f"What is {sp_a}'s car brand and color?", "answer": "Not mentioned"},
    ])

    return {
        "world_id": f"synth_{world_id:04d}",
        "speakers": [sp_a, sp_b],
        "sessions": sessions,
        "qas": qas,
    }


def build_sft_examples(worlds: list[dict], system_prompt: str) -> list[dict]:
    """Convert synthetic worlds into sequential SFT chat examples matching runtime format."""
    examples: list[dict] = []
    for w in worlds:
        existing_mem: list[dict] = []
        next_id = 1
        for s in w["sessions"]:
            s_date = s["date"]
            # Render existing memories with IDs
            if existing_mem:
                ex_lines = [
                    f"{m['id']} | [event:{m['event_date']}] {m['fact']}"
                    for m in existing_mem[-12:]
                ]
                ex_str = "\n".join(ex_lines)
            else:
                ex_str = "(none)"

            # Annotate turns with deterministic temporal anchoring (identical to runtime!)
            tx_lines = []
            for t in s["turns"]:
                ann, _ = anchor_relative_dates(t["text"], s_date)
                line = f"{t['speaker']}: {ann}"
                if t.get("caption"):
                    line += f" [shared photo: {t['caption']}]"
                tx_lines.append(line)

            user_msg = (
                f"SESSION_DATE: {s_date}\n"
                f"EXISTING_MEMORIES:\n{ex_str}\n\n"
                f"SESSION_TRANSCRIPT:\n" + "\n".join(tx_lines)
            )

            # Build gold JSON output resolving target_ids from existing_mem
            out_ops = []
            for g in s["gold_ops"]:
                target_id = None
                if g.get("replaces_predicate"):
                    for m in reversed(existing_mem):
                        if m["entity"] == g["entity"] and m["predicate"] == g["replaces_predicate"]:
                            target_id = m["id"]
                            break
                elif g.get("extends_predicate"):
                    for m in reversed(existing_mem):
                        if m["entity"] == g["entity"] and m["predicate"] == g["extends_predicate"]:
                            target_id = m["id"]
                            break
                op_item = {
                    "op": g["op"],
                    "entity": g["entity"],
                    "predicate": g["predicate"],
                    "fact": g["fact"],
                    "kind": g["kind"],
                    "event_date": g["event_date"],
                    "target_id": target_id,
                    "source_ids": [],
                    "entities": g.get("entities", []),
                }
                out_ops.append(op_item)
                existing_mem.append({
                    "id": f"m_{next_id:05d}",
                    "entity": g["entity"],
                    "predicate": g["predicate"],
                    "fact": g["fact"],
                    "event_date": g["event_date"],
                })
                next_id += 1

            assistant_msg = json.dumps({"ops": out_ops}, ensure_ascii=False)
            examples.append({
                "world_id": w["world_id"],
                "session_id": s["session_id"],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ],
                "qas": w["qas"],
            })
    return examples


def main() -> None:
    from opendream.dreamer import EXTRACTOR_SYSTEM_PROMPT

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="artifacts/synth_data")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_worlds = [generate_world(i, rng) for i in range(args.n_train)]
    val_worlds = [generate_world(args.n_train + i, rng) for i in range(args.n_val)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_sft = build_sft_examples(train_worlds, EXTRACTOR_SYSTEM_PROMPT)
    val_sft = build_sft_examples(val_worlds, EXTRACTOR_SYSTEM_PROMPT)

    with open(out_dir / "train_worlds.json", "w", encoding="utf-8") as f:
        json.dump(train_worlds, f, indent=2)
    with open(out_dir / "val_worlds.json", "w", encoding="utf-8") as f:
        json.dump(val_worlds, f, indent=2)
    with open(out_dir / "train_sft.jsonl", "w", encoding="utf-8") as f:
        for ex in train_sft:
            f.write(json.dumps({"messages": ex["messages"]}) + "\n")
    with open(out_dir / "val_sft.jsonl", "w", encoding="utf-8") as f:
        for ex in val_sft:
            f.write(json.dumps({"messages": ex["messages"]}) + "\n")

    print(
        f"Generated {len(train_worlds)} train worlds ({len(train_sft)} SFT examples) and "
        f"{len(val_worlds)} val worlds ({len(val_sft)} SFT examples) in {out_dir}"
    )


if __name__ == "__main__":
    main()
