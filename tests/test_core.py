"""Unit tests for OpenDream core engine."""

from pathlib import Path

from opendream.cost import CostTracker
from opendream.dreamer import parse_delta_ops
from opendream.gate import filter_turns, is_filler_turn
from opendream.retriever import HybridRetriever
from opendream.schema import DeltaOp, EntityDossier, MemoryKind, OpType, SessionTurn
from opendream.store import OpenDreamStore
from opendream.temporal import anchor_relative_dates, format_relative_offset, parse_session_date, parse_temporal_intent


def test_parse_session_date_formats() -> None:
    assert parse_session_date("1:56 pm on 8 May, 2023").isoformat() == "2023-05-08"
    assert parse_session_date("2023/05/20 (Sat) 02:21").isoformat() == "2023-05-20"
    assert parse_session_date("2024-07-14T09:00:00Z").isoformat() == "2024-07-14"
    assert parse_session_date("May 8th, 2023").isoformat() == "2023-05-08"


def test_anchor_relative_dates() -> None:
    out, primary = anchor_relative_dates("I went to the dentist yesterday.", "8 May, 2023")
    assert "2023-05-07" in out
    assert primary == "2023-05-07"

    out2, p2 = anchor_relative_dates("We moved here two months ago.", "2023-05-08")
    assert "2023-03" in out2
    assert p2 == "2023-03"

    out3, p3 = anchor_relative_dates("I visited Japan last year.", "8 May, 2023")
    assert "2022" in out3
    assert p3 == "2022"


def test_temporal_intent() -> None:
    assert parse_temporal_intent("Where does Alice currently live?").mode == "latest"
    assert parse_temporal_intent("When did Alice move to Boston?").mode == "history"
    assert parse_temporal_intent("Where did Alice used to live before Boston?").mode == "history"
    assert parse_temporal_intent("What happened first, the trip or the job?").asks_order is True


def test_tier0_gate_skips_filler() -> None:
    assert is_filler_turn(SessionTurn(speaker="A", text="Thanks so much!")) is True
    assert is_filler_turn(SessionTurn(speaker="A", text="haha cool")) is True
    assert is_filler_turn(SessionTurn(speaker="A", text="I moved to Seattle yesterday.")) is False
    assert is_filler_turn(SessionTurn(speaker="A", text="Look!", caption="a golden retriever")) is False

    kept, skipped, total = filter_turns([
        SessionTurn(speaker="A", text="hey!"),
        SessionTurn(speaker="B", text="I adopted a rescue dog named Milo last week."),
        SessionTurn(speaker="A", text="awesome!"),
    ])
    assert total == 3
    assert skipped == 2
    assert len(kept) == 1
    assert "Milo" in kept[0].text


def test_bitemporal_store_and_supersession(tmp_path: Path) -> None:
    store = OpenDreamStore("test")
    w1 = store.apply_ops(
        [
            DeltaOp(
                op=OpType.ADD,
                entity="Alice",
                predicate="city",
                fact="Alice lives in Austin, Texas.",
                event_date="2023-01-10",
            )
        ],
        session_date="2023-01-10",
    )
    assert len(w1) == 1
    old_id = w1[0].id
    assert store.facts[old_id].active is True

    # Near-duplicate ADD should be suppressed
    dup = store.apply_ops(
        [
            DeltaOp(
                op=OpType.ADD,
                entity="Alice",
                predicate="city",
                fact="Alice lives in Austin Texas",
                event_date="2023-01-10",
            )
        ],
        session_date="2023-01-10",
    )
    assert len(dup) == 0

    # UPDATE supersedes old fact while keeping it for historical queries
    w2 = store.apply_ops(
        [
            DeltaOp(
                op=OpType.UPDATE,
                entity="Alice",
                predicate="city",
                fact="Alice moved to Seattle, Washington.",
                event_date="2023-09-01",
                target_id=old_id,
            )
        ],
        session_date="2023-09-01",
    )
    assert len(w2) == 1
    assert store.facts[old_id].active is False
    assert store.facts[old_id].valid_to == "2023-09-01"
    assert store.facts[old_id].superseded_by == w2[0].id
    assert store.facts[w2[0].id].supersedes == old_id

    # Save/load round-trip
    path = tmp_path / "store.json"
    store.save(path)
    loaded = OpenDreamStore.load(path)
    assert loaded.active_fact_count() == 1
    assert len(loaded.facts) == 2

    # Retriever should prefer Seattle on "currently" query and include Austin on "used to" query
    loaded.set_dossier(
        EntityDossier(
            entity="Alice",
            summary="Alice is currently living in Seattle after moving from Austin in September 2023.",
            timeline=["2023-01-10: lived in Austin", "2023-09-01: moved to Seattle"],
        )
    )
    retr = HybridRetriever(loaded)
    res_now = retr.retrieve("Where does Alice currently live?", top_k_facts=4, max_tokens=600)
    assert "Seattle" in res_now.context_text
    assert res_now.estimated_tokens <= 600
    assert res_now.facts[0].id == w2[0].id

    res_hist = retr.retrieve("Where did Alice used to live before Seattle?", top_k_facts=4, max_tokens=600)
    assert "Austin" in res_hist.context_text


def test_parse_delta_ops_handles_fences() -> None:
    raw = '```json\n{"ops":[{"op":"ADD","entity":"Bob","predicate":"pet","fact":"Bob owns a cat named Luna.","kind":"fact","event_date":"2024-02-01"}]}\n```'
    ops = parse_delta_ops(raw)
    assert len(ops) == 1
    assert ops[0].entity == "Bob"
    assert ops[0].event_date == "2024-02-01"


def test_verbatim_turn_fallback() -> None:
    store = OpenDreamStore("turn_test")
    store.turns = [
        {"session_id": "s1", "date": "2023-05-08", "speaker": "Melanie", "text": "Melanie: I painted a sunrise over the lake yesterday (2023-05-07). [shared photo: orange sunrise reflection]"},
        {"session_id": "s2", "date": "2023-06-01", "speaker": "Caroline", "text": "Caroline: My charity race raised $1,450 for local schools."},
    ]
    retr = HybridRetriever(store)
    res = retr.retrieve("How much did Caroline's charity race raise?", top_k_facts=4, top_k_turns=2, max_tokens=500)
    assert "$1,450" in res.context_text
    assert "Exact Conversation Excerpts" in res.context_text
    assert res.estimated_tokens <= 500


def test_sort_after_pack_keeps_newer_high_ranked_window() -> None:
    """Regression test: chronological sorting must happen AFTER packing into max_tokens."""
    store = OpenDreamStore("pack_test")
    store.turns = [
        {"session_id": "s1", "date": "2023-01-01", "speaker": "User", "text": "User: Old filler note about weather and coffee and pancakes " + ("blah " * 80)},
        {"session_id": "s2", "date": "2023-02-01", "speaker": "User", "text": "User: Another old filler note about sunny days and traffic " + ("yada " * 80)},
        {"session_id": "s3", "date": "2024-06-15", "speaker": "User", "text": "User: My new internet plan speed is 500 Mbps."},
    ]
    retr = HybridRetriever(store, window_size=1)
    res = retr.retrieve("What speed is my new internet plan?", top_k_facts=2, top_k_turns=3, max_tokens=220)
    assert "500 Mbps" in res.context_text


def test_cost_tracker() -> None:
    ct = CostTracker(writer_model="qwen2.5-7b-api", answer_model="claude-sonnet-5-5")
    ct.write_bucket.add(10000, 1000)
    ct.answer_bucket.add(1000, 100)
    ct.total_retrieved_tokens = 900
    ct.num_questions = 1
    s = ct.summary(writer_self_hosted=False)
    assert s["cost_per_task_usd"] < 0.010
    assert s["self_hosted_write_cost_usd"] == 0.0
    s_local = ct.summary(writer_self_hosted=True)
    assert s_local["write_cost_usd_total"] == 0.0


def test_format_relative_offset() -> None:
    assert format_relative_offset("2023-05-30", "2023/05/30 (Tue) 23:40") == " (same day as CURRENT_DATE)"
    past = format_relative_offset("2023-05-16", "2023-05-30")
    assert "14 days" in past and "2.0 weeks" in past and "before CURRENT_DATE" in past
    fut = format_relative_offset("2023-06-05", "2023-05-30")
    assert fut == " (6 days after CURRENT_DATE)"
    assert format_relative_offset(None, "2023-05-30") == ""
    assert format_relative_offset("not-a-date", "2023-05-30") == ""


def test_overlapping_windows_stride() -> None:
    store = OpenDreamStore("overlap_test")
    store.turns = [
        {"session_id": "s1", "date": "2023-05-01", "speaker": "A", "text": f"A: turn {i}"}
        for i in range(6)
    ]
    retr = HybridRetriever(store, window_size=4)
    retr.rebuild_index()
    # 6 turns, window_size=4, stride=2 -> windows [0..3], [2..5]
    assert len(retr._windows) == 2
    assert "turn 2" in retr._windows[0]["text"] and "turn 2" in retr._windows[1]["text"]


def test_always_include_dossiers_and_reference_date() -> None:
    store = OpenDreamStore("dossier_ref_test")
    store.set_dossier(
        EntityDossier(
            entity="user",
            summary="User prefers Sony-compatible photography gear and boutique hotels.",
            preferences=["Sony E-mount lenses", "rooftop views"],
        )
    )
    store.apply_ops(
        [
            DeltaOp(
                op=OpType.ADD,
                entity="user",
                predicate="event",
                fact="User attended the Nordstrom sale.",
                event_date="2022-11-17",
            )
        ],
        session_date="2022-11-17",
    )
    store.turns = [
        {"session_id": "s1", "date": "2022-11-17", "speaker": "user", "text": "user: I went to the Nordstrom sale today."},
    ]
    retr = HybridRetriever(store, window_size=1)
    # Query has zero keyword overlap with "user" dossier ("Miami")
    res = retr.retrieve(
        "Can you suggest a hotel in Miami?",
        top_k_dossiers=1,
        top_k_facts=2,
        top_k_turns=2,
        max_tokens=800,
        always_include_dossiers=True,
        reference_date="2022-12-01",
    )
    assert len(res.dossiers) == 1
    assert "Sony-compatible" in res.context_text
    assert "14 days / 2.0 weeks" in res.context_text
    assert "before CURRENT_DATE" in res.context_text


def test_rerank_noise_filter_drops_low_scores_after_top3() -> None:
    store = OpenDreamStore("noise_test")
    for i in range(6):
        store.apply_ops(
            [
                DeltaOp(
                    op=OpType.ADD,
                    entity="user",
                    predicate=f"item_{i}",
                    fact=f"User mentioned topic alpha item {i}.",
                    event_date=f"2023-05-0{i+1}",
                )
            ],
            session_date=f"2023-05-0{i+1}",
        )
    # Top 3 stay even if score <= -2.0; rank >= 3 with score <= -2.0 are filtered out
    score_map = {"item 0": 1.0, "item 1": 0.5, "item 2": -3.0, "item 3": -1.5, "item 4": -2.0, "item 5": -5.0}

    def fake_rerank(q: str, docs: list[str]) -> list[float]:
        out = []
        for doc in docs:
            sc = -4.0
            for k, v in score_map.items():
                if k in doc:
                    sc = v
                    break
            out.append(sc)
        return out

    retr = HybridRetriever(store, rerank_fn=fake_rerank)
    res = retr.retrieve("topic alpha", top_k_facts=10, top_k_turns=0, max_tokens=1200)
    # Keep item 0 (1.0), item 1 (0.5), item 3 (-1.5), item 4 (-2.0 is rank 3 -> dropped), item 2 (-3.0 is rank 4 -> dropped)
    assert len(res.facts) == 3
    joined = "\n".join(f.fact for f in res.facts)
    assert "item 0" in joined and "item 1" in joined and "item 3" in joined
    assert "item 4" not in joined and "item 5" not in joined


def test_oversized_dossier_truncated_when_always_include() -> None:
    store = OpenDreamStore("big_dossier_test")
    long_summary = "User prefers boutique hotels with rooftop pools. " * 120
    store.set_dossier(EntityDossier(entity="user", summary=long_summary))
    retr = HybridRetriever(store, window_size=1)
    res = retr.retrieve(
        "hotel recommendation",
        top_k_dossiers=1,
        top_k_facts=2,
        top_k_turns=1,
        max_tokens=900,
        always_include_dossiers=True,
    )
    assert len(res.dossiers) == 1
    assert "## user (dossier)" in res.context_text
    assert res.context_text.endswith("...")


def test_smart_router_and_model_rates() -> None:
    from scripts.eval_2hop_kiro import _model_rates, is_hard_query

    # Simple single-session factual queries stay on fast/cheap Muse Ember 1.1
    assert not is_hard_query("What instrument do I play?")
    assert not is_hard_query("Where did I buy my coffee mug?")
    # Multi-session / temporal / counting / preference / update cues escalate to Sonnet 5.6
    assert is_hard_query("How many model kits have I built in total?")
    assert is_hard_query("How many days ago did I go to the concert?")
    assert is_hard_query("Can you recommend a hotel in Miami?")
    assert is_hard_query("What is my favorite brand of camera lens?")
    assert is_hard_query("Where am I currently living?")

    assert _model_rates("opencode-go/muse-ember-1.1") == (0.07, 0.35)
    assert _model_rates("claude-sonnet-5.6") == (3.00, 15.00)
    assert _model_rates("claude-opus-5.5") == (5.00, 25.00)


def test_build_user_history_text() -> None:
    from scripts.eval_2hop_kiro import _build_user_history_text

    turns = [
        {"session_id": "s2", "turn_idx": 0, "date": "2023-05-20", "role": "user", "text": "user: I bought a ukulele."},
        {"session_id": "s1", "turn_idx": 0, "date": "2023-05-10", "role": "assistant", "text": "assistant: Big essay..."},
        {"session_id": "s1", "turn_idx": 1, "date": "2023-05-10", "role": "user", "text": "user: I play guitar."},
        {"session_id": "s3", "turn_idx": 0, "date": "2023-05-22", "role": "Caroline", "text": "Caroline: I painted a sunset."},
        {"session_id": "s3", "turn_idx": 1, "date": "2023-05-22", "role": "Melanie", "text": "Melanie: That looks awesome."},
    ]
    out = _build_user_history_text(turns, "2023-05-30")
    assert "Big essay" not in out
    assert "guitar" in out and "ukulele" in out
    assert "Caroline: I painted a sunset." in out and "Melanie: That looks awesome." in out
    assert out.index("guitar") < out.index("ukulele") < out.index("Caroline")
    assert "20 days" in out and "before CURRENT_DATE" in out
