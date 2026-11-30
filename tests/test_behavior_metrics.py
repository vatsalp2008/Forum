"""Behavior checks measure how a room behaved, never how accurate it was."""

import pytest

from backtest.behavior import (
    gap_kept,
    measure_gaps,
    render_sweep_behavior,
    room_behavior,
    sweep_behavior,
    topic_support,
)


def _room(first, final, parties, measure="wa_x", seed=1, statements=(), topic=None, attitudes=None):
    ids = [f"p{i}" for i in range(len(first))]
    votes = [{"persona_id": pid, "round": 0, "stance": s} for pid, s in zip(ids, first, strict=True)]
    votes += [{"persona_id": pid, "round": 6, "stance": s} for pid, s in zip(ids, final, strict=True)]
    personas = [{"persona_id": pid, "priors": {"party_id": party},
                 "attitudes": (attitudes or {}).get(pid, [])} for pid, party in zip(ids, parties, strict=True)]
    return {"report": {"measure_id": measure, "seed": seed}, "topic": topic, "votes": votes,
            "personas": personas, "statements": list(statements)}


def test_a_room_that_converges_has_a_low_spread_ratio():
    b = room_behavior(_room([0.9, 0.8, 0.2, 0.1], [0.3, 0.3, 0.2, 0.25], ["dem", "dem", "rep", "rep"]))
    assert b.first_sd == pytest.approx(0.3536, abs=1e-3)
    assert b.spread_ratio == pytest.approx(b.final_sd / b.first_sd)
    assert b.spread_ratio < 0.2
    assert b.party_gap_first == pytest.approx(0.7)
    assert b.party_gap_final == pytest.approx(0.075)
    assert b.flip_rate == pytest.approx(0.5)


def test_constant_votes_have_no_ratio_or_correlation_instead_of_crashing():
    b = room_behavior(_room([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], ["dem", "ind", "rep"]))
    assert b.spread_ratio is None and b.order_kept is None
    assert b.torn_share == 1.0 and b.mean_abs_change == 0.0


def test_a_missing_party_gives_no_gap():
    b = room_behavior(_room([0.9, 0.7, 0.4], [0.8, 0.6, 0.5], ["dem", "dem", "ind"]))
    assert b.party_gap_first is None and b.party_gap_final is None


def test_echo_is_counted_per_round_and_the_moderator_is_ignored():
    statements = [
        {"speaker_id": "moderator", "round": 0, "text": "I agree with everyone."},
        {"speaker_id": "p0", "round": 1, "text": "I agree with what was said."},
        {"speaker_id": "p1", "round": 1, "text": "My costs would go up."},
        {"speaker_id": "p2", "round": 2, "text": "The consensus is clear."},
    ]
    b = room_behavior(_room([0.6, 0.4, 0.5], [0.6, 0.4, 0.5], ["dem", "rep", "ind"],
                            statements=statements))
    assert b.echo_by_round == {1: 0.5, 2: 1.0}


def test_gap_kept_pools_rooms_per_measure_and_counts_a_reversal_against():
    rooms = [
        _room([0.9, 0.1], [0.7, 0.3], ["dem", "rep"], measure="wa_a", seed=1),
        _room([0.8, 0.2], [0.6, 0.4], ["dem", "rep"], measure="wa_a", seed=2),
        _room([0.6, 0.4], [0.4, 0.6], ["dem", "rep"], measure="wa_b", seed=1),
    ]
    gaps = {g.measure_id: g for g in measure_gaps(rooms)}
    assert gaps["wa_a"].first_gap == pytest.approx(0.7)
    assert gaps["wa_a"].final_gap == pytest.approx(0.3)
    assert gaps["wa_b"].final_gap == pytest.approx(-0.2)
    assert gap_kept(list(gaps.values())) == pytest.approx((0.3 - 0.2) / (0.7 + 0.2))


def test_attitude_check_compares_drawn_supporters_and_opponents_within_a_party():
    sup = [{"topic": "climate", "item": "a", "level": "support"},
           {"topic": "climate", "item": "b", "level": "neither"}]
    opp = [{"topic": "climate", "item": "a", "level": "oppose"},
           {"topic": "climate", "item": "b", "level": "oppose"}]
    assert topic_support({"attitudes": sup}, "climate") == 0.75
    assert topic_support({"attitudes": []}, "climate") is None
    attitudes = {"p0": sup, "p1": sup, "p2": opp, "p3": opp}
    room = _room([0.8, 0.7, 0.3, 0.2], [0.8, 0.7, 0.3, 0.2], ["rep"] * 4,
                 topic="climate", attitudes=attitudes)
    sweep = sweep_behavior([room])
    assert len(sweep.attitudes) == 1
    assert sweep.attitudes[0].gap == pytest.approx(0.5)
    assert sweep.attitude_gap == pytest.approx(0.5)


def test_the_report_has_the_checks_and_never_a_prediction_or_result():
    room = _room([0.9, 0.8, 0.2, 0.1], [0.7, 0.6, 0.3, 0.2], ["dem", "dem", "rep", "rep"])
    text = render_sweep_behavior(sweep_behavior([room], expected_rooms=2))
    assert "Pre-registered checks" in text
    assert "1 of 2" in text and "FAIL" in text          # a missing room fails check 6
    for word in ("actual", "predicted", "MAE", "Brier", "yes%"):
        assert word.lower() not in text.lower()


# ---------- ADR-004 discussion checks ----------

def _checks(rooms):
    return {c.name.split(":")[0]: c for c in sweep_behavior(rooms).discussion_checks()}


def test_every_measure_sliding_toward_no_fails_the_one_way_slide_check():
    rooms = [_room([0.9, 0.8, 0.3, 0.2], [0.4, 0.3, 0.1, 0.1], ["dem", "dem", "rep", "rep"],
                   measure=m) for m in ("wa_a", "wa_b")]
    checks = _checks(rooms)
    slide = checks["7a. No one-way slide"]
    assert slide.at_most and slide.value == pytest.approx(0.325)
    assert slide.passed is False and "signed -0.33" in slide.detail
    assert checks["7b. No one-way slide"].passed is False


def test_shifts_that_cancel_across_measures_pass_the_mean_but_not_a_big_single_shift():
    up = _room([0.4, 0.4], [0.75, 0.75], ["dem", "rep"], measure="wa_a")
    down = _room([0.6, 0.6], [0.25, 0.25], ["dem", "rep"], measure="wa_b")
    checks = _checks([up, down])
    assert checks["7a. No one-way slide"].value == pytest.approx(0.0)
    assert checks["7a. No one-way slide"].passed is True
    assert checks["7b. No one-way slide"].value == pytest.approx(0.35)
    assert checks["7b. No one-way slide"].passed is False


def test_a_widening_party_gap_fails_the_pulling_apart_check():
    room = _room([0.7, 0.6, 0.4, 0.3], [1.0, 0.9, 0.1, 0.0], ["dem", "dem", "rep", "rep"])
    checks = _checks([room])
    assert checks["8a. No pulling apart"].value == pytest.approx(0.4528 / 0.1581, abs=1e-3)
    assert checks["8b. No pulling apart"].value == pytest.approx(3.0)
    assert not checks["8a. No pulling apart"].passed and not checks["8b. No pulling apart"].passed


def test_copied_reasons_count_repeated_runs_but_not_wording_from_the_briefing():
    from backtest.behavior import copied_share
    shared = "i cannot support a package that holds a victim liable"
    rationales = {"a": f"Honestly, {shared}.", "b": f"For me {shared} for a crime.",
                  "c": "The costs fall on renters like me."}
    assert copied_share(rationales) == pytest.approx(2 / 3)
    assert copied_share(rationales, source=f"Opponents say {shared}.") == 0.0


def test_the_report_shows_bounds_and_net_shift_without_any_result():
    room = _room([0.9, 0.8, 0.2, 0.1], [0.5, 0.4, 0.2, 0.1], ["dem", "dem", "rep", "rep"])
    text = render_sweep_behavior(sweep_behavior([room], expected_rooms=1))
    assert "| ≤ 0.1 |" in text and "| ≥ 0.6 |" in text
    assert "Net shift" in text and "-0.20" in text
    for word in ("actual", "predicted", "MAE", "Brier", "yes%"):
        assert word.lower() not in text.lower()


def test_a_v04_c_room_measures_the_discussion_from_the_informed_vote():
    """ADR-005: in a C room the cold vote precedes the packet; the discussion's
    effect runs from the informed vote (round 1) to the final vote."""
    from backtest.behavior import _first_and_final
    votes = [{"persona_id": "a", "round": 0, "stance": 0.1}, {"persona_id": "a", "round": 1, "stance": 0.7},
             {"persona_id": "a", "round": 6, "stance": 0.6}]
    c_room = {"votes": votes, "report": {"setup": {"variant": "C"}}}
    assert _first_and_final(c_room) == ({"a": 0.7}, {"a": 0.6})
    assert _first_and_final({"votes": votes[:2], "report": {"setup": {"variant": "P"}}}) == ({}, {})
    assert _first_and_final({"votes": votes, "report": {}}) == ({"a": 0.1}, {"a": 0.6})   # v0.3 rooms
