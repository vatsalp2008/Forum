"""v0.4 rooms (ADR-005 B3/B4): a P room ends at the private informed vote; a C
room reads the cues too and then deliberates without a fact-checker. Every vote
call uses the voter prompt, and the informed vote reads the official packet."""

import pytest

import backtest.run as run_mod
from backtest.measure_loader import GroundTruth, LoadedMeasure
from backtest.run import _stub_personas, run_one
from forum.graph import INFORMED_ROUND, run_deliberation
from forum.prompts import VOTER_SYSTEM_PROMPT_V04
from forum.state import MeasureSpec
from tests.fakes import ScriptedLLM

PACKET = {"ballot_title": "Amendment Z", "ballot_question": "Shall the probate court be nonpartisan?",
          "summary": "It makes probate races nonpartisan.", "fiscal_note": None,
          "arguments_for": None, "arguments_against": None}
CUES = {"legislative_vote": [{"chamber": "House", "yes": 160, "no": 8, "by_party": "R 98-0, D 62-8"}],
        "supporters": ["Zedland Bar Association"], "opponents": ["Zedland Party"]}


def _spec(identity="open"):
    return MeasureSpec(measure_id="zz_az", title="Zedland Amendment Z — Test",
                       framing="Zedland is considering a policy. Should the policy be enacted?",
                       briefing="Probate courts handle wills.", briefing_sources=["The resolution"],
                       pro_arguments=["Fairer races."], con_arguments=["Less information."],
                       n_rounds=2, year=2026, topic="government-admin", identity=identity,
                       state="GA", designation="Amendment Z", packet=PACKET, cues=CUES)


def _measure():
    return LoadedMeasure(spec=_spec(), ground_truth=GroundTruth("zz_az", None, None, None, {}),
                         state="GA", year=2026, topic="government-admin", split="dev",
                         measure_type="legislatively referred constitutional amendment",
                         type_group="referral")


def test_a_p_room_ends_at_the_informed_vote_and_reads_no_cues():
    llm = ScriptedLLM()
    final = run_deliberation(llm, _spec(), _stub_personas(4, "GA", 1), seed=1, variant="P")
    assert {v.round for v in final["votes"]} == {0, INFORMED_ROUND}
    assert final["statements"] == [] and final["prompt_version"] == "v0.4.0-P"
    informed = [u for r, s, u in llm.calls if r == "vote" and "Ballot question" in u]
    assert len(informed) == 4 and all("Shall the probate court be nonpartisan?" in u for u in informed)
    assert not any("Zedland Bar Association" in u for u in informed)            # P: no cues
    assert all(s.startswith(VOTER_SYSTEM_PROMPT_V04) for r, s, u in llm.calls if r == "vote")


def test_a_c_room_reads_the_cues_then_deliberates_without_a_fact_checker():
    llm = ScriptedLLM()
    final = run_deliberation(llm, _spec(), _stub_personas(6, "GA", 2), seed=2, variant="C")
    assert {v.round for v in final["votes"]} == {0, INFORMED_ROUND, 3}
    assert [r for r, _s, _u in llm.calls if r == "critic"] == []
    informed = [u for r, s, u in llm.calls if r == "vote" and "Ballot question" in u
                and "final vote" not in u]
    assert all("Zedland Bar Association" in u and "House 160-8" in u for u in informed)
    finals = [u for r, s, u in llm.calls if r == "vote" and "final vote" in u]
    assert len(finals) == 6 and all("Before the discussion, you were" in u for u in finals)


def test_a_redacted_measure_is_refused_in_a_v04_room():
    with pytest.raises(ValueError, match="identity: open"):
        run_deliberation(ScriptedLLM(), _spec("redacted"), _stub_personas(3, "GA", 1), seed=1, variant="P")


@pytest.mark.parametrize("variant, rounds", [("P", {0, 1}), ("C", {0, 1, 3})])
def test_a_v04_room_report_carries_the_informed_vote(monkeypatch, tmp_path, variant, rounds):
    monkeypatch.setattr(run_mod, "load_measure", lambda mid: _measure())
    monkeypatch.setattr(run_mod, "RUNS_DIR", tmp_path)
    report = run_one("zz_az", n_personas=4, seed=3, stub=True, blind=True, variant=variant)
    assert report.prompt_version == f"v0.4.0-{variant}" and report.setup["variant"] == variant
    assert report.baselines.informed_vote_pct is not None
    if variant == "P":
        assert report.predicted_yes_pct_weighted == pytest.approx(report.baselines.informed_vote_pct)
