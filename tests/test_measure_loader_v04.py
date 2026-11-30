"""v0.4 measure files (ADR-005): the open layer loads, a recorded result never
changes a measure's hash, and an open measure's outcome must be stated."""

import pytest
import yaml

import backtest.measure_loader as ml

BASE = {
    "measure_id": "zz_q1", "title": "Zedland Question 1 — Test", "year": 2026, "state": "WA",
    "designation": "Question 1", "topic": "taxes", "split": "dev",
    "type": "legislatively referred constitutional amendment", "identity": "open",
    "pass_threshold": {"rule": "simple majority", "share": 50, "source": "Const."},
    "framing": "Zedland is considering a policy. Should the policy be enacted?",
    "briefing": "Facts.", "briefing_sources": ["A source"], "pro_arguments": ["a"], "con_arguments": ["b"],
    "packet": {"ballot_question": "Shall the tax be cut?", "summary": "It cuts a tax."},
    "cues": {"legislative_vote": [{"chamber": "House", "yes": 90, "no": 8}], "supporters": ["X"],
             "opponents": []},
}


@pytest.fixture
def measures(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "MEASURES_DIR", tmp_path)

    def write(**changes):
        d = {**BASE, **changes}
        (tmp_path / "zz").mkdir(exist_ok=True)
        (tmp_path / "zz" / "zz_q1.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
        return d
    return write


def test_the_open_layer_and_type_group_load(measures):
    measures()
    m = ml.load_measure("zz_q1")
    assert m.spec.identity == "open" and m.spec.packet["ballot_question"] == "Shall the tax be cut?"
    assert m.spec.cues["legislative_vote"][0]["yes"] == 90 and m.spec.state == "WA"
    assert m.type_group == "referral" and m.pass_threshold["share"] == 50
    assert not m.ground_truth.recorded


def test_recording_a_result_leaves_the_hash_alone_but_any_material_change_moves_it(measures):
    measures()
    before = ml.measure_hash("zz_q1")
    measures(ground_truth={"yes_pct": 61.0, "no_pct": 39.0, "passed": True},
             result_source={"yes_votes": 61, "no_votes": 39})
    assert ml.measure_hash("zz_q1") == before
    measures(packet={"ballot_question": "Shall the tax be cut?", "summary": "It cuts a tax a lot."})
    assert ml.measure_hash("zz_q1") != before


def test_an_open_measure_must_state_whether_it_passed(measures):
    measures(ground_truth={"yes_pct": 52.0, "no_pct": 48.0})
    with pytest.raises(ValueError, match="passed must be recorded"):
        ml.load_measure("zz_q1")
    measures(identity="redacted", ground_truth={"yes_pct": 52.0})    # legacy files keep the old rule
    assert ml.load_measure("zz_q1").ground_truth.passed is True


def test_a_citizen_measure_groups_as_citizen(measures):
    measures(type="initiative to legislature", cues={"legislative_vote": None, "supporters": [],
                                                     "opponents": []})
    assert ml.load_measure("zz_q1").type_group == "citizen"


def test_bare_yes_and_no_keys_in_a_vote_are_read_as_counts_not_booleans(measures, tmp_path):
    """YAML 1.1 reads `yes:`/`no:` keys as True/False; votes must still render
    and the measure must still hash (a pilot file had exactly this)."""
    measures()
    path = tmp_path / "zz" / "zz_q1.yaml"
    text = path.read_text().replace("legislative_vote:\n  - chamber: House\n    'no': 8\n    'yes': 90",
                                    "legislative_vote:\n  - chamber: House\n    yes: 90\n    no: 8")
    if "yes: 90" not in text:   # the dump order differs; write the vote block by hand
        import yaml
        d = yaml.safe_load(path.read_text())
        d["cues"]["legislative_vote"] = "VOTE"
        text = yaml.safe_dump(d, sort_keys=False).replace("legislative_vote: VOTE",
                                                         "legislative_vote:\n  - chamber: House\n    yes: 90\n    no: 8")
    path.write_text(text)
    m = ml.load_measure("zz_q1")
    assert m.spec.cues["legislative_vote"][0] == {"chamber": "House", "yes": 90, "no": 8}
    assert len(ml.measure_hash("zz_q1")) == 64
