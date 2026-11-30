"""The v0.4 curation check (ADR-005 A3): it passes a clean measure and catches
every way a result or a post-election source could slip into one."""

import copy

import pytest

from backtest.check_measures_v04 import _eligible, _splits, check

PRO = ["It would make every county's probate race work the same way as other courts.",
       "Judges would answer to the law instead of to a party organization.",
       "It keeps public trust that estate and guardianship rulings are impartial."]
CON = ["Party labels tell voters something useful in races few people follow.",
       "Counties can already choose nonpartisan races through local legislation.",
       "Removing labels can make low-profile candidates harder to tell apart."]
BRIEFING = " ".join(["Probate courts handle wills, estates and guardianships in every county."] * 12)

GOOD = {
    "measure_id": "ga_a1", "title": "Georgia Amendment 1 — Test", "year": 2026, "state": "GA",
    "designation": "Amendment 1", "election_date": "2026-11-03", "topic": "taxes", "split": "dev",
    "type": "legislatively referred constitutional amendment", "identity": "open",
    "pass_threshold": {"rule": "simple majority", "share": 50, "source": "Ga. Const. art. X"},
    "framing": "Georgia is considering a policy that would change how a tax works. "
               "Should the policy be enacted?",
    "briefing": BRIEFING, "briefing_sources": ["The joint resolution placing the amendment on the ballot"],
    "pro_arguments": PRO, "con_arguments": CON,
    "packet": {"ballot_title": None, "ballot_question": "Shall the Constitution be amended to ...?",
               "summary": "The amendment would ...", "fiscal_note": None,
               "arguments_for": None, "arguments_against": None},
    "cues": {"legislative_vote": [{"chamber": "Senate", "yes": 50, "no": 3,
                                   "by_party": "passed the Senate with Republicans 33-0"}],
             "supporters": ["Georgia Chamber of Commerce"], "opponents": []},
    "packet_provenance": [{"what": "ballot question", "source": "Georgia SOS amendments booklet",
                           "url": "https://web.archive.org/web/20261028120000/https://sos.ga.gov/x.pdf",
                           "date": "2026-10-28"}],
}


@pytest.fixture(scope="module")
def ref():
    return _eligible(), _splits()


def _with(**changes):
    d = copy.deepcopy(GOOD)
    for path, value in changes.items():
        node = d
        *parents, leaf = path.split("__")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return d


def test_a_clean_measure_passes(ref):
    assert check(GOOD, *ref) == []


@pytest.mark.parametrize("changes, expected", [
    ({"packet__summary": "Voters approved a similar measure before."}, "outcome language"),
    ({"packet__summary": "It got 61.2% of the vote."}, "outcome language"),
    ({"packet_provenance": [{"what": "guide", "url": "https://sos.ga.gov/g.pdf", "date": "2026-11-05"}]},
     "after 2026-11-02"),
    ({"packet_provenance": [{"what": "guide", "url": "https://web.archive.org/web/20261110000000/https://x.org",
                             "date": "2026-10-01"}]}, "archive capture"),
    ({"packet_provenance": [{"what": "guide", "url": "https://results.sos.ga.gov/x", "date": "2026-10-01"}]},
     "results page"),
    ({"ground_truth": {"yes_pct": 60.0}, "split": "test"}, "split"),
    ({"framing": "Georgia is considering Amendment 1 in 2026. Should the policy be enacted?"}, "redacted layer"),
    ({"cues__legislative_vote": None}, "legislative vote"),
])
def test_each_leak_or_gap_is_caught(ref, changes, expected):
    assert any(expected in p for p in check(_with(**changes), *ref))


def test_a_test_measure_with_a_result_is_refused(ref):
    eligible, splits = ref
    key = next(k for k, v in splits.items() if v == "test")
    row = eligible[key]
    d = _with(state=key[0], designation=key[1], split="test", type=row["type"], topic=row["topic"])
    d["ground_truth"] = {"yes_pct": 55.0}
    assert "a test measure carries a result" in check(d, eligible, splits)


def test_an_earlier_measures_history_in_official_text_is_allowed(ref):
    """Official text may say an earlier fund was "approved by voters in 2014"; only
    language about this measure's own outcome is refused."""
    d = _with(packet__summary="The fund, approved by voters in 2014, holds reserves.")
    assert check(d, *ref) == []
    assert any("outcome" in p for p in check(_with(packet__summary="It was approved by voters."), *ref))


def test_an_official_name_with_outcome_words_can_be_allowed_verbatim(ref):
    """An official name that contains outcome words stays verbatim when listed."""
    d = _with(packet__summary="It is titled the Voters Approved Accountability Act.")
    assert any("outcome" in p for p in check(d, *ref))
    d["checker_allow"] = ["Voters Approved Accountability Act"]
    assert check(d, *ref) == []
    # Election administration may speak of faster election results: not an outcome.
    assert check(_with(packet__summary="It would give voters faster election results."), *ref) == []


def test_a_measure_decided_in_august_cuts_its_sources_off_the_day_before(ref):
    eligible, splits = ref
    key = next(k for k, r in eligible.items() if r["election_date"] == "2026-08-25" and splits.get(k) == "dev")
    row = eligible[key]
    d = _with(state=key[0], designation=key[1], election_date="2026-08-25", type=row["type"], topic=row["topic"])
    d["packet_provenance"] = [{"what": "guide", "url": "https://x.gov/g.pdf", "date": "2026-09-01"}]
    assert any("after 2026-08-24" in p for p in check(d, *ref))


def test_a_conditional_in_official_text_is_not_an_outcome(ref):
    """Florida's official text: "if approved by the voters, ... shall take effect"."""
    assert check(_with(packet__summary="If approved by the voters, the amendment takes effect in January."), *ref) == []
    assert any("outcome" in p for p in check(_with(packet__summary="It was approved by the voters."), *ref))
