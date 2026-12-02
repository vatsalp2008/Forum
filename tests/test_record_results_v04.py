"""Recording agreed results (ADR-005 A4) never changes a measure's hash."""

import pytest

import backtest.measure_loader as loader
import backtest.record_results_v04 as rec

MEASURE = """measure_id: xx_q1
title: "Example Question 1 — test"
year: 2026
framing: >-
  A state is considering a policy. Should the policy be enacted?
briefing: >-
  Facts.
"""

A = {"xx_q1": {"yes_votes": 600, "no_votes": 400, "passed": True, "certified": True,
               "certified_date": "2026-11-30", "count_as_of": "2026-11-30", "source": "SOS",
               "source_url": "https://sos.example.gov/results", "retrieved": "2026-12-02", "notes": ""}}


def test_compare_agrees_only_on_identical_counts_and_outcome():
    agreed, problems = rec.compare(A, A)
    assert list(agreed) == ["xx_q1"] and not problems
    b = {"xx_q1": dict(A["xx_q1"], no_votes=401)}
    agreed, problems = rec.compare(A, b)
    assert not agreed and "no_votes" in problems["xx_q1"]
    agreed, problems = rec.compare(A, {})
    assert problems["xx_q1"] == "recorded in one pass only"
    agreed, _ = rec.compare(A, {"xx_q1": dict(A["xx_q1"], certified=False)})
    assert agreed["xx_q1"]["certified"] is False and agreed["xx_q1"]["certified_date"] is None
    undeclared = {"xx_q1": dict(A["xx_q1"], passed=None)}         # e.g. Tennessee before the governor canvass
    agreed, problems = rec.compare(undeclared, undeclared)
    assert not agreed and "not declared" in problems["xx_q1"]


def test_write_records_without_changing_the_measure_hash(tmp_path, monkeypatch):
    path = tmp_path / "xx_q1.yaml"
    path.write_text(MEASURE)
    monkeypatch.setattr(rec, "_measure_path", lambda mid: path)
    monkeypatch.setattr(loader, "_measure_path", lambda mid: path)
    monkeypatch.setattr(rec, "split_ids", lambda split: {"xx_q1"})
    before = loader.measure_hash("xx_q1")
    assert rec.write(A, "dev", "2026-12-02") == ["xx_q1"]
    data = loader.read_measure_yaml(path)
    assert data["ground_truth"]["yes_pct"] == 60.0 and data["ground_truth"]["passed"] is True
    assert data["result_source"]["url"] == "https://sos.example.gov/results"
    assert loader.measure_hash("xx_q1") == before
    rec.write({"xx_q1": dict(A["xx_q1"], yes_votes=700)}, "dev", "2026-12-03")   # re-recording replaces
    data = loader.read_measure_yaml(path)
    assert data["ground_truth"]["yes_votes"] == 700 and path.read_text().count("ground_truth:") == 1
    assert loader.measure_hash("xx_q1") == before


def test_write_refuses_a_measure_outside_the_split(tmp_path, monkeypatch):
    monkeypatch.setattr(rec, "split_ids", lambda split: set())
    with pytest.raises(ValueError, match="not a dev measure"):
        rec.write(A, "dev", "2026-12-02")
