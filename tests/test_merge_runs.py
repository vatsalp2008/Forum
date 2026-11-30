"""Merging a job array's run folders (ADR-005 E3): rooms are copied once, a
conflicting duplicate is refused, and the merged sweep resumes with no call."""

import json
from pathlib import Path

import pytest

import backtest.run as run_mod
from backtest.merge_runs import MergeError, merge
from backtest.run import run_sensitivity


def _task(run_id, measures, seeds):
    run_sensitivity(measure_ids=measures, n_personas=4, seeds=seeds, stub=True, run_id=run_id, blind=True)


def test_two_tasks_merge_into_one_sweep_that_resumes_without_running_a_room(monkeypatch):
    _task("t1", ["wa_i1631"], [1, 2])
    _task("t2", ["wa_i502"], [1, 2])
    (Path("backtest/runs/t2") / "aborted.txt").write_text("wa_i502-seed9: something failed\n")
    out = merge("merged", ["t1", "t2"])
    assert out == {"rooms": 8, "measures": 2, "seeds": 2, "aborts": 1}
    record = json.loads(Path("backtest/runs/merged/sweep.json").read_text())
    assert record["measure_ids"] == ["wa_i1631", "wa_i502"] and record["seeds"] == [1, 2]
    monkeypatch.setattr(run_mod, "run_one", lambda *a, **k: pytest.fail("a room was run"))
    rows = run_sensitivity(measure_ids=record["measure_ids"], n_personas=4, seeds=[1, 2], stub=True,
                           run_id="merged", blind=True)
    assert len(rows) == 2 and "aborts logged 1" in Path("backtest/runs/merged/behavior.md").read_text()


def test_a_conflicting_duplicate_room_is_refused():
    _task("t1", ["wa_i1631"], [1])
    _task("t2", ["wa_i1631"], [1])
    path = Path("backtest/runs/t2/wa_i1631-seed1.json")
    room = json.loads(path.read_text())
    room["votes"][0]["stance"] = 0.123
    path.write_text(json.dumps(room))
    with pytest.raises(MergeError, match="differs"):
        merge("merged", ["t1", "t2"])
