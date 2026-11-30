"""ADR-004: a test measure's result is not recorded until its scored runs are
done. Until then it runs only blind; recording the result and resuming
unblinds it with no model calls, every score computed from the result."""

import json
import math
import shutil
from pathlib import Path

import pytest
import yaml

import backtest.measure_loader as loader
import backtest.run as run
from backtest.measure_loader import ResultNotRecordedError, list_measures, load_measure
from backtest.run import run_one, run_sensitivity

REAL = Path(loader.__file__).resolve().parent / "measures" / "wa"


@pytest.fixture
def measures(tmp_path, monkeypatch):
    """A measures dir with one dev measure and one sealed test measure (a copy
    of I-1631 with its result removed, filed under another state's prefix)."""
    root = tmp_path / "measures"
    (root / "wa").mkdir(parents=True)
    (root / "me").mkdir()
    shutil.copy(REAL / "i1631.yaml", root / "wa" / "i1631.yaml")
    data = yaml.safe_load((REAL / "i1631.yaml").read_text())
    data.update(measure_id="me_q9", state="ME", split="test")
    del data["ground_truth"]
    (root / "me" / "me_q9.yaml").write_text(yaml.safe_dump(data))
    monkeypatch.setattr(loader, "MEASURES_DIR", root)
    return root


def _record(root: Path, yes: float) -> None:
    path = root / "me" / "me_q9.yaml"
    data = yaml.safe_load(path.read_text())
    data["ground_truth"] = {"yes_pct": yes, "no_pct": 100 - yes, "passed": yes > 50}
    path.write_text(yaml.safe_dump(data))


def test_splits_are_listed_separately_and_a_sealed_result_is_not_recorded(measures):
    assert list_measures("dev") == ["i1631"] and list_measures("test") == ["me_q9"]
    assert list_measures() == ["me_q9", "i1631"]
    sealed = load_measure("me_q9")
    assert sealed.split == "test" and not sealed.ground_truth.recorded
    assert sealed.ground_truth.yes_pct is None and sealed.ground_truth.passed is None


def test_an_out_of_range_result_is_refused(measures):
    _record(measures, 140.0)
    with pytest.raises(ValueError, match="yes_pct"):
        load_measure("me_q9")


def test_a_sealed_measure_runs_only_blind(measures):
    with pytest.raises(ResultNotRecordedError, match="--blind"):
        run_one("me_q9", n_personas=4, seed=1, stub=True)
    with pytest.raises(ResultNotRecordedError):
        run_sensitivity(measure_ids=["me_q9"], n_personas=4, seeds=[1], stub=True, run_id="s")
    report = run_one("me_q9", n_personas=4, seed=1, stub=True, run_id="b", blind=True)
    assert math.isnan(report.mae_weighted) and math.isnan(report.brier)


def test_recording_the_result_unblinds_with_no_model_calls(measures, monkeypatch):
    sweep = dict(measure_ids=["me_q9"], n_personas=4, seeds=[1, 2], stub=True, run_id="t")
    run_sensitivity(**sweep, blind=True)
    room = json.loads(Path("backtest/runs/t/me_q9-seed1.json").read_text())
    assert math.isnan(room["report"]["mae_weighted"])

    _record(measures, 41.0)
    calls = []
    real = run.run_one
    monkeypatch.setattr(run, "run_one", lambda mid, **kw: calls.append(mid) or real(mid, **kw))
    rows = run_sensitivity(**sweep)
    assert calls == []
    room = json.loads(Path("backtest/runs/t/me_q9-seed1.json").read_text())["report"]
    assert room["actual_yes_pct"] == 41.0
    assert room["mae_weighted"] == pytest.approx(abs(room["predicted_yes_pct_weighted"] - 41.0))
    assert rows[0].pooled_final_miss == pytest.approx(abs(rows[0].mean_predicted - 41.0))
    text = Path("backtest/runs/t/sensitivity.md").read_text()
    assert "Pooled forecasts (headline, ADR-004)" in text and "nan" not in text.lower()


def test_the_cli_runs_the_dev_split_by_default_and_refuses_an_unblinded_test_run(measures):
    from typer.testing import CliRunner

    from forum.cli import app

    runner = CliRunner()
    dev = runner.invoke(app, ["sensitivity", "--stub", "--blind", "--seeds", "1", "--n", "4"])
    assert dev.exit_code == 0, dev.output
    run_id = dev.output.split("Run id ", 1)[1].split(".", 1)[0]
    assert json.loads((Path("backtest/runs") / run_id / "sweep.json").read_text())[
        "measure_ids"] == ["i1631"]

    test = runner.invoke(app, ["sensitivity", "--stub", "--split", "test", "--seeds", "1",
                               "--n", "4"])
    assert test.exit_code == 2 and "no recorded result" in test.output.lower()
    blind = runner.invoke(app, ["sensitivity", "--stub", "--split", "test", "--blind",
                                "--seeds", "1", "--n", "4"])
    assert blind.exit_code == 0, blind.output


def test_the_contamination_probe_records_a_claim_on_a_sealed_measure_without_a_result():
    from backtest.contamination import ContaminationResult, render_contamination_report

    claim = ContaminationResult("me_q9", 1, None, True, 55.0, 0.9, "recalls it")
    silent = ContaminationResult("me_q9", 2, None, False, None, 0.1, "")
    assert claim.flag == "CLAIMS" and claim.recall_error is None
    assert silent.flag == "NONE"
    text = render_contamination_report([claim, silent], model="m", mode="live")
    assert "| sealed |" in text and "CLAIMS" in text
