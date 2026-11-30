"""An interrupted sweep resumes from its finished rooms, and never mixes setups."""

import json
from pathlib import Path

import pytest

import backtest.run as run
from backtest.run import ResumeError, completed_rooms, run_sensitivity

SWEEP = dict(measure_ids=["wa_i1631", "wa_i502"], n_personas=4, seeds=[1, 2], stub=True)
RUN_DIR = Path("backtest/runs/sweep")


def _count_room_runs(monkeypatch) -> list:
    calls = []
    real = run.run_one

    def counting(mid, **kw):
        calls.append((mid, kw["seed"]))
        return real(mid, **kw)

    monkeypatch.setattr(run, "run_one", counting)
    return calls


def test_resume_reruns_only_the_missing_room(monkeypatch):
    run_sensitivity(**SWEEP, run_id="sweep")
    uninterrupted = (RUN_DIR / "sensitivity.md").read_text()
    assert len(completed_rooms("sweep")) == 4

    (RUN_DIR / "wa_i502-seed2.json").unlink()        # as if the sweep died in this room
    calls = _count_room_runs(monkeypatch)
    run_sensitivity(**SWEEP, run_id="sweep")

    assert calls == [("wa_i502", 2)]
    assert (RUN_DIR / "sensitivity.md").read_text() == uninterrupted


@pytest.mark.parametrize("field, value", [
    ("mode", "live"),                                  # never mix stub rooms into a live sweep
    ("model_version", "gemini:gemma-4-31b-it"),        # or rooms from another model
    ("n_personas", 12),                                # or another room size
    ("prompt_version", "v0.0.9"),                      # or rooms run with other prompts
])
def test_resume_refuses_a_room_saved_with_a_different_setup(monkeypatch, field, value):
    run_sensitivity(**SWEEP, run_id="sweep")
    path = RUN_DIR / "wa_i1631-seed1.json"
    saved = json.loads(path.read_text())
    saved["report"][field] = value
    path.write_text(json.dumps(saved))
    (RUN_DIR / "wa_i502-seed2.json").unlink()

    calls = _count_room_runs(monkeypatch)
    with pytest.raises(ResumeError, match=field):
        run_sensitivity(**SWEEP, run_id="sweep")
    assert calls == []                                 # refused before running anything


HIDDEN = ("Actual yes", "Predicted yes", "MAE", "Brier", "Survey prior only")


def test_a_blind_sweep_hides_results_and_unblinds_without_calling_the_model(monkeypatch):
    run_sensitivity(**SWEEP, run_id="sweep", blind=True)
    assert (RUN_DIR / "behavior.md").exists()
    assert not (RUN_DIR / "sensitivity.md").exists()
    for md in RUN_DIR.glob("*-seed*.md"):
        text = md.read_text()
        assert "Behavior" in text and not any(word in text for word in HIDDEN)

    calls = _count_room_runs(monkeypatch)
    run_sensitivity(**SWEEP, run_id="sweep")              # the same sweep, unblinded
    assert calls == []
    assert "Mean MAE" in (RUN_DIR / "sensitivity.md").read_text()
    assert all("Actual yes" in md.read_text() for md in RUN_DIR.glob("*-seed*.md"))


def test_cli_blind_sweep_prints_only_behavior_checks():
    from typer.testing import CliRunner

    from forum.cli import app

    out = CliRunner().invoke(app, ["sensitivity", "--stub", "--blind", "--measures", "wa_i1631",
                                   "--seeds", "1,2", "--n", "4"])
    assert out.exit_code == 0, out.output
    assert "Pre-registered checks" in out.output or "Behavior checks" in out.output
    assert "actual" not in out.output.lower() and "mean predicted" not in out.output


def test_cli_resume_reports_progress_and_rejects_unknown_runs():
    from typer.testing import CliRunner

    from forum.cli import app

    runner = CliRunner()
    args = ["sensitivity", "--stub", "--measures", "wa_i1631", "--seeds", "1,2", "--n", "4"]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    run_id = first.output.split("Run id ", 1)[1].split(".", 1)[0]

    (Path("backtest/runs") / run_id / "wa_i1631-seed2.json").unlink()
    resumed = runner.invoke(app, [*args, "--resume", run_id])
    assert resumed.exit_code == 0, resumed.output
    assert f"Resuming {run_id}: 1 of 2 rooms already finished." in resumed.output

    missing = runner.invoke(app, [*args, "--resume", "no-such-run"])
    assert missing.exit_code == 2


def test_a_bare_resume_continues_the_sweeps_own_rooms_not_the_defaults(monkeypatch):
    """A blind run's hint is `--resume <run id>` alone. Falling back to seeds 1-5
    would run new rooms, with scored-seed people, inside a dev sweep (seeds 11-13)."""
    from typer.testing import CliRunner

    from forum.cli import app

    runner = CliRunner()
    first = runner.invoke(app, ["sensitivity", "--stub", "--blind", "--measures", "wa_i1631",
                                "--seeds", "11,12", "--n", "4"])
    assert first.exit_code == 0, first.output
    run_id = first.output.split("Run id ", 1)[1].split(".", 1)[0]
    run_dir = Path("backtest/runs") / run_id
    assert json.loads((run_dir / "sweep.json").read_text()) == {
        "measure_ids": ["wa_i1631"], "seeds": [11, 12], "n_personas": 4, "variant": None}

    calls = _count_room_runs(monkeypatch)
    resumed = runner.invoke(app, ["sensitivity", "--stub", "--resume", run_id])
    assert resumed.exit_code == 0, resumed.output
    assert f"Resuming {run_id}: 2 of 2 rooms already finished." in resumed.output
    assert calls == []                                    # unblinded without running a room
    assert sorted(p.name for p in run_dir.glob("*-seed*.json")) == [
        "wa_i1631-seed11.json", "wa_i1631-seed12.json"]
    assert "Mean MAE" in (run_dir / "sensitivity.md").read_text()


def test_a_bare_resume_of_an_older_run_continues_its_finished_rooms(monkeypatch):
    from typer.testing import CliRunner

    from forum.cli import app

    run_sensitivity(**{**SWEEP, "seeds": [11, 12]}, run_id="sweep")
    (RUN_DIR / "sweep.json").unlink()                     # saved before the record existed

    calls = _count_room_runs(monkeypatch)
    resumed = CliRunner().invoke(app, ["sensitivity", "--stub", "--resume", "sweep"])
    assert resumed.exit_code == 0, resumed.output         # room size (4) is kept too
    assert "No sweep record" in resumed.output
    assert "Resuming sweep: 4 of 4 rooms already finished." in resumed.output
    assert calls == []


def test_every_room_is_stamped_with_its_measure_and_platform():
    run_sensitivity(**SWEEP, run_id="sweep")
    setup = json.loads((RUN_DIR / "wa_i1631-seed1.json").read_text())["report"]["setup"]
    assert setup["measure_hash"] == run.measure_hash("wa_i1631")
    assert setup["platform"]["stub"] is True and "attitude_items" in setup["persona_source"]


def test_resume_refuses_rooms_whose_measure_file_changed(monkeypatch):
    run_sensitivity(**SWEEP, run_id="sweep")
    (RUN_DIR / "wa_i502-seed2.json").unlink()
    monkeypatch.setattr(run, "measure_hash", lambda mid: "materials edited since")
    calls = _count_room_runs(monkeypatch)
    with pytest.raises(ResumeError, match="measure file for wa_i1631 changed"):
        run_sensitivity(**SWEEP, run_id="sweep")
    assert calls == []


def test_resume_refuses_rooms_from_two_platforms(monkeypatch):
    run_sensitivity(**SWEEP, run_id="sweep")
    path = RUN_DIR / "wa_i1631-seed1.json"
    saved = json.loads(path.read_text())
    saved["report"]["setup"]["platform"] = {"provider": "ollama", "gpu": "NVIDIA H200"}
    path.write_text(json.dumps(saved))
    calls = _count_room_runs(monkeypatch)
    with pytest.raises(ResumeError, match="different platforms"):
        run_sensitivity(**SWEEP, run_id="sweep")
    assert calls == []
