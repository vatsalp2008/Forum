"""The ADR-005 report runner end to end on synthetic run folders: development
chooses and freezes calibrations; the test step applies them unchanged."""

import json
import random
from pathlib import Path

import backtest.report_v04 as rep
from backtest.measure_loader import GroundTruth, LoadedMeasure
from tests.test_rooms_v04 import _spec


def _rooms(run_id, mids, truth, field, scale, seed):
    rng = random.Random(seed)
    d = Path("backtest/runs") / run_id
    d.mkdir(parents=True, exist_ok=True)
    for m in mids:
        for s in (1, 2, 3):
            v = 50 + scale * (truth[m] - 50) + rng.gauss(0, 2)
            report = {"measure_id": m, "predicted_yes_pct_weighted": v,
                      "baselines": {"informed_vote_pct": v if field == "informed" else v + 5,
                                    "pre_vote_pct": 50.0}}
            (d / f"{m}-seed{s}.json").write_text(json.dumps({"report": report}))


def test_development_freezes_a_choice_that_the_test_step_applies(monkeypatch):
    rng = random.Random(7)
    mids = [f"zz_m{i}" for i in range(24)]
    truth = {m: rng.uniform(30, 75) for m in mids}
    loaded = {m: LoadedMeasure(spec=_spec(), ground_truth=GroundTruth(m, truth[m], 100 - truth[m],
                               truth[m] > 50, {}), state=f"S{i % 6}", year=2026, topic="taxes",
                               measure_type="x", type_group="referral" if i % 3 else "citizen",
                               pass_threshold={"share": 50}) for i, m in enumerate(mids)}
    monkeypatch.setattr(rep, "load_measure", lambda m: loaded[m])
    _rooms("p_q", mids, truth, "informed", 0.4, 1)       # P: weak signal
    _rooms("p_g", mids, truth, "informed", 0.4, 2)
    _rooms("c_q", mids, truth, "informed", 1.8, 3)       # C's informed vote: strong signal
    _rooms("c_g", mids, truth, "informed", 1.8, 4)
    config = {"candidates": {"P": {"qwen": "p_q", "gemma": "p_g"}, "C": {"qwen": "c_q", "gemma": "c_g"}}}
    choice = rep.run_dev(config)
    # C's final vote equals its informed vote here, so D ties C and the simpler C wins (C4).
    assert choice["chosen"] == "C" and set(choice["calibrations"]) == {"qwen", "gemma"}
    assert choice["loo_mae"]["C"] < choice["loo_mae"]["P"]
    assert len(choice["loo_residuals"]) == 24
    report = rep.run_test(config, choice)
    assert "type base rate (primary, D1)" in report and "Winners called" in report
