"""ADR-005 analysis on synthetic forecasts: calibration recovers a known map,
falls back to the type base rate when a forecast carries no signal, the choice
rule prefers the simpler candidate within one paired SE, and the bootstrap
resamples states."""

import random

import pytest

from backtest import analysis_v04 as an


def _world(n=40, seed=0, signal=1.0):
    rng = random.Random(seed)
    group = {f"m{i}": ("referral" if i % 3 else "citizen") for i in range(n)}
    actual = {m: (62 if g == "referral" else 47) + rng.gauss(0, 8) for m, g in group.items()}
    # A forecast twice as extreme as the truth around 50, plus noise: slope 0.5 recovers it.
    raw = {m: 50 + 2 * (actual[m] - 50) * signal + rng.gauss(0, 3) + (1 - signal) * rng.gauss(0, 25)
           for m in group}
    return raw, actual, group


def test_calibration_recovers_a_compressing_map():
    raw, actual, group = _world()
    cal = an.fit_calibration(raw, actual, group)
    assert cal.b == pytest.approx(0.5, abs=0.08)
    mae_raw = sum(abs(raw[m] - actual[m]) for m in raw) / len(raw)
    mae_cal = sum(abs(cal.apply(raw[m], group[m]) - actual[m]) for m in raw) / len(raw)
    assert mae_cal < mae_raw / 3


def test_a_forecast_without_signal_falls_back_toward_the_type_base_rate():
    raw, actual, group = _world(signal=0.0)
    cal = an.fit_calibration(raw, actual, group)
    base = an.type_base_rate(actual, group)
    assert cal.b < 0.15
    for g in base:
        assert cal.a[g] == pytest.approx(base[g], abs=4)


def test_the_choice_takes_the_simpler_candidate_within_one_paired_se():
    raw, actual, group = _world(seed=1)
    noisy = {m: v + random.Random(m).gauss(0, 0.5) for m, v in raw.items()}
    candidates = {"P": {"q": raw, "g": raw}, "C": {"q": noisy, "g": noisy}}
    choice = an.choose(candidates, actual, group)
    assert choice.chosen == "P"                                   # C is no better beyond noise
    useless = {m: random.Random(m + "x").uniform(20, 80) for m in raw}
    assert an.choose({"P": {"q": useless, "g": useless}, "C": candidates["C"]}, actual, group).chosen == "C"


def test_the_bootstrap_resamples_states_and_is_seeded():
    diffs = {f"m{i}": (-2.0 if i < 20 else -1.0) for i in range(40)}
    state = {f"m{i}": f"S{i % 8}" for i in range(40)}
    mean, ci = an.clustered_bootstrap(diffs, state, n=2000)
    assert mean == pytest.approx(-1.5) and ci[1] < 0
    assert an.clustered_bootstrap(diffs, state, n=2000) == (mean, ci)


def test_scores_call_winners_at_each_measures_legal_threshold():
    forecast = {"a": 53.0, "b": 58.0, "c": 40.0}
    actual = {"a": 52.0, "b": 56.0, "c": 45.0}
    passed = {"a": False, "b": True, "c": False}                 # a needed 55%
    threshold = {"a": 55.0, "b": 50.0, "c": 50.0}
    s = an.scores(forecast, actual, passed, threshold)
    assert s.winners == 3 and s.n == 3 and s.mae == pytest.approx((1 + 2 + 5) / 3)
    assert an.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)


def test_interval_coverage_uses_development_residuals():
    residuals = [x / 10 for x in range(-50, 51)]                 # -5 .. +5
    forecast = {"a": 50.0, "b": 50.0}
    assert an.interval_coverage(forecast, {"a": 53.0, "b": 49.0}, residuals) == 1.0
    assert an.interval_coverage(forecast, {"a": 58.0, "b": 49.0}, residuals) == 0.5
