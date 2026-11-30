"""ADR-004 headline: one forecast per measure (the mean over its rooms),
compared once with the real result, before and after the discussion."""

import math

import pytest

from backtest.measure_loader import GroundTruth
from backtest.metrics import (
    SensitivityRow,
    bootstrap_mean_ci,
    pooled_comparisons,
    render_sensitivity_report,
    rescore_report,
)


def _row(mid, actual, final, first, matched=None):
    return SensitivityRow(measure_id=mid, actual_yes_pct=actual, seeds=list(range(len(final))),
                          predicted_weighted=final, mae_weighted=[abs(f - actual) for f in final],
                          brier=[0.2] * len(final), pre_predicted=first,
                          matched_prior_pct=matched or [None] * len(final))


def test_pooling_averages_rooms_before_comparing_so_room_noise_cancels():
    row = _row("m", 50.0, final=[35.0, 65.0], first=[40.0, 50.0])
    assert row.mean_mae == pytest.approx(15.0)           # each room alone misses by 15
    assert row.pooled_final_miss == pytest.approx(0.0)   # their mean is exact
    assert row.pooled_first_miss == pytest.approx(5.0)


def test_comparisons_are_paired_by_measure_and_read_by_their_interval():
    rows = [_row(f"m{i}", 40.0 + i, final=[40.0 + i + 1] * 2, first=[40.0 + i + 3] * 2)
            for i in range(6)]
    by_label = {c.label: c for c in pooled_comparisons(rows)}
    vs_coin = by_label["Post-discussion forecast vs coin flip"]
    assert vs_coin.n_measures == 6
    assert vs_coin.mean_diff < 0 and vs_coin.ci[1] < 0 and vs_coin.verdict == "clearly closer"
    final_vs_first = by_label["Post-discussion vs first-vote forecast"]
    assert final_vs_first.mean_diff == pytest.approx(-2.0)
    assert "vs matched survey items" not in " ".join(by_label)   # no measure has an item


def test_a_mixed_result_is_reported_as_within_noise():
    rows = [_row("a", 40.0, [45.0], [40.0]), _row("b", 60.0, [60.0], [70.0]),
            _row("c", 52.0, [40.0], [52.0])]
    verdicts = {c.label: c.verdict for c in pooled_comparisons(rows)}
    assert verdicts["Post-discussion forecast vs coin flip"] == "closer, but within noise"


def test_one_measure_is_never_read_as_clearly_closer_or_further():
    """Only one test measure has a matched survey item: its bootstrap interval is
    a point, which must not pass for a clear result (fixed before unblinding)."""
    rows = [_row("a", 40.0, [45.0], [44.0], matched=[50.0]), _row("b", 60.0, [58.0], [57.0])]
    by_label = {c.label: c for c in pooled_comparisons(rows)}
    vs_items = by_label["Post-discussion forecast vs matched survey items"]
    assert vs_items.n_measures == 1 and vs_items.ci == (-5.0, -5.0)
    assert vs_items.verdict == "closer, one measure (no interval)"
    worse = pooled_comparisons([_row("a", 40.0, [55.0], [44.0], matched=[50.0])])
    assert {c.label: c.verdict for c in worse}[
        "Post-discussion forecast vs matched survey items"] == "not closer, one measure (no interval)"
    text = render_sensitivity_report(rows, n_personas=12)
    assert "(1 measure with an item)" in text
    assert "| Post-discussion forecast vs matched survey items | 1 | -5.0 | — | closer, one measure" in text


def test_the_bootstrap_is_seeded_and_one_value_has_no_spread():
    assert bootstrap_mean_ci([1.0, 5.0, 9.0]) == bootstrap_mean_ci([1.0, 5.0, 9.0])
    assert bootstrap_mean_ci([4.0]) == (4.0, 4.0)
    assert all(math.isnan(x) for x in bootstrap_mean_ci([]))


def test_the_sensitivity_report_leads_with_the_pooled_headline():
    rows = [_row("wa_a", 40.0, [45.0, 47.0], [50.0, 52.0], matched=[60.0, 60.0])]
    text = render_sensitivity_report(rows, n_personas=12)
    assert text.index("Pooled forecasts (headline, ADR-004)") < text.index("Per-room view")
    assert "| wa_a | 40.0% | 2 | 46.0% | 6.0 | 51.0% | 11.0 | 10.0 | 20.0 |" in text
    assert "Post-discussion forecast vs coin flip" in text


def test_rescoring_a_sealed_room_fills_in_every_score_from_the_recorded_result():
    nan = float("nan")
    sealed = {"predicted_yes_pct_threshold": 50.0, "predicted_yes_pct_weighted": 46.0,
              "actual_yes_pct": nan, "mae_threshold": nan, "mae_weighted": nan, "brier": nan,
              "baselines": {"pre_vote_pct": 52.0, "pre_vote_mae": nan, "coin_flip_mae": nan,
                            "prior_only_pct": None, "prior_only_mae": None,
                            "matched_prior_pct": 61.0, "matched_prior_mae": nan}}
    out = rescore_report(sealed, GroundTruth("wa_x", 41.0, 59.0, False, {}))
    assert out["actual_yes_pct"] == 41.0
    assert out["mae_weighted"] == pytest.approx(5.0) and out["mae_threshold"] == pytest.approx(9.0)
    assert out["brier"] == pytest.approx(0.46 ** 2)
    b = out["baselines"]
    assert b["pre_vote_mae"] == pytest.approx(11.0) and b["coin_flip_mae"] == pytest.approx(9.0)
    assert b["matched_prior_mae"] == pytest.approx(20.0) and b["prior_only_mae"] is None
    assert math.isnan(sealed["mae_weighted"])          # the input is left as it was
