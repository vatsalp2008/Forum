"""The ADR-005 analysis: calibration (C2), the choice among candidates (C3-C4),
and the test-set comparisons (D1-D2). Pure computation on pooled per-measure
forecasts; it reads no room and calls no model.

A forecast set maps measure id -> pooled raw yes share (the mean over a
measure's rooms). A candidate maps model -> forecast set.
"""

from __future__ import annotations

import math
import random
import statistics as st
from dataclasses import dataclass, field

COIN_FLIP = 50.0
B_GRID = [i / 100 for i in range(101)]          # C2: b on a 0.01 grid in [0, 1]
ORDER = ("R", "P", "C", "D")                     # C4: simplest first
BOOT_N, BOOT_SEED = 10_000, 0                    # D1


@dataclass(frozen=True)
class Calibration:
    """forecast = a[type group] + b * (raw - 50)."""

    a: dict[str, float]
    b: float

    def apply(self, raw: float, group: str) -> float:
        return self.a[group] + self.b * (raw - COIN_FLIP)


def _median(xs: list[float]) -> float:
    return st.median(xs) if xs else COIN_FLIP


def fit_calibration(raw: dict[str, float], actual: dict[str, float], group: dict[str, str]) -> Calibration:
    """Minimize mean absolute error: for each b, each type's intercept is the
    median residual of its type (L1-optimal); keep the b with the lowest error.
    Ties go to the smaller b. With b = 0 the forecast is the type base rate."""
    mids = [m for m in raw if m in actual]
    groups = sorted({group[m] for m in mids})
    best: tuple[float, Calibration] | None = None
    for b in B_GRID:
        a = {g: _median([actual[m] - b * (raw[m] - COIN_FLIP) for m in mids if group[m] == g])
             for g in groups}
        cal = Calibration(a, b)
        err = sum(abs(actual[m] - cal.apply(raw[m], group[m])) for m in mids)
        if best is None or err < best[0] - 1e-12:
            best = (err, cal)
    assert best is not None
    return best[1]


def type_base_rate(actual: dict[str, float], group: dict[str, str]) -> dict[str, float]:
    """D1's bar: the median development yes share of each type."""
    return {g: _median([actual[m] for m in actual if group[m] == g]) for g in sorted(set(group.values()))}


def candidate_forecast(candidate: dict[str, dict[str, float]], cals: dict[str, Calibration],
                       mid: str, group: str) -> float:
    """C3: the mean over models of each model's calibrated forecast."""
    return st.fmean(cals[model].apply(raw[mid], group) for model, raw in candidate.items())


def loo_errors(candidate: dict[str, dict[str, float]], actual: dict[str, float],
               group: dict[str, str]) -> dict[str, float]:
    """C4: each development measure's absolute error with calibration refit
    on the other measures."""
    mids = sorted(set.intersection(*(set(r) for r in candidate.values())) & set(actual))
    out = {}
    for held in mids:
        train = {m: actual[m] for m in mids if m != held}
        cals = {model: fit_calibration({m: raw[m] for m in train}, train, group)
                for model, raw in candidate.items()}
        out[held] = abs(candidate_forecast(candidate, cals, held, group[held]) - actual[held])
    return out


@dataclass
class Choice:
    chosen: str
    loo_mae: dict[str, float]
    paired_se: dict[str, float] = field(default_factory=dict)


def choose(candidates: dict[str, dict[str, dict[str, float]]], actual: dict[str, float],
           group: dict[str, str], order: tuple[str, ...] = ORDER) -> Choice:
    """C4: the lowest leave-one-out MAE; a simpler candidate within one paired
    standard error of it is taken instead (order: simplest first)."""
    errors = {name: loo_errors(c, actual, group) for name, c in candidates.items()}
    common = sorted(set.intersection(*(set(e) for e in errors.values())))
    mae = {name: st.fmean(e[m] for m in common) for name, e in errors.items()}
    best = min(mae, key=lambda n: (mae[n], order.index(n) if n in order else len(order)))
    se = {}
    for name in candidates:
        diffs = [errors[name][m] - errors[best][m] for m in common]
        se[name] = st.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 and name != best else 0.0
    ranked = [n for n in order if n in candidates] + [n for n in candidates if n not in order]
    chosen = next(n for n in ranked if mae[n] <= mae[best] + se[n])
    return Choice(chosen, mae, se)


def clustered_bootstrap(diffs: dict[str, float], state: dict[str, str], n: int = BOOT_N,
                        seed: int = BOOT_SEED) -> tuple[float, tuple[float, float]]:
    """D1: the mean paired difference over measures, with a 95% interval that
    resamples states (measures in one state share personas)."""
    by_state: dict[str, list[float]] = {}
    for m, d in diffs.items():
        by_state.setdefault(state[m], []).append(d)
    states = sorted(by_state)
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        picked = [d for s in (rng.choice(states) for _ in states) for d in by_state[s]]
        means.append(sum(picked) / len(picked))
    means.sort()
    return st.fmean(diffs.values()), (means[int(0.025 * n)], means[min(n - 1, int(0.975 * n))])


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = st.fmean(rx), st.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def calibration_slope(forecast: list[float], actual: list[float]) -> float:
    mf, ma = st.fmean(forecast), st.fmean(actual)
    var = sum((f - mf) ** 2 for f in forecast)
    return sum((f - mf) * (a - ma) for f, a in zip(forecast, actual, strict=True)) / var if var else float("nan")


@dataclass
class Scores:
    mae: float
    rmse: float
    spearman: float
    slope: float
    winners: int
    n: int


def scores(forecast: dict[str, float], actual: dict[str, float], passed: dict[str, bool],
           threshold: dict[str, float]) -> Scores:
    """D2 metrics. A winner is called when the forecast is on the same side of
    the measure's legal threshold as the declared outcome."""
    mids = sorted(set(forecast) & set(actual))
    f, a = [forecast[m] for m in mids], [actual[m] for m in mids]
    errs = [abs(x - y) for x, y in zip(f, a, strict=True)]
    winners = sum((forecast[m] > threshold.get(m, COIN_FLIP)) == passed[m] for m in mids if m in passed)
    return Scores(mae=st.fmean(errs), rmse=math.sqrt(st.fmean([e * e for e in errs])),
                  spearman=spearman(f, a), slope=calibration_slope(f, a), winners=winners, n=len(mids))


def interval_coverage(forecast: dict[str, float], actual: dict[str, float],
                      dev_residuals: list[float], level: float = 0.8) -> float:
    """D2: share of measures whose result falls in forecast + [q(10%), q(90%)]
    of the development leave-one-out residuals (actual minus forecast)."""
    r = sorted(dev_residuals)
    lo = r[int((1 - level) / 2 * (len(r) - 1))]
    hi = r[int((1 + level) / 2 * (len(r) - 1))]
    mids = sorted(set(forecast) & set(actual))
    return st.fmean(forecast[m] + lo <= actual[m] <= forecast[m] + hi for m in mids)
