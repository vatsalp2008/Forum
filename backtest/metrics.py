"""Metrics for backtest reporting.

Definitions follow standard prediction-evaluation conventions used in the
political-forecasting literature (e.g. Tetlock 2005). All percentages are in
the 0..100 scale; all probabilities in the 0..1 scale.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, fields

from forum.state import Vote

# Minimum cell size for a per-segment result to be reported (k-anonymity /
# small-N suppression, matching the persona sampler's K_ANONYMITY_MIN).
SEGMENT_MIN_N = 5

COIN_FLIP_PCT = 50.0

# Survey items that directly measure support for a measure's topic, used for
# the prior-only (no-LLM) baseline. Topics without a matching item (e.g.
# labor, drug policy) get no prior-only baseline rather than a forced proxy.
TOPIC_PRIOR_FIELD = {
    "climate": "p_climate_action_support",
    "firearms": "p_gun_restriction_support",
}


def predicted_yes_pct(post_votes: list[Vote], threshold: float = 0.5) -> float:
    """Return predicted yes-percentage from post-deliberation stances.

    A persona's post-deliberation stance > threshold counts as a yes vote.
    """
    if not post_votes:
        return 50.0
    yeses = sum(1 for v in post_votes if v.stance > threshold)
    return 100.0 * yeses / len(post_votes)


def predicted_yes_share_weighted(post_votes: list[Vote]) -> float:
    """Stance-weighted predicted yes-share (uses the continuous stance directly)."""
    if not post_votes:
        return 50.0
    return 100.0 * sum(v.stance for v in post_votes) / len(post_votes)


def mean_absolute_error(predicted_pct: float, actual_pct: float) -> float:
    return abs(predicted_pct - actual_pct)


def brier_score(predicted_yes_prob: float, actual_passed: bool) -> float:
    """Brier score: (p - o)^2 where p in [0,1], o in {0,1}."""
    o = 1.0 if actual_passed else 0.0
    return (predicted_yes_prob - o) ** 2


def bootstrap_ci_yes_share(
    post_votes: list[Vote],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the weighted predicted yes-share.

    Resamples personas (with replacement) to estimate the sampling variance of
    the predicted yes-share given this persona pool. Returns (low, high) on the
    0..100 scale. Degenerate pools return a point interval.
    """
    if not post_votes:
        return (50.0, 50.0)
    if len(post_votes) == 1:
        v = 100.0 * post_votes[0].stance
        return (v, v)
    rng = random.Random(seed)
    n = len(post_votes)
    stances = [v.stance for v in post_votes]
    shares: list[float] = []
    for _ in range(n_boot):
        sample = [stances[rng.randrange(n)] for _ in range(n)]
        shares.append(100.0 * sum(sample) / n)
    shares.sort()
    lo_idx = int((alpha / 2) * n_boot)
    hi_idx = min(n_boot - 1, int((1 - alpha / 2) * n_boot))
    return (shares[lo_idx], shares[hi_idx])


def matched_prior_yes_pct(personas: list, topic: str) -> float | None:
    """Predicted yes-share from the survey items matched to the topic, no LLM
    (ADR-003 A5, the primary prior-only baseline).

    Each persona scores its cell's answer shares on the topic's concepts as
    P(support) + 0.5 * P(neither), averaged over concepts; the result is the
    mean over personas. Cell probabilities, not the drawn views, so it is the
    survey's own expectation. None when the topic has no matched item.
    """
    from personas.items import support_score

    scores = []
    for p in personas:
        shares = [s for s in getattr(p.priors, "item_shares", ()) if s.topic == topic]
        if shares:
            scores.append(sum(support_score(s.model_dump()) for s in shares) / len(shares))
    if not scores:
        return None
    return 100.0 * sum(scores) / len(scores)


def prior_only_yes_pct(personas: list, topic: str) -> float | None:
    """Predicted yes-share straight from the personas' survey priors, no LLM.

    Mean of the topic-matched prior (e.g. P(support greenhouse-emissions
    regulation) for a climate measure). None when no survey item matches.
    """
    item = TOPIC_PRIOR_FIELD.get(topic)
    if item is None or not personas:
        return None
    return 100.0 * sum(getattr(p.priors, item) for p in personas) / len(personas)


@dataclass
class Baselines:
    """What the deliberation must beat to be adding information.

    - pre-vote: the same personas polled before any briefing or discussion
      (DP phase 1). Post-deliberation MAE below this means deliberation helped.
    - matched survey items: the survey answers on the concepts matched to the
      measure's topic, no LLM (ADR-003; the primary prior-only baseline).
    - prior-only (v0.1 item): the original single survey item, kept so v0.2
      can be compared with v0.1.
    - coin flip: always predicting 50%.
    """

    pre_vote_pct: float
    pre_vote_mae: float
    coin_flip_mae: float
    prior_item: str | None = None
    prior_only_pct: float | None = None
    prior_only_mae: float | None = None
    matched_prior_pct: float | None = None
    matched_prior_mae: float | None = None
    # ADR-005: a v0.4 room's private informed vote, after the official packet.
    informed_vote_pct: float | None = None
    informed_vote_mae: float | None = None


def compute_baselines(
    personas: list, pre_votes: list[Vote], actual_pct: float, topic: str
) -> Baselines:
    pre = predicted_yes_share_weighted(pre_votes)
    prior = prior_only_yes_pct(personas, topic)
    matched = matched_prior_yes_pct(personas, topic)
    return Baselines(
        pre_vote_pct=pre,
        pre_vote_mae=mean_absolute_error(pre, actual_pct),
        coin_flip_mae=mean_absolute_error(COIN_FLIP_PCT, actual_pct),
        prior_item=TOPIC_PRIOR_FIELD.get(topic),
        prior_only_pct=prior,
        prior_only_mae=None if prior is None else mean_absolute_error(prior, actual_pct),
        matched_prior_pct=matched,
        matched_prior_mae=None if matched is None else mean_absolute_error(matched, actual_pct),
    )


def rescore_report(report: dict, ground_truth) -> dict:
    """Recompute every score that depends on the real result from a saved
    room report's stored predictions (a dict as saved in the room JSON).

    A sealed test measure is run blind before its result is recorded, so its
    rooms hold NaN scores; unblinding rescores them here (ADR-004). For a room
    scored against the same result this returns identical values.
    """
    actual = ground_truth.yes_pct
    out = dict(report)
    out["actual_yes_pct"] = actual
    out["mae_threshold"] = mean_absolute_error(out["predicted_yes_pct_threshold"], actual)
    out["mae_weighted"] = mean_absolute_error(out["predicted_yes_pct_weighted"], actual)
    out["brier"] = brier_score(out["predicted_yes_pct_weighted"] / 100.0, ground_truth.passed)
    base = dict(out.get("baselines") or {})
    if base:
        base["pre_vote_mae"] = mean_absolute_error(base["pre_vote_pct"], actual)
        base["coin_flip_mae"] = mean_absolute_error(COIN_FLIP_PCT, actual)
        for pct, mae in (("prior_only_pct", "prior_only_mae"),
                         ("matched_prior_pct", "matched_prior_mae"),
                         ("informed_vote_pct", "informed_vote_mae")):
            base[mae] = None if base.get(pct) is None else mean_absolute_error(base[pct], actual)
        out["baselines"] = base
    return out


def render_baselines(b: Baselines, post_pct: float, post_mae: float) -> list[str]:
    """Markdown section comparing the deliberation to its baselines."""
    lines = [
        "## Baselines: does deliberation add anything?",
        "",
        "| Method | Predicted yes | MAE |",
        "|---|---:|---:|",
        f"| FORUM, after deliberation | {post_pct:.1f}% | {post_mae:.1f} |",
        f"| Same personas before deliberation (pre-vote) | {b.pre_vote_pct:.1f}% | {b.pre_vote_mae:.1f} |",
    ]
    if b.matched_prior_pct is not None:
        lines.append(
            f"| Matched survey items, no LLM | {b.matched_prior_pct:.1f}% "
            f"| {b.matched_prior_mae:.1f} |"
        )
    if b.prior_only_pct is not None:
        lines.append(
            f"| Survey prior only, no LLM ({b.prior_item}) | {b.prior_only_pct:.1f}% "
            f"| {b.prior_only_mae:.1f} |"
        )
    else:
        lines.append("| Survey prior only, no LLM | n/a (no matching survey item) | — |")
    lines.append(f"| Coin flip | {COIN_FLIP_PCT:.1f}% | {b.coin_flip_mae:.1f} |")
    gain = b.pre_vote_mae - post_mae
    if abs(gain) < 0.05:
        verdict = "no change in accuracy from deliberation"
    elif gain > 0:
        verdict = f"deliberation improved accuracy by {gain:.1f} pts"
    else:
        verdict = f"deliberation made accuracy worse by {-gain:.1f} pts"
    lines += ["", f"- Deliberation vs. pre-vote: MAE {post_mae:.1f} vs {b.pre_vote_mae:.1f} ({verdict})", ""]
    return lines


def segment_breakdown(
    personas: list,
    pre_votes: list[Vote],
    post_votes: list[Vote],
    k_min: int = SEGMENT_MIN_N,
) -> dict:
    """Predicted per-demographic-segment breakdown from the deliberation.

    Groups personas along a fixed set of axes and, for each cell, reports the
    weighted predicted yes-share and mean |Δstance|. Cells with fewer than
    k_min personas are suppressed (reported as suppressed, not with numbers) to
    honor the k-anonymity promise in methodology §2/§5.

    This is a *predicted* breakdown (methodology §5). Comparison against
    certified per-segment returns is done separately, only when ground-truth
    segment_results are populated for the measure.
    """
    def axis_value(p, axis: str) -> str:
        if axis == "party_id":
            return p.priors.party_id
        return getattr(p.demographics, axis)

    axes = ["party_id", "age_band", "education", "race_eth"]
    post_by = {v.persona_id: v for v in post_votes}
    out: dict = {}
    for axis in axes:
        cells: dict[str, list] = {}
        for p in personas:
            cells.setdefault(axis_value(p, axis), []).append(p)
        axis_out: dict = {}
        for value, members in sorted(cells.items()):
            ids = {p.persona_id for p in members}
            cell_post = [v for v in post_votes if v.persona_id in ids]
            cell_pre = [v for v in pre_votes if v.persona_id in ids]
            n = len(cell_post)
            if n < k_min:
                axis_out[value] = {"n": n, "suppressed": True}
                continue
            delta = opinion_change(cell_pre, cell_post)
            axis_out[value] = {
                "n": n,
                "pred_yes_pct": predicted_yes_share_weighted(cell_post),
                "mean_abs_delta": delta["mean_abs_delta"],
            }
        out[axis] = axis_out
    return out


def opinion_change(pre_votes: list[Vote], post_votes: list[Vote]) -> dict:
    """Aggregate pre/post deltas. Personas matched by persona_id."""
    pre_by = {v.persona_id: v for v in pre_votes}
    deltas: list[float] = []
    flips = 0
    for v in post_votes:
        pre = pre_by.get(v.persona_id)
        if pre is None:
            continue
        deltas.append(v.stance - pre.stance)
        if (pre.stance > 0.5) != (v.stance > 0.5):
            flips += 1
    if not deltas:
        return {"mean_abs_delta": 0.0, "flip_rate": 0.0, "n": 0}
    n = len(deltas)
    mean_abs = sum(abs(d) for d in deltas) / n
    return {"mean_abs_delta": mean_abs, "flip_rate": flips / n, "n": n}


@dataclass
class SensitivityRow:
    measure_id: str
    actual_yes_pct: float
    seeds: list[int]
    predicted_weighted: list[float]
    mae_weighted: list[float]
    brier: list[float]
    pre_mae_weighted: list[float] = field(default_factory=list)
    matched_prior_mae: list[float | None] = field(default_factory=list)
    prior_mae: list[float | None] = field(default_factory=list)
    # Per-room forecasts for the pooled headline (ADR-004): the first vote's
    # yes share and the matched-items prediction, alongside predicted_weighted.
    pre_predicted: list[float | None] = field(default_factory=list)
    matched_prior_pct: list[float | None] = field(default_factory=list)
    informed_predicted: list[float | None] = field(default_factory=list)   # ADR-005

    @staticmethod
    def _mean_known(xs: list) -> float | None:
        known = [x for x in xs if x is not None]
        return sum(known) / len(known) if known else None

    # ----- pooled forecasts (ADR-004): one forecast per measure, the mean over its rooms -----

    @property
    def pooled_first(self) -> float | None:
        return self._mean_known(self.pre_predicted)

    @property
    def pooled_informed(self) -> float | None:
        return self._mean_known(self.informed_predicted)

    @property
    def pooled_informed_miss(self) -> float | None:
        v = self.pooled_informed
        return None if v is None else abs(v - self.actual_yes_pct)

    @property
    def pooled_final_miss(self) -> float:
        return mean_absolute_error(self.mean_predicted, self.actual_yes_pct)

    @property
    def pooled_first_miss(self) -> float | None:
        first = self.pooled_first
        return None if first is None else mean_absolute_error(first, self.actual_yes_pct)

    @property
    def pooled_matched_prior_miss(self) -> float | None:
        matched = self._mean_known(self.matched_prior_pct)
        return None if matched is None else mean_absolute_error(matched, self.actual_yes_pct)

    @property
    def mean_matched_prior_mae(self) -> float | None:
        return self._mean_known(self.matched_prior_mae)

    @property
    def mean_prior_mae(self) -> float | None:
        return self._mean_known(self.prior_mae)

    @property
    def coin_flip_mae(self) -> float:
        return mean_absolute_error(COIN_FLIP_PCT, self.actual_yes_pct)

    @property
    def mean_pre_mae(self) -> float:
        if not self.pre_mae_weighted:
            return float("nan")
        return sum(self.pre_mae_weighted) / len(self.pre_mae_weighted)

    @property
    def mean_predicted(self) -> float:
        return sum(self.predicted_weighted) / len(self.predicted_weighted)

    @property
    def stdev_predicted(self) -> float:
        m = self.mean_predicted
        var = sum((x - m) ** 2 for x in self.predicted_weighted) / max(1, len(self.predicted_weighted) - 1)
        return var ** 0.5

    @property
    def min_predicted(self) -> float:
        return min(self.predicted_weighted)

    @property
    def max_predicted(self) -> float:
        return max(self.predicted_weighted)

    @property
    def mean_mae(self) -> float:
        return sum(self.mae_weighted) / len(self.mae_weighted)

    @property
    def mean_brier(self) -> float:
        return sum(self.brier) / len(self.brier)

    @property
    def ci95_predicted(self) -> tuple[float, float]:
        """Normal-approximation 95% CI of the predicted yes-share across seeds."""
        half = 1.96 * self.stdev_predicted
        return (self.mean_predicted - half, self.mean_predicted + half)


def bootstrap_mean_ci(
    values: list[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI of a mean, resampling the values (here: measures).

    For a paired comparison pass the per-measure differences. Fewer than two
    values give a point interval: one measure says nothing about spread.
    """
    if not values:
        return (float("nan"), float("nan"))
    n = len(values)
    if n == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (means[int((alpha / 2) * n_boot)], means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))])


@dataclass
class Comparison:
    """Mean per-measure difference in miss (method minus baseline; negative =
    the method lands closer), with its paired bootstrap CI over measures."""

    label: str
    n_measures: int
    mean_diff: float
    ci: tuple[float, float]

    @property
    def verdict(self) -> str:
        """The ADR-004 reading: "better" needs a lower mean miss; "clearly"
        needs the whole 95% interval below zero. One measure has no interval
        (the bootstrap returns a point), so it can't be "clearly" either way."""
        if self.n_measures < 2:
            return ("closer" if self.mean_diff < 0 else "not closer") + ", one measure (no interval)"
        if self.ci[1] < 0:
            return "clearly closer"
        if self.ci[0] > 0:
            return "clearly further"
        return "closer, but within noise" if self.mean_diff < 0 else "not closer"


def _compare(label: str, method: list[float | None], base: list[float | None]) -> Comparison | None:
    diffs = [m - b for m, b in zip(method, base, strict=True) if m is not None and b is not None]
    if not diffs:
        return None
    return Comparison(label, len(diffs), sum(diffs) / len(diffs), bootstrap_mean_ci(diffs))


def pooled_comparisons(rows: list[SensitivityRow]) -> list[Comparison]:
    """The pre-registered ADR-004 comparisons, in order: the post-discussion
    forecast against the coin flip, the first-vote forecast against the coin
    flip, then the discussion's own contribution (final against first vote).
    Matched survey items follow as a context row, over the measures that have
    them."""
    final = [r.pooled_final_miss for r in rows]
    first = [r.pooled_first_miss for r in rows]
    coin = [r.coin_flip_mae for r in rows]
    matched = [r.pooled_matched_prior_miss for r in rows]
    out = [
        _compare("Post-discussion forecast vs coin flip", final, coin),
        _compare("First-vote forecast vs coin flip", first, coin),
        _compare("Post-discussion vs first-vote forecast", final, first),
        _compare("Post-discussion forecast vs matched survey items", final, matched),
        _compare("First-vote forecast vs matched survey items", first, matched),
    ]
    return [c for c in out if c is not None]


def render_pooled_section(rows: list[SensitivityRow]) -> list[str]:
    """The ADR-004 headline: each measure's forecast is the mean over its rooms,
    compared once with the real result; misses are averaged over measures."""
    if not rows:
        return []
    fmt = lambda x: "—" if x is None else f"{x:.1f}"  # noqa: E731
    lines = [
        "## Pooled forecasts (headline, ADR-004)",
        "",
        "Each measure gets one forecast: the mean yes share over its rooms, taken once after the",
        "discussion and once at the first vote. The miss is |forecast − actual|, in points.",
        "",
        "| Measure | Actual | Rooms | Post-discussion | Miss | First vote | Miss | Coin-flip miss "
        "| Matched-items miss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.measure_id} | {r.actual_yes_pct:.1f}% | {len(r.predicted_weighted)} "
            f"| {r.mean_predicted:.1f}% | {r.pooled_final_miss:.1f} "
            f"| {fmt(r.pooled_first)}{'%' if r.pooled_first is not None else ''} "
            f"| {fmt(r.pooled_first_miss)} | {r.coin_flip_mae:.1f} "
            f"| {fmt(r.pooled_matched_prior_miss)} |"
        )
    final = [r.pooled_final_miss for r in rows]
    first = [r.pooled_first_miss for r in rows if r.pooled_first_miss is not None]
    matched = [r.pooled_matched_prior_miss for r in rows if r.pooled_matched_prior_miss is not None]
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    lo, hi = bootstrap_mean_ci(final)
    lines += ["", f"Mean miss over {len(rows)} measures (95% CI, bootstrap over measures):", "",
              f"- Post-discussion forecast: {mean(final):.1f} ({lo:.1f}–{hi:.1f})"]
    if first:
        lo, hi = bootstrap_mean_ci(first)
        lines.append(f"- First-vote forecast: {mean(first):.1f} ({lo:.1f}–{hi:.1f})")
    informed = [r.pooled_informed_miss for r in rows if r.pooled_informed_miss is not None]
    if informed:
        lo, hi = bootstrap_mean_ci(informed)
        lines.append(f"- Informed vote (after the official packet, ADR-005): {mean(informed):.1f} "
                     f"({lo:.1f}–{hi:.1f})")
    lines.append(f"- Coin flip: {mean([r.coin_flip_mae for r in rows]):.1f}")
    if matched:
        n = len(matched)
        lines.append(f"- Matched survey items, no LLM ({n} measure{'s' if n != 1 else ''} with an "
                     f"item): {mean(matched):.1f}")
    lines += ["", "| Comparison (method minus baseline; negative = closer) | Measures "
              "| Mean difference | 95% CI | Reading |", "|---|---:|---:|---:|---|"]
    for c in pooled_comparisons(rows):
        ci = "—" if c.n_measures < 2 else f"{c.ci[0]:+.1f} to {c.ci[1]:+.1f}"
        lines.append(f"| {c.label} | {c.n_measures} | {c.mean_diff:+.1f} | {ci} | {c.verdict} |")
    return lines + [""]


def render_sensitivity_report(
    rows: list[SensitivityRow], n_personas: int, header: list[str] | None = None
) -> str:
    """Render an aggregate sensitivity report across measures and seeds.

    header carries the run's provenance (run id, models, prompt version).
    """
    lines = [
        "# Sensitivity report",
        "",
        *(header or []),
        f"N personas per run: {n_personas}",
        f"Seeds per measure: {len(rows[0].seeds) if rows else 0}",
        "",
        *render_pooled_section(rows),
        "## Per-room view (each room scored on its own)",
        "",
        "A room's handful of people is a small sample, so one room's yes share is noisy",
        "from seed to seed, and that noise is in every per-room miss below.",
        "",
        "## Aggregate across seeds",
        "",
        "| Measure | Actual | Mean Predicted | 95% CI | Std Dev | Min | Max | Spread | Mean MAE "
        "| Mean pre-vote MAE | Coin-flip MAE | Matched-items MAE | v0.1-item MAE | Mean Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fmt = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
    for r in rows:
        spread = r.max_predicted - r.min_predicted
        ci_lo, ci_hi = r.ci95_predicted
        lines.append(
            f"| {r.measure_id} | {r.actual_yes_pct:.1f}% "
            f"| {r.mean_predicted:.1f}% | {ci_lo:.1f}–{ci_hi:.1f} | {r.stdev_predicted:.2f} "
            f"| {r.min_predicted:.1f}% | {r.max_predicted:.1f}% "
            f"| {spread:.1f} pts | {r.mean_mae:.2f} | {r.mean_pre_mae:.2f} "
            f"| {r.coin_flip_mae:.2f} | {fmt(r.mean_matched_prior_mae)} | {fmt(r.mean_prior_mae)} "
            f"| {r.mean_brier:.4f} |"
        )
    lines += ["", "## Per-seed detail", "", "| Measure | Seed | Predicted | MAE | Brier |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        for seed, pred, mae, brier in zip(r.seeds, r.predicted_weighted, r.mae_weighted, r.brier):
            lines.append(f"| {r.measure_id} | {seed} | {pred:.1f}% | {mae:.2f} | {brier:.4f} |")
    lines += [
        "",
        "## Interpretation guide",
        "",
        "- **Low std dev (<2 pts) AND low MAE (<3 pts)**: result is stable. Either real signal OR contamination — run `forum contamination-probe` to disambiguate.",
        "- **Low std dev AND high MAE**: methodology is biased but reproducible. Investigate per-segment errors.",
        "- **High std dev (>5 pts)**: result is noise-dominated. Increase N or rethink methodology.",
        "- **Wide spread relative to MAE**: a single-seed report would be misleading. Always report variance.",
        "- **Mean MAE not below the pre-vote MAE**: deliberation is not adding accuracy over simply polling the personas.",
        "- **Mean MAE not below the coin-flip MAE**: the prediction carries no information about this measure.",
    ]
    return "\n".join(lines)


@dataclass
class MeasureReport:
    measure_id: str
    n_personas: int
    n_rounds: int
    predicted_yes_pct_threshold: float
    predicted_yes_pct_weighted: float
    actual_yes_pct: float
    mae_threshold: float
    mae_weighted: float
    brier: float
    opinion_change: dict
    cost_usd: float
    seed: int
    mode: str
    model_version: str
    prompt_version: str
    persona_lib_versions: dict
    notes: list[str]
    ci_low: float = 0.0
    ci_high: float = 0.0
    segments: dict = field(default_factory=dict)
    baselines: Baselines | None = None
    # ADR-005 E2: measure hash, platform (Ollama version, model digests, GPU,
    # context and batch sizes, pinned sampling) and persona source.
    setup: dict = field(default_factory=dict)

    def render(self) -> str:
        lines = [
            f"# Backtest report: {self.measure_id}",
            "",
            f"- Mode: {self.mode.upper()}"
            + ("  ⚠️  STUB — pseudo-random, not a real result" if self.mode == "stub" else ""),
            f"- Personas: {self.n_personas}",
            f"- Rounds: {self.n_rounds}",
            f"- Seed: {self.seed}",
            f"- Models: {self.model_version}",
            f"- Prompt version: {self.prompt_version}",
            f"- Persona library versions: {self.persona_lib_versions}",
            f"- Cost: ${self.cost_usd:.4f}",
            "",
            "## Prediction vs. ground truth",
            "",
            f"- Predicted yes (threshold rule): {self.predicted_yes_pct_threshold:.1f}%",
            f"- Predicted yes (weighted): {self.predicted_yes_pct_weighted:.1f}% "
            f"(95% CI {self.ci_low:.1f}–{self.ci_high:.1f}, bootstrap over personas)",
            f"- Actual yes: {self.actual_yes_pct:.1f}%",
            f"- MAE (threshold): {self.mae_threshold:.1f} pts",
            f"- MAE (weighted): {self.mae_weighted:.1f} pts",
            f"- Brier: {self.brier:.4f}",
            "",
        ]
        if self.baselines is not None:
            lines += render_baselines(
                self.baselines, self.predicted_yes_pct_weighted, self.mae_weighted
            )
        lines += [
            "## Opinion change (pre vs. post deliberation)",
            "",
            f"- Mean |Δstance|: {self.opinion_change.get('mean_abs_delta', 0):.3f}",
            f"- Flip rate: {self.opinion_change.get('flip_rate', 0):.3f}",
            f"- N matched: {self.opinion_change.get('n', 0)}",
            "",
        ]
        lines += self._render_segments()
        lines += ["## Notes", ""]
        for n in self.notes:
            lines.append(f"- {n}")
        return "\n".join(lines)

    def _render_segments(self) -> list[str]:
        if not self.segments:
            return []
        lines = [
            "## Predicted per-segment breakdown",
            "",
            f"Cells with fewer than {SEGMENT_MIN_N} personas are suppressed "
            "(k-anonymity). Predicted, not certified — see methodology §5.",
            "",
        ]
        for axis, cells in self.segments.items():
            lines += [f"### {axis}", "", "| Segment | N | Predicted yes | Mean |Δstance| |",
                      "|---|---:|---:|---:|"]
            for value, cell in cells.items():
                if cell.get("suppressed"):
                    lines.append(f"| {value} | {cell['n']} | suppressed (N<{SEGMENT_MIN_N}) | — |")
                else:
                    lines.append(
                        f"| {value} | {cell['n']} | {cell['pred_yes_pct']:.1f}% "
                        f"| {cell['mean_abs_delta']:.3f} |"
                    )
            lines.append("")
        return lines


def report_from_dict(d: dict) -> MeasureReport:
    """Rebuild a room's MeasureReport from its saved JSON (used to unblind).

    Keys a newer or older version doesn't know are ignored, and missing
    optional fields keep their defaults.
    """
    known = {f.name for f in fields(MeasureReport)}
    data = {k: v for k, v in d.items() if k in known}
    b = data.get("baselines")
    if isinstance(b, dict):
        b_known = {f.name for f in fields(Baselines)}
        data["baselines"] = Baselines(**{k: v for k, v in b.items() if k in b_known})
    return MeasureReport(**data)


@dataclass
class MultiGroupReport:
    """Aggregate of several independent deliberating groups on one measure.

    A single group of ~12 is noisy; running G independent groups and pooling
    them stabilizes the point estimate and yields a between-group variance —
    a second, complementary uncertainty measure alongside the within-group
    bootstrap CI (methodology §5, "sensitivity range across persona seeds").
    """

    measure_id: str
    mode: str
    n_groups: int
    group_size: int
    seed: int
    actual_yes_pct: float
    n_rounds: int
    group_predicted: list[float]     # per-group weighted predicted yes-share
    pooled_predicted: float          # pooled over all personas
    pooled_ci: tuple[float, float]   # bootstrap CI over pooled personas
    cost_usd: float
    model_version: str
    prompt_version: str
    persona_lib_versions: dict
    opinion_change: dict
    segments: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    baselines: Baselines | None = None

    @property
    def between_group_mean(self) -> float:
        return sum(self.group_predicted) / len(self.group_predicted)

    @property
    def between_group_stdev(self) -> float:
        m = self.between_group_mean
        n = len(self.group_predicted)
        var = sum((x - m) ** 2 for x in self.group_predicted) / max(1, n - 1)
        return var ** 0.5

    @property
    def between_group_ci95(self) -> tuple[float, float]:
        half = 1.96 * self.between_group_stdev
        return (self.between_group_mean - half, self.between_group_mean + half)

    @property
    def mae_weighted(self) -> float:
        return abs(self.pooled_predicted - self.actual_yes_pct)

    def render(self) -> str:
        bg_lo, bg_hi = self.between_group_ci95
        lines = [
            f"# Multi-group backtest report: {self.measure_id}",
            "",
            f"- Mode: {self.mode.upper()}"
            + ("  ⚠️  STUB — pseudo-random, not a real result" if self.mode == "stub" else ""),
            f"- Groups: {self.n_groups} × {self.group_size} personas",
            f"- Rounds: {self.n_rounds}",
            f"- Seed (base): {self.seed}",
            f"- Models: {self.model_version}",
            f"- Prompt version: {self.prompt_version}",
            f"- Persona library versions: {self.persona_lib_versions}",
            f"- Cost: ${self.cost_usd:.4f}",
            "",
            "## Prediction vs. ground truth",
            "",
            f"- Pooled predicted yes (weighted): {self.pooled_predicted:.1f}% "
            f"(95% CI {self.pooled_ci[0]:.1f}–{self.pooled_ci[1]:.1f}, bootstrap over personas)",
            f"- Between-group mean: {self.between_group_mean:.1f}% "
            f"(95% CI {bg_lo:.1f}–{bg_hi:.1f}, σ={self.between_group_stdev:.2f} across {self.n_groups} groups)",
            f"- Actual yes: {self.actual_yes_pct:.1f}%",
            f"- MAE (pooled weighted): {self.mae_weighted:.1f} pts",
            "",
            "## Per-group predictions",
            "",
            "| Group | Predicted yes |",
            "|---:|---:|",
        ]
        for i, p in enumerate(self.group_predicted):
            lines.append(f"| {i} | {p:.1f}% |")
        lines.append("")
        if self.baselines is not None:
            lines += render_baselines(self.baselines, self.pooled_predicted, self.mae_weighted)
        lines += [
            "## Opinion change (pooled, pre vs. post)",
            "",
            f"- Mean |Δstance|: {self.opinion_change.get('mean_abs_delta', 0):.3f}",
            f"- Flip rate: {self.opinion_change.get('flip_rate', 0):.3f}",
            f"- N matched: {self.opinion_change.get('n', 0)}",
            "",
        ]
        lines += MeasureReport._render_segments(self)  # reuse segment renderer
        lines += ["## Notes", ""]
        for n in self.notes:
            lines.append(f"- {n}")
        return "\n".join(lines)
