"""Behavior checks: does a simulated room behave like a real deliberation?

None of these metrics uses the real result, so they can be read during blind
development. The pass thresholds are pre-registered in
docs/adr/0003-v0.2-preregistration.md. This module only measures and
compares against them.

Per room (first vote = the earliest voting round, final vote = the last):
- spread ratio: SD of the final votes / SD of the first votes. Herding shows up
  as the whole room converging on one spot, a ratio well below 1.
- order kept: correlation of each person's final vote with their own first
  vote. Near zero means the votes were reshuffled at random.
- change: mean |final - first| and the flip rate (share crossing 0.5). Near
  zero means minds no longer change at all.
- echo share by round: statements using "I agree", "consensus" and similar
  phrases. A coarse word count, reported only as a diagnostic.
- torn share: final stances of exactly 0.5 (diagnostic only).

Per measure, pooling its rooms: the party gap (mean Democrat stance minus mean
Republican stance) at the first and the final vote.

Per sweep:
- gap kept: final gaps divided by first gaps, summed over measures.
- attitude check: within each party, how much higher the first votes of
  personas drawn as supporters of the measure's topic are than those of
  personas drawn as opponents. It needs v0.2 personas, which carry attitudes.

Discussion checks (docs/adr/0004-v0.3-preregistration.md), added after the
v0.2 rooms slid one way or pulled apart:
- net shift per measure: mean final stance minus mean first stance, rooms
  pooled. Real deliberation moves some proposals up and others down; every
  measure sliding the same way is the failure seen in v0.2 Gemma.
- upper bounds on the spread ratio and on the party gap kept: real
  deliberation narrows party gaps more often than it widens them.
- copied reasons (diagnostic only; no human benchmark exists): the share of
  final-vote rationales that repeat another person's rationale in the same
  room word for word (an 8-word run not taken from the briefing). One argument
  snowballing through a room shows up here.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ECHO_PATTERN = re.compile(
    r"\b(consensus|completely aligned|i agree|agree with|i feel the same|same way|"
    r"echo(?:ing)?|building on|as (?:others|everyone|several people) (?:said|mentioned|noted)|"
    r"like (?:others|everyone) (?:said|here))\b",
    re.IGNORECASE,
)

# Pre-registered pass thresholds (docs/adr/0003-v0.2-preregistration.md).
PASS_SPREAD_RATIO = 0.6     # median within-room SD(final) / SD(first), at least
PASS_GAP_KEPT = 0.5         # party gap kept, summed over measures, at least
PASS_ORDER_KEPT = 0.3       # mean within-room corr(final, first), at least
PASS_MEAN_CHANGE = 0.05     # mean |final - first| over all people, at least
PASS_FLIP_RATE = 0.05       # share of people whose vote crosses 0.5, at least
PASS_ATTITUDE_GAP = 0.2     # supporters' minus opponents' first vote within a party, at least
MIN_ATTITUDE_GROUP = 2      # people needed on each side of a (measure, party) cell

# ADR-004 discussion checks (docs/adr/0004-v0.3-preregistration.md), upper bounds
# set from real deliberative polls (ADR-004 "Threshold derivation"):
MAX_MEAN_SHIFT = 0.10       # |mean signed net shift over measures|: the largest poll-wide mean, +9.9 pp
MAX_MEASURE_SHIFT = 0.30    # largest |net shift| of a measure: the largest of 100 DP items, 28.8 pp
MAX_SPREAD_RATIO = 1.10     # median spread ratio: 21 DPs average about 0.95, plus 15-room noise
MAX_GAP_KEPT = 1.00         # party gap kept: America in One Room's polarized items, median 0.78
COPY_NGRAM = 8              # copied-reasons diagnostic: words in a run

LEVEL_SCORE = {"support": 1.0, "neither": 0.5, "oppose": 0.0}

ABORT_LOG = "aborted.txt"   # one line per room that stopped on a model failure

# The moderator's briefing and (v0.3.1) end-of-discussion summary: text every
# participant read, never a participant's own statement.
MODERATOR_SPEAKERS = ("moderator", "moderator-summary")


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    try:
        return statistics.correlation(xs, ys)
    except statistics.StatisticsError:     # a constant series has no correlation
        return None


def _first_and_final(room: dict) -> tuple[dict[str, float], dict[str, float]]:
    """The votes before and after the discussion. In a v0.4 room (ADR-005) the
    discussion starts after the private informed vote (round 1), so that vote,
    not the cold one, is "first"; a P room has no discussion and gives nothing."""
    rounds = sorted({v["round"] for v in room["votes"]})
    if len(rounds) < 2:
        return {}, {}
    variant = (room.get("report", {}).get("setup") or {}).get("variant")
    if variant == "P":
        return {}, {}
    start = rounds[1] if variant == "C" and len(rounds) >= 3 else rounds[0]
    first = {v["persona_id"]: v["stance"] for v in room["votes"] if v["round"] == start}
    final = {v["persona_id"]: v["stance"] for v in room["votes"] if v["round"] == rounds[-1]}
    return first, final


def _ngrams(text: str, n: int = COPY_NGRAM) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def copied_share(rationales: dict[str, str], n: int = COPY_NGRAM, source: str = "") -> float:
    """Share of people whose rationale shares an n-word run with someone
    else's in the same set, ignoring runs found in `source` (the briefing
    everyone read). People writing on their own rarely repeat eight words in a
    row; a room echoing one argument does."""
    quoted = _ngrams(source, n)
    grams = {pid: _ngrams(t, n) - quoted for pid, t in rationales.items()}
    if len(grams) < 2:
        return 0.0
    hits = 0
    for pid, mine in grams.items():
        others: set[tuple[str, ...]] = set()
        for other, theirs in grams.items():
            if other != pid:
                others |= theirs
        hits += bool(mine & others)
    return hits / len(grams)


def _final_rationales(room: dict) -> dict[str, str]:
    rounds = sorted({v["round"] for v in room["votes"]})
    if len(rounds) < 2:
        return {}
    return {v["persona_id"]: v.get("rationale") or "" for v in room["votes"]
            if v["round"] == rounds[-1]}


def _parties(room: dict) -> dict[str, str | None]:
    return {p["persona_id"]: (p.get("priors") or {}).get("party_id")
            for p in room.get("personas", [])}


@dataclass
class RoomBehavior:
    measure_id: str
    seed: int
    n: int
    first_sd: float
    final_sd: float
    spread_ratio: float | None
    order_kept: float | None
    mean_abs_change: float
    flip_rate: float
    echo_by_round: dict[int, float]
    torn_share: float
    party_gap_first: float | None
    party_gap_final: float | None
    first_mean: float = 0.0
    final_mean: float = 0.0
    copied_share: float = 0.0


def _party_gap(stances: dict[str, float], party: dict[str, str | None]) -> float | None:
    dem = [s for pid, s in stances.items() if party.get(pid) == "dem"]
    rep = [s for pid, s in stances.items() if party.get(pid) == "rep"]
    if not dem or not rep:
        return None
    return statistics.fmean(dem) - statistics.fmean(rep)


def room_behavior(room: dict) -> RoomBehavior:
    """Behavior of one saved room (the JSON that backtest.run writes)."""
    report = room.get("report", {})
    first, final = _first_and_final(room)
    ids = [pid for pid in first if pid in final]
    xs = [first[i] for i in ids]
    ys = [final[i] for i in ids]
    first_sd = statistics.pstdev(xs) if xs else 0.0
    final_sd = statistics.pstdev(ys) if ys else 0.0
    echo: dict[int, list[int]] = {}
    for s in room.get("statements", []):
        if s["speaker_id"] in MODERATOR_SPEAKERS:
            continue
        tally = echo.setdefault(s["round"], [0, 0])
        tally[0] += bool(ECHO_PATTERN.search(s["text"]))
        tally[1] += 1
    party = _parties(room)
    return RoomBehavior(
        measure_id=report.get("measure_id", "?"),
        seed=report.get("seed", -1),
        n=len(ids),
        first_sd=first_sd,
        final_sd=final_sd,
        spread_ratio=final_sd / first_sd if first_sd > 0 else None,
        order_kept=_pearson(xs, ys),
        mean_abs_change=statistics.fmean(abs(b - a) for a, b in zip(xs, ys, strict=True)) if ids else 0.0,
        flip_rate=sum((a > 0.5) != (b > 0.5) for a, b in zip(xs, ys, strict=True)) / len(ids) if ids else 0.0,
        echo_by_round={r: hit / n for r, (hit, n) in sorted(echo.items())},
        torn_share=sum(1 for y in ys if y == 0.5) / len(ys) if ys else 0.0,
        party_gap_first=_party_gap({i: first[i] for i in ids}, party),
        party_gap_final=_party_gap({i: final[i] for i in ids}, party),
        first_mean=statistics.fmean(xs) if xs else 0.0,
        final_mean=statistics.fmean(ys) if ys else 0.0,
        copied_share=copied_share(_final_rationales(room), source=" ".join(
            s["text"] for s in room.get("statements", []) if s["speaker_id"] in MODERATOR_SPEAKERS)),
    )


@dataclass
class MeasureGap:
    """Party gap for one measure, pooling the votes of all its rooms."""

    measure_id: str
    first_gap: float | None
    final_gap: float | None
    first_mean: float | None = None
    final_mean: float | None = None

    @property
    def net_shift(self) -> float | None:
        """Mean final stance minus mean first stance, rooms pooled."""
        if self.first_mean is None or self.final_mean is None:
            return None
        return self.final_mean - self.first_mean


def measure_gaps(rooms: list[dict]) -> list[MeasureGap]:
    pooled: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: {"first": {}, "final": {}})
    parties: dict[str, dict[str, str | None]] = defaultdict(dict)
    for room in rooms:
        mid = room.get("report", {}).get("measure_id", "?")
        seed = room.get("report", {}).get("seed", -1)
        first, final = _first_and_final(room)
        party = _parties(room)
        for pid in first.keys() & final.keys():
            key = f"{seed}:{pid}"               # the same person in another room is another vote
            pooled[mid]["first"][key] = first[pid]
            pooled[mid]["final"][key] = final[pid]
            parties[mid][key] = party.get(pid)
    mean = lambda xs: statistics.fmean(xs) if xs else None  # noqa: E731
    return [
        MeasureGap(mid, _party_gap(d["first"], parties[mid]), _party_gap(d["final"], parties[mid]),
                   mean(list(d["first"].values())), mean(list(d["final"].values())))
        for mid, d in sorted(pooled.items())
    ]


def mean_signed_shift(gaps: list[MeasureGap]) -> float | None:
    shifts = [g.net_shift for g in gaps if g.net_shift is not None]
    return statistics.fmean(shifts) if shifts else None


def largest_shift(gaps: list[MeasureGap]) -> float | None:
    shifts = [abs(g.net_shift) for g in gaps if g.net_shift is not None]
    return max(shifts) if shifts else None


def gap_kept(gaps: list[MeasureGap]) -> float | None:
    """Share of the first-vote party gap still there at the final vote, summed
    over measures. A gap that reverses sign counts against, not for."""
    pairs = [(g.first_gap, g.final_gap) for g in gaps
             if g.first_gap is not None and g.final_gap is not None and g.first_gap != 0]
    denom = sum(abs(f) for f, _ in pairs)
    if denom == 0:
        return None
    return sum(fin * math.copysign(1.0, f) for f, fin in pairs) / denom


def topic_support(persona: dict, topic: str) -> float | None:
    """A persona's drawn support for a topic: support = 1, neither = 0.5,
    oppose = 0, averaged over the topic's items. None without attitudes."""
    levels = [LEVEL_SCORE[a["level"]] for a in persona.get("attitudes") or []
              if a.get("topic") == topic and a.get("level") in LEVEL_SCORE]
    return statistics.fmean(levels) if levels else None


@dataclass
class AttitudeCell:
    measure_id: str
    party: str
    gap: float          # mean first vote of supporters minus that of opponents
    n_support: int
    n_oppose: int


def attitude_cells(rooms: list[dict]) -> list[AttitudeCell]:
    groups: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: {"support": [], "oppose": []})
    for room in rooms:
        topic = room.get("topic")
        if not topic:
            continue
        mid = room.get("report", {}).get("measure_id", "?")
        first, _ = _first_and_final(room)
        for p in room.get("personas", []):
            support = topic_support(p, topic)
            party = (p.get("priors") or {}).get("party_id")
            if support is None or party is None or p["persona_id"] not in first or support == 0.5:
                continue
            side = "support" if support > 0.5 else "oppose"
            groups[(mid, party)][side].append(first[p["persona_id"]])
    return [
        AttitudeCell(mid, party, statistics.fmean(g["support"]) - statistics.fmean(g["oppose"]),
                     len(g["support"]), len(g["oppose"]))
        for (mid, party), g in sorted(groups.items())
        if len(g["support"]) >= MIN_ATTITUDE_GROUP and len(g["oppose"]) >= MIN_ATTITUDE_GROUP
    ]


@dataclass
class Check:
    name: str
    value: float | None
    threshold: float
    detail: str = ""
    at_most: bool = False       # an upper bound: passes when value <= threshold

    @property
    def passed(self) -> bool | None:
        if self.value is None:
            return None
        return self.value <= self.threshold if self.at_most else self.value >= self.threshold

    @property
    def bound(self) -> str:
        return f"{'≤' if self.at_most else '≥'} {self.threshold:g}"


@dataclass
class SweepBehavior:
    rooms: list[RoomBehavior]
    gaps: list[MeasureGap]
    attitudes: list[AttitudeCell]
    n_aborted: int = 0
    expected_rooms: int | None = None

    def _pooled(self, attr: str) -> float | None:
        total = sum(r.n for r in self.rooms)
        if not total:
            return None
        return sum(getattr(r, attr) * r.n for r in self.rooms) / total

    @property
    def spread_ratio_median(self) -> float | None:
        ratios = [r.spread_ratio for r in self.rooms if r.spread_ratio is not None]
        return statistics.median(ratios) if ratios else None

    @property
    def order_kept_mean(self) -> float | None:
        rs = [r.order_kept for r in self.rooms if r.order_kept is not None]
        return statistics.fmean(rs) if rs else None

    @property
    def attitude_gap(self) -> float | None:
        return statistics.fmean(c.gap for c in self.attitudes) if self.attitudes else None

    def checks(self) -> list[Check]:
        mean_change, flips = self._pooled("mean_abs_change"), self._pooled("flip_rate")
        return [
            Check("1. No collapse: median spread ratio (final SD / first SD)",
                  self.spread_ratio_median, PASS_SPREAD_RATIO),
            Check("2. Party gap kept, summed over measures", gap_kept(self.gaps), PASS_GAP_KEPT),
            Check("3. Order kept: mean within-room corr(final, first)",
                  self.order_kept_mean, PASS_ORDER_KEPT),
            Check("4a. Minds still change: mean |final - first|", mean_change, PASS_MEAN_CHANGE),
            Check("4b. Minds still change: flip rate", flips, PASS_FLIP_RATE),
            Check("5. Attitudes matter: supporters minus opponents, within party",
                  self.attitude_gap, PASS_ATTITUDE_GAP,
                  f"{len(self.attitudes)} (measure, party) cells"),
        ]

    def discussion_checks(self) -> list[Check]:
        """ADR-004: the discussion must not slide every measure one way, pull
        people apart, or pass one argument around the room."""
        mean_shift = mean_signed_shift(self.gaps)
        return [
            Check("7a. No one-way slide: |mean net shift over measures|",
                  None if mean_shift is None else abs(mean_shift), MAX_MEAN_SHIFT,
                  "" if mean_shift is None else f"signed {mean_shift:+.2f}", at_most=True),
            Check("7b. No one-way slide: largest |net shift| of a measure",
                  largest_shift(self.gaps), MAX_MEASURE_SHIFT, at_most=True),
            Check("8a. No pulling apart: median spread ratio (final SD / first SD)",
                  self.spread_ratio_median, MAX_SPREAD_RATIO, at_most=True),
            Check("8b. No pulling apart: party gap kept, summed over measures",
                  gap_kept(self.gaps), MAX_GAP_KEPT, at_most=True),
        ]

    @property
    def rooms_ok(self) -> bool:
        complete = self.expected_rooms is None or len(self.rooms) >= self.expected_rooms
        return self.n_aborted == 0 and complete

    def echo_by_round(self) -> dict[int, float]:
        hits: dict[int, list[float]] = defaultdict(list)
        for r in self.rooms:
            for rnd, share in r.echo_by_round.items():
                hits[rnd].append(share)
        return {rnd: statistics.fmean(v) for rnd, v in sorted(hits.items())}


def sweep_behavior(rooms: list[dict], n_aborted: int = 0,
                   expected_rooms: int | None = None) -> SweepBehavior:
    return SweepBehavior(
        rooms=[room_behavior(r) for r in rooms],
        gaps=measure_gaps(rooms),
        attitudes=attitude_cells(rooms),
        n_aborted=n_aborted,
        expected_rooms=expected_rooms,
    )


def _fmt(x: float | None, digits: int = 2) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def render_room_behavior(b: RoomBehavior) -> list[str]:
    """A short behavior section for one room's report."""
    echo = ", ".join(f"r{r} {100 * s:.0f}%" for r, s in b.echo_by_round.items()) or "—"
    return [
        "## Behavior (uses no real result)",
        "",
        f"- Spread of votes (SD): first {b.first_sd:.2f}, final {b.final_sd:.2f} "
        f"(ratio {_fmt(b.spread_ratio)})",
        f"- Order kept, corr(final, first): {_fmt(b.order_kept)}",
        f"- Mean |final - first|: {b.mean_abs_change:.3f}; flip rate {b.flip_rate:.2f}",
        f"- Party gap (Democrats minus Republicans): first {_fmt(b.party_gap_first)}, "
        f"final {_fmt(b.party_gap_final)}",
        f"- Net shift (mean final minus mean first): {b.final_mean - b.first_mean:+.2f}",
        f"- Final rationales repeating another's 8-word run: {100 * b.copied_share:.0f}%",
        f"- Echo share by round (diagnostic): {echo}",
        f"- Final stances of exactly 0.5 (diagnostic): {100 * b.torn_share:.0f}%",
        "",
    ]


def _check_row(c: Check) -> str:
    result = {True: "pass", False: "FAIL", None: "n/a"}[c.passed]
    detail = f" ({c.detail})" if c.detail else ""
    return f"| {c.name}{detail} | {_fmt(c.value)} | {c.bound} | {result} |"


def render_sweep_behavior(sweep: SweepBehavior, header: list[str] | None = None) -> str:
    """The behavior report for a sweep, with the pre-registered checks."""
    lines = ["# Behavior report", ""]
    lines += header or []
    lines += [
        "None of these numbers uses the real result. Pass thresholds are",
        "pre-registered in docs/adr/0003-v0.2-preregistration.md.",
        "",
        "## Pre-registered checks",
        "",
        "| Check | Value | Pass at | Result |",
        "|---|---:|---:|---|",
    ]
    for c in sweep.checks():
        lines.append(_check_row(c))
    found = f"{len(sweep.rooms)} of {sweep.expected_rooms}" if sweep.expected_rooms else f"{len(sweep.rooms)}"
    lines.append(f"| 6. No room aborted: rooms finished {found}, aborts logged {sweep.n_aborted} "
                 f"| — | — | {'pass' if sweep.rooms_ok else 'FAIL'} |")
    for c in sweep.discussion_checks():
        lines.append(_check_row(c))
    echo = ", ".join(f"r{r} {100 * s:.0f}%" for r, s in sweep.echo_by_round().items()) or "—"
    torn = sweep._pooled("torn_share")
    lines += [
        "",
        "## Diagnostics (not pass/fail)",
        "",
        f"- Echo share by round: {echo}",
        f"- Final rationales repeating another's 8-word run (not from the briefing): "
        f"{_fmt(None if sweep._pooled('copied_share') is None else 100 * sweep._pooled('copied_share'), 0)}%",
        f"- Final stances of exactly 0.5: {_fmt(None if torn is None else 100 * torn, 0)}%",
        f"- Mean SD of first votes {_fmt(statistics.fmean(r.first_sd for r in sweep.rooms) if sweep.rooms else None)}, "
        f"of final votes {_fmt(statistics.fmean(r.final_sd for r in sweep.rooms) if sweep.rooms else None)}",
        "",
        "## By measure (rooms pooled)",
        "",
        "Party gap = mean Democrat stance minus mean Republican stance. Net shift = mean final",
        "stance minus mean first stance.",
        "",
        "| Measure | Party gap, first | Party gap, final | Net shift |",
        "|---|---:|---:|---:|",
    ]
    for g in sweep.gaps:
        shift = "—" if g.net_shift is None else f"{g.net_shift:+.2f}"
        lines.append(f"| {g.measure_id} | {_fmt(g.first_gap)} | {_fmt(g.final_gap)} | {shift} |")
    if sweep.attitudes:
        lines += ["", "## Attitude check cells", "",
                  "| Measure | Party | Supporters minus opponents | Supporters | Opponents |",
                  "|---|---|---:|---:|---:|"]
        for c in sweep.attitudes:
            lines.append(f"| {c.measure_id} | {c.party} | {c.gap:.2f} | {c.n_support} | {c.n_oppose} |")
    lines += ["", "## Rooms", "",
              "| Measure | Seed | First SD | Final SD | Spread ratio | Order kept | Mean change | Flip rate "
              "| Net shift | Copied reasons |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(sweep.rooms, key=lambda r: (r.measure_id, r.seed)):
        lines.append(f"| {r.measure_id} | {r.seed} | {r.first_sd:.2f} | {r.final_sd:.2f} "
                     f"| {_fmt(r.spread_ratio)} | {_fmt(r.order_kept)} "
                     f"| {r.mean_abs_change:.3f} | {r.flip_rate:.2f} "
                     f"| {r.final_mean - r.first_mean:+.2f} | {r.copied_share:.2f} |")
    return "\n".join(lines) + "\n"


def load_rooms(run_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(run_dir).glob("*-seed*.json"))]


def count_aborts(run_dir: Path) -> int:
    log = Path(run_dir) / ABORT_LOG
    return len([ln for ln in log.read_text().splitlines() if ln.strip()]) if log.exists() else 0
