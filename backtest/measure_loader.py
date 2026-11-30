"""Load measure YAMLs into MeasureSpec + ground-truth records."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from forum.state import MeasureSpec

MEASURES_DIR = Path(__file__).resolve().parent / "measures"

# ADR-004: the measures FORUM was developed on ("dev": the five Washington
# measures whose results everyone has seen) and the fresh out-of-sample set
# ("test"), decided after the models' training cutoffs.
SPLITS = ("dev", "test")


@dataclass
class GroundTruth:
    """The certified result. A test measure's result stays unrecorded (None)
    until its scored runs have finished (ADR-004), so it can't be seen,
    tuned to, or leaked into a room while the runs are going."""

    measure_id: str
    yes_pct: float | None
    no_pct: float | None
    passed: bool | None
    segment_results: dict

    @property
    def recorded(self) -> bool:
        return self.yes_pct is not None


class ResultNotRecordedError(ValueError):
    """A measure whose result isn't recorded yet was asked for an unblinded result."""


@dataclass
class LoadedMeasure:
    spec: MeasureSpec
    ground_truth: GroundTruth
    state: str
    year: int
    topic: str
    split: str = "dev"


def _measure_path(measure_id: str) -> Path:
    candidates = list(MEASURES_DIR.rglob(f"{measure_id.replace('wa_', '')}.yaml"))
    if not candidates:
        candidates = list(MEASURES_DIR.rglob(f"{measure_id}.yaml"))
    if not candidates:
        raise FileNotFoundError(f"Measure {measure_id} not found under {MEASURES_DIR}")
    return candidates[0]


def _ground_truth(measure_id: str, block: dict | None) -> GroundTruth:
    if not block or block.get("yes_pct") is None:
        return GroundTruth(measure_id, None, None, None, {})
    yes = float(block["yes_pct"])
    if not math.isfinite(yes) or not 0.0 <= yes <= 100.0:
        raise ValueError(f"{measure_id}: ground_truth.yes_pct must be in [0, 100], got {yes!r}")
    no = float(block.get("no_pct", 100.0 - yes))
    return GroundTruth(measure_id, yes, no, bool(block.get("passed", yes > 50.0)), {})


def load_measure(measure_id: str) -> LoadedMeasure:
    with _measure_path(measure_id).open("r") as f:
        data = yaml.safe_load(f)

    spec = MeasureSpec(
        measure_id=data["measure_id"],
        title=data["title"],
        framing=data["framing"].strip(),
        briefing=data["briefing"].strip(),
        briefing_sources=list(data.get("briefing_sources", [])),
        pro_arguments=list(data.get("pro_arguments", [])),
        con_arguments=list(data.get("con_arguments", [])),
        n_rounds=int(data.get("n_rounds", 5)),
        year=int(data["year"]) if data.get("year") is not None else None,
        topic=data.get("topic"),
    )
    gt = _ground_truth(spec.measure_id, data.get("ground_truth"))
    gt.segment_results = dict(data.get("segment_results") or {})
    split = data.get("split", "dev")
    if split not in SPLITS:
        raise ValueError(f"{spec.measure_id}: split must be one of {SPLITS}, got {split!r}")
    return LoadedMeasure(
        spec=spec,
        ground_truth=gt,
        state=data["state"],
        year=int(data["year"]),
        topic=data["topic"],
        split=split,
    )


def measure_split(path: Path) -> str:
    with path.open("r") as f:
        return (yaml.safe_load(f) or {}).get("split", "dev")


def list_measures(split: str | None = None) -> list[str]:
    """Measure ids (file stems), optionally only one split's. Sorted, so a
    sweep's rooms run in the same order on every machine."""
    paths = sorted(MEASURES_DIR.rglob("*.yaml"), key=lambda p: (p.parent.name, p.stem))
    return [p.stem for p in paths if split is None or measure_split(p) == split]
