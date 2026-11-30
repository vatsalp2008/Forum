"""Load measure YAMLs into MeasureSpec + ground-truth records."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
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
    # ADR-005: "citizen" or "referral" (the type groups of backtest/select_test_set.py),
    # the eligible list's exact type and designation, and the legal pass threshold.
    measure_type: str | None = None
    type_group: str | None = None
    designation: str | None = None
    pass_threshold: dict = field(default_factory=dict)


def read_measure_yaml(path: Path) -> dict:
    """A measure file as a dict. YAML 1.1 reads the bare keys `yes:` and `no:`
    (legislative votes) as the booleans True and False; they are turned back
    into "yes" and "no" so votes render and the file's hash can sort its keys."""
    def fix(obj):
        if isinstance(obj, dict):
            return {({True: "yes", False: "no"}.get(k, k) if isinstance(k, bool) else k): fix(v)
                    for k, v in obj.items()}
        if isinstance(obj, list):
            return [fix(v) for v in obj]
        return obj
    return fix(yaml.safe_load(path.read_text()) or {})


# Keys that hold a recorded result. They are left out of a measure's hash, so
# recording a result never makes a finished room look stale (ADR-005 E2).
RESULT_KEYS = ("ground_truth", "result_source", "segment_results")


def measure_hash(measure_id: str, missing_ok: bool = False) -> str | None:
    """sha256 of everything in a measure file except its recorded result.
    With missing_ok, a measure that has no file (a test double) gives None."""
    try:
        path = _measure_path(measure_id)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    data = read_measure_yaml(path)
    content = {k: v for k, v in data.items() if k not in RESULT_KEYS}
    return hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()


def _measure_path(measure_id: str) -> Path:
    candidates = list(MEASURES_DIR.rglob(f"{measure_id.replace('wa_', '')}.yaml"))
    if not candidates:
        candidates = list(MEASURES_DIR.rglob(f"{measure_id}.yaml"))
    if not candidates:
        raise FileNotFoundError(f"Measure {measure_id} not found under {MEASURES_DIR}")
    return candidates[0]


def _ground_truth(measure_id: str, block: dict | None, require_passed: bool = False) -> GroundTruth:
    if not block or block.get("yes_pct") is None:
        return GroundTruth(measure_id, None, None, None, {})
    yes = float(block["yes_pct"])
    if not math.isfinite(yes) or not 0.0 <= yes <= 100.0:
        raise ValueError(f"{measure_id}: ground_truth.yes_pct must be in [0, 100], got {yes!r}")
    no = float(block.get("no_pct", 100.0 - yes))
    if require_passed and "passed" not in block:
        # Thresholds differ (55% in Colorado, 60% in Florida, all ballots cast in
        # Minnesota), so a v0.4 result must state the declared outcome (ADR-005 A3).
        raise ValueError(f"{measure_id}: ground_truth.passed must be recorded, not inferred")
    return GroundTruth(measure_id, yes, no, bool(block.get("passed", yes > 50.0)), {})


def load_measure(measure_id: str) -> LoadedMeasure:
    data = read_measure_yaml(_measure_path(measure_id))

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
        identity=str(data.get("identity", "redacted")),
        state=data.get("state"),
        designation=data.get("designation"),
        election_date=(str(data["election_date"]) if data.get("election_date") else None),
        packet=data.get("packet"),
        cues=data.get("cues"),
    )
    if spec.identity not in ("redacted", "open"):
        raise ValueError(f"{spec.measure_id}: identity must be redacted or open, got {spec.identity!r}")
    gt = _ground_truth(spec.measure_id, data.get("ground_truth"), require_passed=spec.identity == "open")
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
        measure_type=data.get("type"),
        type_group=_type_group(data.get("type")),
        designation=data.get("designation"),
        pass_threshold=dict(data.get("pass_threshold") or {}),
    )


def _type_group(measure_type: str | None) -> str | None:
    if not measure_type:
        return None
    from backtest.select_test_set import CITIZEN_TYPES
    return "citizen" if measure_type.strip().lower() in CITIZEN_TYPES else "referral"


def measure_split(path: Path) -> str:
    with path.open("r") as f:
        return (yaml.safe_load(f) or {}).get("split", "dev")


def list_measures(split: str | None = None) -> list[str]:
    """Measure ids (file stems), optionally only one split's. Sorted, so a
    sweep's rooms run in the same order on every machine."""
    paths = sorted(MEASURES_DIR.rglob("*.yaml"), key=lambda p: (p.parent.name, p.stem))
    return [p.stem for p in paths if split is None or measure_split(p) == split]
