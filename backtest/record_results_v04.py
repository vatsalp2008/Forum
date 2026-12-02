"""Compare two independent result passes and record agreed results (ADR-005 A4).

Each pass is one or more JSON files written by a recorder:
  {"pass": "A", "measures": {"<measure_id>": {"yes_votes": int, "no_votes": int,
   "yes_pct": float, "no_pct": float, "passed": bool, "certified": bool,
   "certified_date": str|null, "count_as_of": str, "source": str,
   "source_url": str, "retrieved": str, "notes": str}}, ...}

A measure is recorded only when both passes report the same yes and no counts
and the same declared outcome. Results go into `ground_truth` and the source
into `result_source`, both excluded from the measure hash, so recording a
result never changes a room's setup stamp.

  python -m backtest.record_results_v04 compare <passA.json>... -- <passB.json>...
  python -m backtest.record_results_v04 write   <passA.json>... -- <passB.json>... --split dev
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from backtest.measure_loader import _measure_path

SPLIT_FILE = Path(__file__).resolve().parent / "test_set" / "measure_ids_v04.csv"


def load_pass(paths: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in paths:
        for mid, rec in json.loads(Path(p).read_text()).get("measures", {}).items():
            if mid in out:
                raise ValueError(f"{mid} appears twice in one pass")
            out[mid] = rec
    return out


def compare(a: dict[str, dict], b: dict[str, dict]) -> tuple[dict[str, dict], dict[str, str]]:
    agreed, problems = {}, {}
    for mid in sorted(set(a) | set(b)):
        if mid not in a or mid not in b:
            problems[mid] = "recorded in one pass only"
            continue
        ra, rb = a[mid], b[mid]
        if ra.get("passed") is None or rb.get("passed") is None:
            problems[mid] = "outcome not declared yet (passed is null); not recorded"
            continue
        diffs = [k for k in ("yes_votes", "no_votes", "passed") if ra.get(k) != rb.get(k)]
        if diffs:
            problems[mid] = "passes differ on " + ", ".join(
                f"{k} (A {ra.get(k)!r}, B {rb.get(k)!r})" for k in diffs)
            continue
        both_certified = bool(ra.get("certified")) and bool(rb.get("certified"))   # conservative
        agreed[mid] = dict(ra, certified=both_certified,
                           certified_date=ra.get("certified_date") if both_certified else None)
    return agreed, problems


def ground_truth_block(rec: dict) -> dict:
    yes, no = int(rec["yes_votes"]), int(rec["no_votes"])
    return {"yes_pct": round(100.0 * yes / (yes + no), 2), "no_pct": round(100.0 * no / (yes + no), 2),
            "passed": bool(rec["passed"]), "yes_votes": yes, "no_votes": no,
            "certified": bool(rec.get("certified")), "certified_date": rec.get("certified_date"),
            "count_as_of": rec.get("count_as_of")}


def split_ids(split: str) -> set[str]:
    import csv
    return {r["measure_id"] for r in csv.DictReader(SPLIT_FILE.open()) if r["split"] == split}


def write(agreed: dict[str, dict], split: str, recorded: str) -> list[str]:
    """Append ground_truth and result_source to each agreed measure of the split."""
    import yaml
    allowed, written = split_ids(split), []
    for mid, rec in agreed.items():
        if mid not in allowed:
            raise ValueError(f"{mid} is not a {split} measure; refusing to record it")
        path = _measure_path(mid)
        text = path.read_text()
        if "\nground_truth:" in text or text.startswith("ground_truth:"):
            text = _drop_result_blocks(text)
        block = {"ground_truth": ground_truth_block(rec),
                 "result_source": {"source": rec.get("source"), "url": rec.get("source_url"),
                                   "retrieved": rec.get("retrieved"), "recorded": recorded,
                                   "passes": "two independent passes agreed (ADR-005 A4)",
                                   "notes": rec.get("notes") or ""}}
        path.write_text(text.rstrip("\n") + "\n" + yaml.safe_dump(block, sort_keys=False, allow_unicode=True))
        written.append(mid)
    return written


def _drop_result_blocks(text: str) -> str:
    """Remove existing top-level ground_truth / result_source blocks (re-recording)."""
    out, skip = [], False
    for line in text.splitlines(keepends=True):
        top = line[:1] not in (" ", "\t", "-", "\n", "#") and ":" in line
        if top:
            skip = line.split(":", 1)[0] in ("ground_truth", "result_source")
        if not skip:
            out.append(line)
    return "".join(out)


def main(argv: list[str]) -> None:
    mode, rest = argv[0], argv[1:]
    split = "dev"
    if "--split" in rest:
        i = rest.index("--split")
        split = rest[i + 1]
        rest = rest[:i] + rest[i + 2:]
    sep = rest.index("--")
    a, b = load_pass(rest[:sep]), load_pass(rest[sep + 1:])
    agreed, problems = compare(a, b)
    print(f"{len(agreed)} agreed, {len(problems)} to resolve")
    for mid, why in problems.items():
        print(f"  {mid}: {why}")
    if mode == "write":
        import datetime
        done = write(agreed, split, datetime.date.today().isoformat())
        print(f"recorded {len(done)} {split} results")


if __name__ == "__main__":
    main(sys.argv[1:])
