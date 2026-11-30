"""Split a set of measures into job-array blocks that each fit in one job.

Each output line is a comma-separated list of measure ids for one array task
(the line number is the task id, from 0). A task runs every seed of its
measures, so a block holds at most floor(hours * 60 / (minutes_per_room x seeds))
measures. Use the per-room time the smoke test printed.

Usage: python hpc/make_shards.py <split: dev|test> <out.txt> --minutes-per-room 2.0 [--seeds 10] [--hours 7]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtest.measure_loader import list_measures, load_measure  # noqa: E402


def blocks(mids: list[str], minutes_per_room: float, seeds: int, hours: float) -> list[list[str]]:
    per_task = max(1, math.floor(hours * 60 / (minutes_per_room * seeds)))
    return [mids[i:i + per_task] for i in range(0, len(mids), per_task)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "test"])
    ap.add_argument("out")
    ap.add_argument("--minutes-per-room", type=float, required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--hours", type=float, default=7.0)
    args = ap.parse_args()
    mids = [m for m in list_measures(args.split) if load_measure(m).year == 2026]
    out = blocks(mids, args.minutes_per_room, args.seeds, args.hours)
    Path(args.out).write_text("\n".join(",".join(b) for b in out) + "\n")
    print(f"{len(mids)} measures in {len(out)} tasks of up to {len(out[0])} measures: "
          f"submit with --array=0-{len(out) - 1}%4")


if __name__ == "__main__":
    main()
