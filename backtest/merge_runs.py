"""Merge the run folders of a cluster job array into one sweep (ADR-005 E3).

Each array task runs a block of measures x seeds in its own folder. This copies
every room into one folder, refuses a duplicate room whose content differs,
writes a complete sweep.json (refusing tasks that disagree on room size or
variant) and concatenates the abort logs. Afterwards
`forum sensitivity --resume <merged> --blind` writes behavior.md with no model
call; it also checks every room's setup stamp (model digest, Ollama version,
GPU, measure hash), so rooms from different platforms can't be merged unseen.

Usage: python -m backtest.merge_runs <merged run id> <task run id> [<task run id> ...]
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from backtest.run import ABORT_LOG, RUNS_DIR, SWEEP_RECORD


class MergeError(ValueError):
    pass


def merge(dst_id: str, src_ids: list[str], runs_dir: Path | None = None) -> dict:
    runs = runs_dir or RUNS_DIR
    dst = runs / dst_id
    dst.mkdir(parents=True, exist_ok=True)
    measures: list[str] = []
    seeds: set[int] = set()
    settings: dict[str, object] = {}
    aborts: list[str] = []
    copied = 0
    for src_id in src_ids:
        src = runs / src_id
        record = json.loads((src / SWEEP_RECORD).read_text()) if (src / SWEEP_RECORD).exists() else {}
        for key in ("n_personas", "variant"):
            if key in record:
                if key in settings and settings[key] != record[key]:
                    raise MergeError(f"{src_id} has {key}={record[key]!r}, others {settings[key]!r}")
                settings[key] = record[key]
        measures += [m for m in record.get("measure_ids", []) if m not in measures]
        seeds |= set(record.get("seeds", []))
        for path in sorted(src.glob("*-seed*.*")):
            if path.suffix not in (".json", ".md"):
                continue
            target = dst / path.name
            if target.exists():
                if target.read_bytes() != path.read_bytes():
                    raise MergeError(f"{path.name} differs between {src_id} and an earlier task")
                continue
            shutil.copy2(path, target)
            copied += 1
        if (src / ABORT_LOG).exists():
            aborts += [f"[{src_id}] {line}" for line in (src / ABORT_LOG).read_text().splitlines() if line]
    record = {"measure_ids": measures, "seeds": sorted(seeds), **settings, "merged_from": src_ids}
    (dst / SWEEP_RECORD).write_text(json.dumps(record, indent=2))
    if aborts:
        (dst / ABORT_LOG).write_text("\n".join(aborts) + "\n")
    return {"rooms": copied, "measures": len(measures), "seeds": len(seeds), "aborts": len(aborts)}


def main(argv: list[str]) -> None:
    out = merge(argv[0], argv[1:])
    print(f"merged {out['rooms']} room files ({out['measures']} measures x {out['seeds']} seeds); "
          f"{out['aborts']} aborts logged. Next: forum sensitivity --resume {argv[0]} --blind")


if __name__ == "__main__":
    main(sys.argv[1:])
