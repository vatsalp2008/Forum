"""Draw the v0.4 development and test splits by the pre-registered rule
(docs/adr/0005-v0.4-preregistration.md, A2).

The pool is the ADR-004 eligible list, minus the 12 measures ADR-004 drew (now
spent) and the seen list (A1). Each type is sorted by (state, designation); 9
citizen-initiated measures are drawn with random.Random(20261130).sample and 21
referrals with random.Random(20261201).sample. Those 30 join development with
the spent and seen measures; every other measure is the sealed test set. No
topic, state or difficulty filter.

Usage: python -m backtest.split_v04 [eligible.csv] [output.txt]
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

from backtest.select_test_set import CITIZEN_TYPES, _key
from backtest.select_test_set import draw as draw_v03

DEV_CITIZEN_PLACES = 9
DEV_REFERRAL_PLACES = 21
DEV_CITIZEN_SEED = 20261130
DEV_REFERRAL_SEED = 20261201
# A1: untouched measures the analyst may have been exposed to (ADR-005).
SEEN = frozenset({("CA", "Proposition 40"), ("CO", "Proposition NN")})

ELIGIBLE = Path(__file__).parent / "test_set" / "eligible_2026.csv"
SPLIT_FILE = Path(__file__).parent / "test_set" / "split_v04.txt"


def is_citizen(row: dict) -> bool:
    return row["type"].strip().lower() in CITIZEN_TYPES


def spent(rows: list[dict]) -> set[tuple[str, str]]:
    """The 12 measures ADR-004 drew, recomputed by its own rule."""
    citizen, referral = draw_v03(rows)
    return {_key(r) for r in citizen + referral}


def split(rows: list[dict], seen: frozenset = SEEN) -> dict[str, list[dict]]:
    """{"spent", "seen", "dev_fresh", "test"}, each sorted by (state, designation)."""
    used = spent(rows)
    keys = {_key(r) for r in rows}
    missing = set(seen) - keys
    if missing:
        raise ValueError(f"seen measures not in the eligible list: {sorted(missing)}")
    pool = [r for r in rows if _key(r) not in used and _key(r) not in seen]
    citizen = sorted((r for r in pool if is_citizen(r)), key=_key)
    referral = sorted((r for r in pool if not is_citizen(r)), key=_key)
    dev = (random.Random(DEV_CITIZEN_SEED).sample(citizen, min(DEV_CITIZEN_PLACES, len(citizen)))
           + random.Random(DEV_REFERRAL_SEED).sample(referral,
                                                    min(DEV_REFERRAL_PLACES, len(referral))))
    dev_keys = {_key(r) for r in dev}
    return {
        "spent": sorted((r for r in rows if _key(r) in used), key=_key),
        "seen": sorted((r for r in rows if _key(r) in seen), key=_key),
        "dev_fresh": sorted(dev, key=_key),
        "test": sorted((r for r in pool if _key(r) not in dev_keys), key=_key),
    }


def render(parts: dict[str, list[dict]]) -> str:
    def block(title: str, rows: list[dict]) -> list[str]:
        n_cit = sum(is_citizen(r) for r in rows)
        out = [f"## {title}: {len(rows)} ({n_cit} citizen-initiated, {len(rows) - n_cit} referrals)"]
        out += [f"  {r['state']} | {r['designation']} | {r['type']} | {r['topic']}" for r in rows]
        return out + [""]

    lines = ["# v0.4 split (ADR-005 A2)", ""]
    lines += block("Development: spent (ADR-004 test set)", parts["spent"])
    lines += block("Development: seen list (A1)", parts["seen"])
    lines += block("Development: fresh draw", parts["dev_fresh"])
    lines += block("Test (sealed)", parts["test"])
    return "\n".join(lines)


def main(path: str = str(ELIGIBLE), out: str = str(SPLIT_FILE)) -> None:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    text = render(split(rows))
    Path(out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
