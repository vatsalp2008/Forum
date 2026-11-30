"""Draw the sealed v0.3 test set by the pre-registered rule (docs/adr/0004, §A1).

Input: a CSV of every eligible measure (statewide, decided 2026-07-01 to
2026-11-28, with an official results page), with columns state, designation,
type and description. Type is one of the ADR's categories: the citizen-initiated
ones are "citizen initiated statute", "citizen initiated constitutional
amendment", "initiative to legislature" and "veto referendum"; everything else
is a legislative referral (bonds included).

The draw: sort each group by (state, designation); take 8 citizen-initiated
measures with random.Random(20261103).sample, or all of them if 8 or fewer;
fill the remaining places up to 12 from the referrals with
random.Random(20261104).sample. Nothing else enters: no topic, state or
difficulty filter.

Usage: python -m backtest.select_test_set eligible.csv
"""

from __future__ import annotations

import csv
import random
import sys

TEST_SET_SIZE = 12
CITIZEN_PLACES = 8
CITIZEN_SEED = 20261103
REFERRAL_SEED = 20261104
CITIZEN_TYPES = {
    "citizen initiated statute",
    "citizen initiated constitutional amendment",
    "initiative to legislature",
    "veto referendum",
}


def _key(row: dict) -> tuple[str, str]:
    return (row["state"].strip().upper(), row["designation"].strip())


def draw(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(citizen-initiated draws, referral draws), each in sorted order."""
    citizen = sorted((r for r in rows if r["type"].strip().lower() in CITIZEN_TYPES), key=_key)
    referral = sorted((r for r in rows if r["type"].strip().lower() not in CITIZEN_TYPES),
                      key=_key)
    if len(citizen) <= CITIZEN_PLACES:
        picked_citizen = citizen
    else:
        picked_citizen = sorted(random.Random(CITIZEN_SEED).sample(citizen, CITIZEN_PLACES),
                                key=_key)
    places = min(TEST_SET_SIZE - len(picked_citizen), len(referral))
    picked_referral = sorted(random.Random(REFERRAL_SEED).sample(referral, places), key=_key)
    return picked_citizen, picked_referral


def main(path: str) -> None:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    citizen, referral = draw(rows)
    n_cit = sum(r["type"].strip().lower() in CITIZEN_TYPES for r in rows)
    print(f"Eligible: {len(rows)} ({n_cit} citizen-initiated, {len(rows) - n_cit} referrals)")
    print(f"Drawn: {len(citizen)} citizen-initiated + {len(referral)} referrals")
    for r in citizen + referral:
        print(f"  {r['state']} | {r['designation']} | {r['type']} | {r['description']}")


if __name__ == "__main__":
    main(sys.argv[1])
