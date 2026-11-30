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
IDS_FILE = Path(__file__).parent / "test_set" / "measure_ids_v04.csv"
SPLIT_FILE = Path(__file__).parent / "test_set" / "split_v04.txt"


# File names for measures whose designation doesn't reduce cleanly (and the 12
# ADR-004 files, which keep their names).
_ID_OVERRIDES = {
    ("KS", "Constitutional Amendment (HCR 5004)"): "ks_hcr5004",
    ("KS", "Constitutional Amendment (SCR 1611)"): "ks_scr1611",
    ("MN", "Constitutional Amendment (Permanent School Fund)"): "mn_ca_school_fund",
    ("NC", "Constitutional Amendment - Maximum Income Tax Rate of 3.5% (S.L. 2026-4)"): "nc_ca_income_tax_cap",
    ("NC", "Constitutional Amendment - Property Tax Levy Limit (S.L. 2026-5)"): "nc_ca_property_tax_limit",
    ("NC", "Constitutional Amendment - Require Photo ID for Voting (S.L. 2024-58)"): "nc_ca_photo_id",
    ("ND", "Constitutional Measure No. 1 (HCR 3003)"): "nd_cm1",
    ("ND", "Initiated Constitutional Measure No. 2"): "nd_icm2",
    ("CO", "Proposition NN"): "co_prop_nn",
    ("MI", "Proposal 2026-1"): "mi_proposal1",
    ("MI", "Proposal 2026-2"): "mi_proposal2",
    ("MT", "CI-132"): "mt_ci132",
    ("MT", "CI-133"): "mt_ci133",
    ("MT", "I-194"): "mt_i194",
    ("WA", "Initiative Measure IL26-001"): "wa_il26_001",
    ("WA", "Initiative Measure IL26-638"): "wa_il26_638",
    ("WA", "Initiative Measure IP26-645"): "wa_ip26_645",
    ("WY", "Initiative Proposition No. 1"): "wy_ip1",
    ("NM", "Bond Question 1"): "nm_bq1",
    ("NM", "Bond Question 2"): "nm_bq2",
    ("NM", "Bond Question 3"): "nm_bq3",
    ("VT", "Proposal 3"): "vt_proposal3",
    ("VT", "Proposal 4"): "vt_proposal4",
    ("OH", "State Issue 3"): "oh_issue3",
    ("ID", "HJR 4"): "id_hjr4",
    ("ID", "HJR 6"): "id_hjr6",
}
_PREFIXES = [(r"Constitutional Amendment", "ca"), (r"Statewide Amendment", "a"), (r"Amendment No\.?", "a"),
             (r"Amendment", "a"), (r"Proposition", "prop"), (r"Question No\.?", "q"), (r"Question", "q"),
             (r"Issue No\.?", "issue"), (r"Issue", "issue"), (r"Initiative Measure No\.?", "im"),
             (r"Initiative Measure", "im"), (r"Ballot Measure No\.?", "bm"), (r"Public Question", "pq"),
             (r"State Question", "sq"), (r"Measure", "m")]


def measure_id_for(state: str, designation: str) -> str:
    """The measure file's name: state + short designation (ca_prop38, sd_ca_i, wa_il26_001)."""
    import re
    key = (state.strip().upper(), designation.strip())
    if key in _ID_OVERRIDES:
        return _ID_OVERRIDES[key]
    d = re.sub(r"\(.*?\)", "", key[1]).strip()
    for pat, short in _PREFIXES:
        m = re.match(rf"^{pat}\s*(.*)$", d)
        if m:
            rest = re.sub(r"[^a-z0-9]+", "_", m.group(1).lower()).strip("_")
            d = f"{short}{rest}" if rest.isdigit() else f"{short}_{rest}"
            break
    else:
        d = re.sub(r"[^a-z0-9]+", "_", d.lower()).strip("_")
    return f"{key[0].lower()}_{d}"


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


def write_ids(rows: list[dict], parts: dict[str, list[dict]], path: Path = IDS_FILE) -> None:
    """The frozen measure-id table: state, designation, measure_id, split."""
    role = {_key(r): ("test" if name == "test" else "dev") for name, rs in parts.items() for r in rs}
    ids = sorted((r["state"], r["designation"], measure_id_for(r["state"], r["designation"]), role[_key(r)])
                 for r in rows)
    if len({i[2] for i in ids}) != len(ids):
        raise ValueError("measure ids are not unique")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["state", "designation", "measure_id", "split"])
        w.writerows(ids)


def main(path: str = str(ELIGIBLE), out: str = str(SPLIT_FILE)) -> None:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    parts = split(rows)
    text = render(parts)
    Path(out).write_text(text + "\n")
    write_ids(rows, parts)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
