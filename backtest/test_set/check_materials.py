"""Mechanical checks on the sealed test measures' materials (ADR-004 A2).

Run: python backtest/test_set/check_materials.py
Prints one line per test measure and the problems found, if any.
"""

import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backtest.measure_loader import MEASURES_DIR  # noqa: E402
from forum.redaction import _ID_WORDS  # noqa: E402

OUTCOME = re.compile(r"\b(approved|rejected|passed|failed|defeated|adopted by voters|poll(s|ed|ing)?|"
                     r"endorse[sd]?|endorsement|landslide|margin|percent of (the )?vote|won|lost)\b", re.I)
YEAR = re.compile(r"\b(19|20)\d{2}\b")


def check(path: Path) -> list[str]:
    d = yaml.safe_load(path.read_text())
    problems = []
    if d.get("split") != "test":
        problems.append("split is not test")
    if d.get("ground_truth"):
        problems.append("ground_truth present (results must stay sealed)")
    if not d["framing"].strip().endswith("Should the policy be enacted?"):
        problems.append("framing does not end with the question")
    pro, con = d.get("pro_arguments", []), d.get("con_arguments", [])
    if len(pro) != 3 or len(con) != 3:
        problems.append(f"{len(pro)} pro / {len(con)} con arguments")
    ratio = sum(map(len, pro)) / max(1, sum(map(len, con)))
    if not 0.7 <= ratio <= 1.4:
        problems.append(f"pro/con length ratio {ratio:.2f}")
    words = len(d["briefing"].split())
    if not 100 <= words <= 240:
        problems.append(f"briefing has {words} words")
    shown = "\n".join([d["framing"], d["briefing"], *pro, *con])
    head = d["title"].split(" — ")[0]
    designation = head.split(" ", 1)[1] if " " in head else head
    for pattern, label in ((YEAR, "a year"), (_ID_WORDS, "a ballot identifier"), (OUTCOME, "an outcome word")):
        m = pattern.search(shown)
        if m:
            problems.append(f"{label}: {m.group(0)!r}")
    for token in {designation, designation.split()[-1]}:
        if len(token) >= 4 and token.lower() in shown.lower():
            problems.append(f"designation {token!r}")
    return problems


def main() -> int:
    bad = 0
    for path in sorted(MEASURES_DIR.rglob("*.yaml")):
        if yaml.safe_load(path.read_text()).get("split") != "test":
            continue
        problems = check(path)
        bad += bool(problems)
        print(f"{path.stem}: {'ok' if not problems else '; '.join(problems)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
