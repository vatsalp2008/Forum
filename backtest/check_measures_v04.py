"""Check the 2026 measure files against the v0.4 rules (docs/measure_schema_v04.md,
ADR-005 A3 and B3).

Run: python -m backtest.check_measures_v04 [measure_id ...]
Prints one line per 2026 measure file and the problems found; exits 1 if any.
A test measure may not carry a result; a development measure may, once results
are recorded under ADR-005 A4, but no shown text may ever describe an outcome.
"""

from __future__ import annotations

import csv
import re
import sys

from backtest.measure_loader import MEASURES_DIR, read_measure_yaml
from backtest.select_test_set import CITIZEN_TYPES
from backtest.split_v04 import ELIGIBLE, SPLIT_FILE
from forum.redaction import _ID_WORDS

CUTOFF = "2026-11-02"
YEAR = re.compile(r"\b(19|20)\d{2}\b")
# The ADR-004 list for the redacted layer, which also bans endorsements.
OUTCOME_REDACTED = re.compile(
    r"\b(approved|rejected|passed|failed|defeated|adopted by voters|poll(s|ed|ing)?|"
    r"endorse[sd]?|endorsement|landslide|margin|percent of (the )?vote|won|lost)\b", re.I)
# The open layer may name supporters and the legislature's vote, never the electorate's.
OUTCOME_OPEN = re.compile(
    r"\bvoters\s+(approved|rejected|passed|defeated|adopted|turned down)\b"
    r"|\b(approved|rejected|defeated|adopted|turned down)\s+by\s+(the\s+)?(voters|electorate)\b"
    r"|\b(passed|failed)\s+(at\s+the\s+polls|by\s+voters|with\s+\d)"
    # "election results" alone is not outcome language: election-administration measures
    # (32 in the pool) use it routinely ("faster election results"). A leaked result still
    # trips the vote-share, vote-count and "passed with" patterns.
    r"|\d+(\.\d+)?\s*%\s*(of\s+(the\s+)?(votes?|voters|ballots)|yes\b|no\b)"
    r"|\b(yes|no)\s+votes?\s*[:=]?\s*\d[\d,]{2,}", re.I)
CONDITIONAL = re.compile(r"\b(if|unless|when|once|until|upon)\b[^.;]*$", re.I)
PAST_YEAR = re.compile(r"\W*(?:\w+\W+){0,2}?(?:in|of)\s+((?:19|20)\d{2})\b", re.I)
RESULTS_URL = re.compile(r"results|returns|canvass|\benr\.|/enr/", re.I)
WAYBACK = re.compile(r"web\.archive\.org/web/(\d{8})")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LIMITS = {"summary": 250, "fiscal_note": 150}
ARG_LIMIT = 120


def _eligible() -> dict[tuple[str, str], dict]:
    with open(ELIGIBLE, newline="") as f:
        return {(r["state"].strip().upper(), r["designation"].strip()): r for r in csv.DictReader(f)}


def _splits() -> dict[tuple[str, str], str]:
    out, section = {}, None
    for line in SPLIT_FILE.read_text().splitlines():
        if line.startswith("## "):
            section = "test" if line.startswith("## Test") else "dev"
        elif line.startswith("  ") and section:
            st, des = (p.strip() for p in line.split("|")[:2])
            out[(st, des)] = section
    return out


def _words(text) -> int:
    return len(str(text or "").split())


def _scan(texts: list[str], pattern: re.Pattern, label: str, past_ok: bool = False) -> list[str]:
    """Matches of `pattern`. With past_ok, a match followed within a few words by
    an earlier year ("approved by voters in 2014") is history about another
    measure, which official text may carry verbatim, and is not counted."""
    hits = set()
    for t in texts:
        for m in pattern.finditer(t or ""):
            after = PAST_YEAR.match((t or "")[m.end():m.end() + 24])
            if past_ok and after and int(after.group(1)) < 2026:
                continue
            # "if approved by the voters, this takes effect ...": a condition, not an outcome.
            if past_ok and CONDITIONAL.search((t or "")[max(0, m.start() - 24):m.start()]):
                continue
            hits.add(m.group(0))
    return [f"{label}: {sorted(hits)[:3]}"] if hits else []


def check(d: dict, eligible: dict, splits: dict) -> list[str]:
    problems: list[str] = []
    key = (str(d.get("state", "")).upper(), str(d.get("designation", "")).strip())
    row = eligible.get(key)
    if row is None:
        return [f"designation {key} is not in the eligible list"]
    if d.get("identity") != "open":
        problems.append("identity is not open")
    if d.get("split") != splits.get(key):
        problems.append(f"split {d.get('split')!r}, expected {splits.get(key)!r}")
    if str(d.get("election_date", "")) != row["election_date"]:
        problems.append(f"election_date {d.get('election_date')!r}, expected {row['election_date']!r}")
    import datetime
    cutoff = (datetime.date.fromisoformat(row["election_date"]) - datetime.timedelta(days=1)).isoformat()
    if d.get("type") != row["type"]:
        problems.append(f"type {d.get('type')!r}, expected {row['type']!r}")
    if d.get("topic") != row["topic"]:
        problems.append(f"topic {d.get('topic')!r}, expected {row['topic']!r}")
    if d.get("split") == "test" and (d.get("ground_truth") or d.get("result_source")):
        problems.append("a test measure carries a result")

    thr = d.get("pass_threshold") or {}
    if not thr.get("rule") or not thr.get("source") or "share" not in thr:
        problems.append("pass_threshold needs rule, share and source")

    # Redacted layer (ADR-004 rules).
    framing, briefing = str(d.get("framing", "")), str(d.get("briefing", ""))
    pro, con = d.get("pro_arguments") or [], d.get("con_arguments") or []
    if not framing.strip().endswith("Should the policy be enacted?"):
        problems.append("framing does not end with the question")
    if len(pro) != 3 or len(con) != 3:
        problems.append(f"{len(pro)} pro / {len(con)} con arguments")
    elif not 0.7 <= sum(map(len, pro)) / max(1, sum(map(len, con))) <= 1.4:
        problems.append("pro/con length ratio outside 0.7-1.4")
    if not 100 <= _words(briefing) <= 240:
        problems.append(f"briefing has {_words(briefing)} words")
    redacted = [framing, briefing, *map(str, pro), *map(str, con), *map(str, d.get("briefing_sources") or [])]
    problems += _scan(redacted, YEAR, "redacted layer has a year")
    problems += _scan(redacted, _ID_WORDS, "redacted layer has a ballot identifier")
    problems += _scan(redacted, OUTCOME_REDACTED, "redacted layer has an outcome or endorsement word")
    designation = key[1]
    for token in {designation, designation.split()[-1]}:
        if len(token) >= 4 and any(token.lower() in t.lower() for t in redacted):
            problems.append(f"redacted layer names the designation {token!r}")

    # Open layer.
    packet, cues = d.get("packet") or {}, d.get("cues") or {}
    if not str(packet.get("ballot_question") or "").strip():
        problems.append("packet.ballot_question missing")
    for field, limit in LIMITS.items():
        if _words(packet.get(field)) > limit:
            problems.append(f"packet.{field} over {limit} words")
    if not str(packet.get("summary") or "").strip():
        problems.append("packet.summary missing")
    for side in ("arguments_for", "arguments_against"):
        args = packet.get(side)
        if args is not None and any(_words(a) > ARG_LIMIT for a in args):
            problems.append(f"packet.{side} has an argument over {ARG_LIMIT} words")
    if (packet.get("arguments_for") is None) != (packet.get("arguments_against") is None):
        problems.append("official arguments given for one side only")
    for side in ("supporters", "opponents"):
        if not isinstance(cues.get(side), list):
            problems.append(f"cues.{side} must be a list (empty if none found)")
    provenance = d.get("packet_provenance") or []
    is_referral = row["type"].strip().lower() not in CITIZEN_TYPES
    vote = cues.get("legislative_vote")
    if is_referral and not vote and not any("legislative vote" in str(p.get("what", "")).lower()
                                            for p in provenance):
        problems.append("referral without a legislative vote or a note saying why")
    shown_open = [str(packet.get(k) or "") for k in ("ballot_title", "ballot_question", "summary",
                                                     "fiscal_note")]
    shown_open += [str(a) for side in ("arguments_for", "arguments_against") for a in (packet.get(side) or [])]
    shown_open += [str(x) for side in ("supporters", "opponents") for x in (cues.get(side) or [])]
    shown_open += [str(v.get("by_party") or "") for v in (vote or []) if isinstance(v, dict)]
    for v in vote or []:
        if not isinstance(v, dict) or v.get("yes") is None or v.get("no") is None:
            problems.append(f"legislative vote entry needs yes and no counts: {v}")
    allow = [str(a) for a in (d.get("checker_allow") or [])]
    if len(allow) > 5 or any(len(a) < 12 for a in allow):
        problems.append("checker_allow takes at most 5 phrases of 12+ characters")
    for a in allow:
        if not any(a in s for s in shown_open):
            problems.append(f"checker_allow phrase not in the open layer: {a!r}")
    scanned = [s for s in shown_open]
    for a in allow:                     # an official name that contains outcome words
        scanned = [s.replace(a, " ") for s in scanned]
    problems += _scan(scanned, OUTCOME_OPEN, "open layer has outcome language", past_ok=True)

    # Sources: published or captured before election day, and never a results page.
    if not provenance:
        problems.append("packet_provenance missing")
    for p in provenance:
        url, date = str(p.get("url") or ""), str(p.get("date") or "")
        if not url or not DATE.match(date):
            problems.append(f"source {p.get('what')!r} needs a url and a YYYY-MM-DD date")
            continue
        if date > cutoff:
            problems.append(f"source {p.get('what')!r} dated {date}, after {cutoff}")
        m = WAYBACK.search(url)
        if m and m.group(1) > cutoff.replace("-", ""):
            problems.append(f"archive capture {m.group(1)} is after {cutoff}")
        if RESULTS_URL.search(url.split("web.archive.org/web/")[-1]):
            problems.append(f"source {p.get('what')!r} looks like a results page")
    return problems


def main(argv: list[str]) -> int:
    eligible, splits = _eligible(), _splits()
    wanted = set(argv)
    bad = n = 0
    for path in sorted(MEASURES_DIR.rglob("*.yaml")):
        d = read_measure_yaml(path)
        if d.get("year") != 2026 or (wanted and path.stem not in wanted):
            continue
        n += 1
        problems = check(d, eligible, splits)
        bad += bool(problems)
        print(f"{path.stem}: {'ok' if not problems else '; '.join(problems)}")
    print(f"{n} files checked, {bad} with problems")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
