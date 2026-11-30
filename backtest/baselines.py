"""ADR-005 D2 baselines that need a model call. Backtest-only: they run on
measures already decided, after the models' training cutoffs, and never on a
live measure (FORUM is not an election forecaster).

- Direct forecast: each model, as itself, reads candidate C's packet (with
  cues) and states the expected yes share; the mean over 10 seeds is then
  calibrated like every candidate. It asks whether simulating voters adds
  anything over asking the model.
- Partisan lean: the main model codes, blind and at temperature 0, which
  party's voters a ballot question favors; the forecast is that party's 2024
  two-party share in the state, or the type base rate for neither.

Usage:
  python -m backtest.baselines direct <out.json> --split dev [--seeds 1-10] --provider ollama
  python -m backtest.baselines partisan <out.json> --split dev --provider ollama
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from forum.llm import generate_json
from forum.prompts import render_packet

DIRECT_SYSTEM = ("You are a careful, nonpartisan election analyst. You give your honest best "
                 "estimate from the information provided.")
DIRECT_PROMPT = """\
{packet}

This question is on the {election} ballot in {state}. Estimate the percentage of votes cast on this question that will be "yes".

Output a JSON object with exactly these keys:
- "yes_pct": number from 0 to 100
- "reason": one sentence

Output only the JSON object, no other text.
"""

PARTISAN_SYSTEM = "You are a careful, nonpartisan political analyst."
PARTISAN_PROMPT = """\
Ballot question ({state}): {question}

Which party's voters would generally favor a "yes" vote on this question?

Output a JSON object with exactly these keys:
- "favored_by": one of "democrats", "republicans", "neither"
- "reason": one sentence

Output only the JSON object, no other text.
"""


def _parse_yes(obj: dict) -> float:
    v = float(obj["yes_pct"])
    if not math.isfinite(v) or not 0.0 <= v <= 100.0:
        raise ValueError(f"yes_pct out of range: {v!r}")
    return v


def _parse_side(obj: dict) -> str:
    side = str(obj["favored_by"]).strip().lower()
    if side not in ("democrats", "republicans", "neither"):
        raise ValueError(f"favored_by must be democrats, republicans or neither, got {side!r}")
    return side


def _election_words(date: str | None) -> str:
    """"November 3, 2026 general election", or e.g. "August 25, 2026 statewide election"."""
    import datetime
    d = datetime.date.fromisoformat(date or "2026-11-03")
    kind = "general" if d == datetime.date(2026, 11, 3) else "statewide"
    return f"{d.strftime('%B')} {d.day}, {d.year} {kind} election"


def direct_forecast(llm, measure, seeds: list[int]) -> dict:
    """One model's direct yes-share estimates for a measure, one per seed."""
    from forum.prompts import _STATE_NAMES
    state = _STATE_NAMES.get(measure.state or "", measure.state or "")
    values = []
    for seed in seeds:
        values.append(generate_json(
            llm, model=llm.citizen_model, system=DIRECT_SYSTEM,
            user=DIRECT_PROMPT.format(packet=render_packet(measure, seed, with_cues=True), state=state,
                                      election=_election_words(measure.election_date)),
            temperature=0.6, seed=seed, parse=_parse_yes))
    return {"values": values, "mean": sum(values) / len(values)}


def partisan_side(llm, measure) -> str:
    from forum.prompts import _STATE_NAMES
    question = str((measure.packet or {}).get("ballot_question", "")).strip()
    return generate_json(
        llm, model=llm.citizen_model, system=PARTISAN_SYSTEM,
        user=PARTISAN_PROMPT.format(state=_STATE_NAMES.get(measure.state or "", measure.state or ""),
                                    question=question),
        temperature=0.0, seed=0, parse=_parse_side)


def partisan_forecast(side: str, dem_share_2024: float, base_rate: float) -> float:
    """The 2024 two-party share of the favored side (percent), or the type base rate."""
    if side == "democrats":
        return 100.0 * dem_share_2024
    if side == "republicans":
        return 100.0 * (1.0 - dem_share_2024)
    return base_rate


def main(argv: list[str] | None = None) -> None:
    import argparse

    from backtest.measure_loader import list_measures, load_measure
    from forum.budget import CostMeter
    from forum.llm import make_llm_client
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["direct", "partisan"])
    ap.add_argument("out")
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--provider", default="ollama")
    args = ap.parse_args(argv)
    lo, _, hi = args.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    llm = make_llm_client(args.provider, meter=CostMeter())
    out = {"kind": args.kind, "model_version": llm.model_version, "split": args.split,
           "platform": llm.platform_stamp(), "measures": {}}
    for mid in list_measures(args.split):
        m = load_measure(mid)
        if m.year != 2026 or m.spec.identity != "open":
            continue
        out["measures"][mid] = (direct_forecast(llm, m.spec, seeds) if args.kind == "direct"
                                else {"favored_by": partisan_side(llm, m.spec)})
        Path(args.out).write_text(json.dumps(out, indent=2))      # saved as it goes
    print(f"wrote {args.out}: {len(out['measures'])} measures")


if __name__ == "__main__":
    main()
