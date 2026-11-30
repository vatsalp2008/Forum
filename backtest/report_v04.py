"""Run the ADR-005 analysis from finished run folders (no model call).

A config JSON names the run folders:
  {"candidates": {"R": {"qwen": "<run id>", "gemma": "<run id>"},
                  "P": {...}, "C": {...}},            # D reads C's rooms
   "baselines": {"direct": {"qwen": "<file>", "gemma": "<file>"}, "partisan": "<file>"}}

  python -m backtest.report_v04 dev <dev config> <choice.json>
      -> applies C4 and freezes the chosen candidate's calibrations (C2) in choice.json
  python -m backtest.report_v04 test <test config> <choice.json> <report.md>
      -> applies the frozen calibrations to the test set and writes D1-D2
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

from backtest import analysis_v04 as an
from backtest.measure_loader import load_measure
from backtest.run import RUNS_DIR

# Where each candidate's forecast sits in a room report (ADR-005 C1).
FIELDS = {"R": ("predicted_yes_pct_weighted", None), "P": ("baselines", "informed_vote_pct"),
          "C": ("baselines", "informed_vote_pct"), "D": ("predicted_yes_pct_weighted", None),
          "cold": ("baselines", "pre_vote_pct")}
ROOMS_OF = {"R": "R", "P": "P", "C": "C", "D": "C", "cold": "C"}


def pooled(run_id: str, candidate: str) -> dict[str, float]:
    """Measure id -> mean over the run's rooms of the candidate's forecast."""
    key, sub = FIELDS[candidate]
    values: dict[str, list[float]] = {}
    for path in sorted((RUNS_DIR / run_id).glob("*-seed*.json")):
        rep = json.loads(path.read_text())["report"]
        v = rep.get(key) if sub is None else (rep.get(key) or {}).get(sub)
        if v is not None:
            values.setdefault(rep["measure_id"], []).append(float(v))
    return {m: st.fmean(v) for m, v in values.items()}


def candidate_sets(config: dict, names=("R", "P", "C", "D")) -> dict[str, dict[str, dict[str, float]]]:
    runs = config["candidates"]
    return {name: {model: pooled(run_id, name) for model, run_id in runs[ROOMS_OF[name]].items()}
            for name in names if ROOMS_OF[name] in runs}


def measure_facts(mids) -> tuple[dict, dict, dict, dict, dict]:
    actual, group, passed, threshold, state = {}, {}, {}, {}, {}
    for m in mids:
        lm = load_measure(m)
        group[m], state[m] = lm.type_group or "referral", lm.state
        share = (lm.pass_threshold or {}).get("share")
        threshold[m] = float(share) if share is not None else an.COIN_FLIP
        if lm.ground_truth.recorded:
            actual[m], passed[m] = lm.ground_truth.yes_pct, bool(lm.ground_truth.passed)
    return actual, group, passed, threshold, state


def run_dev(config: dict) -> dict:
    cands = candidate_sets(config)
    mids = sorted(set.intersection(*(set(r) for c in cands.values() for r in c.values())))
    actual, group, *_ = measure_facts(mids)
    choice = an.choose(cands, actual, group)
    chosen = cands[choice.chosen]
    cals = {model: an.fit_calibration(raw, actual, group) for model, raw in chosen.items()}
    signed = []
    for held in mids:                                     # signed LOO residuals for D2 intervals
        train = {m: actual[m] for m in mids if m != held}
        cv = {mo: an.fit_calibration({m: raw[m] for m in train}, train, group) for mo, raw in chosen.items()}
        signed.append(actual[held] - an.candidate_forecast(chosen, cv, held, group[held]))
    direct = config.get("baselines", {}).get("direct", {})
    direct_cals = {}
    for model, path in direct.items():
        raw = {m: v["mean"] for m, v in json.loads(Path(path).read_text())["measures"].items()}
        direct_cals[model] = _cal_json(an.fit_calibration(raw, actual, group))
    return {"chosen": choice.chosen, "loo_mae": choice.loo_mae, "paired_se": choice.paired_se,
            "n_dev": len(mids), "calibrations": {m: _cal_json(c) for m, c in cals.items()},
            "type_base_rate": an.type_base_rate(actual, group), "loo_residuals": signed,
            "direct_calibrations": direct_cals}


def _cal_json(c: an.Calibration) -> dict:
    return {"a": c.a, "b": c.b}


def _cal(d: dict) -> an.Calibration:
    return an.Calibration(dict(d["a"]), float(d["b"]))


def run_test(config: dict, choice: dict) -> str:
    cands = candidate_sets(config)
    chosen = cands[choice["chosen"]]
    mids = sorted(set.intersection(*(set(r) for r in chosen.values())))
    actual, group, passed, threshold, state = measure_facts(mids)
    if set(actual) != set(mids):
        raise RuntimeError(f"results missing for {sorted(set(mids) - set(actual))}; record them first")
    cals = {m: _cal(c) for m, c in choice["calibrations"].items()}
    head = {m: an.candidate_forecast(chosen, cals, m, group[m]) for m in mids}
    base = {m: choice["type_base_rate"].get(group[m], an.COIN_FLIP) for m in mids}
    comps = {"type base rate (primary, D1)": base, "coin flip": dict.fromkeys(mids, an.COIN_FLIP)}
    direct = config.get("baselines", {}).get("direct", {})
    if direct:
        raw = {model: {m: v["mean"] for m, v in json.loads(Path(p).read_text())["measures"].items()}
               for model, p in direct.items()}
        dcals = {model: _cal(c) for model, c in choice["direct_calibrations"].items()}
        comps["direct LLM forecast"] = {m: an.candidate_forecast(raw, dcals, m, group[m]) for m in mids}
    part = config.get("baselines", {}).get("partisan")
    if part:
        from personas.ces_loader import pres_2024_dem_share
        sides = json.loads(Path(part).read_text())["measures"]
        dem = pres_2024_dem_share()
        from backtest.baselines import partisan_forecast
        comps["partisan lean"] = {m: partisan_forecast(sides[m]["favored_by"], dem[state[m]], base[m])
                                  for m in mids}
    lines = ["# ADR-005 test-set result", "",
             f"Chosen candidate (C4): **{choice['chosen']}**; {len(mids)} test measures; calibrations "
             "frozen on development.", "",
             "| Comparison (headline minus comparator; negative = closer) | Mean difference in miss | "
             "95% CI (states resampled) | Reading |", "|---|---:|---:|---|"]
    for name, comp in comps.items():
        diffs = {m: abs(head[m] - actual[m]) - abs(comp[m] - actual[m]) for m in mids}
        mean, (lo, hi) = an.clustered_bootstrap(diffs, state)
        reading = "clearly closer" if hi < 0 else "clearly further" if lo > 0 else (
            "closer, within noise" if mean < 0 else "not closer")
        lines.append(f"| {name} | {mean:+.1f} | {lo:+.1f} to {hi:+.1f} | {reading} |")
    s = an.scores(head, actual, passed, threshold)
    always_yes = sum(passed[m] for m in mids)
    cover = an.interval_coverage(head, actual, choice["loo_residuals"])
    lines += ["", f"- Headline MAE {s.mae:.1f}, RMSE {s.rmse:.1f}, Spearman {s.spearman:.2f}, "
              f"calibration slope {s.slope:.2f}",
              f"- Winners called {s.winners} of {s.n} (calling every measure yes: {always_yes})",
              f"- 80% interval coverage {cover:.0%}"]
    for name, comp in comps.items():
        lines.append(f"- {name}: MAE {an.scores(comp, actual, passed, threshold).mae:.1f}")
    for g in sorted(set(group[m] for m in mids)):
        ms = [m for m in mids if group[m] == g]
        lines.append(f"- {g}: {len(ms)} measures, headline MAE "
                     f"{st.fmean(abs(head[m] - actual[m]) for m in ms):.1f}")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> None:
    mode, config = argv[0], json.loads(Path(argv[1]).read_text())
    if mode == "dev":
        out = run_dev(config)
        Path(argv[2]).write_text(json.dumps(out, indent=2))
        print(f"chosen {out['chosen']}; LOO MAE {out['loo_mae']}; frozen in {argv[2]}")
    else:
        Path(argv[3]).write_text(run_test(config, json.loads(Path(argv[2]).read_text())))
        print(f"wrote {argv[3]}")


if __name__ == "__main__":
    main(sys.argv[1:])
