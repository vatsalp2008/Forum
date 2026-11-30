"""Backtest runner.

Loads a measure, samples personas, runs the deliberation graph, computes
metrics, and writes a report to backtest/runs/<run_id>/<measure_id>.md.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from backtest import persona_manifest
from backtest.behavior import (
    ABORT_LOG,
    count_aborts,
    render_room_behavior,
    render_sweep_behavior,
    room_behavior,
    sweep_behavior,
)
from backtest.measure_loader import (
    LoadedMeasure,
    ResultNotRecordedError,
    load_measure,
    measure_hash,
)
from backtest.metrics import (
    MeasureReport,
    MultiGroupReport,
    SensitivityRow,
    bootstrap_ci_yes_share,
    brier_score,
    compute_baselines,
    mean_absolute_error,
    opinion_change,
    predicted_yes_pct,
    predicted_yes_share_weighted,
    render_sensitivity_report,
    report_from_dict,
    rescore_report,
    segment_breakdown,
)
from forum.budget import DEFAULT_DELIBERATION_BUDGET_USD, CostMeter
from forum.graph import INFORMED_ROUND, run_deliberation
from forum.llm import PROVIDER_GEMINI, LLMError, make_llm_client
from forum.prompts import PROMPT_VERSION, PROMPT_VERSION_V04, render_persona_backstory
from forum.refusal import RefusalError, check_output, check_request
from forum.state import Vote
from personas.db import connect, get_source_versions
from personas.items import ATTITUDE_ITEMS_VERSION
from personas.sample import require_attitudes, sample_personas, stub_attitudes
from personas.schema import PopulationSpec

RUNS_DIR = Path("backtest/runs")


def _write_atomic(path: Path, text: str) -> None:
    """Write through a temporary file and a rename, so a job killed mid-write
    never leaves a truncated file that would stop a resume (ADR-005 E2)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)

# First line of a room report written in blind mode. Unblinding (a resume
# without --blind) re-renders every report that still carries it.
BLIND_MARKER = "<!-- BLIND REPORT: predictions and results are hidden -->"

log = logging.getLogger(__name__)


def _render_blind_room(report: MeasureReport, behavior_lines: list[str]) -> str:
    """A room report with no prediction, result, error or segment: only how
    the room behaved. Used for blind development (docs/adr/0003)."""
    lines = [
        BLIND_MARKER,
        f"# Backtest report (blind): {report.measure_id}",
        "",
        f"- Mode: {report.mode.upper()}"
        + ("  ⚠️  STUB — pseudo-random, not a real result" if report.mode == "stub" else ""),
        f"- Personas: {report.n_personas}",
        f"- Rounds: {report.n_rounds}",
        f"- Seed: {report.seed}",
        f"- Models: {report.model_version}",
        f"- Prompt version: {report.prompt_version}",
        f"- Persona library versions: {report.persona_lib_versions}",
        f"- Cost: ${report.cost_usd:.4f}",
        "",
        "Predictions and real results are hidden. Unblind with a resume without --blind.",
        "",
        *behavior_lines,
        "## Notes",
        "",
    ]
    lines += [f"- {n}" for n in report.notes]
    return "\n".join(lines)


def run_one(
    measure_id: str,
    n_personas: int = 12,
    seed: int = 42,
    stub: bool = False,
    budget_usd: float = DEFAULT_DELIBERATION_BUDGET_USD,
    run_id: str | None = None,
    provider: str = PROVIDER_GEMINI,
    blind: bool = False,
    variant: str | None = None,
) -> MeasureReport:
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + ("-stub" if stub else "")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log.info("room %s-seed%d: started (%d personas, %s)", measure_id, seed, n_personas,
             "stub" if stub else "live")

    measure: LoadedMeasure = load_measure(measure_id)
    if not measure.ground_truth.recorded and not blind:
        raise ResultNotRecordedError(
            f"{measure_id} has no recorded result yet (a sealed test measure, ADR-004). "
            "Run it with --blind; it is unblinded once the result is added to its YAML.")

    # Binding refusal layer (methodology §6), input side: halt before any LLM
    # cost if the framing matches a refused category.
    req = check_request(measure.spec.framing)
    if req.refused:
        raise RefusalError(req)

    persona_stamp: dict | None = None
    if persona_manifest.active():
        # ADR-005 E1: frozen personas; the worker never opens the duckdb library.
        personas, persona_stamp = persona_manifest.personas_for(measure.state, seed, n_personas)
        source_versions = persona_stamp["library"]
    else:
        con = connect()
        source_versions = get_source_versions(con)
        if not source_versions and not stub:
            raise RuntimeError(
                "Persona library has no loaded sources. "
                "Run `forum personas build --state WA --cces` first, or use --stub."
            )

        if stub and not source_versions:
            # Fabricate a tiny in-memory persona pool for stub runs so that
            # the pipeline can be exercised without the ACS/ANES data.
            personas = _stub_personas(n_personas, state=measure.state, seed=seed)
        else:
            spec = PopulationSpec(
                name=f"{measure.state}-likely-voters",
                state=measure.state,
                n=n_personas,
                seed=seed,
                source_versions=source_versions,
                likely_voters=True,   # ballot outcomes are decided by voters, not all adults
            )
            personas = sample_personas(con, spec)
            if not stub:
                require_attitudes(personas)

    meter = CostMeter(cap_usd=budget_usd)
    llm = make_llm_client(provider, meter=meter, stub=stub)
    setup = {
        "measure_hash": measure_hash(measure_id, missing_ok=True),
        "platform": llm.platform_stamp(),
        "persona_source": persona_stamp or {"library": source_versions or {},
                                            "attitude_items": ATTITUDE_ITEMS_VERSION},
        "variant": variant,
    }

    final = run_deliberation(llm, measure.spec, personas, seed=seed, variant=variant)

    pre_votes: list[Vote] = [v for v in final["votes"] if v.round == 0]
    informed_votes: list[Vote] = ([v for v in final["votes"] if v.round == INFORMED_ROUND]
                                  if variant else [])
    # A P room (ADR-005) ends at the informed vote, which is then its headline.
    post_votes: list[Vote] = ([v for v in final["votes"] if v.round == measure.spec.n_rounds + 1]
                              or informed_votes)

    pred_thresh = predicted_yes_pct(post_votes)
    pred_weighted = predicted_yes_share_weighted(post_votes)
    # A sealed measure (blind only) is scored against NaN; unblinding rescores
    # every room against the recorded result (rescore_report).
    gt = measure.ground_truth
    actual = gt.yes_pct if gt.recorded else float("nan")
    mae_thresh = mean_absolute_error(pred_thresh, actual)
    mae_weighted = mean_absolute_error(pred_weighted, actual)
    brier = brier_score(pred_weighted / 100.0, gt.passed) if gt.recorded else float("nan")
    delta = opinion_change(pre_votes, post_votes)
    ci_low, ci_high = bootstrap_ci_yes_share(post_votes, seed=seed)
    segments = segment_breakdown(personas, pre_votes, post_votes)
    baselines = compute_baselines(personas, pre_votes, actual, measure.topic)
    if informed_votes:
        baselines.informed_vote_pct = predicted_yes_share_weighted(informed_votes)
        baselines.informed_vote_mae = mean_absolute_error(baselines.informed_vote_pct, actual)

    notes: list[str] = []
    if stub:
        notes.append("STUB MODE: no LLM calls; predictions are pseudo-random. Not a real result.")
    if not source_versions:
        notes.append("Persona library not loaded; personas were fabricated for pipeline test.")
    flagged = sum(1 for s in final.get("statements", []) if s.flagged_by_critic)
    if variant:
        notes.append(f"v0.4 room {variant} (ADR-005): "
                     + ("ends at the informed vote." if variant == "P" else "no fact-checker."))
    else:
        notes.append(f"Critic flagged {flagged} statements.")
    repaired = getattr(llm, "repaired_replies", 0)
    if repaired:
        replies = "reply was" if repaired == 1 else "replies were"
        notes.append(f"{repaired} model {replies} read with a misspelled JSON key "
                     "repaired, after every attempt had failed.")

    report = MeasureReport(
        measure_id=measure.spec.measure_id,
        n_personas=len(personas),
        n_rounds=measure.spec.n_rounds,
        predicted_yes_pct_threshold=pred_thresh,
        predicted_yes_pct_weighted=pred_weighted,
        actual_yes_pct=actual,
        mae_threshold=mae_thresh,
        mae_weighted=mae_weighted,
        brier=brier,
        opinion_change=delta,
        cost_usd=meter.spent_usd,
        seed=seed,
        mode=final.get("mode", "stub" if stub else "live"),
        model_version=final.get("model_version", "stub"),
        prompt_version=final.get("prompt_version", "stub"),
        persona_lib_versions=source_versions or {"acs": "stub", "anes": "stub"},
        notes=notes,
        ci_low=ci_low,
        ci_high=ci_high,
        segments=segments,
        baselines=baselines,
        setup=setup,
    )

    room = _serialize_run(final, asdict(report), topic=measure.topic)
    behavior_lines = render_room_behavior(room_behavior(room))

    # Binding refusal layer (methodology §6), output side: the Output
    # Synthesizer refuses to emit content that looks like messaging guidance
    # or an election forecast, regardless of how clean the input was.
    full_text = report.render() + "\n\n" + "\n".join(behavior_lines)
    out = check_output(full_text)
    if out.refused:
        raise RefusalError(out)
    report_text = _render_blind_room(report, behavior_lines) if blind else full_text

    # Include the seed in the filename so multiple seeds of the same measure
    # (e.g. a sensitivity sweep sharing one run_id) do not clobber each other.
    stem = f"{measure_id}-seed{seed}"
    _write_atomic(run_dir / f"{stem}.md", report_text)
    _write_atomic(run_dir / f"{stem}.json", json.dumps(room, default=str, indent=2))
    minutes = (time.monotonic() - started) / 60
    if blind:
        log.info("room %s: done in %.1f min", stem, minutes)
    else:
        log.info("room %s: done in %.1f min, predicted yes %.1f%% (actual %.1f%%)", stem,
                 minutes, pred_weighted, actual)
    return report


def run_multigroup(
    measure_id: str,
    n_groups: int = 5,
    group_size: int = 12,
    seed: int = 42,
    stub: bool = False,
    budget_usd: float = DEFAULT_DELIBERATION_BUDGET_USD,
    run_id: str | None = None,
    provider: str = PROVIDER_GEMINI,
) -> MultiGroupReport:
    """Run N independent deliberating groups on one measure and aggregate.

    Each group is an independent persona draw (base seed + group index) that
    deliberates separately; results are pooled for the point estimate and CI,
    and the spread of per-group predictions gives a between-group variance.
    """
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S") + "-mg" + ("-stub" if stub else "")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    measure: LoadedMeasure = load_measure(measure_id)
    req = check_request(measure.spec.framing)   # input-side refusal, before cost
    if req.refused:
        raise RefusalError(req)

    con = connect()
    source_versions = get_source_versions(con)
    if not source_versions and not stub:
        raise RuntimeError(
            "Persona library has no loaded sources. "
            "Run `forum personas build --state WA --cces` first, or use --stub."
        )

    meter = CostMeter(cap_usd=budget_usd)
    llm = make_llm_client(provider, meter=meter, stub=stub)

    all_pre: list[Vote] = []
    all_post: list[Vote] = []
    all_personas: list = []
    group_predicted: list[float] = []
    final_state: dict = {}
    for g in range(n_groups):
        gseed = seed + g
        if stub and not source_versions:
            personas = _stub_personas(group_size, state=measure.state, seed=gseed)
        else:
            spec = PopulationSpec(
                name=f"{measure.state}-likely-voters",
                state=measure.state,
                n=group_size,
                seed=gseed,
                source_versions=source_versions,
                likely_voters=True,
            )
            personas = sample_personas(con, spec)
            if not stub:
                require_attitudes(personas)
        final_state = run_deliberation(llm, measure.spec, personas, seed=gseed)
        pre = [v for v in final_state["votes"] if v.round == 0]
        post = [v for v in final_state["votes"] if v.round == measure.spec.n_rounds + 1]
        group_predicted.append(predicted_yes_share_weighted(post))
        all_pre += pre
        all_post += post
        all_personas += personas

    pooled_pred = predicted_yes_share_weighted(all_post)
    pooled_ci = bootstrap_ci_yes_share(all_post, seed=seed)
    delta = opinion_change(all_pre, all_post)
    segments = segment_breakdown(all_personas, all_pre, all_post)

    notes: list[str] = []
    if stub:
        notes.append("STUB MODE: no LLM calls; predictions are pseudo-random. Not a real result.")
    if not source_versions:
        notes.append("Persona library not loaded; personas were fabricated for pipeline test.")

    report = MultiGroupReport(
        measure_id=measure.spec.measure_id,
        mode=final_state.get("mode", "stub" if stub else "live"),
        n_groups=n_groups,
        group_size=group_size,
        seed=seed,
        actual_yes_pct=measure.ground_truth.yes_pct,
        n_rounds=measure.spec.n_rounds,
        group_predicted=group_predicted,
        pooled_predicted=pooled_pred,
        pooled_ci=pooled_ci,
        cost_usd=meter.spent_usd,
        model_version=final_state.get("model_version", "stub"),
        prompt_version=final_state.get("prompt_version", "stub"),
        persona_lib_versions=source_versions or {"acs": "stub", "anes": "stub"},
        opinion_change=delta,
        segments=segments,
        notes=notes,
        baselines=compute_baselines(
            all_personas, all_pre, measure.ground_truth.yes_pct, measure.topic
        ),
    )

    report_text = report.render()
    out = check_output(report_text)             # output-side refusal, before write
    if out.refused:
        raise RefusalError(out)
    _write_atomic(run_dir / f"{measure_id}-multigroup-seed{seed}.md", report_text)
    return report


def run_all(
    measure_ids: Iterable[str] | None = None,
    n_personas: int = 12,
    seed: int = 42,
    stub: bool = False,
    provider: str = PROVIDER_GEMINI,
    blind: bool = False,
) -> list[MeasureReport]:
    from backtest.measure_loader import list_measures
    if measure_ids is None:
        measure_ids = list_measures("dev")   # the sealed test set runs only when named (ADR-004)
    measure_ids = list(measure_ids)
    run_id = time.strftime("%Y%m%d-%H%M%S") + ("-stub" if stub else "")
    reports = []
    for mid in measure_ids:
        reports.append(
            run_one(mid, n_personas=n_personas, seed=seed, stub=stub,
                    run_id=run_id, provider=provider, blind=blind)
        )
    _write_behavior(run_id, [(mid, seed) for mid in measure_ids], header=[
        f"Run id: {run_id}", f"Models: {reports[0].model_version}" if reports else "",
        f"Prompt version: {PROMPT_VERSION}", "",
    ])
    if not blind:
        _write_summary(run_id, reports)
    return reports


def _room_paths(run_id: str, rooms: Iterable[tuple[str, int]]) -> list[Path]:
    run_dir = RUNS_DIR / run_id
    return [run_dir / f"{mid}-seed{seed}.json" for mid, seed in rooms
            if (run_dir / f"{mid}-seed{seed}.json").exists()]


def _write_behavior(run_id: str, rooms: list[tuple[str, int]], header: list[str]) -> str:
    """Write behavior.md for the given rooms of a run; return its text."""
    run_dir = RUNS_DIR / run_id
    saved = [json.loads(p.read_text()) for p in _room_paths(run_id, rooms)]
    sweep = sweep_behavior(saved, n_aborted=count_aborts(run_dir), expected_rooms=len(rooms))
    text = render_sweep_behavior(sweep, header=[ln for ln in header if ln is not None])
    _write_atomic(run_dir / "behavior.md", text)
    return text


def _rescore_room(run_id: str, mid: str, seed: int, report: dict) -> dict:
    """Score a saved room against its measure's recorded result, rewriting the
    room's JSON when anything changed. A room run blind before its result was
    recorded holds NaN scores until this runs; for any other room it changes
    nothing."""
    rescored = rescore_report(report, load_measure(mid).ground_truth)
    if json.dumps(rescored, default=str) != json.dumps(report, default=str):
        path = RUNS_DIR / run_id / f"{mid}-seed{seed}.json"
        room = json.loads(path.read_text())
        room["report"] = rescored
        _write_atomic(path, json.dumps(room, default=str, indent=2))
    return rescored


def _unblind_room_reports(run_id: str, rooms: list[tuple[str, int]]) -> None:
    """Re-render, as full reports, any room report written in blind mode."""
    for path in _room_paths(run_id, rooms):
        md = path.with_suffix(".md")
        if md.exists() and md.read_text().startswith(BLIND_MARKER):
            room = json.loads(path.read_text())
            behavior_lines = render_room_behavior(room_behavior(room))
            _write_atomic(md, report_from_dict(room["report"]).render() + "\n\n"
                          + "\n".join(behavior_lines))


class ResumeError(ValueError):
    """A saved room can't be reused because it was run differently."""


def new_sensitivity_run_id(stub: bool) -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-sens" + ("-stub" if stub else "")


def completed_rooms(run_id: str) -> dict[tuple[str, int], dict]:
    """The saved report of every finished room in a run, keyed by (measure, seed).

    run_one writes a room's JSON only after its deliberation completes, so an
    interrupted room leaves nothing behind and simply runs again on resume.
    """
    rooms: dict[tuple[str, int], dict] = {}
    for path in sorted((RUNS_DIR / run_id).glob("*-seed*.json")):
        mid, _, seed = path.stem.rpartition("-seed")
        if seed.isdigit():
            rooms[(mid, int(seed))] = json.loads(path.read_text())["report"]
    return rooms


SWEEP_RECORD = "sweep.json"


def saved_sweep(run_id: str) -> dict:
    """The rooms a sweep was started for (measure ids, seeds, room size), so that a
    bare `--resume <run id>` continues those rooms rather than the defaults.

    A run from before the record falls back to what its finished rooms show,
    marked "inferred"; it can't show rooms that never finished. A run with
    neither gives {}.
    """
    path = RUNS_DIR / run_id / SWEEP_RECORD
    if path.exists():
        return json.loads(path.read_text())
    rooms = completed_rooms(run_id)
    if not rooms:
        return {}
    from backtest.measure_loader import list_measures
    order = {m: i for i, m in enumerate(list_measures())}
    mids = sorted({m for m, _ in rooms}, key=lambda m: (order.get(m, len(order)), m))
    return {"measure_ids": mids, "seeds": sorted({s for _, s in rooms}),
            "n_personas": next(iter(rooms.values())).get("n_personas"), "inferred": True}


def _expected_setup(provider: str, stub: bool, n_personas: int, variant: str | None = None) -> dict:
    """What a room run now would be stamped with. Building a stub client makes
    no API call but resolves the same models (FORUM_GEMINI_MODEL included).
    The prompt version is part of the setup: rooms run with other prompts are
    a different experiment and are never mixed into the same sweep."""
    model = "stub" if stub else make_llm_client(provider, meter=CostMeter(), stub=True).model_version
    return {"mode": "stub" if stub else "live", "model_version": model, "n_personas": n_personas,
            "prompt_version": f"{PROMPT_VERSION_V04}-{variant}" if variant else PROMPT_VERSION}


def _check_same_setup(report: dict, expected: dict, room: str) -> None:
    for key, want in expected.items():
        got = report.get(key)
        if got != want:
            raise ResumeError(
                f"Can't resume: room {room} was saved with {key}={got!r}, but this run "
                f"would use {want!r}. Start a new sweep rather than mixing the two."
            )
    # ADR-005 E2: a room run before its measure file changed (results aside) is stale.
    saved_hash = (report.get("setup") or {}).get("measure_hash")
    mid = room.rsplit("-seed", 1)[0]
    if saved_hash and saved_hash != measure_hash(mid):
        raise ResumeError(
            f"Can't resume: the measure file for {mid} changed after room {room} ran "
            "(recorded results don't count). Start a new sweep for the new materials."
        )


def _platform_key(report: dict) -> str | None:
    platform = (report.get("setup") or {}).get("platform")
    return json.dumps(platform, sort_keys=True) if platform else None


def _check_one_platform(saved: dict, to_run: list, provider: str, stub: bool) -> None:
    """Every room of a sweep comes from one platform, and new rooms join only on
    the same one (ADR-005 E2: never mix Mac and cluster rooms, or model files)."""
    keys = {k for k in map(_platform_key, saved.values()) if k}
    if len(keys) > 1:
        raise ResumeError(
            "Can't resume: the saved rooms were run on different platforms (model digest, "
            "Ollama version, GPU or settings). Keep them in separate sweeps."
        )
    if keys and to_run and not stub:
        live = json.dumps(make_llm_client(provider, meter=CostMeter(), stub=False).platform_stamp(),
                          sort_keys=True)
        if live not in keys:
            raise ResumeError(
                "Can't resume here: this machine's model setup differs from the saved rooms' "
                f"(saved {next(iter(keys))}, here {live}). Run the missing rooms where the others ran."
            )


def run_sensitivity(
    measure_ids: Iterable[str] | None = None,
    n_personas: int = 12,
    seeds: Iterable[int] = (1, 2, 3, 4, 5),
    stub: bool = False,
    provider: str = PROVIDER_GEMINI,
    run_id: str | None = None,
    blind: bool = False,
    variant: str | None = None,
) -> list[SensitivityRow]:
    """Run each (measure, seed) combination; emit per-run reports plus an
    aggregate sensitivity report.

    Passing the run_id of an interrupted sweep resumes it: rooms already saved
    in that run directory are reused instead of re-run, after checking that
    they share this run's mode (stub/live), model, room size and prompt
    version. Nothing is called until every reused room has passed that check.

    blind=True writes only behavior.md and blind room reports: no prediction,
    real result or error is shown (docs/adr/0003). Resuming the same run
    without blind unblinds it with no model calls.
    """
    from backtest.measure_loader import list_measures, load_measure
    if measure_ids is None:
        measure_ids = list_measures("dev")   # the sealed test set runs only when named (ADR-004)
    measure_ids = list(measure_ids)
    seeds = list(seeds)
    run_id = run_id or new_sensitivity_run_id(stub)

    expected = _expected_setup(provider, stub, n_personas, variant)
    finished = completed_rooms(run_id)
    run_dir = RUNS_DIR / run_id
    if not finished and not (run_dir / SWEEP_RECORD).exists():   # a new sweep
        run_dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(run_dir / SWEEP_RECORD, json.dumps(
            {"measure_ids": measure_ids, "seeds": seeds, "n_personas": n_personas,
             "variant": variant}, indent=2))
    saved = {room: report for room, report in finished.items()
             if room[0] in measure_ids and room[1] in seeds}
    for (mid, seed), report in saved.items():
        _check_same_setup(report, expected, f"{mid}-seed{seed}")
    _check_one_platform(saved, [(m, s) for m in measure_ids for s in seeds if (m, s) not in saved],
                        provider, stub)

    if not blind:
        missing = [m for m in measure_ids if not load_measure(m).ground_truth.recorded]
        if missing:
            raise ResultNotRecordedError(
                f"No recorded result yet for {', '.join(missing)} (sealed test measures, "
                "ADR-004). Run with --blind, and unblind after the results are added.")

    rows: list[SensitivityRow] = []
    for mid in measure_ids:
        preds: list[float] = []
        maes: list[float] = []
        pre_maes: list[float] = []
        matched_maes: list[float | None] = []
        prior_maes: list[float | None] = []
        pre_preds: list[float | None] = []
        matched_preds: list[float | None] = []
        informed_preds: list[float | None] = []
        briers: list[float] = []
        for seed in seeds:
            report = saved.get((mid, seed))
            if report is not None:
                log.info("room %s-seed%d: reused from the saved run", mid, seed)
            else:
                try:
                    r = run_one(mid, n_personas=n_personas, seed=seed, stub=stub, run_id=run_id,
                                provider=provider, blind=blind, variant=variant)
                except LLMError as e:
                    # Recorded for the pre-registered "no room aborts" check, which
                    # must still see the failure after the room is resumed.
                    with (RUNS_DIR / run_id / ABORT_LOG).open("a") as f:
                        f.write(f"{mid}-seed{seed}: {str(e).splitlines()[0][:200]}\n")
                    raise
                report = asdict(r)
                _check_same_setup(report, expected, f"{mid}-seed{seed}")
            if not blind:
                report = _rescore_room(run_id, mid, seed, report)
            preds.append(report["predicted_yes_pct_weighted"])
            maes.append(report["mae_weighted"])
            base = report.get("baselines") or {}
            pre_maes.append(base.get("pre_vote_mae", float("nan")))
            matched_maes.append(base.get("matched_prior_mae"))
            prior_maes.append(base.get("prior_only_mae"))
            pre_preds.append(base.get("pre_vote_pct"))
            matched_preds.append(base.get("matched_prior_pct"))
            informed_preds.append(base.get("informed_vote_pct"))
            briers.append(report["brier"])
        gt = load_measure(mid).ground_truth
        actual = gt.yes_pct if gt.recorded else float("nan")
        rows.append(SensitivityRow(
            measure_id=mid, actual_yes_pct=actual, seeds=seeds,
            predicted_weighted=preds, mae_weighted=maes, brier=briers,
            pre_mae_weighted=pre_maes, matched_prior_mae=matched_maes, prior_mae=prior_maes,
            pre_predicted=pre_preds, matched_prior_pct=matched_preds,
            informed_predicted=informed_preds,
        ))

    header = [f"Run id: {run_id}", f"Models: {expected['model_version']}",
              f"Prompt version: {expected['prompt_version']}", ""]
    rooms = [(mid, seed) for mid in measure_ids for seed in seeds]
    _write_behavior(run_id, rooms, header)
    if not blind:
        _write_atomic(run_dir / "sensitivity.md",
            render_sensitivity_report(rows, n_personas, header=header))
        _unblind_room_reports(run_id, rooms)
    return rows


def _write_summary(run_id: str, reports: list[MeasureReport]) -> None:
    if not reports:
        return
    run_dir = RUNS_DIR / run_id
    lines = [
        "# Backtest summary",
        "",
        f"Run id: {run_id}",
        f"Models: {reports[0].model_version}",
        f"Prompt version: {reports[0].prompt_version}",
        "",
        "| Measure | Personas | Predicted (weighted) | Actual | MAE | Pre-vote MAE "
        "| Matched-items MAE | Prior-only MAE | Coin-flip MAE | Brier | Cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fmt = lambda x: "—" if x is None else f"{x:.1f}"  # noqa: E731
    for r in reports:
        b = r.baselines
        lines.append(
            f"| {r.measure_id} | {r.n_personas} | {r.predicted_yes_pct_weighted:.1f}% "
            f"| {r.actual_yes_pct:.1f}% | {r.mae_weighted:.1f} "
            f"| {fmt(b.pre_vote_mae if b else None)} | {fmt(b.matched_prior_mae if b else None)} "
            f"| {fmt(b.prior_only_mae if b else None)} "
            f"| {fmt(b.coin_flip_mae if b else None)} | {r.brier:.4f} | ${r.cost_usd:.4f} |"
        )
    if reports:
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
        with_b = [r for r in reports if r.baselines]
        with_prior = [r for r in with_b if r.baselines.prior_only_mae is not None]
        lines += [
            "",
            f"Mean MAE (weighted): {mean([r.mae_weighted for r in reports]):.2f} points",
            f"Mean pre-vote MAE (no deliberation): "
            f"{mean([r.baselines.pre_vote_mae for r in with_b]):.2f} points",
            f"Mean coin-flip MAE: {mean([r.baselines.coin_flip_mae for r in with_b]):.2f} points",
            f"Mean prior-only MAE ({len(with_prior)} measures with a matching survey item): "
            f"{mean([r.baselines.prior_only_mae for r in with_prior]):.2f} points",
            f"Mean Brier: {mean([r.brier for r in reports]):.4f}",
            f"Total cost: ${sum(r.cost_usd for r in reports):.4f}",
        ]
    _write_atomic(run_dir / "summary.md", "\n".join(lines))


def _serialize_run(final_state: dict, report_dict: dict, topic: str | None = None) -> dict:
    return {
        "report": report_dict,
        "topic": topic,
        "statements": [
            {
                "speaker_id": s.speaker_id,
                "round": s.round,
                "text": s.text,
                "flagged": s.flagged_by_critic,
                "critic_note": s.critic_note,
            }
            for s in final_state.get("statements", [])
        ],
        "votes": [
            {
                "persona_id": v.persona_id,
                "round": v.round,
                "stance": v.stance,
                "confidence": v.confidence,
                "rationale": v.rationale,
            }
            for v in final_state.get("votes", [])
        ],
        "personas": [
            {
                "persona_id": p.persona_id,
                "demographics": p.demographics.model_dump(),
                "priors": p.priors.model_dump(),
                "attitudes": [a.model_dump() for a in p.attitudes],
                # Exactly what this persona was told about itself (ADR-003 A4).
                "backstory": render_persona_backstory(p, topic),
            }
            for p in final_state.get("personas", [])
        ],
    }


# ---------- stub helpers ----------

def _stub_personas(n: int, state: str, seed: int) -> list:
    """Fabricate personas for stub-mode pipeline tests. Not for real runs."""
    import random as _r

    from personas.schema import DemographicSkeleton, IssuePriors, Persona

    rng = _r.Random(seed)
    out = []
    age_bands = ["18-29", "30-44", "45-64", "65+"]
    for i in range(n):
        skel = DemographicSkeleton(
            state=state, puma="00000",
            age_band=rng.choice(age_bands),  # type: ignore[arg-type]
            sex=rng.choice(["male", "female"]),  # type: ignore[arg-type]
            race_eth=rng.choice(["white_nh", "black_nh", "hispanic", "asian_nh", "other_nh"]),  # type: ignore[arg-type]
            education=rng.choice(["lt_hs", "hs", "some_college", "bachelors", "graduate"]),  # type: ignore[arg-type]
            income_band=rng.choice(["lt_25k", "25_50k", "50_75k", "75_125k", "125k_plus"]),  # type: ignore[arg-type]
        )
        party = rng.choice(["dem", "ind", "rep"])
        # Seed-scoped id so pooling multiple stub groups (multigroup) does not
        # collide persona_ids across groups.
        persona_id = f"stub-{seed}-{i:04d}"
        attitudes, shares = stub_attitudes(persona_id, party)
        priors = IssuePriors(
            party_id=party,  # type: ignore[arg-type]
            p_climate_action_support=rng.uniform(0.2, 0.8),
            p_gun_restriction_support=rng.uniform(0.2, 0.8),
            p_tax_on_rich_support=rng.uniform(0.2, 0.8),
            ideology_score=rng.uniform(-1, 1),
            item_shares=shares,
        )
        out.append(
            Persona(
                persona_id=persona_id,
                demographics=skel,
                priors=priors,
                sampling_seed=seed,
                source_versions={"acs": "stub", "anes": "stub"},
                attitudes=attitudes,
            )
        )
    return out
