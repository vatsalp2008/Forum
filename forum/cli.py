"""FORUM command-line interface.

Commands:
    forum personas build --state WA      # ingest ACS+ANES into the persona DB
    forum personas info                  # show loaded sources
    forum deliberate <measure_id>        # run a single deliberation
    forum backtest [--measure ...]       # run backtest on resolved measures
    forum refusal-check "<framing>"      # test the refusal layer

All commands accept --stub to run without LLM calls (uses canned outputs).
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table


def _load_dotenv() -> None:
    """Tiny .env loader. No dependency on python-dotenv."""
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()

from backtest.measure_loader import ResultNotRecordedError, list_measures
from backtest.run import (
    RUNS_DIR,
    ResumeError,
    completed_rooms,
    new_sensitivity_run_id,
    run_all,
    run_multigroup,
    run_one,
    run_sensitivity,
    saved_sweep,
)
from forum.llm import LLMError
from forum.refusal import RefusalError, check_request
from personas.db import connect, get_source_versions

app = typer.Typer(help="FORUM — synthetic deliberative-polling research artifact.")
personas_app = typer.Typer(help="Persona library management.")
app.add_typer(personas_app, name="personas")

console = Console()

SPLIT_HELP = ("Which measures to run when --measures is not given: dev (the measures FORUM was "
              "developed on), test (the sealed out-of-sample set, blind only; ADR-004) or all")


def _full_id(measure_id: str) -> str:
    """Washington ids may drop their prefix (i1631 -> wa_i1631); other states'
    ids carry their own (me_q2)."""
    return measure_id if re.match(r"^[a-z]{2}_", measure_id) else f"wa_{measure_id}"


def _measures_for(measures: list[str] | None, split: str) -> list[str] | None:
    if measures:
        return [_full_id(m) for m in measures]
    if split not in ("dev", "test", "all"):
        console.print(f"[red]--split must be dev, test or all, not {split!r}[/red]")
        raise typer.Exit(code=2)
    return list_measures(None if split == "all" else split)


@app.callback()
def _progress_logging() -> None:
    # Timestamped progress on stderr: rooms started/finished and retried calls,
    # so a long live run shows whether it is working, slow, or retrying.
    # httpx's one-line-per-request INFO logs stay off.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)


@personas_app.command("build")
def personas_build(
    state: str = typer.Option("WA", help="Two-letter state code"),
    national: bool = typer.Option(False, help="Load all 50 states + DC from psam_pus[a-d].csv"),
    skip_acs: bool = typer.Option(False, help="Skip ACS load (priors only)"),
    skip_anes: bool = typer.Option(False, help="Skip ANES load (skeleton only)"),
    cces: bool = typer.Option(
        False, help="Also load CCES 2018: priors, validated turnout, state party targets "
                    "(needed for likely-voter backtests)"
    ),
    ces: bool = typer.Option(
        False, help="v0.3: after CCES, replace party targets with CES 2024 and turnout with "
                    "CES 2022 (the latest validated midterm), and load CES 2024 attitude items"
    ),
) -> None:
    """Load ACS PUMS and ANES (optionally CCES) into the persona library."""
    con = connect()
    if not skip_acs:
        if national:
            from personas.acs_loader import load_national
            n = load_national(con)
            console.print(f"[green]ACS:[/green] loaded {n} cells nationally (50 states + DC)")
        else:
            from personas.acs_loader import load_state
            n = load_state(con, state=state)
            console.print(f"[green]ACS:[/green] loaded {n} cells for {state}")
    if not skip_anes:
        from personas.anes_loader import load_anes
        np_, pp = load_anes(con)
        console.print(f"[green]ANES:[/green] loaded {np_} prior cells, {pp} party-id cells")
    if cces:
        from personas.cces_loader import load_cces
        nc = load_cces(con)
        console.print(
            f"[green]CCES:[/green] loaded {nc['priors']} prior cells (blended with ANES), "
            f"{nc['turnout']} turnout cells, {nc['party_targets']} state party targets"
        )
    if ces:
        from personas.ces_loader import load_ces
        nv = load_ces(con)
        console.print(
            f"[green]CES:[/green] {nv['party_targets']} state party targets (2024), "
            f"{nv['voter_targets']} likely-voter targets (2024 vote, ADR-005 B1), "
            f"{nv['turnout']} turnout cells (2022 midterm), {nv['items']} attitude-item rows (2024)"
        )
        from personas.ces_loader import load_latent
        console.print("Fitting the latent-class persona model (ADR-005 B2), a few minutes ...")
        lv = load_latent(con)
        console.print(f"[green]Latent classes:[/green] K = {lv['latent_k']} on "
                      f"{lv['latent_n']} validated 2024 voters")


@personas_app.command("info")
def personas_info() -> None:
    """Show loaded persona-library source versions."""
    con = connect()
    versions = get_source_versions(con)
    if not versions:
        console.print("[yellow]No sources loaded. Run `forum personas build`.[/yellow]")
        return
    t = Table("source", "version")
    for k, v in versions.items():
        t.add_row(k, v)
    console.print(t)


@personas_app.command("sample")
def personas_sample(
    state: str = typer.Option("US", help="Two-letter state, or 'US' for a national sample"),
    n: int = typer.Option(12, help="Number of personas"),
    seed: int = typer.Option(42),
    likely_voters: bool = typer.Option(
        False, help="Weight by validated turnout (CCES) to preview the electorate"
    ),
) -> None:
    """Preview a population sample (state or national) as a demographic summary."""
    from collections import Counter

    from personas.sample import sample_personas, sampling_coverage
    from personas.schema import PopulationSpec

    con = connect()
    versions = get_source_versions(con)
    if not versions:
        console.print("[yellow]No sources loaded. Run `forum personas build`.[/yellow]")
        raise typer.Exit(code=1)
    spec = PopulationSpec(
        name=f"{state}-{'likely-voters' if likely_voters else 'adult-citizens'}",
        state=state, n=n, seed=seed, source_versions=versions,
        likely_voters=likely_voters,
    )
    personas = sample_personas(con, spec)
    by_state = Counter(p.demographics.state for p in personas)
    by_party = Counter(p.priors.party_id for p in personas)
    console.print(f"[green]{len(personas)}[/green] personas ({'national' if state.upper() in ('US', '*') else state})")
    console.print(f"  states: {dict(by_state)}")
    console.print(f"  party:  {dict(by_party)}")
    console.print(
        f"  coverage: {sampling_coverage(con, state):.2%} of population weight is "
        f"sampleable (the rest is too rare to sample without breaking k-anonymity)"
    )


@app.command()
def deliberate(
    measure_id: str = typer.Argument(..., help="Measure id, e.g. wa_i1631 or i1631"),
    n: int = typer.Option(12, help="Number of personas"),
    seed: int = typer.Option(42),
    stub: bool = typer.Option(False, help="Run without LLM calls (canned outputs)"),
    budget: float = typer.Option(5.0, help="USD budget cap for this run"),
    provider: str = typer.Option("gemini", help="Model family: gemini | anthropic | ollama"),
) -> None:
    """Run a single deliberation on a measure."""
    measure_id = _full_id(measure_id)
    try:
        report = run_one(measure_id, n_personas=n, seed=seed, stub=stub,
                         budget_usd=budget, provider=provider)
    except RefusalError as e:
        console.print(f"[red]REFUSED:[/red] {e}")
        raise typer.Exit(code=2)
    console.print(report.render())


BLIND_HELP = ("Hide predictions and real results; write only the behavior checks "
              "(blind development, docs/adr/0003)")
DEFAULT_SEEDS = [1, 2, 3, 4, 5]
DEFAULT_N = 12


def _print_behavior_checks(run_id: str) -> None:
    """Print the pre-registered checks section of a run's behavior.md."""
    text = (RUNS_DIR / run_id / "behavior.md").read_text()
    section = text.split("## Pre-registered checks", 1)[1].split("\n## ", 1)[0]
    console.print("Behavior checks (uses no real result):")
    console.print(section.strip())


@app.command()
def backtest(
    measures: list[str] = typer.Option(None, help="Restrict to specific measure ids"),
    n: int = typer.Option(12),
    seed: int = typer.Option(42),
    stub: bool = typer.Option(False, help="Run without LLM calls"),
    provider: str = typer.Option("gemini", help="Model family: gemini | anthropic | ollama"),
    blind: bool = typer.Option(False, help=BLIND_HELP),
    split: str = typer.Option("dev", help=SPLIT_HELP),
) -> None:
    """Run backtest on all (or some) resolved measures."""
    mids = _measures_for(measures, split)
    try:
        reports = run_all(measure_ids=mids, n_personas=n, seed=seed, stub=stub,
                          provider=provider, blind=blind)
    except RefusalError as e:
        console.print(f"[red]REFUSED:[/red] {e}")
        raise typer.Exit(code=2)
    console.print(f"[green]Wrote {len(reports)} reports.[/green]")


@app.command()
def sensitivity(
    measures: list[str] = typer.Option(
        None, help="Restrict to specific measure ids (--resume keeps the sweep's own)"),
    n: int = typer.Option(None, help="Personas per room (default 12; --resume keeps the sweep's)"),
    seeds: str = typer.Option(
        None, help="Comma-separated seed list (default 1,2,3,4,5; --resume keeps the sweep's own)"),
    stub: bool = typer.Option(False, help="Run without LLM calls"),
    provider: str = typer.Option("gemini", help="Model family: gemini | anthropic | ollama"),
    resume: str = typer.Option(
        None, help="Run id of an interrupted sweep to continue; its finished rooms are reused"
    ),
    blind: bool = typer.Option(False, help=BLIND_HELP),
    split: str = typer.Option("dev", help=SPLIT_HELP + "; --resume keeps the sweep's own"),
    variant: str = typer.Option(
        None, help="ADR-005 v0.4 room: P (packet, ends at the informed vote) or C (packet + cues, "
                   "full discussion). Omit for the v0.3.1 flow; --resume keeps the sweep's own"),
) -> None:
    """Run a sensitivity sweep: each measure x each seed, with aggregate stats.

    A blind sweep shows only the behavior checks. Resuming it without --blind
    unblinds it without calling the model again.
    """
    mids = [_full_id(m) for m in measures] if measures else None
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds else None
    if resume:
        if not (RUNS_DIR / resume).is_dir():
            console.print(f"[red]No run directory {RUNS_DIR / resume}[/red]")
            raise typer.Exit(code=2)
        run_id = resume
        # A bare --resume continues the sweep's own rooms, never the defaults: a
        # sweep of seeds 11-13 resumed as seeds 1-5 would run rooms nobody asked for.
        kept = saved_sweep(run_id)
        if kept.get("inferred") and not (mids and seed_list):
            console.print("No sweep record (an older run): continuing the measures and seeds of "
                          "its finished rooms. Pass --measures and --seeds if it had more.")
        mids = mids or kept.get("measure_ids")
        seed_list = seed_list or kept.get("seeds") or DEFAULT_SEEDS
        n = n or kept.get("n_personas") or DEFAULT_N
        variant = variant or kept.get("variant")
        wanted = {(m, s) for m in (mids or list_measures()) for s in seed_list}
        done = len(wanted & completed_rooms(run_id).keys())
        console.print(f"Resuming {run_id}: {done} of {len(wanted)} rooms already finished.")
        console.print(f"Seeds {','.join(map(str, seed_list))}; "
                      f"{len(mids or list_measures())} measures; {n} personas per room.")
    else:
        seed_list, n = seed_list or DEFAULT_SEEDS, n or DEFAULT_N
        mids = _measures_for(mids, split)
        run_id = new_sensitivity_run_id(stub)
        console.print(f"Run id {run_id}. If it stops, continue with --resume {run_id}")
    try:
        if variant not in (None, "P", "C"):
            console.print(f"[red]--variant must be P or C, got {variant!r}[/red]")
            raise typer.Exit(code=2)
        rows = run_sensitivity(measure_ids=mids, n_personas=n, seeds=seed_list, stub=stub,
                               provider=provider, run_id=run_id, blind=blind, variant=variant)
    except (ResumeError, ResultNotRecordedError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=2) from e
    except LLMError as e:
        console.print(f"[red]Stopped:[/red] {e}")
        console.print(f"Finished rooms are saved. Continue with --resume {run_id}")
        raise typer.Exit(code=1) from e
    if blind:
        _print_behavior_checks(run_id)
        console.print(f"Blind run: results hidden. Unblind with --resume {run_id} (no --blind).")
        return
    for r in rows:
        spread = r.max_predicted - r.min_predicted
        console.print(
            f"[green]{r.measure_id}[/green] | actual {r.actual_yes_pct:.1f}% "
            f"| mean predicted {r.mean_predicted:.1f}% (sd {r.stdev_predicted:.2f}) "
            f"| spread {spread:.1f} pts | mean MAE {r.mean_mae:.2f} "
            f"(pre-vote {r.mean_pre_mae:.2f}, coin flip {r.coin_flip_mae:.2f})"
        )


@app.command()
def behavior(
    run_id: str = typer.Argument(..., help="Run id under backtest/runs, e.g. 20261127-202202-sens"),
) -> None:
    """Score a finished run on the pre-registered behavior checks (no real result used)."""
    from backtest.behavior import count_aborts, load_rooms, render_sweep_behavior, sweep_behavior

    run_dir = RUNS_DIR / run_id
    rooms = load_rooms(run_dir) if run_dir.is_dir() else []
    if not rooms:
        console.print(f"[red]No saved rooms in {run_dir}[/red]")
        raise typer.Exit(code=2)
    models = {r["report"].get("model_version") for r in rooms}
    prompts = {r["report"].get("prompt_version") for r in rooms}
    header = [f"Run id: {run_id}", f"Models: {', '.join(sorted(map(str, models)))}",
              f"Prompt version: {', '.join(sorted(map(str, prompts)))}", ""]
    sweep = sweep_behavior(rooms, n_aborted=count_aborts(run_dir))
    (run_dir / "behavior.md").write_text(render_sweep_behavior(sweep, header=header))
    _print_behavior_checks(run_id)


@app.command()
def multigroup(
    measure_id: str = typer.Argument(..., help="Measure id, e.g. wa_i1631 or i1631"),
    groups: int = typer.Option(5, help="Number of independent deliberating groups"),
    size: int = typer.Option(12, help="Personas per group"),
    seed: int = typer.Option(42, help="Base seed (group g uses seed+g)"),
    stub: bool = typer.Option(False, help="Run without LLM calls"),
    budget: float = typer.Option(15.0, help="USD budget cap for this run"),
    provider: str = typer.Option("gemini", help="Model family: gemini | anthropic | ollama"),
) -> None:
    """Run several independent groups on a measure and aggregate them."""
    measure_id = _full_id(measure_id)
    try:
        report = run_multigroup(
            measure_id, n_groups=groups, group_size=size, seed=seed,
            stub=stub, budget_usd=budget, provider=provider,
        )
    except RefusalError as e:
        console.print(f"[red]REFUSED:[/red] {e}")
        raise typer.Exit(code=2)
    console.print(report.render())


@app.command("persuasion-graph")
def persuasion_graph(
    measure_id: str = typer.Argument(..., help="Measure id, e.g. wa_i1631 or i1631"),
    n: int = typer.Option(12, help="Number of personas"),
    seed: int = typer.Option(42),
    stub: bool = typer.Option(False, help="Run without LLM calls"),
    provider: str = typer.Option("gemini", help="Model family: gemini | anthropic | ollama"),
) -> None:
    """Counterfactual leave-one-speaker-out influence on the final vote (§5.5)."""
    from backtest.persuasion import run_persuasion_graph

    measure_id = _full_id(measure_id)
    try:
        rows = run_persuasion_graph(measure_id, n_personas=n, seed=seed,
                                    stub=stub, provider=provider)
    except RefusalError as e:
        console.print(f"[red]REFUSED:[/red] {e}")
        raise typer.Exit(code=2)
    for r in rows:
        console.print(
            f"[green]{r.speaker_id}[/green] | {r.n_statements} stmts "
            f"| |shift| {r.mean_abs_shift:.3f} | signed {r.mean_signed_shift:+.3f} "
            f"| {'above' if r.above_noise else 'within'} noise floor {r.noise_floor:.3f}"
        )


@app.command("contamination-probe")
def contamination_probe(
    measures: list[str] = typer.Option(None, help="Restrict to specific measure ids"),
    seeds: str = typer.Option("1", help="Comma-separated seed list"),
    stub: bool = typer.Option(False, help="Run without LLM calls"),
    provider: str = typer.Option("gemini", help="Model family: gemini | anthropic | ollama"),
) -> None:
    """Probe the model's cold prior knowledge of each measure's outcome.

    Measures LLM-priors contamination — the backtest's central confound.
    Probe the same provider and model that the backtest deliberates with.
    """
    from backtest.contamination import run_contamination_probe

    mids = None
    if measures:
        mids = [_full_id(m) for m in measures]
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    results = run_contamination_probe(measure_ids=mids, seeds=seed_list, stub=stub,
                                      provider=provider)
    for r in results:
        my = f"{r.model_yes_pct:.1f}%" if r.model_yes_pct is not None else "—"
        actual = "sealed" if r.actual_yes_pct is None else f"{r.actual_yes_pct:.1f}%"
        color = "red" if r.flag in ("HIGH", "MODERATE", "CLAIMS") else "green"
        console.print(
            f"[{color}]{r.measure_id}[/{color}] (seed {r.seed}) | knows={r.model_knows} "
            f"| model {my} vs actual {actual} | flag {r.flag}"
        )


@app.command("list-measures")
def cmd_list_measures() -> None:
    """List available measure YAML files."""
    for m in list_measures():
        console.print(f"- {m}")


@app.command("refusal-check")
def refusal_check(framing: str = typer.Argument(..., help="Framing to test")) -> None:
    """Test the input-side refusal check on a framing string."""
    res = check_request(framing)
    if res.refused:
        console.print(f"[red]REFUSED:[/red] {res.reason}")
        raise typer.Exit(code=1)
    console.print("[green]OK:[/green] framing passes the input-side refusal check.")


@app.command()
def info() -> None:
    """Show repo layout / status."""
    docs = [
        "README.md",
        "docs/methodology.md",
        "docs/aup.md",
        "docs/adr/0001-methodology-deliberative-polling.md",
        "docs/adr/0002-persona-library-v1.md",
    ]
    for d in docs:
        marker = "[green]ok[/green]" if Path(d).exists() else "[red]missing[/red]"
        console.print(f"- {d}  {marker}")


if __name__ == "__main__":
    app()
