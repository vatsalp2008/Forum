# FORUM

**AI voter panels that read the official voter guide and vote on real ballot measures, tested blind against the real results.**

FORUM builds panels of synthetic voters from a large national survey and gives them the same official materials real voters get. It records how they vote and turns those votes into a forecast of each measure's yes share. The forecasts are then scored against official results, under a plan that was written down and frozen before any test result was seen.

> **Status, December 2026.** The v0.4 blind test is running.
> - The plan was frozen on December 2 (tag [`v0.4-freeze`](https://github.com/vatsalp2008/Forum/tree/v0.4-freeze)).
> - The version to test was chosen on December 4, by a fixed rule and before any test run.
> - 108 sealed 2026 ballot measures are being simulated now.
> - Every result will be published, whichever way it comes out, once all test runs finish and the official results are recorded.

## How it works

1. **Electorate.** Each state's synthetic electorate matches its 2024 voters:
   - party ID from respondents validated as 2024 voters in the Cooperative Election Study (CES 2024);
   - turnout from CES 2022 validated propensities;
   - demographics from the Census ACS.
2. **Voters.**
   - Each synthetic voter belongs to one of 16 voter types. The types come from a latent-class model fit to 36,158 CES 2024 respondents on 50 survey questions: issues, 2024 vote, religion, place, children and income.
   - Every draw is seeded, and no voter copies a real respondent.
3. **What they read.**
   - **The official packet, as printed:** the ballot title and question, the official summary, the fiscal note, and the arguments for and against.
   - **Cues, in one version:** the legislature's roll call and the published positions of the parties, the governor and major groups.
4. **Rooms of 12.**
   - Each voter casts a cold vote, reads the packet, and votes again in private.
   - In the full version, the room then discusses for five rounds and casts a final vote.
5. **Calibration.** A per-model correction, fit only on development measures, turns the panel's raw yes share into a forecast: `forecast = a_type + b × (raw − 50)`, with `b` between 0 and 1.
6. **Models.**
   - Two open-weight models: Qwen 3.6 35B-A3B and Gemma 4 26B-A4B. They're pinned by digest and served by Ollama 0.40.19 on NVIDIA H200 GPUs on Northeastern's Explorer cluster.
   - With the same seed, a room repeats word for word.

## The v0.4 blind test

The full plan, and every change made since, is pre-registered in [ADR-005](docs/adr/0005-v0.4-preregistration.md).

| | |
|---|---|
| Measures | 152 statewide ballot measures decided in 2026, in 39 states, after both models were released |
| Development | 44 measures, used to choose a version and fit its calibration |
| Test | 108 measures (33 citizen-initiated, 75 legislative referrals), sealed until every test run finishes |
| Versions declared in advance | **R**, the v0.3.1 design; **P**, packet then private vote; **C**, packet with cues and full discussion; **D**, C's vote after discussion |
| Primary question | Does the chosen version miss the real yes share by less than the type base rate (the typical yes share for each kind of measure)? "Clearly closer" requires the whole 95% interval below zero, with intervals resampling states. |
| Also reported | a coin flip, each model asked directly, partisan lean, the other versions, and winners called at each measure's legal threshold |

**Timeline**

| 2026 | Step |
|---|---|
| Nov 30 | Plan written. The 44/108 split drawn by a seeded lottery. |
| Dec 2 | Code, prompts, measures, voters, model digests and GPU type frozen. |
| Dec 2–3 | 2,640 development runs. Re-runs on different machines matched word for word. |
| Dec 4 | All 44 development results recorded, each from two independent passes. The fixed rule chose **P**. |
| Dec 4– | Contamination probe, then 6,480 test runs (108 measures × 10 panels × 3 designs × 2 models). |
| Next | 108 official results recorded in two independent passes, then unsealing and the report. |

**Development results.** These scores come from practice measures and are leave-one-out. They chose the version, so they are optimistic. The sealed test is the real check.

| On the 44 development measures | Average miss (points of yes share) | Winners called |
|---|---:|---:|
| **P, the chosen version** | **8.2** | **29 of 44** |
| D, after discussion | 8.0 | 29 of 44 |
| C | 8.3 | 30 of 44 |
| R, the v0.3.1 design | 8.7 | 31 of 44 |
| Type base rate | 10.8 | 19 of 44 |
| Coin flip | 9.5 | |
| Calling every measure "yes" | | 22 of 44 |

D had the lowest miss. P is simpler and within one paired standard error of D, so the pre-registered rule chose P.

**The previous test (v0.3) failed, and that result is published.** On 12 measures decided in November 2026, sealed until every run finished, FORUM did not beat a coin flip: its forecasts missed by 11.8–14.3 points, against 10.7 for the coin flip. The diagnosis in [ADR-005](docs/adr/0005-v0.4-preregistration.md) led to the v0.4 design.

## How the test is kept honest

- **Frozen before testing.** A tagged commit and a sha256 manifest fix the code, prompts, measure files, voters, model digests and GPU type. Every run is stamped and checked against them.
- **Blind runs.** Test runs print no forecasts. The results are recorded only after every scored run finishes.
- **Two independent passes.** Each official result is recorded by two separate script-filtered passes. A result counts only if both passes report the same yes and no counts.
- **An append-only change log.** Every deviation and every possible exposure is written down when it happens.
- **Reproducible runs.** Each job first replays a reference room and compares hashes. A room re-run on another node matches word for word.

## What FORUM is not

- **Not a survey of real people.** The voters are statistical composites, and the output is a simulated vote, not a poll.
- **Not a copy of anyone.** No synthetic voter corresponds to a real person.
- **Not an election forecaster.** FORUM does not forecast upcoming elections or referenda. It is scored only on measures already decided.
- **Not a messaging tool.** It refuses to write persuasive messaging aimed at any group.

## Running it

You need Python 3.11+. Live runs need [Ollama](https://ollama.com) and a GPU. The cluster runbook, with the pinned container, the model digests and the job scripts, is [hpc/README.md](hpc/README.md).

```bash
git clone https://github.com/vatsalp2008/Forum && cd Forum
python3 -m venv .venv && source .venv/bin/activate
pip install -r hpc/requirements-lock.txt && pip install -e . --no-deps   # pinned versions
python -m pytest -q                                                     # test suite, no model calls

# One room offline with canned replies, using the frozen v0.4 voters (seeds 1-10):
FORUM_PERSONA_MANIFEST=backtest/test_set/persona_manifest_v04.json.gz \
  forum deliberate wa_i1631 --stub --seed 1
```

**Live runs on a local GPU.** These use the same models, but results from another platform are never mixed with the H200 runs.

```bash
ollama pull qwen3.6:35b-a3b-q4_K_M && ollama pull gemma4:26b-a4b-it-qat
FORUM_PERSONA_MANIFEST=backtest/test_set/persona_manifest_v04.json.gz FORUM_OLLAMA_MODEL=qwen3.6:35b-a3b-q4_K_M \
  forum sensitivity --provider ollama --variant P --measures ar_issue1 --seeds 1 --n 12
```

**Other commands.**
- `forum contamination-probe`: checks what a model already knows about each measure.
- `forum behavior <run_id>`: scores a finished run on the pre-registered behavior checks.
- `python -m backtest.report_v04`: the choice and the test report.
- `python -m backtest.record_results_v04`: compares the two result passes.

`--provider gemini` and `--provider anthropic` also exist for exploratory runs. v0.4 uses local models only.

## Repository layout

```
forum/        room engine (LangGraph), model clients, CLI
personas/     electorate model, voter types, persona sampler
backtest/     measures, splits, result recording, analysis and reports
  measures/   one YAML per ballot measure: packet, cues, sources, recorded result
  test_set/   split, freeze manifest, persona manifest, result passes, frozen choice
hpc/          Slurm job scripts and the Explorer cluster runbook
docs/         methodology, acceptable use, decision records (adr/)
tests/        pytest suite
lit-review/   summaries of foundational sources
```

## Documentation

- [docs/methodology.md](docs/methodology.md): the methodological position and its known limitations.
- [docs/adr/](docs/adr/): decision records. ADR-005 is the current pre-registration and change log.
- [docs/measure_schema_v04.md](docs/measure_schema_v04.md): the measure file format.
- [docs/aup.md](docs/aup.md): acceptable use.

## Acceptable use

FORUM is licensed under Apache 2.0, but the system itself refuses certain uses. See [docs/aup.md](docs/aup.md). In short:

- No election prediction within 60 days of a named vote.
- No persuasive-messaging generation.
- No targeting of named demographics for conversion.
- Public-sector deployments must publish full deliberation logs within 90 days.

## Contributing and advising

This is an open methodological project. Political scientists, survey methodologists and civic-tech researchers who want to advise or collaborate are welcome to open an issue.

## License

Apache 2.0. See [LICENSE](LICENSE).
