# FORUM

**A research artifact, not a product (yet).**

FORUM simulates structured deliberation among demographically grounded synthetic personas, using deliberative-polling methodology, and reports the result with full transparency about its synthetic nature. The v0 goal is one defensible artifact: a backtest of FORUM's predictions against past Washington State ballot measures, with full methodology, code, and per-measure error tables.

## What FORUM is

A multi-agent LLM system that:
- Samples synthetic personas from joint distributions of public demographic microdata (ACS PUMS): adult citizens, weighted toward likely voters with validated turnout (CCES), with party ID calibrated to each state and issue-position priors from published survey microdata (ANES + CCES).
- Runs a deliberative-polling protocol (Fishkin) over those personas: information presentation → small-group deliberation → opinion measurement.
- Produces a deliberation transcript, a weighted opinion-change report, and a per-segment outcome breakdown.
- Backtests its predictions against resolved ballot measures and reports calibration error alongside baselines: the personas' own pre-deliberation vote, survey priors with no LLM, and a coin flip.

## What FORUM is not

- **Not a prediction of what real people think.** Personas are statistical composites; outputs are simulated deliberative outcomes, not survey results.
- **Not a representation of any individual.** No persona corresponds to any real person.
- **Not an election forecaster.** FORUM does not predict named live elections or referenda.
- **Not a messaging tool.** FORUM refuses to generate persuasive messaging targeted at any demographic.
- **Not production-grade software.** v0 is a CLI-driven research artifact.

See [docs/methodology.md](docs/methodology.md) for the full methodological position.

## Status

v0, in development. Solo-maintained. Free-tier-only stack.

**Latest scored result (v0.3, [ADR-004](docs/adr/0004-v0.3-preregistration.md)):** on 12 ballot measures decided in November 2026, after the models' training cutoffs and sealed until every simulated room had run, FORUM did not beat a coin flip. The pooled forecast missed the real yes share by 11.8–14.3 points; a coin flip missed by 10.7. See limitation 10 in [docs/methodology.md](docs/methodology.md).

## Quick start

```bash
# Requires Python 3.11+
uv sync                                 # install dependencies
echo "GEMINI_API_KEY=..." > .env        # default model: gemini-2.5-flash-lite
forum personas build --state WA --cces # build persona library (needs ACS+ANES+CCES data)
forum deliberate i1631                 # run a single deliberation
forum backtest                          # run all measures, emit per-measure reports
forum sensitivity --n 12 --seeds 1,2,3,4,5
                                        # sensitivity sweep across seeds (with CIs)
forum contamination-probe              # measure LLM prior-knowledge leakage
forum refusal-check "predict the next election"
                                        # test the input-side refusal layer
```

**Population scope.** Personas are adult citizens, sampled per-state by
default. Backtests weight them toward likely voters, using CCES 2018 validated
turnout, and calibrate party ID to the state's own partisan balance, so `--cces`
is required for backtests. Preview a population with
`forum personas sample --state WA --likely-voters`. Load ACS nationally
(`personas build --national --cces`) to sample across states with `--state US`.
The v0 measure set is WA-only, so national sampling matters once national
measures are added.

A single deliberation in stub mode (no API key needed) is the fastest way to
verify everything works: `forum deliberate i1631 --stub`. The full pipeline
runs end-to-end and produces a report with pseudo-random stances. Every report
is stamped `Mode: STUB` or `Mode: LIVE` so stub output is never mistaken for a
real result.

**Live runs and quota.** Live mode calls the model API and fails loudly on
errors rather than fabricating data — set `stub=True` for offline runs. That
includes replies the model garbles: an unreadable vote or fact check is asked
for once more, then stops the run. It is never replaced by a neutral default.
Google's free tier caps requests per day (as low as ~20/day for some models),
which is below a single full deliberation (65 calls for 12 personas).

- **Choose the model:** `FORUM_GEMINI_MODEL=gemma-4-31b-it` runs every role on
  that model. For example, Gemma 4 is free on the same key. It must be listed in
  `forum/budget.py` PRICING, and reports are stamped with it.
- **Resume a sweep:** `forum sensitivity` prints its run id. If a sweep stops
  (daily cap, timeouts), `forum sensitivity --resume <run_id>` reuses every
  finished room and runs only the rest. It continues the sweep's own measures,
  seeds and room size (recorded in the run's `sweep.json`). Use the same model
  as before; FORUM refuses to mix rooms from different setups.
- **Pacing:** tune with `FORUM_LLM_MIN_INTERVAL_S` and `FORUM_LLM_MAX_RETRIES`.
- **Blind development:**
  - `forum sensitivity --blind` hides every prediction and real result and writes only the behavior checks (`behavior.md`).
  - Resuming the run without `--blind` unblinds it with no new model calls.
  - `forum behavior <run_id>` scores any finished run on the pre-registered behavior checks ([ADR-003](docs/adr/0003-v0.2-preregistration.md)).
- **Persona views (v0.2):** personas carry individually drawn survey views. After updating, rebuild them with `forum personas build --skip-acs --cces`; live runs refuse a library without them.
- **v0.3 electorate data:** `forum personas build --skip-acs --cces --ces` also replaces the state party targets with CES 2024 and the turnout model with CES 2022, the latest validated midterm. CES files are free (CC0) on the Harvard Dataverse; see `personas/ces_loader.py`.
- **Development and test sets (ADR-004):**
  - Measures carry `split: dev` (the five Washington measures FORUM was developed on) or `split: test` (a fresh, sealed set decided after the models' training cutoffs).
  - `forum sensitivity` runs the dev set unless given `--measures` or `--split test`.
  - A test measure has no recorded result until its scored runs finish, so it runs only with `--blind`. Adding the result to its YAML and resuming without `--blind` scores every room, with no model calls.
- **Headline:** `sensitivity.md` leads with pooled forecasts. Each measure's forecast is the mean over its rooms, taken after the discussion and at the first vote, compared with a coin flip with a 95% interval over measures. One 12-person room is too noisy to score alone.

**Local models (free, no quota).** `--provider ollama` runs FORUM on
open-weight models served on your own machine by [Ollama](https://ollama.com):
no API key, no daily cap, no "high demand" errors. On a 36 GB Apple-silicon Mac:

```bash
brew install ollama && brew services start ollama
ollama pull gemma4:26b-a4b-it-qat     # the default local model (16 GB)
forum backtest --provider ollama --measures wa_i1631 --n 4
FORUM_OLLAMA_MODEL=qwen3.6:35b-a3b-q4_K_M forum sensitivity --provider ollama   # a second family
```

FORUM sets the context window itself (`FORUM_OLLAMA_NUM_CTX`, default 16384)
and refuses a prompt that would not fit, because Ollama would otherwise silently
drop the prompt's beginning (the persona and the briefing). Every call passes
its seed, local calls are not paced, and tokens are metered at $0.
`FORUM_OLLAMA_URL` points at another server. Probe the model you deliberate
with: `forum contamination-probe --provider ollama`.

Each run starts from a fresh model load with a pinned prompt batch size
(`FORUM_OLLAMA_NUM_BATCH`, default 512; Ollama would otherwise choose it from
free memory). With a GGUF build served by llama.cpp (such as the Gemma default
or `qwen3.6:35b-a3b-q4_K_M`), the same room then repeats word for word.
Every request also sets `presence_penalty` to 0. Some model packages ship one,
and it bends replies away from words the prompt just used. If a JSON reply
still misses a required key after every attempt, FORUM reads it once more with
a single obvious misspelling corrected (Qwen writes "flaged"), and counts that
in the room's notes.
Ollama's MLX builds (such as `qwen3.6:35b-a3b` on Apple silicon) do not repeat
exactly and cannot force JSON output, so FORUM asks them for JSON in the prompt
and still validates every reply.

**Cross-model robustness (v2).** Runs can use a second model family for the
cross-model audit in [docs/methodology.md](docs/methodology.md) §5.6:

```bash
echo "ANTHROPIC_API_KEY=..." >> .env
forum deliberate i1631 --provider anthropic   # default claude-opus-5
FORUM_ANTHROPIC_MODEL=claude-haiku-4-5 forum deliberate i1631 --provider anthropic
```

The Anthropic path meters real token usage, so the `--budget` cap actually
binds (unlike the free Gemma tier). A Claude API key needs credit balance —
the free "Evaluation access" plan has none.

## Repository layout

```
docs/                     methodology, ADRs
  adr/                    architecture decision records
lit-review/               summaries of foundational sources
personas/                 schema, sampler, priors loaders
forum/                    agent graph (LangGraph DP protocol)
backtest/                 harness, metrics, measure ground-truth
  measures/wa/            per-measure YAML definitions
tests/                    pytest suite
```

## Acceptable use

FORUM is licensed under Apache 2.0, but the system itself refuses certain uses. See `docs/aup.md`. In short:

- No election prediction within 60 days of a named vote
- No persuasive-messaging generation
- No targeting of named demographics for conversion
- Public-sector deployments must publish full deliberation logs within 90 days

## Contributing / advising

This is an open methodological project. If you are a political scientist, public-policy methodologist, or civic-tech researcher and want to advise, open an issue or email the maintainer.

## License

Apache 2.0 — see [LICENSE](LICENSE).
