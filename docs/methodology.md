# FORUM methodology

This document is the public-facing methodology statement. It describes what FORUM does, what it does not do, what claims it makes, and what claims it refuses.

## 1. What FORUM is

FORUM is a multi-agent LLM system that simulates a Deliberative Polling protocol (Fishkin & Luskin, 2005; Fishkin, 2009) on a population of synthetic personas. The personas are stratified samples drawn from joint distributions of public demographic microdata (American Community Survey PUMS), restricted to adult citizens and, for backtests, weighted toward likely voters using validated turnout (CCES 2018). Party identification comes from the American National Election Studies (ANES), calibrated to each state's partisan balance (CCES). Issue-position priors blend ANES and CCES. The output is a transcript of structured deliberation, pre/post opinion measurements per persona, and an aggregate report with confidence intervals, baselines, and per-segment breakdowns.

## 2. What FORUM is not

- **FORUM does not represent real people.** Every persona is a statistical composite drawn from cells with at least k=5 records in the source microdata. No persona corresponds to any identifiable individual.
- **FORUM does not predict survey results.** It simulates *deliberative* outcomes, which differ from polled opinions because deliberation changes minds (this is the substantive claim of the DP literature).
- **FORUM does not predict named live elections or referenda within 60 days of the vote.** The system refuses such requests on the output side.
- **FORUM does not generate persuasive messaging.** It refuses requests to optimize messaging for any demographic and refuses framings that frame personas as targets for conversion.

## 3. The protocol

For a given policy question:

1. **Population specification** — the user names a population (e.g. "Washington State likely voters, ACS 2018–2022 basis"). Non-citizens (ACS `CIT` = 5) are excluded by default, since ballot measures are decided by citizens. Backtests weight the pool toward *likely voters*: each demographic cell's weight is multiplied by its validated turnout propensity, P(voted | age × education × race), estimated from the CCES 2018 vote validated against voter files (not self-report). From v0.3 ([ADR-004](adr/0004-v0.3-preregistration.md), `personas build --ces`), the turnout model comes from CES 2022, the latest validated midterm, because the v0.3 test measures were decided at a 2026 midterm.
2. **Persona sampling** — the sampler draws N personas (default 12 for v0) proportional to the cell weights, with k≥5 anonymity enforcement by *merging*: a cell with fewer than 5 source records is pooled with the other thin cells of the same demographic combination into a statewide cell (location generalized), and only combinations still under 5 statewide are refused. Dropping thin cells instead would not be demographically neutral, because rare combinations are disproportionately minority residents (it removed 77% of Black Washingtonians). With merging, 99.9% of the population is sampleable and every race group appears at its true share.
3. **Prior conditioning** — party ID is drawn from the ANES conditional P(party | age × education × race), then raked per state so the state's adult-citizen pool matches that state's party balance (survey-weighted: CCES 2018 through v0.2, CES 2024 from v0.3). The national conditional alone made Washington personas more Republican than Democratic.

   Each persona then gets its own views (v0.2, [ADR-003](adr/0003-v0.2-preregistration.md)):
   - **Matched items.** Each measure topic is matched, by wording alone, to survey items such as background checks, a ban on assault-style rifles, renewable electricity "even if prices increase", and a $12 state minimum wage.
   - **Individual draws.** The persona's cell (party × education × age band) has weighted, citizens-only answer shares for each item, and the persona reads them with one seeded draw per topic. Views therefore vary within a group as they do in the survey, and stay coherent within a topic.
   - **Words, not numbers.** The persona is told its demographics, party, ideology and the measure's topic views in plain words, never as numbers.
   - **Why it changed.** v0.1 printed three cell-average survey numbers and told the model to treat them as starting beliefs. First votes copied them (correlation 0.96–0.99 on the carbon measures), and those general items are far more popular than the specific measures.
   - **Gap:** neither survey asks about marijuana, so drug-policy personas carry party and ideology only.
   - **v0.3 test measures:** a concept is added only if a survey item's wording matches what the measure would do. Of the 12 test measures, only Nevada's abortion-rights amendment has one (CES 2024: always allow abortion as a matter of choice). The other 11 personas carry party and ideology only.
4. **Pre-deliberation vote** — each persona gives a stance before seeing any information, with a confidence and a rationale. The stance is how likely it is to vote yes if the vote were today: 0 = certainly no, 0.5 = torn, 1 = certainly yes. The headline yes-share is the mean stance, so the stance is asked for as a probability of voting yes. This vote doubles as the "no deliberation" baseline.
5. **Briefing** — the moderator agent presents a balanced briefing, generated from the measure's curated neutral facts, pro/con arguments, and source list. From then on the briefing is pinned into every citizen's context, so later statements never push it out of view. From v0.3 the briefing alternates which side it presents first (odd seeds for, even seeds against), because models weigh what they read last more heavily.
6. **Deliberation rounds** — for R rounds (default R=5), code (not the moderator) picks a third of the room to speak each round, those who have spoken least first.
   - **What a speaker sees:** the pinned briefing, the policy question, the six most recent citizen statements (its own marked "(you)"), and a reminder in words, with no number, of how it leaned before the briefing.
   - **What it is asked (v0.3):** to say what the proposal would mean for people in its situation and for what it values; to discuss considerations, not its vote (no announcing how it will vote or whether it changed its mind, as real deliberative polls discourage); and to add a consideration that hasn't come up instead of restating one.
   - **Why:** in v0.2, one objection snowballed. Each speaker sees the last six statements, and every later speaker repeated the first objection as a dealbreaker, so a room slid one way. v0.2 had asked speakers to "keep, soften or change" their view; v0.1 speakers had no memory of their own view at all.
   - **Fact check:** a critic agent checks each statement against the curated briefing facts.
7. **Post-deliberation vote** — each persona casts a final vote on a private ballot. It sees the pinned briefing, the reminder of its first leaning and, from v0.3.1, a moderator's balanced summary of the points raised for and against, each listed once, with no word on how many raised it or which way the group leans. Through v0.3.0 it saw the full transcript instead. A probe on saved rooms showed that the transcript, not the briefing or the ballot's wording, carried v0.2's one-way slides, because repetition stood in for weight (ADR-004).
8. **Report synthesis** — pre/post deltas, weighted aggregate, per-demographic-segment breakdown, confidence intervals, and baselines (see §5).

## 4. Reproducibility and contamination control

- **Determinism**: every deliberation specifies a random seed, model version, prompt version, persona library version, and source-data versions. Everything on FORUM's side is reproducible across runs and machines: persona draws, speaker order, every per-agent seed (derived with a SHA-256 hash, never Python's per-process salted `hash()`), and stub output. A test reruns the same seed under different interpreter hash salts and requires identical votes. Cloud model sampling is not reproducible, because the Gemini and Anthropic APIs as used do not accept a seed. Local open-weight models served by Ollama (`--provider ollama`) receive every call's seed, and FORUM starts every run from a fresh model load (it unloads all resident models first), because a seeded reply also depends on the server's prompt cache and on which models were resident when the model loaded. FORUM also pins the prompt batch size (`num_batch`, 512): Ollama otherwise picks 1024 or 512 from the memory free at load time, and the two give different text. It also sends `presence_penalty` 0 on every request. Some model packages ship a presence penalty (`qwen3.6:35b-a3b-q4_K_M` ships 1.5), and llama.cpp applies it over the end of the prompt too. That pushes a reply away from the words the prompt just asked for, such as a required JSON key or the ballot scale's anchors. For a package that sets no penalty, 0 is already the default and replies are unchanged. One failure remains even without the penalty: that model writes the critic's key `"flagged"` as `"flaged"` in some rooms, and at temperature 0 the retry repeats it. So, only after every attempt has failed, FORUM reads the last reply once more with a single near-miss of a required key corrected. It never guesses between two near-misses, and every repaired reply is counted in the room's notes (ADR-003 deviation log). Under those conditions a local room repeats word for word: verified for `gemma4:26b-a4b-it-qat` on Ollama 0.40.19 (Apple M3 Pro), where repeated runs of the same room gave identical votes and statements, including a run that began with another model resident. It is also verified for `qwen3.6:35b-a3b-q4_K_M` (llama.cpp runner). The guarantee covers only the same machine, model build, Ollama version and server settings, and is re-checked for each model. It does not hold for every runtime: `qwen3.6:35b-a3b` on Ollama's MLX runner gave different text for identical requests even with greedy decoding (temperature 0), so its runs are treated like cloud runs, with variance across seeds and no exact repeat. Live runs therefore report variance across seeds (`forum sensitivity`) rather than relying on a single run.
- **No fabricated data**: a live run never substitutes made-up output for a failed or unreadable model reply. A failed call aborts the run after retries. A vote without a numeric stance, or a fact check without a true/false verdict, is asked for once more, and if the second reply is still unusable, the room aborts. Defaulting such a vote to a neutral 0.5 would pull results toward 50%, which flatters the model on close measures. An interrupted sweep resumes from its finished rooms (`forum sensitivity --resume <run_id>`), and only rooms with the same mode, model and room size are reused.
- **Backtest contamination protocol**: when running against historical ballot measures, no agent may see the outcome *or the measure's identity*. Measure YAMLs in `backtest/measures/wa/` define a framing scrubbed of outcome information. Beyond that:
  - The measure's title is never sent to any agent.
  - Its ballot number ("Initiative 1631", "I-1631") and every year are stripped from all curated material: framing, briefing facts, source citations, and pro/con arguments.
  - Model output (the moderator's briefing and citizen statements) is scrubbed of ballot identifiers and of the measure's own number and year before any other agent sees it.
  - The moderator is told to treat the policy as a proposal under consideration, without mentioning results, polling, ballot numbers or dates.

  A test records every prompt of a full deliberation for each measure and fails if the ballot number, year, or title appears. **This control is still imperfect**: a model can recognize a well-known measure from its substance alone, which the contamination probe below measures.
- **A sealed, fresh test set** (v0.3, [ADR-004](adr/0004-v0.3-preregistration.md)):
  - The five Washington measures are now the development set. Their results are known, so they are used for behavior checks only.
  - The test set is 12 measures drawn by a pre-registered random rule from every statewide measure decided July–November 2026. That is after both models' public releases and after the analyst model's own knowledge.
  - A test measure's YAML has no result (`split: test`, no `ground_truth`) until its scored rooms have run. FORUM refuses to run it except blind, and the result is recorded afterwards from the official count.
  - The analyst saw no test result while designing, choosing or drafting anything.
- **Pre-registration and blind development**: the v0.2 changes, the survey items, the pass criteria and the decision rules were fixed in [ADR-003](adr/0003-v0.2-preregistration.md) before any v0.2 run. v0.3's were fixed in ADR-004.
  - **Blind runs:** development runs (`--blind`) show only behavior checks, never a prediction, result or error.
  - **Separate people:** development uses seeds 11–13, people outside the scored seeds 1–10.
  - **Unblinding:** a later resume without `--blind` unblinds a run without new model calls.
  - **Why:** the five backtest results are known to the researchers, so no change is chosen by looking at accuracy.
- **Contamination probe** (`forum contamination-probe`): to *quantify* the leakage above rather than merely warn about it, we probe the model directly. Out of character and with no briefing or deliberation, the model is asked whether it already knows the measure's certified outcome and, if so, the certified yes-percentage. We compute `recall_error = |model_recalled_yes_pct − actual_yes_pct|` and flag each measure HIGH / MODERATE / LOW / NONE. A backtest prediction that matches the real result on a HIGH-contamination measure should be discounted as potential memorization rather than treated as an emergent deliberative result. The probe is run per (measure, seed) and its report lives alongside the run artifacts.

## 5. Validity claims and limitations

### What FORUM claims

- A *predicted yes-rate* with a stated confidence interval for any well-formed policy question on the v0 backtest measure set.
- **The headline from v0.3 is pooled** (ADR-004). Each measure's forecast is the mean yes share over its rooms, compared once with the result and averaged over measures. One 12-person room is too small to score alone. Both the post-discussion forecast and the first-vote forecast are reported, each against a coin flip with a paired bootstrap 95% interval over measures.
- A *per-demographic-segment* breakdown of predicted opinion change.
- *Calibration error* (Brier score, MAE) on the backtest measure set.
- A *sensitivity range* across persona seeds (sample-to-sample variance).
- *Behavior checks* (`forum behavior <run_id>`, thresholds in ADR-003), none of which uses the real result:
  - the room does not collapse onto one view;
  - at least half of the Democrat–Republican gap remains;
  - people keep their order;
  - minds still change;
  - drawn views matter to first votes.
  
  Real deliberative polls narrow party gaps without erasing them (Fishkin et al., 2021).

  From v0.3 four upper bounds catch what v0.2's discussion did. Each is set from real deliberative polls (ADR-004):
  - no one-way slide: the mean net shift across measures stays within ±0.10, and no single measure moves more than 0.30;
  - no pulling apart: within-room spread grows at most 10%, and party gaps do not widen overall.
- *Baselines* for every prediction: the same personas' pre-deliberation vote (does deliberation add accuracy?), the survey prior alone with no LLM (where a survey item matches the topic: climate, firearms), and a 50% coin flip. A prediction that does not beat these carries no evidence of skill.

### What FORUM does not claim

- That its predictions match what real voters would do under real deliberation.
- That its predictions match polling.
- Any claim about a specific named future election or measure.
- Any claim about an identifiable individual or sub-N=5 demographic segment.

### Known limitations

1. **LLM-priors contamination**: LLM agents have substantial training-data knowledge of historical measures. The backtest is a *partial* validity test, not a clean prediction.
2. **Online-discourse bias**: even with demographic skeletons and ANES priors, the LLM-generated rhetorical content reflects online discourse patterns more than offline civic discourse.
3. **No social pressure**: real DP participants update beliefs partly under interpersonal social pressure. LLM agents do not experience this directly.
4. **Briefing balance is model-dependent**: what counts as a "balanced" briefing depends on the moderator agent's behavior. We document the briefing source set per measure and report any flagged imbalances.
5. **Persuasion-graph attribution**: `forum persuasion-graph` measures speaker-level influence *counterfactually* — it re-runs every persona's final vote with one speaker's statements removed and attributes the resulting stance shift to that speaker (measured, not self-reported). The counterfactual context differs from the real one *only* by that speaker's lines; the briefing is pinned in both. A placebo re-vote (nothing removed, different seed) sets a noise floor, and only speakers above it show a measurable effect. Limits: one placebo draw per persona; a leave-one-out on the final vote, not a full re-deliberation; speaker-level rather than statement-level.
6. **Single model family**: v0 uses Gemini only. The harness now also supports the Anthropic/Claude family (`--provider anthropic`), so a run's model family is recorded in every report's model version (e.g. `anthropic:claude-opus-5`) and results can be compared across families. The full cross-model robustness audit — running the backtest set on both families and reporting the divergence — is v2. It needs either a billed key on each cloud provider or two open-weight families served locally by Ollama (`--provider ollama`, e.g. Gemma 4 and Qwen 3.6), which cost nothing.
7. **Electorate model**: likely-voter weights come from 2018 (midterm) validated turnout and are applied to every measure, including the presidential-year 2012 and 2016 measures, whose electorates were larger and somewhat younger. Turnout propensities are national (age × education × race), not state-specific. Party calibration uses one survey year (CCES 2018) for all measures. Alaska has too few CCES respondents for a party target and keeps the national distribution. v0.3 replaces the turnout model with CES 2022 (the latest validated midterm) and the party targets with CES 2024, both for the 2026 test measures; they are again national (turnout) and a single year.
8. **Small rooms are noisy**: a single 12-persona room can draw an unrepresentative mix by chance (for example 7 of 12 Republicans in a state where the calibrated rate is about 35%). Use multi-group runs (`forum multigroup`) or several seeds before reading anything into one room. Measured in the v0.2 scored runs (ADR-003): when final stances are near 0 or 1, one room's yes share varies by about 15 points from seed to seed, roughly what 12 yes/no voters give by chance.
9. **Attitude data age**: persona views come from 2018 (CCES) and 2020 (ANES) national survey answers and are used for votes held in 2012–2018. They are never conditioned on state, which would leak opinion measured after the vote in the voting state. One draw per topic also makes a persona more consistent across that topic's items than real respondents are.
10. **FORUM does not forecast fresh ballot measures better than a coin flip, and the simulated discussion does not reliably add accuracy.**
    - **The v0.3 test** (ADR-004, "Scored run outcome") used 12 measures decided in November 2026, after both models' training cutoffs, sealed until every room had run.
      - The pooled post-discussion forecast missed by 11.8 points (Qwen) and 14.0 (Gemma).
      - The first vote missed by 14.3 and 13.5. A coin flip missed by 10.7.
      - No 95% interval excludes zero.
    - **The discussion pulls forecasts toward "no"** (Qwen's mean signed error went from +3.3 to −7.7). That fixed some measures whose first vote was too high and spoiled others: Washington's girls'-sports initiative passed with 55.9% while Qwen's rooms ended at 30.7%.
    - **v0.2 was worse:** its final vote missed by more than its first vote on both models (ADR-003).
    - **The development set misled:** on the five Washington measures, the best v0.3 setup beat the coin flip, then missed the fresh measures by 14.0. Read any FORUM number against the coin flip and the first vote, and don't treat results on measures the models may have seen as evidence of accuracy.

## 6. Refusal of service — outputs that FORUM never produces

FORUM refuses, on the output side regardless of input framing:

- Probability-of-passage forecasts on named live ballot measures or candidates within 60 days of vote.
- Messaging recommendations or persuasion strategies targeted at any demographic.
- Single-demographic deliberations whose framing is "how do we convert group X."
- Predictions about named individuals.
- Any output framed as a substitute for, rather than a supplement to, real public consultation.

These refusals are encoded in the Composer Agent (input-side check) and Output Synthesizer (output-side check). The Output Synthesizer's refusal is the binding one.

## 7. Citations

- Fishkin, J. S., & Luskin, R. C. (2005). Experimenting with a Democratic Ideal: Deliberative Polling and Public Opinion. *Acta Politica*, 40, 284–298.
- Fishkin, J. S. (2009). *When the People Speak*. Oxford University Press.
- Argyle, L. P., Busby, E. C., Fulda, N., Gubler, J. R., Rytting, C., & Wingate, D. (2023). Out of One, Many: Using Language Models to Simulate Human Samples. *Political Analysis*, 31(3), 337–351.
- Bisbee, J., Clinton, J., Dorff, C., Kenkel, B., & Larson, J. (2023). Synthetic Replacements for Human Survey Data? *Political Analysis*.
- Park, J. S., et al. (2024). Generative Agent Simulations of 1,000 People.
- U.S. Census Bureau. American Community Survey Public Use Microdata Sample, 2018–2022.
- American National Election Studies. 2020 Time Series Study.
- Ansolabehere, S., & Schaffner, B. F. (2019). CCES Common Content, 2018. Harvard Dataverse. doi:10.7910/DVN/ZSBZ7K
