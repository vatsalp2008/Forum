# Addendum: adding the v0.4 open layer to an existing measure file

Some measure files already exist from an earlier version: the 12 measures ADR-004 tested, now development measures. For these, follow `curation_brief_v04.md` and `docs/measure_schema_v04.md` with four differences.

1. **Don't change any existing field.** That covers `measure_id`, `title`, `year`, `state`, `topic`, `framing`, `briefing`, `briefing_sources`, `pro_arguments`, `con_arguments`, `provenance`, `ground_truth` and `result_source`. The one exception: change `split: test` to `split: dev`.
2. **Add the new fields:**
   - `designation`, exactly as in `backtest/test_set/eligible_2026.csv`;
   - `type`, copied from the eligible list;
   - `identity: open`;
   - `pass_threshold`, `packet`, `cues` and `packet_provenance`, exactly as for a new measure.
3. **Your sources are still pre-election only.** The file already holds this measure's recorded result; that's expected, so leave it as it is. Nothing you add may mention any outcome, and don't open results pages.
4. **Run the checker on your files.** It must print `ok`:

```
.venv/bin/python -m backtest.check_measures_v04 <measure_id> [...]
```

The checker accepts the result block on a development measure. If it reports a problem in a field you were told not to change, report it; don't fix it.
