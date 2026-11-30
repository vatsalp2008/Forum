# Measure files for v0.4 (ADR-005)

Each measure is one YAML file, `backtest/measures/<state>/<measure_id>.yaml`. A v0.4 file has two layers:
- **The redacted layer** (ADR-004 rules): candidate R (v0.3.1) reads it. It is also the cold vote's framing and the discussion's briefing.
- **The open layer** (ADR-005 B3): what a voter reads in the booth and in the official guide, plus who supports and opposes the measure.

`python -m backtest.check_measures_v04` checks every 2026 file against these rules.

## Fields

```yaml
measure_id: ga_a1                 # file stem; lower case
title: "Georgia Amendment 1 — <short subject>"
year: 2026
state: GA
designation: "Amendment 1"        # exactly as in backtest/test_set/eligible_2026.csv
election_date: "2026-11-03"       # the eligible list's election_date (8 measures were on August ballots)
topic: taxes                      # the topic column of backtest/test_set/eligible_2026.csv, unchanged
split: dev                        # dev or test (backtest/test_set/split_v04.txt)
type: legislatively referred constitutional amendment   # the type column of the eligible list
identity: open                    # every 2026 measure: shown to voters as printed

pass_threshold:                   # from law, never from the outcome
  rule: "simple majority"         # e.g. "55% of votes on the measure", "60%", "two-thirds",
                                  #      "majority of all ballots cast in the election"
  share: 50                       # yes share (% of votes on the measure) needed; null if the rule
                                  # counts blank ballots (Minnesota amendments)
  source: "Ga. Const. art. X, sec. I, para. II"

# ---- Redacted layer (ADR-004 rules: no year, no designation or bill number, no outcome words,
#      no endorsements). Written as for v0.3.
framing: >-
  <State> is considering a policy that would ... Should the policy be enacted?
briefing: >-
  100-240 words of neutral facts: current law, what changes, cost, effective timing, then
  supporters' and opponents' main arguments in one sentence each.
briefing_sources:
- <kinds of sources, with no names, numbers or dates>
pro_arguments: [three, roughly equal length to the con side]
con_arguments: [three]

# ---- Open layer (ADR-005 B3). Verbatim from official sources wherever they exist.
packet:
  ballot_title: "<official ballot title as printed, or null>"
  ballot_question: >-
    <the exact question voters saw, as printed on the ballot>
  summary: >-
    <the official summary or explanation (voter guide, attorney general or legislative
    council), at most 250 words; trimmed, never reworded>
  fiscal_note: >-
    <the official fiscal impact statement, at most 150 words, or null if none was published>
  arguments_for:                  # the official guide's arguments, excerpted (each <= 120 words);
  - "..."                         # null if the state publishes none (the redacted pair is used)
  arguments_against:
  - "..."

cues:                             # candidate C only
  legislative_vote:               # referrals: the final passage votes; null for citizen measures
  - chamber: House
    yes: 160
    no: 8
    by_party: "Republicans 98-0, Democrats 62-8"   # null if the record has no party breakdown
  supporters:                     # state parties, the governor, major statewide groups, as published
  - "Georgia Republican Party"    # before November 3, 2026; [] if none found
  opponents:
  - "..."

checker_allow:                    # optional, at most 5: official names that contain words the
- "Fast and Accurate Election Results Act"   # outcome check would flag, so official text stays verbatim

packet_provenance:                # one entry per source used in packet, cues or pass_threshold
- what: ballot question
  source: "Georgia Secretary of State, 2026 constitutional amendments booklet"
  url: "https://web.archive.org/web/20261028120000/https://sos.ga.gov/..."
  date: "2026-10-28"              # publication or archive capture date; before election day

provenance: [...]                 # the redacted layer's exact citations, as in ADR-004
```

## Rules the checker enforces

1. **Identity and split:** `identity: open`, `year: 2026`. `split`, `type` and `topic` match the eligible list and `split_v04.txt`.
2. **No result anywhere, in either layer:** no `ground_truth` until results are recorded under ADR-005 A4, and no outcome language. Outcome language means vote shares, "voters approved/rejected", "approved/rejected by voters", "passed/failed at the polls", "election results", "won/lost". Legislative passage ("passed the Senate 37–0") is allowed in `cues`.
3. **Redacted layer (as ADR-004):**
   - The framing ends with "Should the policy be enacted?".
   - Three arguments a side, with a length ratio of 0.7–1.4.
   - A briefing of 100–240 words.
   - No year, ballot identifier, designation or "endorse".
4. **Open layer:**
   - A ballot question is present.
   - The summary is at most 250 words, the fiscal note at most 150, and each argument at most 120.
   - Referrals have a legislative vote or an explicit `null` with a note in `packet_provenance` saying why.
5. **Sources:**
   - Every `packet_provenance` entry has a URL and a date before the measure's `election_date`: on or before 2026-11-02 for November 3, on or before the day before for the August ballots.
   - An Internet Archive URL's capture timestamp must be on or before that same day.
   - Results pages (URLs containing "results", "returns", "canvass" or "electionresults") are refused.
