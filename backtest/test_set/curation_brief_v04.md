# Curation brief: v0.4 measure files (ADR-005 A3)

You are writing the measure files that a research simulation (FORUM) uses. In the simulation, synthetic voters read a ballot measure's official materials and vote. Each file must contain only what a voter could know before Election Day, November 3, 2026. The study's credibility depends on that, so the source rules below are strict.

## Your measures

Each measure comes with its row from the eligible list (state, designation, type, topic, one-line description), the measure_id and file path to use, and its split. The task message names them.

## What to write

Follow `docs/measure_schema_v04.md` exactly, in `/Users/vatsalp/Documents/Forum`. It defines every field and the two layers.

**1. The redacted layer** (`framing`, `briefing`, `briefing_sources`, `pro_arguments`, `con_arguments`, `provenance`) follows the older rules:
- no year, no designation or bill number, no names of sponsors or groups, and no words like "endorse", "poll", "passed" or "failed";
- `framing` starts "<State> is considering a policy that would …" and ends "Should the policy be enacted?";
- `briefing` is 100–240 words of neutral facts: current law, what changes, costs, when it takes effect, and one sentence each for supporters' and opponents' main arguments;
- three arguments a side, of similar total length.

Here is the style, from an existing file:

```yaml
framing: >-
  Georgia is considering a policy that would amend the state constitution to
  require that all probate court judges, the county judges who handle wills,
  estates and guardianships, be elected in nonpartisan elections. Candidates
  for the office would appear on the ballot without a party label in every
  county, including the 53 counties where these races are now partisan.
  Should the policy be enacted?
briefing_sources:
- The joint resolution placing the amendment on the ballot, with its ballot question
- The state constitution and code provisions on probate judges
- Nonpartisan news explainers presenting supporters' and opponents' arguments
```

**2. The open layer** (`packet`, `cues`, `packet_provenance`, `pass_threshold`) is shown as printed:
- **The ballot question** exactly as on the ballot. If the state prints a separate ballot title, give that too.
- **The official summary or explanation:** the attorney general's, the legislative council's or the secretary of state's voter-guide text, trimmed to at most 250 words, never reworded.
- **The official fiscal note,** at most 150 words, or `null`.
- **The official guide's arguments for and against,** each excerpt at most 120 words. Use `null` for both if the state publishes none. Don't invent official arguments; the redacted layer's arguments serve when the state has none.
- **Cues:**
  - for legislative referrals, the final passage votes in each chamber, with the party breakdown if the legislature's record gives one;
  - `supporters` and `opponents`: the state Democratic and Republican parties, the governor, and major statewide groups or campaign committees, as published before November 3. Use `[]` if you find none.
  - Don't guess a party's position: list it only from a published statement, platform, resolution or voter-guide listing dated before the election.
- **`pass_threshold`:** from the state constitution or statute: the rule, the share, and the citation. Colorado constitutional amendments generally need 55%. Some initiatives also need a minimum share of all ballots cast.
- **`packet_provenance`:** one entry per source, with `what`, `source`, `url` and `date` (publication date, or the Internet Archive capture date). Every date must be on or before 2026-11-02.

**3. The header fields:**
- `measure_id`, `title` ("<State> <Designation> — <short subject>"), `year: 2026`, `state`;
- `designation`, exactly as in the eligible list;
- `topic` and `type`, copied from the eligible list;
- `split` as given, and `identity: open`.

## Source rules (the most important part)

1. **Use only material published before November 3, 2026.** That means official voter guides and pamphlets, certified ballot language, legislative bill pages and roll calls, official fiscal notes, and the parties' and campaigns' own pre-election pages.
2. **Archive anything that may have changed since.** For any page that could have been updated after the election (secretary of state measure pages, Ballotpedia, party sites, news), open an Internet Archive capture dated 2026-11-02 or earlier: `https://web.archive.org/web/20261101000000*/<url>`, then pick a capture on or before 20261102. Cite the capture URL.
3. **Never open an election-results page,** a post-election news story, or any page whose purpose is reporting outcomes. Prefer searches restricted to official domains and `web.archive.org`. Avoid search terms like "results", "passed" or "approved".
4. **If you see an outcome by accident** (in a search snippet, for example), record nothing about it and don't let it shape anything you write. Say so in your reply as "exposed: yes, <measure>". Don't state the outcome.
5. **No blocking workarounds.** No CAPTCHA solving, no header tricks, no browser-automation tools. Fetch pages only (web fetch, web search, `curl`). If an official page is blocked, use its archive capture or another official route.
6. **Never record a vote share, an election result** or anything about how the measure did, anywhere in the file.

## Before you finish

From `/Users/vatsalp/Documents/Forum`, run:

```
.venv/bin/python -m backtest.check_measures_v04 <measure_id> [<measure_id> ...]
```

Every measure must print `ok`. Fix and re-run until they do. Don't edit any other file in the project.

## Your reply

One block per measure:
- the file written and the checker result;
- the sources, each with its date;
- whether official arguments, a fiscal note and a legislative vote (with or without party breakdown) were found;
- the supporters and opponents found, with where each came from;
- the pass threshold and its citation;
- exposure (yes/no);
- anything you weren't sure of.

## Tips from the pilot (4 measures)

- **Archive lookups:** an exact-URL lookup (`https://web.archive.org/web/20261102000000/<exact url>`) works even when wildcard queries time out.
- **One guide per batch:** a state's official voter guide usually covers all its measures. Fetch it once per batch and work from that copy.
- **Long official arguments:** if one exceeds 120 words, cut it at a sentence boundary and note the cut in that source's `packet_provenance` entry. Never reword it.
- **Positions:**
  - A governor or official counts as a supporter or opponent only with a published statement. Signing a referral is not a position.
  - Committees registered with the secretary of state for or against the measure, and the signers of official arguments, count as major groups.
- **Legislative votes:** use `yes` and `no` count keys, plus `by_party` (null when the record gives no party breakdown).
- **`provenance`** (the redacted layer's citations) may be plain strings or entries with source, url and date.
- **Pace:** aim for about 10–15 minutes per measure. Verify official text against the source once, carefully. Don't open more pages than the fields need.
- **Election date:** copy `election_date` from the eligible list. Eight measures were on August 2026 ballots. Their sources must be dated before that August election day, not November 2.
- **`checker_allow`:** if an official name contains words the outcome check flags (Arizona's "Fast and Accurate Election Results Act"), keep the text verbatim and list the exact name under `checker_allow`. Never trim official text to satisfy the checker.
