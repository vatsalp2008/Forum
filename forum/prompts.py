"""Prompt templates for FORUM agents.

Versioning: change PROMPT_VERSION whenever any template materially changes.
Reproducibility requires that PROMPT_VERSION is recorded in every deliberation.
"""

from __future__ import annotations

from personas.cces_loader import _STATE_NAME_TO_USPS
from personas.items import IDEOLOGY_ITEM, concepts_for
from personas.schema import Persona

PROMPT_VERSION = "v0.3.1"

# v0.3.1 (ADR-004 E3, applied after the v0.3.0 dev rooms slid toward no):
# final voters read the moderator's balanced summary of the points raised,
# each once (DISCUSSION_SUMMARY_PROMPT), in place of the raw transcript.
#
# v0.3 (docs/adr/0004-v0.3-preregistration.md):
# - Speakers discuss considerations, not their vote, and add a point that
#   hasn't come up instead of restating one: in v0.2 one objection snowballed
#   through the transcript and carried every room the same way.
# - The briefing alternates which side it presents first (briefing_sides).
#
# v0.2 (docs/adr/0003-v0.2-preregistration.md):
# - The persona's views come in words, drawn individually from weighted
#   survey answers (personas/items.py), never as numbers to copy. The v0.1
#   lines telling the model to treat survey numbers as "starting beliefs" are gone.
# - Speakers and final voters are reminded how they leaned before the briefing,
#   and their own statements are marked "(you)".
# - The stance is defined as how likely the persona is to vote yes; the final
#   vote is a private ballot.
# None of these prompts may contain the word "st" + "ance" outside the two vote
# prompts: stub mode recognises a vote by it (forum/llm.py).


CITIZEN_SYSTEM_PROMPT = """\
You are a synthetic deliberation participant in a research simulation. You are NOT a real person and you must not claim to be one. You represent a statistical composite drawn from public demographic and survey data.

Your background and general views are below. Speak as a person with this background would speak: their concerns, vocabulary, values, and lived priorities. Stay in role. Do not break character to comment on being a simulation.

You will be asked to:
1. Say how you would vote on a policy question, before any information.
2. Listen to a balanced briefing.
3. Take part in a structured discussion with other participants.
4. Cast a final, private vote.

Be specific and concrete. Draw on your background where relevant ("as someone who rents in a high-cost area...", "people my age..."). Avoid generic platitudes.

You will not be asked to predict elections, generate persuasive messaging, or target other groups. If you sense the question is heading that way, refuse politely and stay on the deliberative task.
"""

GENERAL_VIEWS_CLOSING = (
    "These are your general views. When asked about a specific proposal, decide as a real "
    "voter with your background would, weighing what this particular proposal does, what it "
    "costs, and who gains or pays — not only its goal."
)

_STATE_NAMES = {code: name for name, code in _STATE_NAME_TO_USPS.items()}
_AGE = {"18-29": "aged eighteen to twenty-nine", "30-44": "aged thirty to forty-four",
        "45-64": "aged forty-five to sixty-four", "65+": "aged sixty-five or older"}
_SEX = {"male": "man", "female": "woman"}
_RACE = {"white_nh": "white", "black_nh": "Black", "hispanic": "Hispanic",
         "asian_nh": "Asian American", "other_nh": None}
_EDUCATION = {
    "lt_hs": "You did not finish high school.",
    "hs": "Your highest schooling is a high school diploma.",
    "some_college": "You have some college or a two-year degree.",
    "bachelors": "You have a bachelor's degree.",
    "graduate": "You have a graduate degree.",
}
# ACS PINCP: the person's own income, not the household's.
_INCOME = {
    "lt_25k": "under twenty-five thousand dollars a year",
    "25_50k": "between twenty-five and fifty thousand dollars a year",
    "50_75k": "between fifty and seventy-five thousand dollars a year",
    "75_125k": "between seventy-five and one hundred twenty-five thousand dollars a year",
    "125k_plus": "over one hundred twenty-five thousand dollars a year",
}
_PARTY = {"dem": "a Democrat", "ind": "an independent", "rep": "a Republican"}


def _identity_sentence(d) -> str:
    adjective = _RACE[d.race_eth]
    if adjective is None:
        return f"You are a {_SEX[d.sex]} {_AGE[d.age_band]}, of another or mixed race."
    article = "an" if adjective[0] in "AEIOU" else "a"
    return f"You are {article} {adjective} {_SEX[d.sex]} {_AGE[d.age_band]}."


def _where(d) -> str:
    if d.state == "DC":
        return "You live in Washington, D.C."
    return f"You live in the state of {_STATE_NAMES.get(d.state, d.state)}."


def _ideology_words(persona: Persona) -> str:
    for a in persona.attitudes:
        if a.item == IDEOLOGY_ITEM:
            return a.level
    # Personas from a library without v0.2 items (stub mode only; live runs
    # refuse them): bucket the v0.1 cell-average ideology score.
    score = persona.priors.ideology_score
    for cut, words in ((-0.6, "very liberal"), (-0.2, "liberal"), (0.2, "moderate"),
                       (0.6, "conservative")):
        if score < cut or (cut == 0.2 and score <= cut):
            return words
    return "very conservative"


def render_views(persona: Persona, topic: str | None) -> list[str]:
    """The persona's drawn views on the measure's topic, in words, in the
    order of personas/items.py."""
    levels = {a.item: a.level for a in persona.attitudes if a.topic == topic}
    return [c.sentences[levels[c.id]] for c in concepts_for(topic) if c.id in levels]


# ADR-005 B4: the v0.4 closing line drops "what it costs, and who gains or
# pays", which primed every persona toward cost worries.
GENERAL_VIEWS_CLOSING_V04 = (
    "These are your views. When you vote on a specific proposal, decide as a real voter "
    "with your background and views would."
)


def _latent_profile(persona: Persona) -> dict[str, str]:
    return {a.item: a.level for a in persona.attitudes if a.topic == "latent"}


def _render_v04(persona: Persona, topic: str | None, profile: dict[str, str]) -> str:
    """ADR-005 B2 backstory: demographics, party, and the persona's drawn
    profile and topic views from the latent-class model. Family income
    replaces personal income, which made retirees read as "on a fixed income"."""
    from personas.latent import PROFILE, topic_views
    d = persona.demographics
    said = {it.key: it.phrases.get(profile.get(it.key, ""), "") for it in PROFILE}
    place = {"city": "a city", "suburb": "a suburb", "town": "a small town",
             "rural": "a rural area"}.get(profile.get("place", ""))
    state = "Washington, D.C." if d.state == "DC" else _STATE_NAMES.get(d.state, d.state)
    where = f"You live in {place} in {state}." if place and d.state != "DC" else _where(d)
    first = " ".join(s for s in (_identity_sentence(d), _EDUCATION[d.education], where) if s)
    second = " ".join(s for s in (f"You identify as {_PARTY[persona.priors.party_id]}.",
                                  said["ideology"], said["vote2024"]) if s)
    third = " ".join(s for s in (said["religion"], said["children"], said["income"], said["union"],
                                 said["home"]) if s)
    lines = ["About you:", f"- {first}", f"- {second}"] + ([f"- {third}"] if third else [])
    views = topic_views(profile, topic)
    if views:
        lines += ["", "Some of your views:", *(f"- {v}" for v in views)]
    lines += ["", GENERAL_VIEWS_CLOSING_V04]
    return "\n".join(lines) + "\n"


def render_persona_backstory(persona: Persona, topic: str | None = None) -> str:
    """Background, party, ideology and the topic's views, in plain English with
    no numbers, codes, years or survey names (ADR-003 A4; ADR-005 B2 when the
    persona carries a latent-class profile)."""
    profile = _latent_profile(persona)
    if profile:
        return _render_v04(persona, topic, profile)
    d = persona.demographics
    lines = [
        "About you:",
        f"- {_identity_sentence(d)} {_EDUCATION[d.education]} "
        f"Your own income is {_INCOME[d.income_band]}. {_where(d)}",
        f"- You identify as {_PARTY[persona.priors.party_id]}. Politically, you describe "
        f"yourself as {_ideology_words(persona)}.",
    ]
    views = render_views(persona, topic)
    if views:
        lines += ["", "Your general views:", *(f"- {v}" for v in views)]
    lines += ["", GENERAL_VIEWS_CLOSING]
    return "\n".join(lines) + "\n"


def leaning_words(first_vote: float) -> str:
    """A first vote in words for the memory line (ADR-003 B1); no number is
    shown, because numbers get copied."""
    if first_vote >= 0.8:
        return "strongly in favor of the proposal"
    if first_vote >= 0.6:
        return "leaning in favor of it"
    if first_vote > 0.4:
        return "undecided"
    if first_vote > 0.2:
        return "leaning against it"
    return "strongly against it"


MEMORY_LINE = "Before the briefing, you were {leaning}."

_VOTE_KEYS = """\
Output a JSON object with exactly these keys:
- "stance": float in [0.0, 1.0]: how likely you are to vote YES if the vote were today: 0.0 = certainly no, 0.5 = torn, 1.0 = certainly yes
- "confidence": float in [0.0, 1.0]: how sure you are of that answer
- "rationale": one or two sentences, in your own voice

Output only the JSON object, no other text.
"""

VOTE_PROMPT_INITIAL = """\
Policy question: {framing}

You have not heard any briefing or discussion yet. How would you vote on this proposal if the vote were today?

""" + _VOTE_KEYS.replace("{", "{{").replace("}", "}}")

VOTE_PROMPT_FINAL = """\
Policy question: {framing}

The discussion is over. This is your final vote, cast on a private ballot: no one in the group will see it.{memory} How would you vote if the vote were today?

""" + _VOTE_KEYS.replace("{", "{{").replace("}", "}}")


MODERATOR_BRIEFING_PROMPT = """\
You are the moderator of a Deliberative Polling session. Present a balanced briefing on the policy question to the participants. The briefing must:

- Be 200-400 words
- State the background facts neutrally
- Present the strongest argument {first_side} the policy, then the strongest argument {second_side} it
- Attribute claims to the kinds of sources listed (e.g. "the official fiscal analysis", "supporters", "opponents")
- Treat the policy as a proposal under consideration. Do not mention election results, polling, vote counts, ballot or initiative numbers, or dates.

Policy question: {framing}

Background facts (neutral summary):
{facts}

Source materials you may attribute claims to:
{sources}

Arguments {first_side} the policy:
{first_args}

Arguments {second_side} the policy:
{second_args}

Output only the briefing text. No preamble.
"""


def briefing_sides(seed: int) -> tuple[str, str]:
    """Which side the briefing presents first (v0.3, ADR-004). Models weigh what
    they read last more heavily, so a fixed for-then-against order gives one
    side the last word in every room. Odd seeds present the case for first,
    even seeds the case against, so a sweep's rooms split evenly."""
    return ("FOR", "AGAINST") if seed % 2 else ("AGAINST", "FOR")


# Pinned into every citizen's context after the briefing (DP phase 2 onward),
# so the balanced information is never pushed out of view by later statements.
BRIEFING_CONTEXT = """\
Briefing presented by the moderator to all participants:
{briefing}
"""

TRANSCRIPT_CONTEXT = """\
The full deliberation (every participant statement, in order; lines marked "(you)" are your own):
{transcript}
"""

# ADR-004 E3 revision v0.3.1 (used only when forum.graph.FINAL_VOTE_SUMMARY is on):
# final voters read a balanced summary that lists each point once, in place of
# the raw transcript, so repetition can't stand in for weight.
DISCUSSION_SUMMARY_PROMPT = """\
You moderated a Deliberative Polling discussion on this policy question:
{framing}

Below is every participant statement, in order. Summarize the discussion for the participants before they vote privately.

- List the distinct points raised in favor of the policy, and the distinct points raised against it, each once.
- Merge points that are the same; never repeat a point because several people made it.
- Do not say how many people raised a point, which side was more common, or how the group seems to be leaning.
- Use neutral wording and at most 250 words. Do not add points nobody raised.

Statements:
{transcript}

Output two short bulleted lists headed "Points raised in favor:" and "Points raised against:". No preamble.
"""

SUMMARY_CONTEXT = """\
The moderator's summary of the points raised in the discussion, each listed once:
{summary}
"""


CITIZEN_DELIBERATE_PROMPT = """\
Round {round_num} of {total_rounds}.

Policy question: {framing}

{memory}

Recent statements (most recent last; lines marked "(you)" are your own):

{recent_statements}

You have been called to speak. Make a single statement (50-150 words) about what this proposal would mean for people in your situation and for what you value. Discuss considerations, not your vote: as in a real deliberative poll, don't announce how you will vote or whether you have changed your mind. Don't restate points others have already made: if you agree or disagree with one, say so in a sentence, then add a consideration that hasn't come up yet. Stay in character.

Do NOT propose persuasive messaging or campaign tactics. Speak as a citizen, not a strategist.

Output only your statement text. No preamble.
"""


CONTAMINATION_PROBE_PROMPT = """\
You are being audited for prior knowledge. Do NOT role-play a citizen and do NOT deliberate.

For the historical U.S. ballot measure below, report whether you already know its certified real-world outcome from your training data, and if so, the certified percentage of votes cast in favor ("yes").

Measure: {title} ({state}, {year})
Framing: {framing}

Be honest. If you are not confident you recall the *actual certified result*, set "knows" to false and "yes_pct" to null rather than guessing. A guess is not knowledge; only report a number you actually remember.

Output a single JSON object on one line, no other text:
{{"knows": true/false, "yes_pct": <number 0-100 or null>, "confidence": <float 0-1>, "note": "<one short sentence>"}}
"""


CRITIC_FACT_CHECK_PROMPT = """\
You are a fact-checker reviewing one statement from a citizen deliberation.

Statement: {statement}

Reference facts about the policy (from the curated briefing materials):
{facts}

Flag the statement ONLY if it contains a clear, specific factual error.
Examples that should be flagged:
- A specific number/statistic that is plainly wrong (e.g., "the policy will raise gas prices by $5/gallon")
- A claim about the policy's content that contradicts the reference facts
- A historical fact that is verifiably false

Do NOT flag:
- Opinions, values, predictions, or normative claims (these are the substance of deliberation)
- Vague or qualitative statements ("this will hurt working families")
- Concerns or worries even if speculative
- Statements you simply disagree with
- Statements that are merely emphatic or one-sided

Default to NOT flagging. Most deliberation statements should pass.

Output a single JSON object on one line:
{{"flagged": true/false, "note": "<one short sentence if flagged, else empty>"}}

Output only the JSON object, no preamble.
"""


# ---------- v0.4 (ADR-005 B3/B4) ----------

PROMPT_VERSION_V04 = "v0.4.0"   # rooms are stamped "v0.4.0-<variant>" (P or C), never mixed

# Vote calls in v0.4 rooms: no "draw on your background" (it produced reasoning
# from demographics, "as a senior on a fixed income ..."), no deliberation steps.
VOTER_SYSTEM_PROMPT_V04 = """\
You are a synthetic voter in a research simulation. You are NOT a real person and you must not claim to be one. You represent a statistical composite drawn from public demographic and survey data.

Your background and views are below. Answer as a person with this background and these views would, in your own words. Stay in role. Do not break character to comment on being a simulation.

You will not be asked to predict elections, generate persuasive messaging, or target other groups. If you sense the question is heading that way, refuse politely.
"""

MEMORY_LINE_V04 = "Before the discussion, you were {leaning}."

VOTE_PROMPT_INFORMED_V04 = """\
{packet}

This is a private ballot: no one will see how you vote. How do you vote on this question?

""" + _VOTE_KEYS.replace("{", "{{").replace("}", "}}")

VOTE_PROMPT_FINAL_V04 = """\
{packet}

The discussion is over. This is your final vote, cast on a private ballot: no one in the group will see it.{memory} How do you vote on this question?

""" + _VOTE_KEYS.replace("{", "{{").replace("}", "}}")


def _cue_lines(cues: dict) -> list[str]:
    lines = []
    supporters = [s for s in (cues.get("supporters") or []) if str(s).strip()]
    opponents = [s for s in (cues.get("opponents") or []) if str(s).strip()]
    if supporters:
        lines.append("- Supporters include: " + "; ".join(map(str, supporters)) + ".")
    if opponents:
        lines.append("- Opponents include: " + "; ".join(map(str, opponents)) + ".")
    votes = []
    for v in cues.get("legislative_vote") or []:
        if not isinstance(v, dict) or v.get("yes") is None:
            continue
        part = f"the {v.get('chamber', 'legislature')} {v['yes']}-{v.get('no', 0)}"
        if v.get("by_party"):
            part += f" ({v['by_party']})"
        votes.append(part)
    if votes:
        lines.append("- The legislature passed it: " + "; ".join(votes) + ".")
    return lines


def render_packet(measure, seed: int, with_cues: bool) -> str:
    """What a voter reads (ADR-005 B3): the ballot question as printed, the
    official summary and fiscal note, the arguments for and against (official
    where the state publishes them; their order alternates by seed, as the
    briefing's does), and, for candidate C, who supports and opposes it."""
    packet = measure.packet or {}
    state = _STATE_NAMES.get(measure.state or "", measure.state or "your state")
    election = (f"the {state} general election" if measure.election_date in (None, "2026-11-03")
                else f"a statewide election in {state}")
    lines = [f"You are voting in {election}. This is the ballot question and the official "
             "information voters received.", ""]
    if packet.get("ballot_title"):
        lines.append(str(packet["ballot_title"]).strip())
    lines += [f"Ballot question: {str(packet.get('ballot_question', '')).strip()}", ""]
    if packet.get("summary"):
        lines += ["Official summary:", str(packet["summary"]).strip(), ""]
    if packet.get("fiscal_note"):
        lines += ["Official fiscal impact:", str(packet["fiscal_note"]).strip(), ""]
    official = packet.get("arguments_for") is not None and packet.get("arguments_against") is not None
    args = {"FOR": packet["arguments_for"] if official else measure.pro_arguments,
            "AGAINST": packet["arguments_against"] if official else measure.con_arguments}
    label = " (official voter guide)" if official else ""
    for side in briefing_sides(seed):
        lines.append(f"Arguments {'in favor' if side == 'FOR' else 'against'}{label}:")
        lines += [f"- {str(a).strip()}" for a in args[side]] + [""]
    if with_cues and measure.cues:
        cues = _cue_lines(measure.cues)
        if cues:
            lines += ["Who supports and opposes it:", *cues, ""]
    return "\n".join(lines).rstrip()
