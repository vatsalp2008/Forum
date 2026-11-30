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


def render_persona_backstory(persona: Persona, topic: str | None = None) -> str:
    """Background, party, ideology and the topic's views, in plain English with
    no numbers, codes, years or survey names (ADR-003 A4)."""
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
