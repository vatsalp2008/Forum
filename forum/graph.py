"""Deliberative Polling protocol implemented as a LangGraph workflow.

Nodes:
    pre_vote      -> initial stance per persona (DP phase 1; no information yet)
    briefing      -> moderator presents balanced briefing (DP phase 2)
    deliberate    -> R rounds of speaker-selection + statements (DP phase 3)
    post_vote     -> final stance per persona (DP phase 4)

What each agent sees:
    - From phase 2 on, the moderator's briefing is *pinned* into every citizen's
      context. It used to sit in the rolling window of recent statements and
      fell out of view: only 6 of 20 speakers and none of the final voters saw it.
    - A speaker sees the last SPEAKER_CONTEXT_STATEMENTS citizen statements
      (conversational recency).
    - A final voter sees the whole citizen transcript, as a real DP participant
      who sat through the discussion would.

Contamination control (methodology §4): no agent sees the measure's title,
ballot number, or year. Curated materials pass through redact_curated, and
model output passes through redact_generated before other agents see it.
"""

from __future__ import annotations

import hashlib
import math
import random
from datetime import UTC, datetime
from typing import Any

from langgraph.graph import END, StateGraph

from forum.determinism import stable_hash
from forum.llm import LLMClient, generate_json, json_bool
from forum.prompts import (
    BRIEFING_CONTEXT,
    CITIZEN_DELIBERATE_PROMPT,
    CITIZEN_SYSTEM_PROMPT,
    CRITIC_FACT_CHECK_PROMPT,
    DISCUSSION_SUMMARY_PROMPT,
    MEMORY_LINE,
    MEMORY_LINE_V04,
    MODERATOR_BRIEFING_PROMPT,
    PROMPT_VERSION,
    PROMPT_VERSION_V04,
    SUMMARY_CONTEXT,
    TRANSCRIPT_CONTEXT,
    VOTE_PROMPT_FINAL,
    VOTE_PROMPT_FINAL_V04,
    VOTE_PROMPT_INFORMED_V04,
    VOTE_PROMPT_INITIAL,
    VOTER_SYSTEM_PROMPT_V04,
    briefing_sides,
    leaning_words,
    render_packet,
    render_persona_backstory,
)
from forum.redaction import measure_number, redact_curated, redact_generated
from forum.state import DeliberationState, MeasureSpec, Statement, Vote

MODERATOR = "moderator"
# The moderator's end-of-discussion summary (ADR-004 E3, v0.3.1), saved in the
# room like any statement. It is never part of the transcript speakers see.
SUMMARY_SPEAKER = "moderator-summary"

# How many recent citizen statements a speaker sees when taking a turn.
SPEAKER_CONTEXT_STATEMENTS = 6

# Whether the final vote is reminded of the voter's first-vote leaning
# (ADR-003 B1). Pre-registered fallback: set False if the "minds still change"
# behavior check fails, and bump PROMPT_VERSION.
FINAL_VOTE_MEMORY = True

# ADR-004 E3, pre-registered revision v0.3.1 (applied only if check 7a or 7b
# fails): final voters read the briefing and a moderator's balanced summary of
# the points raised, in place of the raw transcript.
FINAL_VOTE_SUMMARY = True   # v0.3.1, applied 2026-11-29 (ADR-004 deviation log)


# ---------- what agents see ----------

def briefing_text(statements: list[Statement]) -> str:
    """The moderator's briefing (empty before phase 2)."""
    for s in statements:
        if s.speaker_id == MODERATOR:
            return s.text
    return ""


def format_transcript(
    statements: list[Statement],
    limit: int | None = None,
    exclude_speaker: str | None = None,
    viewer_id: str | None = None,
) -> str:
    """Citizen statements in order (the briefing is pinned separately).

    limit keeps only the most recent N; exclude_speaker drops one speaker's
    statements (used by the counterfactual persuasion graph); the viewer's own
    statements are marked "(you)", after the id so every line keeps its
    "- {speaker_id} " prefix.
    """
    lines = [s for s in statements
             if s.speaker_id not in (MODERATOR, SUMMARY_SPEAKER) and s.speaker_id != exclude_speaker]
    if limit is not None:
        lines = lines[-limit:]
    if not lines:
        return "(no statements yet)"
    out = []
    for s in lines:
        flag = " [flagged by fact-checker]" if s.flagged_by_critic else ""
        you = " (you)" if viewer_id is not None and s.speaker_id == viewer_id else ""
        out.append(f"- {s.speaker_id}{you} (round {s.round}){flag}: {s.text}")
    return "\n".join(out)


def post_vote_context(
    statements: list[Statement],
    exclude_speaker: str | None = None,
    viewer_id: str | None = None,
) -> tuple[str, str]:
    """(briefing, transcript) a final voter sees.

    Shared by the post_vote node and the persuasion graph, so a counterfactual
    vote differs from the real final vote *only* by the removed speaker.
    """
    return briefing_text(statements), format_transcript(
        statements, exclude_speaker=exclude_speaker, viewer_id=viewer_id)


def summary_text(statements: list[Statement]) -> str:
    """The moderator's end-of-discussion summary, or "" if there is none."""
    for s in statements:
        if s.speaker_id == SUMMARY_SPEAKER:
            return s.text
    return ""


def summarize_discussion(
    llm: LLMClient, measure: MeasureSpec, statements: list[Statement], seed: int,
    exclude_speaker: str | None = None,
) -> str:
    """A balanced list of the points raised, each once (v0.3.1). The persuasion
    graph asks for one without a speaker, so its counterfactual vote differs
    from the real one only by that speaker's points."""
    number, year = _redaction_keys(measure)
    resp = llm.generate(
        model=llm.moderator_model,
        system="You are an impartial deliberation moderator.",
        user=DISCUSSION_SUMMARY_PROMPT.format(
            framing=redact_curated(measure.framing, number),
            transcript=format_transcript(statements, exclude_speaker=exclude_speaker),
        ),
        temperature=0.4,
        seed=seed,
    )
    return redact_generated(resp.text or "[empty summary]", number, year)


# ADR-005: a v0.4 room records a private informed vote, after the official
# packet and before any briefing or discussion, as this round.
INFORMED_ROUND = 1


def first_votes(votes: list[Vote], variant: str | None = None) -> dict[str, float]:
    """Each persona's leaning before the discussion, for the memory line: the
    first (round-0) vote, or in a v0.4 room the informed vote."""
    rnd = INFORMED_ROUND if variant else 0
    return {v.persona_id: v.stance for v in votes if v.round == rnd}


def memory_line(first_vote: float | None, variant: str | None = None) -> str:
    if first_vote is None:
        return ""
    template = MEMORY_LINE_V04 if variant else MEMORY_LINE
    return template.format(leaning=leaning_words(first_vote))


def _citizen_system(persona, briefing: str = "", topic: str | None = None, packet: str = "") -> str:
    system = CITIZEN_SYSTEM_PROMPT + "\n\n" + render_persona_backstory(persona, topic)
    if packet:
        system += "\n\nThe official information you read before the briefing:\n" + packet
    if briefing:
        system += "\n\n" + BRIEFING_CONTEXT.format(briefing=briefing)
    return system


def _voter_system(persona, topic: str | None, extra: str = "") -> str:
    """v0.4 vote calls (ADR-005 B4): the voter prompt and the backstory."""
    system = VOTER_SYSTEM_PROMPT_V04 + "\n\n" + render_persona_backstory(persona, topic)
    return system + ("\n\n" + extra if extra else "")


def _redaction_keys(measure: MeasureSpec) -> tuple[str | None, int | None]:
    return measure_number(measure.measure_id), measure.year


# ---------- helpers ----------

def _parse_vote(obj: dict) -> tuple[float, float, str]:
    """A vote must carry a finite numeric stance; anything else is unusable.

    The stance alone sets the yes-share (backtest.metrics.predicted_yes_share_weighted),
    so it is never defaulted. Confidence is recorded but feeds no metric, so a
    missing or malformed one falls back to 0.5.
    """
    stance = float(obj["stance"])
    if not math.isfinite(stance):
        raise ValueError(f"non-finite stance {stance!r}")
    try:
        confidence = float(obj.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    if not math.isfinite(confidence):
        confidence = 0.5
    return stance, confidence, str(obj.get("rationale", ""))[:600]


def _parse_fact_check(obj: dict) -> tuple[bool, str | None]:
    """The fact-checker must say flagged true/false; its note is optional."""
    return json_bool(obj["flagged"]), str(obj.get("note") or "")[:300] or None


def _vote_for_persona(
    llm: LLMClient,
    persona,
    measure: MeasureSpec,
    round_num: int,
    seed: int,
    briefing: str = "",
    transcript: str = "",
    first_vote: float | None = None,
    summary: str = "",
    variant: str | None = None,
) -> Vote:
    """One persona's vote. Round 0 is the first vote (no information yet);
    any later round is the final, private vote, reminded of the persona's
    first-vote leaning when first_vote is given (ADR-003 B1, B4). A final vote
    reads either the transcript or, under v0.3.1, the moderator's summary.

    In a v0.4 room (variant P or C, ADR-005 B4) every vote uses the voter
    prompt; the informed vote (INFORMED_ROUND) reads the official packet, and
    the final vote reads it again with the briefing, the summary and a memory
    of the informed leaning. The cold vote (round 0) is unchanged."""
    number, _ = _redaction_keys(measure)
    framing = redact_curated(measure.framing, number)
    vote_seed = seed + stable_hash(persona.persona_id, 100_000)
    if variant and round_num == INFORMED_ROUND:
        system = _voter_system(persona, measure.topic)
        user = VOTE_PROMPT_INFORMED_V04.format(packet=render_packet(measure, seed, variant == "C"))
        vote_seed = seed + stable_hash(persona.persona_id + "|informed", 100_000)
    elif variant and round_num > 0:
        extra = BRIEFING_CONTEXT.format(briefing=briefing) if briefing else ""
        if summary:
            extra += "\n" + SUMMARY_CONTEXT.format(summary=summary)
        system = _voter_system(persona, measure.topic, extra)
        memory = memory_line(first_vote, variant)
        user = VOTE_PROMPT_FINAL_V04.format(packet=render_packet(measure, seed, variant == "C"),
                                            memory=f" {memory}" if memory else "")
    elif variant:
        system = _voter_system(persona, measure.topic)
        user = VOTE_PROMPT_INITIAL.format(framing=framing)
    else:
        system = _citizen_system(persona, briefing, measure.topic)
        if summary:
            system += "\n" + SUMMARY_CONTEXT.format(summary=summary)
        elif transcript:
            system += "\n" + TRANSCRIPT_CONTEXT.format(transcript=transcript)
        if round_num == 0:
            user = VOTE_PROMPT_INITIAL.format(framing=framing)
        else:
            memory = memory_line(first_vote) if FINAL_VOTE_MEMORY else ""
            user = VOTE_PROMPT_FINAL.format(framing=framing, memory=f" {memory}" if memory else "")
    stance, confidence, rationale = generate_json(
        llm,
        model=llm.citizen_model,
        system=system,
        user=user,
        temperature=0.6,
        seed=vote_seed,
        parse=_parse_vote,
    )
    return Vote(
        persona_id=persona.persona_id,
        round=round_num,
        stance=max(0.0, min(1.0, stance)),
        confidence=max(0.0, min(1.0, confidence)),
        rationale=rationale,
    )


# ---------- nodes ----------

def make_pre_vote_node(llm: LLMClient):
    def node(state: DeliberationState) -> DeliberationState:
        measure = state["measure"]
        personas = state["personas"]
        seed = state.get("seed", 0)
        votes = list(state.get("votes", []))
        for p in personas:
            votes.append(_vote_for_persona(llm, p, measure, round_num=0, seed=seed,
                                           variant=state.get("variant")))
        return {**state, "votes": votes, "current_round": 0}
    return node


def make_informed_vote_node(llm: LLMClient):
    """ADR-005 B4: each persona reads the official packet and votes privately,
    before any briefing or discussion."""
    def node(state: DeliberationState) -> DeliberationState:
        measure, seed, variant = state["measure"], state.get("seed", 0), state.get("variant")
        votes = list(state.get("votes", []))
        for p in state["personas"]:
            votes.append(_vote_for_persona(llm, p, measure, round_num=INFORMED_ROUND, seed=seed,
                                           variant=variant))
        return {**state, "votes": votes}
    return node


def make_briefing_node(llm: LLMClient):
    def node(state: DeliberationState) -> DeliberationState:
        measure = state["measure"]
        statements = list(state.get("statements", []))
        seed = state.get("seed", 0)
        number, year = _redaction_keys(measure)
        bullet = lambda items: "\n".join(f"- {redact_curated(x, number)}" for x in items)  # noqa: E731
        first_side, second_side = briefing_sides(seed)
        arguments = {"FOR": measure.pro_arguments, "AGAINST": measure.con_arguments}
        resp = llm.generate(
            model=llm.moderator_model,
            system="You are an impartial deliberation moderator.",
            user=MODERATOR_BRIEFING_PROMPT.format(
                framing=redact_curated(measure.framing, number),
                facts=redact_curated(measure.briefing, number),
                sources=bullet(measure.briefing_sources),
                first_side=first_side,
                second_side=second_side,
                first_args=bullet(arguments[first_side]),
                second_args=bullet(arguments[second_side]),
            ),
            temperature=0.4,
            seed=seed,
        )
        statements.append(
            Statement(
                speaker_id=MODERATOR,
                round=0,
                text=redact_generated(resp.text or "[empty briefing]", number, year),
                issued_at=datetime.now(UTC),
            )
        )
        return {**state, "statements": statements}
    return node


def make_deliberate_node(llm: LLMClient):
    def node(state: DeliberationState) -> DeliberationState:
        measure = state["measure"]
        personas = state["personas"]
        statements = list(state.get("statements", []))
        seed = state.get("seed", 0)
        current_round = state.get("current_round", 0) + 1
        rng = random.Random(seed + current_round)
        number, year = _redaction_keys(measure)
        briefing = briefing_text(statements)
        facts = redact_curated(measure.briefing, number)
        framing = redact_curated(measure.framing, number)
        variant = state.get("variant")
        first = first_votes(state.get("votes", []), variant)
        packet = render_packet(measure, seed, variant == "C") if variant else ""

        # Speaker selection: pick K speakers per round; round-robin biased by speaking count.
        speak_counts = {p.persona_id: 0 for p in personas}
        for s in statements:
            if s.speaker_id != MODERATOR:
                speak_counts[s.speaker_id] = speak_counts.get(s.speaker_id, 0) + 1
        eligible_sorted = sorted(personas, key=lambda p: (speak_counts[p.persona_id], p.persona_id))
        speakers_this_round = eligible_sorted[: max(1, len(personas) // 3)]
        rng.shuffle(speakers_this_round)

        for speaker in speakers_this_round:
            user_prompt = CITIZEN_DELIBERATE_PROMPT.format(
                round_num=current_round,
                total_rounds=measure.n_rounds,
                framing=framing,
                memory=memory_line(first.get(speaker.persona_id), variant),
                recent_statements=format_transcript(
                    statements, limit=SPEAKER_CONTEXT_STATEMENTS, viewer_id=speaker.persona_id),
            )
            resp = llm.generate(
                model=llm.citizen_model,
                system=_citizen_system(speaker, briefing, measure.topic, packet),
                user=user_prompt,
                temperature=0.7,
                seed=seed + current_round * 1000 + stable_hash(speaker.persona_id, 100_000),
            )
            text = redact_generated(resp.text or "[empty]", number, year)

            # Critic fact-check against the curated briefing facts. v0.4 rooms drop
            # it (ADR-005 B4): it flagged 8 of 4,800 v0.3 statements at 30% of the calls.
            flagged, note = False, None
            if not variant:
                flagged, note = generate_json(
                    llm,
                    model=llm.critic_model,
                    system="You are a fact-checker. Be precise; do not flag normative disagreement.",
                    user=CRITIC_FACT_CHECK_PROMPT.format(statement=text, facts=facts),
                    temperature=0.0,
                    seed=seed,
                    parse=_parse_fact_check,
                )

            statements.append(
                Statement(
                    speaker_id=speaker.persona_id,
                    round=current_round,
                    text=text,
                    issued_at=datetime.now(UTC),
                    flagged_by_critic=flagged,
                    critic_note=note,
                )
            )

        finished = current_round >= measure.n_rounds
        return {**state, "statements": statements, "current_round": current_round, "finished": finished}
    return node


def final_vote(
    llm: LLMClient,
    persona,
    measure: MeasureSpec,
    statements: list[Statement],
    seed: int,
    first_vote: float | None,
    exclude_speaker: str | None = None,
    variant: str | None = None,
) -> Vote:
    """A persona's final vote, with exactly the context the post_vote node
    gives it. The persuasion graph calls this too (with exclude_speaker), so a
    counterfactual differs from the real vote only by the removed speaker."""
    briefing, transcript = post_vote_context(
        statements, exclude_speaker=exclude_speaker, viewer_id=persona.persona_id)
    summary = ""
    if FINAL_VOTE_SUMMARY:
        summary = (summary_text(statements) if exclude_speaker is None
                   else _counterfactual_summary(llm, measure, statements, seed, exclude_speaker))
        summary = summary or summarize_discussion(llm, measure, statements, seed)
    return _vote_for_persona(
        llm, persona, measure,
        round_num=measure.n_rounds + 1,
        seed=seed,
        briefing=briefing,
        transcript="" if summary else transcript,
        first_vote=first_vote,
        summary=summary,
        variant=variant,
    )


_SUMMARY_CACHE: dict[tuple[str, str, int, str, str], str] = {}


def _counterfactual_summary(llm, measure, statements, seed, exclude_speaker: str) -> str:
    """One summary per removed speaker, shared by every voter in that counterfactual.

    Keyed by content, not object identity: a long-running worker frees rooms and
    Python reuses their ids, so an id key could hand one room another room's
    summary (ADR-005 review)."""
    digest = hashlib.sha256("\n".join(f"{s.speaker_id}\t{s.round}\t{s.text}"
                                      for s in statements).encode()).hexdigest()
    key = (str(getattr(llm, "model_version", type(llm).__name__)), measure.measure_id, seed,
           exclude_speaker, digest)
    if key not in _SUMMARY_CACHE:
        _SUMMARY_CACHE[key] = summarize_discussion(llm, measure, statements, seed, exclude_speaker)
    return _SUMMARY_CACHE[key]


def make_post_vote_node(llm: LLMClient):
    def node(state: DeliberationState) -> DeliberationState:
        measure = state["measure"]
        personas = state["personas"]
        statements = state.get("statements", [])
        votes = list(state.get("votes", []))
        seed = state.get("seed", 0)
        variant = state.get("variant")
        first = first_votes(votes, variant)
        if FINAL_VOTE_SUMMARY and not summary_text(statements):
            statements = [*statements, Statement(
                speaker_id=SUMMARY_SPEAKER, round=measure.n_rounds + 1,
                text=summarize_discussion(llm, measure, statements, seed),
                issued_at=datetime.now(UTC))]
        for p in personas:
            votes.append(final_vote(llm, p, measure, statements, seed, first.get(p.persona_id),
                                    variant=variant))
        return {**state, "statements": statements, "votes": votes}
    return node


# ---------- graph wiring ----------

def _route_after_deliberate(state: DeliberationState) -> str:
    return "post_vote" if state.get("finished") else "deliberate"


def build_graph(llm: LLMClient, variant: str | None = None) -> Any:
    """v0.3.1 flow: pre_vote -> briefing -> deliberate x n -> post_vote. A v0.4
    room adds the informed vote after pre_vote; a P room stops there."""
    builder: StateGraph = StateGraph(DeliberationState)
    builder.add_node("pre_vote", make_pre_vote_node(llm))
    builder.add_node("briefing", make_briefing_node(llm))
    builder.add_node("deliberate", make_deliberate_node(llm))
    builder.add_node("post_vote", make_post_vote_node(llm))

    builder.set_entry_point("pre_vote")
    if variant:
        builder.add_node("informed_vote", make_informed_vote_node(llm))
        builder.add_edge("pre_vote", "informed_vote")
        if variant == "P":
            builder.add_edge("informed_vote", END)
        else:
            builder.add_edge("informed_vote", "briefing")
    else:
        builder.add_edge("pre_vote", "briefing")
    builder.add_edge("briefing", "deliberate")
    builder.add_conditional_edges("deliberate", _route_after_deliberate, {
        "deliberate": "deliberate",
        "post_vote": "post_vote",
    })
    builder.add_edge("post_vote", END)
    return builder.compile()


def run_deliberation(
    llm: LLMClient,
    measure: MeasureSpec,
    personas: list,
    seed: int,
    variant: str | None = None,
) -> DeliberationState:
    if variant not in (None, "P", "C"):
        raise ValueError(f"variant must be None, 'P' or 'C', got {variant!r}")
    if variant and measure.identity != "open":
        raise ValueError(f"{measure.measure_id}: a v0.4 room needs a measure with identity: open")
    graph = build_graph(llm, variant)
    initial: DeliberationState = {
        "measure": measure,
        "personas": personas,
        "statements": [],
        "votes": [],
        "current_round": 0,
        "cost_usd": 0.0,
        "finished": False,
        "seed": seed,
        "mode": "stub" if llm.stub else "live",
        "model_version": "stub" if llm.stub else llm.model_version,
        "prompt_version": f"{PROMPT_VERSION_V04}-{variant}" if variant else PROMPT_VERSION,
        "variant": variant,
    }
    final = graph.invoke(initial, config={"recursion_limit": 50})
    final["cost_usd"] = llm.meter.spent_usd
    return final  # type: ignore[return-value]
