"""What each agent sees: pinned briefing (fix 4) and clean counterfactuals (fix 6)."""
import re

from backtest.measure_loader import load_measure
from backtest.run import _stub_personas
from forum.graph import format_transcript, post_vote_context, run_deliberation
from tests.fakes import ScriptedLLM


def _run(n_personas=6):
    measure = load_measure("wa_i1631")
    llm = ScriptedLLM()
    final = run_deliberation(llm, measure.spec, _stub_personas(n_personas, "WA", 1), seed=1)
    return llm, final


def test_pre_vote_happens_before_any_information():
    llm, _ = _run()
    pre_votes = [p for r, s, u in llm.calls[:6] for p in [s + u]]
    assert all("BRIEFING-TEXT" not in p for p in pre_votes)


def test_every_speaker_sees_the_briefing():
    """It used to scroll out of a 6-statement window: only 6 of 20 speakers saw it."""
    llm, final = _run()
    speaker_prompts = llm.prompts("speaker")
    assert len(speaker_prompts) == 10   # 2 speakers x 5 rounds for 6 personas
    assert all("BRIEFING-TEXT" in p for p in speaker_prompts)


def test_final_vote_sees_briefing_and_the_whole_discussion(monkeypatch):
    """The transcript mode (v0.2-v0.3.0); v0.3.1 replaces it with the summary."""
    import forum.graph as graph

    monkeypatch.setattr(graph, "FINAL_VOTE_SUMMARY", False)
    llm, final = _run()
    final_votes = llm.prompts("vote")[6:]          # first 6 votes are the pre-vote
    n_statements = sum(1 for s in final["statements"] if s.speaker_id not in ("moderator", "moderator-summary"))
    for p in final_votes:
        assert "BRIEFING-TEXT" in p
        assert sum(f"STATEMENT-{i:02d}" in p for i in range(1, n_statements + 1)) == n_statements


def test_removing_a_speaker_changes_only_that_speakers_lines():
    """The persuasion confound: ablation used to pull the briefing back into view."""
    _, final = _run(n_personas=12)
    statements = final["statements"]
    briefing, full = post_vote_context(statements)
    speakers = {s.speaker_id for s in statements if s.speaker_id not in ("moderator", "moderator-summary")}
    assert len(speakers) == 12
    for sp in speakers:
        b_ablated, ablated = post_vote_context(statements, exclude_speaker=sp)
        assert b_ablated == briefing == "BRIEFING-TEXT"
        kept = [line for line in full.splitlines() if not line.startswith(f"- {sp} ")]
        assert ablated.splitlines() == kept


def test_speaker_window_is_recent_citizen_statements_only():
    _, final = _run()
    window = format_transcript(final["statements"], limit=6)
    assert "BRIEFING-TEXT" not in window
    assert len(window.splitlines()) == 6


def test_speakers_are_reminded_of_their_first_vote_and_see_their_own_lines():
    llm, final = _run()
    speaker_calls = [(s, u) for r, s, u in llm.calls if r == "speaker"]
    assert all("Before the briefing, you were " in u for _, u in speaker_calls)
    assert all("Policy question:" in u for _, u in speaker_calls)
    later = [u for _, u in speaker_calls[6:]]                  # everyone has spoken once by then
    assert any("(you)" in u for u in later)


def test_first_vote_is_uninformed_and_final_vote_is_a_private_ballot():
    llm, _ = _run()
    votes = [u for r, s, u in llm.calls if r == "vote"]
    first, final = votes[:6], votes[6:]
    assert all("have not heard any briefing" in u and "Before the briefing" not in u for u in first)
    assert all("private ballot" in u and "Before the briefing, you were " in u for u in final)
    assert all("how likely you are to vote YES" in u for u in votes)


def test_no_citizen_is_handed_survey_numbers():
    llm, _ = _run()
    systems = [s for r, s, u in llm.calls if r in ("vote", "speaker")]
    assert systems
    for s in systems:
        assert not re.search(r"\b0\.\d+\b", s)                  # no 0.xx support numbers to copy
        assert "starting beliefs" not in s and "starting point" not in s
        assert "Your general views:" in s


def test_the_briefing_order_alternates_between_seeds():
    """v0.3 (ADR-004): a fixed for-then-against order gave one side the last word
    in every room. Odd seeds put the case for first, even seeds the case against."""
    measure = load_measure("wa_i1631")
    orders = {}
    for seed in (1, 2):
        llm = ScriptedLLM()
        run_deliberation(llm, measure.spec, _stub_personas(3, "WA", seed), seed=seed)
        prompt = llm.prompts("moderator")[0]           # the briefing (then, in v0.3.1, the summary)
        pro, con = measure.spec.pro_arguments[0][:40], measure.spec.con_arguments[0][:40]
        assert pro in prompt and con in prompt          # both sides, every time
        orders[seed] = "for-first" if prompt.index(pro) < prompt.index(con) else "against-first"
        first_side = "FOR" if seed % 2 else "AGAINST"
        assert f"strongest argument {first_side} the policy, then" in prompt
    assert orders == {1: "for-first", 2: "against-first"}


def test_under_v031_final_voters_read_the_summary_instead_of_the_transcript(monkeypatch):
    """ADR-004 E3 revision v0.3.1: a balanced summary, each point once, replaces
    the raw transcript for final votes; speakers never see it."""
    import forum.graph as graph

    monkeypatch.setattr(graph, "FINAL_VOTE_SUMMARY", True)
    llm, final = _run()
    summaries = [s for s in final["statements"] if s.speaker_id == graph.SUMMARY_SPEAKER]
    assert len(summaries) == 1
    moderator_calls = [u for r, s, u in llm.calls if r == "moderator"]
    assert len(moderator_calls) == 2 and "Points raised in favor" in moderator_calls[1]
    assert "STATEMENT-01" in moderator_calls[1]               # it summarizes the discussion
    final_votes = llm.prompts("vote")[6:]
    assert all("moderator's summary of the points raised" in p for p in final_votes)
    assert not any("STATEMENT-01" in p for p in final_votes)  # no raw transcript
    assert all("summary of the points" not in p for p in llm.prompts("speaker"))


def test_under_v031_a_counterfactual_summary_leaves_out_only_the_removed_speaker(monkeypatch):
    import forum.graph as graph

    monkeypatch.setattr(graph, "FINAL_VOTE_SUMMARY", True)
    llm, final = _run()
    measure = load_measure("wa_i1631")
    persona = _stub_personas(6, "WA", 1)[0]
    removed = next(s.speaker_id for s in final["statements"] if s.round == 1)
    before = len(llm.calls)
    graph.final_vote(llm, persona, measure.spec, final["statements"], 1, 0.5, exclude_speaker=removed)
    graph.final_vote(llm, persona, measure.spec, final["statements"], 1, 0.5, exclude_speaker=removed)
    summary_calls = [u for r, s, u in llm.calls[before:] if r == "moderator"]
    assert len(summary_calls) == 1                           # cached per removed speaker
    removed_lines = [s.text for s in final["statements"] if s.speaker_id == removed]
    assert all(text.split(" ")[0] not in summary_calls[0] for text in removed_lines)
