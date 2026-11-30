"""Unusable model replies must stop the run, never become made-up data.

Before this, an unreadable vote silently became a neutral 0.5 and an unreadable
fact check became "not flagged". Neutral votes drag the yes-share toward 50%,
which flatters FORUM on close measures. Gemma has no native JSON mode, so it
wraps JSON in prose and fences more often than Gemini.
"""

import pytest

from backtest.measure_loader import load_measure
from backtest.run import _stub_personas
from forum.graph import run_deliberation
from forum.llm import LLMError, LLMResponse, extract_json_object, generate_json, json_bool
from tests.fakes import ScriptedLLM


@pytest.mark.parametrize("text, expected", [
    ('{"stance": 0.7}', {"stance": 0.7}),
    ('```json\n{"stance": 0.7}\n```', {"stance": 0.7}),
    ('Here is my vote:\n```json\n{"stance": 0.7}\n```\nThanks!', {"stance": 0.7}),
    ('Sure. {"flagged": false, "note": ""} Hope that helps.', {"flagged": False, "note": ""}),
])
def test_extract_json_object_tolerates_fences_and_prose(text, expected):
    assert extract_json_object(text) == expected


@pytest.mark.parametrize("text", ["", "I would vote yes.", "[0.7]", "42", "{stance: 0.7}"])
def test_extract_json_object_rejects_anything_but_an_object(text):
    assert extract_json_object(text) is None


def test_json_bool_does_not_invert_quoted_booleans():
    assert json_bool(False) is False
    assert json_bool("false") is False          # bool("false") would be True
    assert json_bool(" TRUE ") is True
    with pytest.raises(ValueError):
        json_bool("maybe")
    with pytest.raises(ValueError):
        json_bool(None)


class _Replies:
    """Returns canned replies in order and records the seed of each call."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.seeds = []

    def generate(self, model, system, user, json_mode=False, temperature=0.7, seed=None):
        assert json_mode
        self.seeds.append(seed)
        return LLMResponse(text=self._replies.pop(0), input_tokens=1, output_tokens=1)


def test_generate_json_asks_once_more_after_an_unusable_reply():
    llm = _Replies("I'd lean yes.", '{"stance": 0.8}')
    assert generate_json(llm, model="m", system="s", user="u", seed=10) == {"stance": 0.8}
    assert llm.seeds == [10, 11]


def test_generate_json_raises_after_two_unusable_replies():
    llm = _Replies("garbage", '{"confidence": 0.9}')   # second lacks the stance
    with pytest.raises(LLMError, match="unusable JSON reply from 'm' after 2 attempts"):
        generate_json(llm, model="m", system="s", user="u", seed=1,
                      parse=lambda o: float(o["stance"]))


class _Fake(ScriptedLLM):
    """ScriptedLLM with replaceable vote and fact-check replies."""

    def __init__(self, vote_text=None, critic_text=None, **kw):
        super().__init__(**kw)
        self._vote_text, self._critic_text = vote_text, critic_text

    def generate(self, model, system, user, json_mode=False, temperature=0.7, seed=None):
        resp = super().generate(model, system, user, json_mode, temperature, seed)
        role = self.calls[-1][0]
        if role == "vote" and self._vote_text is not None:
            return LLMResponse(text=self._vote_text, input_tokens=1, output_tokens=1)
        if role == "critic" and self._critic_text is not None:
            return LLMResponse(text=self._critic_text, input_tokens=1, output_tokens=1)
        return resp


def _deliberate(llm):
    measure = load_measure("wa_i1631")
    return run_deliberation(llm, measure.spec, _stub_personas(6, "WA", 1), seed=1)


def test_unreadable_vote_stops_the_room_instead_of_voting_neutral():
    llm = _Fake(vote_text="I'd probably vote yes, honestly.")
    with pytest.raises(LLMError):
        _deliberate(llm)
    assert [role for role, _, _ in llm.calls] == ["vote", "vote"]   # asked twice, then stopped


def test_vote_without_a_stance_is_unusable():
    with pytest.raises(LLMError):
        _deliberate(_Fake(vote_text='{"confidence": 0.9, "rationale": "no stance given"}'))


def test_vote_wrapped_in_prose_is_read_correctly():
    final = _deliberate(_Fake(vote_text='My vote: {"stance": 0.85, "confidence": 0.6, "rationale": "r"}'))
    assert {v.stance for v in final["votes"]} == {0.85}


@pytest.mark.parametrize("critic_text, flagged", [
    ('{"flagged": "false", "note": ""}', False),       # bool("false") used to flag it
    ('```json\n{"flagged": "true", "note": "wrong figure"}\n```', True),
])
def test_fact_check_reads_quoted_booleans_and_fences(critic_text, flagged):
    final = _deliberate(_Fake(critic_text=critic_text))
    citizen = [s for s in final["statements"] if s.speaker_id not in ("moderator", "moderator-summary")]
    assert citizen and all(s.flagged_by_critic is flagged for s in citizen)


def test_unreadable_fact_check_stops_the_room_instead_of_passing_the_statement():
    with pytest.raises(LLMError):
        _deliberate(_Fake(critic_text="Looks accurate to me."))


# ---- A misspelled required key, read only after every attempt failed ----

def _fact_check(obj):
    from forum.graph import _parse_fact_check
    return _parse_fact_check(obj)


def test_a_misspelled_key_is_read_only_after_every_attempt_failed():
    # qwen3.6:35b-a3b-q4_K_M at temperature 0: the retry repeats the typo.
    llm = _Replies('{"flaged": false, "note": ""}', '{"flaged": false, "note": ""}')
    assert generate_json(llm, model="m", system="s", user="u", seed=11,
                         parse=_fact_check) == (False, None)
    assert llm.seeds == [11, 12]            # both attempts were made first
    assert llm.repaired_replies == 1        # and the repair is counted


def test_a_usable_retry_wins_and_nothing_is_repaired():
    llm = _Replies('{"flaged": true, "note": "x"}', '{"flagged": false, "note": ""}')
    assert generate_json(llm, model="m", system="s", user="u", seed=1,
                         parse=_fact_check) == (False, None)
    assert getattr(llm, "repaired_replies", 0) == 0


@pytest.mark.parametrize("reply", [
    '{"flagd": false, "flaged": true}',      # two near-misses: don't guess between them
    '{"verdict": false, "note": ""}',        # nothing close to "flagged"
])
def test_an_ambiguous_or_distant_key_is_never_guessed(reply):
    with pytest.raises(LLMError):
        generate_json(_Replies(reply, reply), model="m", system="s", user="u", seed=1,
                      parse=_fact_check)


def test_a_repaired_key_with_an_unusable_value_is_still_unusable():
    reply = '{"stnce": "high", "confidence": 0.5}'
    with pytest.raises(LLMError):
        generate_json(_Replies(reply, reply), model="m", system="s", user="u", seed=1,
                      parse=lambda o: float(o["stance"]))


def test_a_room_whose_critic_misspells_its_key_finishes_and_counts_the_repairs():
    llm = _Fake(critic_text='{"flaged": false, "note": ""}')
    final = _deliberate(llm)
    citizen = [s for s in final["statements"] if s.speaker_id not in ("moderator", "moderator-summary")]
    assert citizen and not any(s.flagged_by_critic for s in citizen)
    assert llm.repaired_replies == len(citizen)    # one per fact check
    assert sum(role == "critic" for role, _, _ in llm.calls) == 2 * len(citizen)
