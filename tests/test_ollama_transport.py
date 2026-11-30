"""The Ollama provider runs FORUM on local open-weight models (Gemma, Qwen, ...).

Local runs must meet the same bar as cloud runs: a model's thinking never
reaches the transcript, a long prompt is never silently cut to fit the context
window, a missing server or model stops the run before any deliberation, and
nothing is fabricated. Unlike the cloud providers, every call carries its seed.
"""

import json
from pathlib import Path

import httpx
import pytest

from forum.budget import CostMeter
from forum.llm import (
    OLLAMA_PINNED_SAMPLING,
    UNUSABLE_RETRY_TEMPERATURE,
    LLMError,
    OllamaLLMClient,
    UnusableReplyError,
    make_llm_client,
    ollama_answer_text,
)

MODEL = "gemma4:26b-a4b-it-qat"


def _chat(content, done_reason="stop", thinking=None, prompt_eval_count=12, eval_count=5):
    message = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    return {"model": MODEL, "message": message, "done": True, "done_reason": done_reason,
            "prompt_eval_count": prompt_eval_count, "eval_count": eval_count}


@pytest.fixture
def ollama(monkeypatch):
    """Build a live OllamaLLMClient whose traffic goes to a fake server.

    The pre-flight endpoints answer as a healthy server: /api/show reports the
    model as pulled with `capabilities`, and /api/ps returns the successive
    lists in `ps` (then nothing loaded). /api/chat calls go to `chat`, and
    their JSON bodies are recorded; unload requests land in `make.unloads`.
    """
    monkeypatch.setattr("forum.llm.time.sleep", lambda *_: None)
    real_client = httpx.Client
    chats: list[dict] = []
    unloads: list[dict] = []

    def make(chat, capabilities=("completion", "thinking"), pulled=True, ps=(), **kw):
        ps_replies = list(ps)

        def handler(request):
            path = request.url.path
            if path == "/api/version":
                return httpx.Response(200, json={"version": "0.40.19"})
            if path == "/api/ps":
                return httpx.Response(200, json={"models": ps_replies.pop(0) if ps_replies else []})
            if path == "/api/generate":
                unloads.append(json.loads(request.content))
                return httpx.Response(200, json={"done": True, "done_reason": "unload"})
            if path == "/api/show":
                if not pulled:
                    return httpx.Response(404, json={"error": "model not found"})
                return httpx.Response(200, json={"capabilities": list(capabilities)})
            chats.append(json.loads(request.content))
            return chat(request)

        monkeypatch.setattr(httpx, "Client", lambda **ckw: real_client(
            transport=httpx.MockTransport(handler), **ckw))
        # A $0 budget cap: local calls must never be charged.
        llm = OllamaLLMClient(meter=CostMeter(cap_usd=0.0), stub=False, **kw)
        return llm, chats

    make.unloads = unloads
    return make


def test_every_run_starts_from_a_fresh_model_load(ollama):
    """A seeded reply also depends on the server's state (the prompt cache, and
    which models were resident when this one loaded), so every resident model
    is unloaded before the first call, and the run waits until it is gone."""
    resident = [{"name": "llama3.1:8b", "model": "llama3.1:8b"}, {"name": MODEL, "model": MODEL}]
    ollama(lambda r: httpx.Response(200, json=_chat("ok")), ps=[resident, resident[:1], []])
    assert ollama.unloads == [{"model": "llama3.1:8b", "keep_alive": 0},
                              {"model": MODEL, "keep_alive": 0}]


def test_request_carries_seed_context_window_and_json_mode(ollama):
    llm, chats = ollama(lambda r: httpx.Response(200, json=_chat('{"stance": 0.6}')))
    llm.generate(model=MODEL, system="SYS", user="USER", json_mode=True, temperature=0.6, seed=42)
    llm.generate(model=MODEL, system="SYS", user="USER", temperature=0.7)

    vote, statement = chats
    assert vote["messages"] == [{"role": "system", "content": "SYS"},
                                {"role": "user", "content": "USER"}]
    assert vote["stream"] is False
    assert vote["think"] is False                      # thinking model: switched off
    assert vote["format"] == "json"
    assert vote["options"] == {**OLLAMA_PINNED_SAMPLING[MODEL],   # package sampling pinned
                               "temperature": 0.6, "num_ctx": 16384, "num_batch": 512,
                               "presence_penalty": 0.0,   # a packaged penalty can't bend keys
                               "num_predict": 2048, "seed": 42}   # batch pinned: exact repeats
    assert "format" not in statement and "seed" not in statement["options"]
    assert statement["options"]["presence_penalty"] == 0.0   # free text too, not only JSON


def test_models_without_thinking_are_sent_no_think_field(ollama):
    llm, chats = ollama(lambda r: httpx.Response(200, json=_chat("hello")),
                        capabilities=("completion",), model="llama3.1:8b")
    llm.generate(model="llama3.1:8b", system="s", user="u")
    assert "think" not in chats[0]


def test_thinking_never_reaches_the_answer(ollama):
    answer = '{"flagged": false, "note": ""}'
    llm, _ = ollama(lambda r: httpx.Response(200, json=_chat(
        "<think>Role: fact-checker. Not flagged.</think>\n" + answer,
        thinking="private reasoning")))
    assert llm.generate(model=MODEL, system="s", user="u", json_mode=True).text == answer


def test_reply_that_is_only_thinking_is_unusable():
    with pytest.raises(UnusableReplyError):
        ollama_answer_text(_chat("<think>still deciding</think>"))
    with pytest.raises(UnusableReplyError):
        ollama_answer_text(_chat("<think>never closed, then an answer"))


def test_prompt_too_long_for_the_context_is_refused_before_any_call(ollama, monkeypatch):
    monkeypatch.setenv("FORUM_OLLAMA_NUM_CTX", "1000")
    llm, chats = ollama(lambda r: httpx.Response(200, json=_chat("ok")))
    sleeps: list[float] = []
    monkeypatch.setattr("forum.llm.time.sleep", sleeps.append)
    with pytest.raises(LLMError, match="FORUM_OLLAMA_NUM_CTX"):
        llm.generate(model=MODEL, system="x" * 4000, user="u")   # ~1000 tokens > 80% of 1000
    assert chats == []                                  # nothing was sent to be cut
    assert sleeps == []                                 # permanent: not retried


def test_cut_off_reply_is_retried_with_new_seeds_then_fails_loudly(ollama):
    llm, chats = ollama(lambda r: httpx.Response(200, json=_chat("half an ans", "length")),
                        max_retries=3)
    with pytest.raises(LLMError, match="done_reason=length"):
        llm.generate(model=MODEL, system="s", user="u", seed=5)
    seeds = [c["options"]["seed"] for c in chats]
    assert seeds[0] == 5 and len(set(seeds)) == 3       # a seeded retry must not repeat itself


def test_cut_off_greedy_reply_is_retried_by_sampling(ollama):
    """At temperature 0 a new seed alone repeats the same cut-off reply (the
    qwen3.6 fact-checker, 2026-11-29), so the retry samples as well."""
    replies = iter([_chat('{"flagged": true, "note": "Wait, let me re-read', "length"),
                    _chat('{"flagged": false, "note": ""}')])
    llm, chats = ollama(lambda r: httpx.Response(200, json=next(replies)), max_retries=3)
    resp = llm.generate(model=MODEL, system="s", user="u", json_mode=True, temperature=0.0, seed=5)
    assert resp.text == '{"flagged": false, "note": ""}'      # the model's own retried answer
    assert [c["options"]["temperature"] for c in chats] == [0.0, UNUSABLE_RETRY_TEMPERATURE]
    assert chats[0]["options"]["seed"] == 5 and chats[1]["options"]["seed"] != 5


def test_a_sampled_call_keeps_its_temperature_on_retry(ollama):
    llm, chats = ollama(lambda r: httpx.Response(200, json=_chat("half an ans", "length")),
                        max_retries=2)
    with pytest.raises(LLMError, match="done_reason=length"):
        llm.generate(model=MODEL, system="s", user="u", temperature=0.7, seed=5)
    assert [c["options"]["temperature"] for c in chats] == [0.7, 0.7]


def test_a_greedy_call_that_succeeds_is_sent_once_at_temperature_zero(ollama):
    llm, chats = ollama(lambda r: httpx.Response(200, json=_chat('{"flagged": false}')))
    llm.generate(model=MODEL, system="s", user="u", json_mode=True, temperature=0.0, seed=5)
    assert [c["options"]["temperature"] for c in chats] == [0.0]


def test_missing_model_at_call_time_fails_without_retrying(ollama):
    llm, chats = ollama(lambda r: httpx.Response(404, json={"error": "model not found"}),
                        max_retries=4)
    with pytest.raises(LLMError, match="HTTP 404"):
        llm.generate(model=MODEL, system="s", user="u")
    assert len(chats) == 1


def test_model_without_structured_output_is_asked_for_json_by_prompt(ollama):
    """Ollama's MLX runner (e.g. qwen3.6 NVFP4) rejects `format`. FORUM then asks
    by prompt alone and remembers it; the reply is still validated downstream."""
    def chat(request):
        if "format" in json.loads(request.content):
            return httpx.Response(501, json={"error": "structured output is unavailable"})
        return httpx.Response(200, json=_chat('{"stance": 0.4}'))

    llm, chats = ollama(chat, model="qwen3.6:35b-a3b")
    for _ in range(2):
        resp = llm.generate(model="qwen3.6:35b-a3b", system="s", user="u", json_mode=True)
        assert resp.text == '{"stance": 0.4}'
    assert ["format" in c for c in chats] == [True, False, False]   # learned after one refusal


def test_not_implemented_is_not_retried(ollama):
    llm, chats = ollama(lambda r: httpx.Response(501, json={"error": "not implemented"}),
                        max_retries=4)
    with pytest.raises(LLMError, match="HTTP 501"):
        llm.generate(model=MODEL, system="s", user="u")
    assert len(chats) == 1


def test_crashed_model_runner_is_retried(ollama):
    replies = iter([httpx.Response(500, json={"error": "llama runner process has terminated"}),
                    httpx.Response(200, json=_chat("fine"))])
    llm, chats = ollama(lambda r: next(replies))
    assert llm.generate(model=MODEL, system="s", user="u").text == "fine"
    assert len(chats) == 2


def test_any_pulled_model_works_and_costs_nothing(ollama):
    llm, _ = ollama(lambda r: httpx.Response(200, json=_chat("ok", prompt_eval_count=900,
                                                             eval_count=40)),
                    model="qwen3.6:35b-a3b")          # not in PRICING
    llm.generate(model="qwen3.6:35b-a3b", system="s", user="u")
    assert llm.meter.spent_usd == 0.0
    assert llm.meter.calls == [("qwen3.6:35b-a3b", 900, 40, 0.0)]


def test_no_pacing_unless_asked_for(monkeypatch):
    monkeypatch.delenv("FORUM_LLM_MIN_INTERVAL_S", raising=False)
    assert OllamaLLMClient(meter=CostMeter(), stub=True).min_interval_s == 0.0
    monkeypatch.setenv("FORUM_LLM_MIN_INTERVAL_S", "2")
    assert OllamaLLMClient(meter=CostMeter(), stub=True).min_interval_s == 2.0


def test_model_choice_and_report_stamp(monkeypatch):
    assert make_llm_client("ollama", meter=CostMeter(), stub=True).model_version \
        == "ollama:gemma4:26b-a4b-it-qat"
    monkeypatch.setenv("FORUM_OLLAMA_MODEL", "qwen3.6:35b-a3b")
    llm = make_llm_client("ollama", meter=CostMeter(), stub=True)
    assert {llm.citizen_model, llm.moderator_model, llm.critic_model} == {"qwen3.6:35b-a3b"}
    assert llm.model_version == "ollama:qwen3.6:35b-a3b"


def test_resume_expects_the_configured_local_model(monkeypatch):
    from backtest.run import _expected_setup

    monkeypatch.setenv("FORUM_OLLAMA_MODEL", "qwen3.6:35b-a3b")
    expected = _expected_setup("ollama", stub=False, n_personas=12)   # no server needed
    assert expected["model_version"] == "ollama:qwen3.6:35b-a3b"


def test_preflight_says_how_to_start_ollama(monkeypatch):
    real_client = httpx.Client

    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(httpx, "Client", lambda **ckw: real_client(
        transport=httpx.MockTransport(refuse), **ckw))
    with pytest.raises(LLMError, match="brew services start ollama"):
        OllamaLLMClient(meter=CostMeter(), stub=False)


def test_preflight_says_which_model_to_pull(ollama):
    with pytest.raises(LLMError, match="ollama pull gemma4:26b-a4b-it-qat"):
        ollama(lambda r: httpx.Response(200, json=_chat("ok")), pulled=False)


def test_cli_probe_and_multigroup_accept_the_ollama_provider():
    from typer.testing import CliRunner

    from forum.cli import app

    runner = CliRunner()
    probe = runner.invoke(app, ["contamination-probe", "--provider", "ollama", "--stub",
                                "--measures", "wa_i1631"])
    assert probe.exit_code == 0, probe.output
    report = next(Path("backtest/runs").glob("*-contam-stub/contamination.md")).read_text()
    assert "Probed model: gemma4:26b-a4b-it-qat" in report
    groups = runner.invoke(app, ["multigroup", "wa_i1631", "--provider", "ollama", "--stub",
                                 "--groups", "2", "--size", "4"])
    assert groups.exit_code == 0, groups.output


def test_every_request_pins_the_models_sampling_settings(ollama):
    """A re-pulled model package can't change sampling (ADR-005 B5); the call's
    own temperature still wins over anything pinned."""
    llm, chats = ollama(lambda r: httpx.Response(200, json=_chat("ok")))
    llm.generate(model=MODEL, system="s", user="u", temperature=0.6, seed=5)
    opts = chats[0]["options"]
    for key, value in OLLAMA_PINNED_SAMPLING[MODEL].items():
        assert opts[key] == value
    assert opts["temperature"] == 0.6 and opts["seed"] == 5
