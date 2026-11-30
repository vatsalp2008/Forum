"""Thin, provider-aware LLM client wrapper.

FORUM supports several model families so runs can be audited for cross-model
robustness (methodology §5.6):

- "gemini"    — Google's Gemini API (Gemini and Gemma models) over plain HTTPS
                (the v0/v1 default)
- "anthropic" — Claude via the anthropic SDK (v2 cross-model family)
- "ollama"    — open-weight models (Gemma, Qwen, ...) served on this machine by
                Ollama: free, no API key, no quota

All providers share one interface: a `generate(...)` method, a `.meter`, a
`.stub` flag, and `.citizen_model` / `.moderator_model` / `.critic_model`
attributes the graph reads (so the graph is provider-agnostic). A "stub" mode
returns deterministic canned responses so the whole pipeline runs end-to-end
without any API key.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from forum.budget import PRICING, CostMeter
from forum.determinism import stable_hash

# ---- Gemini defaults ----
# gemini-2.5-flash-lite: fast, free-tier-eligible, native JSON mode. Verify
# availability for your key with `genai.list_models()` if a live run 404s.
DEFAULT_CITIZEN_MODEL = "gemini-2.5-flash-lite"
DEFAULT_MODERATOR_MODEL = "gemini-2.5-flash-lite"
DEFAULT_CRITIC_MODEL = "gemini-2.5-flash-lite"

# The Gemini API is called over plain HTTPS. The google-generativeai SDK is
# end-of-life and predates "thinking" models: it can't see the `thought` flag on
# a reply part, so it glued Gemma 4's private reasoning onto every answer.
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_HTTP_TIMEOUT_S = 180.0   # thinking models are slow; override: FORUM_LLM_TIMEOUT_S

# Set FORUM_GEMINI_MODEL to run every role on one other model, e.g. a free
# Gemma model (`FORUM_GEMINI_MODEL=gemma-4-31b-it`). It must be priced in
# forum/budget.py PRICING (0.0 is fine for free models).
GEMINI_MODEL_ENV = "FORUM_GEMINI_MODEL"

# Gemma models do not support the JSON-mode mime type that Gemini does.
JSON_MODE_SUPPORTED_MODELS = {
    "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro",
    "gemini-2.0-flash", "gemini-2.0-flash-lite",
}

# ---- Anthropic / Claude defaults ----
# Default to the most capable model; override per role via FORUM_ANTHROPIC_MODEL
# (e.g. "claude-haiku-4-5" for a cheap, quota-friendly sweep). Sampling params
# are NOT sent (they are rejected on Opus 5 / Sonnet 5). Must be priced in
# forum/budget.py PRICING or the meter raises.
DEFAULT_ANTHROPIC_MODEL = os.environ.get("FORUM_ANTHROPIC_MODEL", "claude-opus-5")
ANTHROPIC_MAX_TOKENS = 4096

# ---- Ollama (local open-weight models) ----
# FORUM_OLLAMA_MODEL picks the model for every role; FORUM_OLLAMA_URL the server.
DEFAULT_OLLAMA_MODEL = "gemma4:26b-a4b-it-qat"
OLLAMA_MODEL_ENV = "FORUM_OLLAMA_MODEL"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
# Ollama's default context window is small, and a longer prompt silently loses
# its beginning: the persona and the briefing. Final votes carry the whole
# transcript, so FORUM always sets the window (FORUM_OLLAMA_NUM_CTX) and refuses
# a prompt estimated above OLLAMA_CONTEXT_FILL of it rather than let it be cut.
DEFAULT_OLLAMA_NUM_CTX = 16384
# Ollama otherwise picks the prompt batch size itself from the memory free when
# the model loads (1024 normally, 512 under memory pressure), and the batch size
# changes the floating-point order: the same seeded room then gives different
# text. FORUM pins it (FORUM_OLLAMA_NUM_BATCH) so a room repeats exactly.
DEFAULT_OLLAMA_NUM_BATCH = 512
# Some model packages ship a presence penalty (qwen3.6:35b-a3b-q4_K_M: 1.5).
# llama.cpp applies it over the end of the prompt too, so it pushes the reply
# away from the words the prompt just asked for: that model wrote the critic's
# required key as "flaged" on every attempt, and the same penalty would nudge
# a stance away from the ballot scale's own anchors (0.0, 0.5, 1.0). FORUM
# sends 0 on every request; that is already Ollama's default for models that
# ship no penalty (gemma4:26b-a4b-it-qat), so their replies don't change.
OLLAMA_PRESENCE_PENALTY = 0.0
OLLAMA_CONTEXT_FILL = 0.8
OLLAMA_MAX_OUTPUT_TOKENS = 2048   # a runaway reply is cut here and treated as unusable
# Sampling settings a model's Ollama package would otherwise supply, pinned in
# every request so a re-pulled package can't change them (ADR-005 B5). Values
# are the packages' own as of 2026-11-30 (`/api/show`), plus Ollama 0.40.19's
# effective defaults for what a package leaves unset (repeat_penalty is 1.0
# there, not the older 1.1). Checked on the Mac from fresh model loads: every
# reply is byte-identical with and without pinning. Temperature, presence
# penalty and the output cap are set per call and override these.
OLLAMA_PINNED_SAMPLING: dict[str, dict[str, float | int]] = {
    "qwen3.6:35b-a3b-q4_K_M": {"top_k": 20, "top_p": 0.95, "min_p": 0.0,
                               "repeat_penalty": 1.0, "repeat_last_n": 64},
    "gemma4:26b-a4b-it-qat": {"top_k": 64, "top_p": 0.95, "min_p": 0.0,
                              "repeat_penalty": 1.0, "repeat_last_n": 64},
}
DEFAULT_OLLAMA_TIMEOUT_S = 600.0  # the first call loads the model into memory

PROVIDER_GEMINI = "gemini"
PROVIDER_ANTHROPIC = "anthropic"
PROVIDER_OLLAMA = "ollama"

# A seeded local model repeats an unusable reply exactly, so a retry after one
# shifts the seed by this much (still deterministic).
UNUSABLE_RETRY_SEED_STEP = 7_919
# At temperature 0 decoding is greedy and ignores the seed, so a shifted seed
# repeats the same unusable reply. A retry of such a call samples instead, at
# the moderator's temperature (the other neutral role). Measured: the qwen3.6
# fact-checker reasoned inside its JSON note past the output cap on all five
# seeds of one statement (2026-11-29, ADR-004 deviation log). Only a call that
# already failed is affected, so every reply that used to succeed is unchanged.
UNUSABLE_RETRY_TEMPERATURE = 0.4

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when a live LLM call fails after all retries.

    We deliberately do NOT degrade to a stub response in live mode: a research
    artifact must never silently emit fabricated data into a "real" run. Callers
    that want stub data must construct the client with stub=True explicitly.
    """


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int


def _approx_tokens(text: str) -> int:
    """Cheap token approximation (4 chars per token)."""
    return max(1, len(text) // 4)


def strip_code_fences(text: str) -> str:
    """Strip surrounding ```json ... ``` or ``` ... ``` fences if present.

    Open-weight models (and occasionally Claude) wrap JSON in markdown fences
    even when asked not to. This strips them before json.loads.
    """
    s = text.strip()
    if s.startswith("```"):
        nl = s.find("\n")
        s = s[nl + 1:] if nl != -1 else s[3:]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


def extract_json_object(text: str) -> dict | None:
    """Parse a model reply as one JSON object, or return None.

    Tolerates markdown fences and prose around the object: models without a
    native JSON mode (Gemma) often add both. Anything that is not a JSON
    object (a list, a bare number, malformed text) returns None.
    """
    s = strip_code_fences(text or "")
    candidates = [s]
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        candidates.append(s[start:end + 1])
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def json_bool(value: Any) -> bool:
    """Strict boolean from a JSON reply: true/false (or "true"/"false") only.

    bool("false") is True, so a plain bool() cast would silently invert a
    model that quotes its booleans.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError(f"expected a boolean, got {value!r}")


JSON_ATTEMPTS = 2
# How alike a reply's key must be to a required key to count as its misspelling
# (difflib ratio: "flaged" vs "flagged" is 0.92; "stance" vs "confidence" 0.5).
KEY_REPAIR_MIN_RATIO = 0.8
_UNREAD = object()


def _rename_misspelled_key(obj: dict, missing: str) -> dict | None:
    """A copy of `obj` with its one near-miss of `missing` renamed, else None."""
    near = [
        k for k in obj
        if isinstance(k, str) and k != missing
        and difflib.SequenceMatcher(None, k.lower(), missing.lower()).ratio()
        >= KEY_REPAIR_MIN_RATIO
    ]
    if len(near) != 1:
        return None   # no candidate, or an ambiguous one: don't guess
    fixed = dict(obj)
    fixed[missing] = fixed.pop(near[0])
    return fixed


def _parse_with_repaired_keys(obj: dict, parse: Callable[[dict], Any]) -> Any:
    """`parse(obj)` after renaming misspelled required keys, or _UNREAD.

    Only a missing key is repaired: a bad value (a stance of "high") is still
    unusable, and so is a key with no single near-miss in the reply.
    """
    for _ in range(len(obj) + 1):
        try:
            return parse(obj)
        except KeyError as e:
            missing = e.args[0] if e.args else None
            fixed = _rename_misspelled_key(obj, missing) if isinstance(missing, str) else None
            if fixed is None:
                return _UNREAD
            obj = fixed
        except (ValueError, TypeError):
            return _UNREAD
    return _UNREAD


def generate_json(
    llm: Any,
    *,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.7,
    seed: int | None = None,
    parse: Callable[[dict], Any] | None = None,
) -> Any:
    """Ask for a JSON object; ask once more if the reply is unusable; then fail.

    A reply is unusable if it holds no JSON object, or if `parse(obj)` raises
    KeyError/ValueError/TypeError (e.g. a vote without a numeric stance).
    Returns `parse(obj)`, or the object itself when no parser is given.

    Never substitutes a default: a neutral 0.5 vote or a "not flagged" fact
    check would put fabricated data into a live run, so the second unusable
    reply raises LLMError and the run aborts (like any other failed call).

    One last read comes first: if the final reply misses a required key but
    holds exactly one near-miss of it (qwen3.6:35b-a3b-q4_K_M wrote "flaged"
    at temperature 0, so the retry repeated it), the model's own answer is read
    under the corrected key and counted in `llm.repaired_replies`. This runs
    only when every attempt failed, so a call that used to succeed is unchanged.
    """
    text = ""
    obj = None
    for attempt in range(JSON_ATTEMPTS):
        resp = llm.generate(
            model=model,
            system=system,
            user=user,
            json_mode=True,
            temperature=temperature,
            seed=None if seed is None else seed + attempt,
        )
        text = resp.text
        obj = extract_json_object(text)
        if obj is None:
            continue
        try:
            return parse(obj) if parse is not None else obj
        except (KeyError, ValueError, TypeError):
            continue
    if obj is not None and parse is not None:
        value = _parse_with_repaired_keys(obj, parse)
        if value is not _UNREAD:
            llm.repaired_replies = getattr(llm, "repaired_replies", 0) + 1
            log.warning("%s: read a reply with a misspelled JSON key repaired: %r",
                        model, text[:200])
            return value
    raise LLMError(
        f"unusable JSON reply from {model!r} after {JSON_ATTEMPTS} attempts: {text[:200]!r}"
    )


# Free-tier defaults. Requests-per-minute limits are low, so we space live
# calls out and back off generously on 429/503/504. Override via env for
# paid tiers: FORUM_LLM_MIN_INTERVAL_S, FORUM_LLM_MAX_RETRIES.
DEFAULT_MIN_CALL_INTERVAL_S = 4.0
DEFAULT_MAX_RETRIES = 5


def _retry_delay_seconds(err: Exception) -> float | None:
    """Extract a server-suggested retry delay: 'retry_delay { seconds: 2 }'
    (gRPC text) or '"retryDelay": "2s"' (REST JSON)."""
    m = re.search(r'seconds:\s*(\d+)|"retryDelay":\s*"(\d+)', str(err))
    if m is None:
        return None
    return float(m.group(1) or m.group(2))


class GeminiHTTPError(RuntimeError):
    """A non-200 reply from the Gemini API.

    `status_code` drives _is_retryable. The body stays in the message so a
    suggested retry delay, and quota details such as the daily limit, survive
    into the logs and the final LLMError.
    """

    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}: {body[:2000]}")
        self.status_code = status_code


class UnusableReplyError(RuntimeError):
    """A 200 reply with no usable answer: blocked, cut off, or empty.

    It carries no status code, so the retry loop treats it as transient.
    """


def gemini_answer_text(payload: dict) -> str:
    """The answer in a generateContent reply, without the model's thinking.

    Thinking models (Gemma 4) return their reasoning as parts marked
    "thought": true, ahead of the answer. That reasoning must never become a
    vote, a statement, or a line in the transcript other personas read.
    """
    candidates = payload.get("candidates") or []
    if not candidates:
        raise UnusableReplyError(f"no candidates; promptFeedback={payload.get('promptFeedback')}")
    candidate = candidates[0]
    finish = candidate.get("finishReason", "STOP")
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if finish != "STOP" or not text:
        raise UnusableReplyError(f"finishReason={finish}, answer length {len(text)}")
    return text


class OllamaHTTPError(RuntimeError):
    """A non-200 reply from the local Ollama server.

    `status_code` drives _is_retryable: a 5xx (e.g. the model runner crashed)
    is retried; a 404 (model not pulled) or 400 (bad request) fails at once.
    """

    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}: {body[:2000]}")
        self.status_code = status_code


class PromptTooLongError(RuntimeError):
    """A prompt that would overflow the local model's context window.

    Ollama would silently drop the prompt's beginning (the persona and the
    briefing), so FORUM refuses it instead. The 413 status marks it permanent
    for _is_retryable: the same prompt never fits on a retry.
    """

    status_code = 413


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def ollama_answer_text(payload: dict) -> str:
    """The answer in an Ollama /api/chat reply, without the model's thinking.

    Thinking models report their reasoning in message.thinking, which is never
    read. A <think>...</think> block that a model's template leaks into the
    answer is removed, so reasoning can never become a vote, a statement, or a
    line in the transcript other personas read.
    """
    message = payload.get("message") or {}
    text = _THINK_BLOCK.sub("", message.get("content") or "").strip()
    done_reason = payload.get("done_reason", "stop")
    if done_reason != "stop" or not text or "<think>" in text:
        raise UnusableReplyError(f"done_reason={done_reason}, answer length {len(text)}")
    return text


def _short_error(err: Exception) -> str:
    """One-line description of a failed call for progress logs."""
    status = getattr(err, "status_code", None)
    return f"HTTP {status}" if isinstance(status, int) else type(err).__name__


def _is_retryable(err: Exception) -> bool:
    """Retry rate limits (429) and server errors (5xx); not permanent 4xx.

    A 400 (bad request / no credit), 401, 403, 404, or 501 (not implemented)
    will fail identically on every attempt, so retrying just wastes time before
    the loud abort. Errors without a recognizable status (network/transport)
    are treated as transient.
    """
    status = getattr(err, "status_code", None) or getattr(err, "code", None)
    if not isinstance(status, int):
        return True
    return status == 429 or status == 408 or (status >= 500 and status != 501)


def gpu_name() -> str:
    """The accelerator rooms run on: FORUM_GPU_NAME if a job script set it, else
    the first NVIDIA GPU, else the machine (Apple silicon has no nvidia-smi)."""
    if os.environ.get("FORUM_GPU_NAME"):
        return os.environ["FORUM_GPU_NAME"]
    import platform
    import shutil
    import subprocess
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            if out:
                return out.splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return f"{platform.system()}-{platform.machine()}"


class _LLMBase:
    """Shared throttle + retry + fail-loud skeleton for all providers."""

    provider = "base"
    # Paid providers must list every model in forum/budget.py PRICING. Local
    # providers set this False: any model works and calls are metered at $0.
    prices_models = True

    def __init__(
        self,
        meter: CostMeter,
        stub: bool = False,
        api_key: str | None = None,
        min_interval_s: float | None = None,
        max_retries: int | None = None,
        citizen_model: str = DEFAULT_CITIZEN_MODEL,
        moderator_model: str = DEFAULT_MODERATOR_MODEL,
        critic_model: str = DEFAULT_CRITIC_MODEL,
    ) -> None:
        self.meter = meter
        self.stub = stub
        self._api_key = api_key
        self._client: Any = None
        self.citizen_model = citizen_model
        self.moderator_model = moderator_model
        self.critic_model = critic_model
        self.repaired_replies = 0   # read with a misspelled key fixed (generate_json)
        # Fail before any call on a model the cost meter can't price (e.g. a
        # typo in FORUM_GEMINI_MODEL), rather than after the first one.
        unknown = sorted({citizen_model, moderator_model, critic_model} - PRICING.keys())
        if unknown and self.prices_models:
            raise ValueError(
                f"Unknown model(s) {unknown}: add them to forum/budget.py PRICING "
                "(0.0 for free models)."
            )
        self.min_interval_s = (
            min_interval_s if min_interval_s is not None
            else float(os.environ.get("FORUM_LLM_MIN_INTERVAL_S", DEFAULT_MIN_CALL_INTERVAL_S))
        )
        self.max_retries = (
            max_retries if max_retries is not None
            else int(os.environ.get("FORUM_LLM_MAX_RETRIES", DEFAULT_MAX_RETRIES))
        )
        self._last_call_ts: float = 0.0
        if not self.stub:
            self._init_client()

    @property
    def model_version(self) -> str:
        """Stable stamp of the models used, for report reproducibility."""
        models = sorted({self.citizen_model, self.moderator_model, self.critic_model})
        return f"{self.provider}:" + "+".join(models)

    def platform_stamp(self) -> dict:
        """What a room's text depends on beyond its prompts and seed (ADR-005
        E2). Rooms whose stamps differ are never mixed in one sweep."""
        return {"provider": self.provider, "models": self.model_version, "stub": self.stub}

    def _init_client(self) -> None:  # pragma: no cover - provider specific
        raise NotImplementedError

    def _raw_generate(
        self, model: str, system: str, user: str, json_mode: bool, temperature: float,
        seed: int | None = None,
    ) -> tuple[str, int, int]:  # pragma: no cover - provider specific
        """Return (text, input_tokens, output_tokens); raise on failure.

        `seed` is the call's sampling seed. Providers whose API accepts one
        (Ollama) pass it on; the others ignore it.
        """
        raise NotImplementedError

    def _throttle(self) -> None:
        if self.min_interval_s <= 0:
            return
        wait = self.min_interval_s - (time.monotonic() - self._last_call_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_call_ts = time.monotonic()

    def generate(
        self,
        model: str,
        system: str,
        user: str,
        json_mode: bool = False,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> LLMResponse:
        if self.stub:
            return _stub_generate(system, user, json_mode, seed=seed)

        last_err: Exception | None = None
        text, in_tok, out_tok = "", 0, 0
        call_seed = seed
        call_temperature = temperature
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                text, in_tok, out_tok = self._raw_generate(
                    model, system, user, json_mode, call_temperature, seed=call_seed
                )
                last_err = None
                break
            except Exception as e:
                last_err = e
                # Don't burn retries on a permanent client error (400/401/403/404).
                if not _is_retryable(e) or attempt == self.max_retries - 1:
                    break
                if isinstance(e, UnusableReplyError):
                    if seed is not None:
                        call_seed = seed + UNUSABLE_RETRY_SEED_STEP * (attempt + 1)
                    if temperature <= 0:
                        call_temperature = UNUSABLE_RETRY_TEMPERATURE
                # Honor a server-suggested retry delay (rate limits carry one);
                # otherwise exponential backoff. Free-tier limits need seconds.
                suggested = _retry_delay_seconds(e)
                delay = suggested if suggested is not None else 2.0 * (2 ** attempt)
                log.warning("%s call failed (%s); retry %d of %d in %.0fs", model,
                            _short_error(e), attempt + 1, self.max_retries - 1, delay)
                time.sleep(delay)
        if last_err is not None:
            # Live mode aborts loudly rather than fabricating data (stub=True
            # is the only path that returns canned output).
            raise LLMError(
                f"{self.provider} LLM call to {model!r} failed after "
                f"{self.max_retries} attempts: {type(last_err).__name__}: {last_err}"
            ) from last_err
        if json_mode:
            text = strip_code_fences(text)
        self.meter.charge(model, in_tok, out_tok, free=not self.prices_models)
        return LLMResponse(text=text, input_tokens=in_tok, output_tokens=out_tok)


class LLMClient(_LLMBase):
    """Google Gemini client (default provider)."""

    provider = PROVIDER_GEMINI

    def __init__(self, meter: CostMeter, stub: bool = False, api_key: str | None = None, **kw):
        # Read at construction, not import, so .env and test overrides apply.
        # Explicit per-role kwargs still win.
        override = os.environ.get(GEMINI_MODEL_ENV)
        if override:
            for role in ("citizen_model", "moderator_model", "critic_model"):
                kw.setdefault(role, override)
        super().__init__(meter, stub=stub, api_key=api_key or os.environ.get("GEMINI_API_KEY"), **kw)

    def _init_client(self) -> None:
        if not self._api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not set and stub=False. "
                "Either set GEMINI_API_KEY or pass stub=True."
            )
        import httpx

        timeout = float(os.environ.get("FORUM_LLM_TIMEOUT_S", DEFAULT_HTTP_TIMEOUT_S))
        # The key travels in a header, never in the URL (URLs end up in logs).
        self._client = httpx.Client(timeout=timeout, headers={"x-goog-api-key": self._api_key})

    def _raw_generate(self, model, system, user, json_mode, temperature, seed=None):
        full_prompt = system + "\n\n" + user
        config: dict[str, Any] = {"temperature": temperature}
        if json_mode and model in JSON_MODE_SUPPORTED_MODELS:
            config["responseMimeType"] = "application/json"
        resp = self._client.post(
            GEMINI_API_URL.format(model=model),
            json={
                "contents": [{"role": "user", "parts": [{"text": full_prompt}]}],
                "generationConfig": config,
            },
        )
        if resp.status_code != 200:
            raise GeminiHTTPError(resp.status_code, resp.text)
        payload = resp.json()
        text = gemini_answer_text(payload)
        usage = payload.get("usageMetadata") or {}
        in_tok = usage.get("promptTokenCount") or _approx_tokens(full_prompt)
        # Thinking tokens are billed as output tokens.
        out_tok = (usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
                   or _approx_tokens(text))
        return text, in_tok, out_tok


class AnthropicLLMClient(_LLMBase):
    """Anthropic Claude client (cross-model family, methodology §5.6)."""

    provider = PROVIDER_ANTHROPIC

    def __init__(
        self,
        meter: CostMeter,
        stub: bool = False,
        api_key: str | None = None,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        **kw,
    ):
        # One Claude model fills all three roles by default; override via `model`.
        kw.setdefault("citizen_model", model)
        kw.setdefault("moderator_model", model)
        kw.setdefault("critic_model", model)
        super().__init__(
            meter, stub=stub, api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"), **kw
        )

    def _init_client(self) -> None:
        if not self._api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set and stub=False. "
                "Either set ANTHROPIC_API_KEY or pass stub=True."
            )
        import anthropic  # late import so the module loads without the SDK

        self._client = anthropic.Anthropic(api_key=self._api_key)

    def _raw_generate(self, model, system, user, json_mode, temperature, seed=None):
        # Sampling params are omitted: temperature/top_p/top_k are rejected on
        # Opus 5 / Sonnet 5 / Fable 5. JSON is requested via the prompt (the
        # templates already say "Output only the JSON object") and fences are
        # stripped by the shared generate().
        resp = self._client.messages.create(
            model=model,
            max_tokens=ANTHROPIC_MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        ).strip()
        return text, resp.usage.input_tokens, resp.usage.output_tokens


class OllamaLLMClient(_LLMBase):
    """Local open-weight models served by Ollama: free, no API key, no quota.

    Unlike the cloud providers, every call passes its seed, so a local run can
    be repeated (methodology §4 records how exactly it repeats per model).
    """

    provider = PROVIDER_OLLAMA
    prices_models = False   # any pulled tag works; tokens are metered at $0

    def __init__(self, meter: CostMeter, stub: bool = False, model: str | None = None, **kw):
        # Read at construction, not import, so .env and test overrides apply.
        # Explicit per-role kwargs still win.
        model = model or os.environ.get(OLLAMA_MODEL_ENV) or DEFAULT_OLLAMA_MODEL
        for role in ("citizen_model", "moderator_model", "critic_model"):
            kw.setdefault(role, model)
        # A local server has no rate limit: no pacing unless explicitly asked for.
        kw.setdefault("min_interval_s", float(os.environ.get("FORUM_LLM_MIN_INTERVAL_S", 0.0)))
        self.base_url = os.environ.get("FORUM_OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")
        self.num_ctx = int(os.environ.get("FORUM_OLLAMA_NUM_CTX", DEFAULT_OLLAMA_NUM_CTX))
        self.num_batch = int(os.environ.get("FORUM_OLLAMA_NUM_BATCH", DEFAULT_OLLAMA_NUM_BATCH))
        self._thinking_models: set[str] = set()
        self._no_structured_output: set[str] = set()
        super().__init__(meter, stub=stub, api_key=None, **kw)

    def _init_client(self) -> None:
        import httpx

        timeout = float(os.environ.get("FORUM_LLM_TIMEOUT_S", DEFAULT_OLLAMA_TIMEOUT_S))
        self._client = httpx.Client(timeout=timeout)
        # Pre-flight, before any deliberation starts: both problems would fail
        # every call identically, so say plainly how to fix them.
        try:
            self._client.get(f"{self.base_url}/api/version").raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(
                f"Ollama isn't answering at {self.base_url} ({type(e).__name__}). "
                "Start it with `brew services start ollama` (or `ollama serve`)."
            ) from e
        self._unload_all_models()
        for m in sorted({self.citizen_model, self.moderator_model, self.critic_model}):
            r = self._client.post(f"{self.base_url}/api/show", json={"model": m})
            if r.status_code == 404:
                raise LLMError(f"Ollama model {m!r} isn't downloaded. Run `ollama pull {m}`.")
            if r.status_code != 200:
                raise OllamaHTTPError(r.status_code, r.text)
            # Thinking is switched off where a model has it; other models are
            # sent no `think` field at all.
            if "thinking" in (r.json().get("capabilities") or []):
                self._thinking_models.add(m)

    def platform_stamp(self) -> dict:
        if self.stub:
            return super().platform_stamp()
        version = self._client.get(f"{self.base_url}/api/version").json().get("version")
        tags = {m.get("name"): m.get("digest")
                for m in self._client.get(f"{self.base_url}/api/tags").json().get("models", [])}
        models = sorted({self.citizen_model, self.moderator_model, self.critic_model})
        return {"provider": self.provider, "ollama_version": version,
                "model_digests": {m: tags.get(m) for m in models}, "gpu": gpu_name(),
                "num_ctx": self.num_ctx, "num_batch": self.num_batch,
                "sampling": {m: OLLAMA_PINNED_SAMPLING.get(m, {}) for m in models}}

    def _unload_all_models(self, timeout_s: float = 60.0) -> None:
        """Start every client (one room) from the same server state.

        A seeded call's output also depends on the server's state: what is
        cached from the previous prompt, and which models were resident when
        this one loaded. Measured on gemma4:26b-a4b-it-qat, the same room with
        the same seeds repeated word for word from a fresh load, but differed
        when another model had been resident at load time. So every loaded
        model is unloaded first, and the first call loads the model afresh.
        """
        loaded = [m.get("model") or m.get("name")
                  for m in self._client.get(f"{self.base_url}/api/ps").json().get("models") or []]
        if not loaded:
            return
        log.info("unloading %s so this run starts from a fresh model load", ", ".join(loaded))
        for name in loaded:
            self._client.post(f"{self.base_url}/api/generate",
                              json={"model": name, "keep_alive": 0})
        deadline = time.monotonic() + timeout_s
        while self._client.get(f"{self.base_url}/api/ps").json().get("models"):
            if time.monotonic() > deadline:
                raise LLMError(f"Ollama did not unload {loaded} within {timeout_s:.0f} s.")
            time.sleep(0.5)

    def _raw_generate(self, model, system, user, json_mode, temperature, seed=None):
        estimated = _approx_tokens(system + user)
        if estimated > OLLAMA_CONTEXT_FILL * self.num_ctx:
            raise PromptTooLongError(
                f"prompt is ~{estimated} tokens, over {OLLAMA_CONTEXT_FILL:.0%} of the "
                f"{self.num_ctx}-token context; raise FORUM_OLLAMA_NUM_CTX"
            )
        options: dict[str, Any] = {
            **OLLAMA_PINNED_SAMPLING.get(model, {}),
            "temperature": temperature,
            "num_ctx": self.num_ctx,
            "num_batch": self.num_batch,
            "presence_penalty": OLLAMA_PRESENCE_PENALTY,
            "num_predict": OLLAMA_MAX_OUTPUT_TOKENS,
        }
        if seed is not None:
            options["seed"] = seed
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": "30m",
            "options": options,
        }
        if model in self._thinking_models:
            body["think"] = False
        if json_mode and model not in self._no_structured_output:
            body["format"] = "json"
        resp = self._client.post(f"{self.base_url}/api/chat", json=body)
        if (resp.status_code == 501 and "format" in body
                and "structured output" in resp.text.lower()):
            # Ollama's MLX runner can't constrain output to JSON. Ask by prompt
            # alone (the templates already demand one JSON object), as the
            # Gemini path does for Gemma; generate_json still validates every
            # reply, asks once more, then fails loudly.
            log.warning("%s: no structured output in Ollama; asking for JSON by prompt only",
                        model)
            self._no_structured_output.add(model)
            del body["format"]
            resp = self._client.post(f"{self.base_url}/api/chat", json=body)
        if resp.status_code != 200:
            raise OllamaHTTPError(resp.status_code, resp.text)
        payload = resp.json()
        text = ollama_answer_text(payload)
        in_tok = payload.get("prompt_eval_count") or estimated
        out_tok = payload.get("eval_count") or _approx_tokens(text)
        return text, in_tok, out_tok


def make_llm_client(
    provider: str,
    meter: CostMeter,
    stub: bool = False,
    **kw,
) -> _LLMBase:
    """Construct the client for a provider ("gemini" | "anthropic" | "ollama")."""
    if provider == PROVIDER_GEMINI:
        return LLMClient(meter=meter, stub=stub, **kw)
    if provider == PROVIDER_ANTHROPIC:
        return AnthropicLLMClient(meter=meter, stub=stub, **kw)
    if provider == PROVIDER_OLLAMA:
        return OllamaLLMClient(meter=meter, stub=stub, **kw)
    raise ValueError(
        f"Unknown provider {provider!r}. Use 'gemini', 'anthropic' or 'ollama'."
    )


# ---------- Stub mode ----------

def _stub_generate(
    system: str, user: str, json_mode: bool, seed: int | None = None
) -> LLMResponse:
    """Deterministic stub for testing the pipeline without an API key.

    Mixes seed and prompt content so different prompts produce different
    canned responses while remaining reproducible.
    """
    base = (seed or 0) ^ stable_hash(system + user)
    rng = random.Random(base)
    if json_mode:
        if '"stance"' in user or "stance" in system:
            obj = {
                "stance": round(rng.uniform(0.2, 0.8), 2),
                "confidence": round(rng.uniform(0.4, 0.9), 2),
                "rationale": "stub rationale (no LLM in this run).",
            }
        elif '"knows"' in user:
            obj = {"knows": False, "yes_pct": None, "confidence": 0.0,
                   "note": "stub probe; no LLM in this run."}
        elif '"flagged"' in user:
            obj = {"flagged": False, "note": ""}
        else:
            obj = {"stub": True}
        text = json.dumps(obj)
    else:
        text = "[stub statement; no LLM in this run]"
    return LLMResponse(
        text=text,
        input_tokens=_approx_tokens(system + user),
        output_tokens=_approx_tokens(text),
    )
