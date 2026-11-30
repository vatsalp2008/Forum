"""No agent may see a measure's title, ballot number, or year (fix 7)."""

import re

import pytest

from backtest.measure_loader import list_measures, load_measure
from backtest.run import _stub_personas
from forum.graph import run_deliberation
from forum.redaction import _ID_WORDS, measure_number, redact_curated, redact_generated
from tests.fakes import ScriptedLLM


@pytest.mark.parametrize("measure_id", sorted(list_measures()))
def test_no_agent_prompt_identifies_the_measure(measure_id):
    m = load_measure(measure_id)
    llm = ScriptedLLM()
    run_deliberation(llm, m.spec, _stub_personas(6, m.state, 1), seed=1)
    number = measure_number(m.spec.measure_id)        # 3+ digit ballot numbers (WA ids)
    designation = _designation(m.spec.title, m.state)  # e.g. "Proposition 38", "CI-133"
    provenance = _provenance(measure_id)
    assert designation, f"title should start with the state and the designation: {m.spec.title}"
    for _role, system, user in llm.calls:
        prompt = system + "\n" + user
        if number:
            assert not re.search(rf"\b{number}\b", prompt), f"ballot number leaked: {prompt[:200]}"
        assert designation.lower() not in prompt.lower(), f"designation leaked: {prompt[:200]}"
        assert not _ID_WORDS.search(prompt), f"a ballot identifier leaked: {prompt[:200]}"
        assert str(m.year) not in prompt, f"ballot year leaked: {prompt[:200]}"
        assert m.spec.title not in prompt
        for citation in provenance:                  # exact citations stay out of every prompt
            assert citation not in prompt


def _provenance(measure_id: str) -> list[str]:
    """The redacted layer's exact citations: strings (ADR-004 files) or, in v0.4
    files, entries with a source title (ADR-005); none may reach a prompt."""
    import backtest.measure_loader as loader
    out = []
    for entry in loader.read_measure_yaml(loader._measure_path(measure_id)).get("provenance") or []:
        if isinstance(entry, dict):
            out += [str(entry[k]) for k in ("source", "what") if entry.get(k) and len(str(entry[k])) > 20]
        else:
            out.append(str(entry))
    return out


def _designation(title: str, state: str) -> str:
    """The ballot designation from a title like "California Proposition 38 — ..."."""
    from personas.cces_loader import _STATE_NAME_TO_USPS

    head = title.split(" — ")[0].strip()
    names = [n for n, code in _STATE_NAME_TO_USPS.items() if code == state]
    for name in names:
        if head.startswith(name + " "):
            return head[len(name) + 1:].strip()
    return ""


def test_moderator_that_recalls_the_initiative_is_scrubbed():
    m = load_measure("wa_i1631")
    llm = ScriptedLLM(moderator_text="Initiative 1631 (I-1631), on the 2018 ballot, would tax carbon.")
    final = run_deliberation(llm, m.spec, _stub_personas(6, "WA", 1), seed=1)
    briefing = final["statements"][0].text
    assert "1631" not in briefing and "2018" not in briefing
    assert all("1631" not in p for p in llm.prompts("speaker"))


def test_citizen_statement_naming_the_initiative_is_scrubbed():
    m = load_measure("wa_i1631")
    llm = ScriptedLLM(statement_text=lambda n: f"Remember I-1631? My commute on I-5 is long ({n}).")
    final = run_deliberation(llm, m.spec, _stub_personas(6, "WA", 1), seed=1)
    texts = [s.text for s in final["statements"] if s.speaker_id not in ("moderator", "moderator-summary")]
    assert all("1631" not in t for t in texts)
    assert all("I-5" in t for t in texts)   # ordinary references survive


def test_redaction_rules():
    src = "Washington State Voters' Pamphlet, Initiative Measure No. 1631 (full text, 2018)"
    assert redact_curated(src, "1631") == "Washington State Voters' Pamphlet, the measure (full text)"
    assert redact_curated("Washington Office of Financial Management, I-1433 fiscal impact statement") \
        == "Washington Office of Financial Management, the measure fiscal impact statement"
    # Model output keeps freeways and future targets but loses this measure's identity.
    out = redact_generated("I-1631 failed in 2018; I-405 traffic; targets for 2030.", "1631", 2018)
    assert "1631" not in out and "2018" not in out
    assert "I-405" in out and "2030" in out
    assert measure_number("wa_i1631") == "1631"
    assert measure_number("ca_prop64") is None   # 2-digit numbers are too ambiguous to strip


@pytest.mark.parametrize("measure_id", sorted(list_measures()))
def test_no_prompt_carries_any_year_or_survey_name(measure_id):
    """v0.2 backstories draw on 2018/2020 survey answers; no prompt may name a
    year or the surveys, which the per-measure audit above would not catch."""
    m = load_measure(measure_id)
    llm = ScriptedLLM()
    run_deliberation(llm, m.spec, _stub_personas(6, m.state, 1), seed=1)
    for _role, system, user in llm.calls:
        prompt = system + "\n" + user
        assert not re.search(r"\b(19|20)\d{2}\b", prompt), f"a year leaked: {prompt[:200]}"
        assert "ANES" not in prompt and "CCES" not in prompt


def test_newer_ballot_codes_are_scrubbed_from_curated_text():
    """ADR-004 test measures use codes the v0 Washington patterns missed."""
    text = "See CI-133, IL26-638, IP26-645, LR19CA and I-1631 for details."
    out = redact_curated(text)
    for code in ("CI-133", "IL26", "IP26", "LR19CA", "1631"):
        assert code not in out
    assert redact_curated("Take Interstate 195 to the site.") == "Take Interstate 195 to the site."
