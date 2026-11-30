"""The v0.4 backstory (ADR-005 B2/B4): a persona with a latent-class profile
reads its drawn profile and only the views tied to the measure's topic, with
family income in place of personal income and no cost-priming line."""

import re

import numpy as np

import personas.latent as lat
from backtest.run import _stub_personas
from forum.prompts import GENERAL_VIEWS_CLOSING, GENERAL_VIEWS_CLOSING_V04, render_persona_backstory
from personas.schema import Attitude


def _with_profile(persona, cells_theta):
    cell = (persona.priors.party_id, persona.demographics.age_band, persona.demographics.education,
            persona.demographics.race_eth)
    profile = lat.draw_profile(persona.persona_id, cell, *cells_theta)
    extra = tuple(Attitude(topic="latent", item=k, level=v) for k, v in profile.items())
    return persona.model_copy(update={"attitudes": persona.attitudes + extra}), profile


def _model():
    cells = {(p, a, e, r): np.array([1.0]) for p in lat.PARTIES for a in lat.AGES
             for e in lat.EDUCATIONS for r in lat.RACES}
    theta = {p: {it.key: np.eye(len(it.categories))[:1] for it in lat.ALL_ITEMS} for p in lat.PARTIES}
    return cells, theta


def test_a_latent_persona_reads_its_profile_and_only_its_topic_views():
    persona, profile = _with_profile(_stub_personas(1, "GA", 3)[0], _model())
    text = render_persona_backstory(persona, topic="taxes")
    assert "Your own income" not in text and "household's income" in text
    assert "You identify as" in text and "In the last presidential election" in text
    assert "Some of your views:" in text and "corporate income tax" in text
    assert "banning assault rifles" not in text                     # another topic's view
    assert GENERAL_VIEWS_CLOSING_V04 in text and GENERAL_VIEWS_CLOSING not in text
    assert "costs" not in text and not re.search(r"\d", text)


def test_a_topic_without_items_shows_the_profile_only():
    persona, _ = _with_profile(_stub_personas(1, "CO", 4)[0], _model())
    text = render_persona_backstory(persona, topic="drug-policy")
    assert "Some of your views:" not in text and "Politically, you describe yourself" in text


def test_a_persona_without_a_profile_keeps_the_v03_text():
    persona = _stub_personas(1, "WA", 5)[0]
    text = render_persona_backstory(persona, topic="climate")
    assert "Your own income" in text and GENERAL_VIEWS_CLOSING in text
