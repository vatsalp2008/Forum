"""Survey items behind persona attitudes (v0.2), frozen by
docs/adr/0003-v0.2-preregistration.md.

v0.1 handed every persona three cell-average survey numbers and told the model
to treat them as its starting beliefs; first votes copied them almost exactly,
and the items (general support for climate regulation and background checks)
were far more popular than the specific ballot measures. v0.2 instead gives
each persona its own views, in words:

- Concepts are matched to a measure's topic by wording alone. Where two
  surveys asked the same concept, their answer distributions are blended by
  respondent count.
- Shares are weighted and citizens-only, per (party x education x age band)
  cell, with a party-level fallback for thin cells (personas/sample.py).
- Each persona draws one number per topic and reads it through every concept's
  ordered distribution (support -> neither -> oppose), so its views are
  coherent: whoever backs the rifle ban also backs background checks.

This module holds the definitions and the pure helpers. The loaders compute
the shares, and the sampler draws.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from forum.determinism import stable_hash

# Bump when any concept, source, coding or weight below changes; libraries
# built with another version must be rebuilt (the sampler checks).
ATTITUDE_ITEMS_VERSION = "v0.3-2026-11-28"   # + the ADR-004 test-set concept (CES 2024)

LEVELS = ("support", "neither", "oppose")          # draw order for issue concepts
IDEOLOGY_ITEM = "ideology"
IDEOLOGY_LEVELS = ("very liberal", "liberal", "moderate", "conservative", "very conservative")

# A cell with fewer respondents than this for an item uses the item's
# party-level distribution instead (and is not stored, for k-anonymity).
MIN_CELL_RESPONDENTS = 5

_CCES_FOR = {"support": ("For",), "oppose": ("Against",)}
_CCES_SUPPORT = {"support": ("Support",), "oppose": ("Oppose",)}
_ANES_FAVOR = {"support": (1,), "neither": (3,), "oppose": (2,)}
_CES_SUPPORT = {"support": (1,), "oppose": (2,)}     # CES 2022/2024 numeric codes


@dataclass(frozen=True)
class Source:
    survey: str                      # "cces" or "anes"
    var: str                         # column in the raw file
    codes: dict                      # level -> raw values meaning that level
    weight_var: str

    @property
    def tag(self) -> str:
        return f"{self.survey}:{self.var}"

    def level_of(self, raw) -> str | None:
        for level, values in self.codes.items():
            if raw in values:
                return level
        return None


@dataclass(frozen=True)
class Concept:
    id: str
    topic: str
    sentences: dict                  # level -> sentence shown to the persona
    sources: tuple = field(default_factory=tuple)


def _views(phrase: str) -> dict:
    return {
        "support": f"You support {phrase}.",
        "neither": f"You neither support nor oppose {phrase}.",
        "oppose": f"You oppose {phrase}.",
    }


CONCEPTS: tuple[Concept, ...] = (
    Concept("background_checks", "firearms",
            _views("background checks for all gun sales, including private sales"),
            (Source("cces", "CC18_320a", _CCES_FOR, "commonweight"),
             Source("anes", "V202339", _ANES_FAVOR, "V200010b"))),
    Concept("assault_rifle_ban", "firearms", _views("banning assault-style rifles"),
            (Source("cces", "CC18_320c", _CCES_FOR, "commonweight"),
             Source("anes", "V202342", _ANES_FAVOR, "V200010b"))),
    Concept("harder_to_buy_guns", "firearms",
            {"support": "You think it should be more difficult to buy a gun.",
             "neither": "You think the rules for buying a gun should stay about the same.",
             "oppose": "You think it should be easier to buy a gun."},
            (Source("anes", "V202337", {"support": (1,), "neither": (3,), "oppose": (2,)},
                    "V200010b"),)),
    Concept("regulate_greenhouse_gases", "climate",
            _views("government regulation of greenhouse-gas emissions from businesses"),
            (Source("cces", "CC18_415a", _CCES_SUPPORT, "commonpostweight"),
             Source("anes", "V202334", _ANES_FAVOR, "V200010b"))),
    Concept("renewables_even_if_prices_rise", "climate",
            _views("requiring a minimum share of renewable electricity, even if electricity "
                   "prices go up"),
            (Source("cces", "CC18_415c", _CCES_SUPPORT, "commonpostweight"),)),
    Concept("enforcement_even_if_jobs", "climate",
            _views("stronger enforcement of clean air and clean water laws, even if it costs jobs"),
            (Source("cces", "CC18_415d", _CCES_SUPPORT, "commonpostweight"),)),
    Concept("state_min_wage_12", "labor",
            _views("raising your state's minimum wage to twelve dollars an hour"),
            (Source("cces", "CC18_414A", _CCES_FOR, "commonpostweight"),)),
    Concept("paid_parental_leave", "labor",
            _views("requiring employers to offer paid leave to parents of new children"),
            (Source("anes", "V201403", _ANES_FAVOR, "V200010a"),)),
    # ADR-004 test set: the only drawn measure with an item worded like what it
    # would do (Nevada's abortion-rights amendment). Pre-election wave.
    Concept("abortion_as_choice", "abortion",
            _views("always allowing a woman to obtain an abortion as a matter of choice"),
            (Source("ces24", "CC24_324a", _CES_SUPPORT, "commonweight"),)),
)

IDEOLOGY_SOURCE = Source(
    "cces", "ideo5",
    {"very liberal": ("Very liberal",), "liberal": ("Liberal",), "moderate": ("Moderate",),
     "conservative": ("Conservative",), "very conservative": ("Very conservative",)},
    "commonweight",
)

TOPICS = tuple(sorted({c.topic for c in CONCEPTS}))


def concepts_for(topic: str | None) -> tuple[Concept, ...]:
    return tuple(c for c in CONCEPTS if c.topic == topic)


def sources_for(survey: str) -> list[tuple[str, Source]]:
    """(item id, source) pairs a survey contributes, ideology included."""
    pairs = [(c.id, s) for c in CONCEPTS for s in c.sources if s.survey == survey]
    if IDEOLOGY_SOURCE.survey == survey:
        pairs.append((IDEOLOGY_ITEM, IDEOLOGY_SOURCE))
    return pairs


# ---------- shares (used by the loaders) ----------

def item_share_rows(df: pd.DataFrame, item: str, source: Source) -> list[dict]:
    """Weighted answer shares per (party x education x age band) cell, plus a
    party-level row (education = age_band = '*') used as the thin-cell fallback.

    df must hold recoded party_id, education and age_band, the source column
    and its weight column, already restricted to the target population.
    Non-answers (codes that map to no level) are dropped.
    """
    levels = [lv for lv in source.codes]
    d = df.dropna(subset=["party_id", "education", "age_band"])
    level = d[source.var].map(source.level_of)
    w = pd.to_numeric(d[source.weight_var], errors="coerce").fillna(0.0)
    d = d.assign(_level=level, _w=w).dropna(subset=["_level"])

    def rows_for(grp: pd.DataFrame, party: str, edu: str, age: str) -> list[dict]:
        total = float(grp["_w"].sum())
        out = []
        for lv in levels:
            mask = grp["_level"] == lv
            share = float(grp.loc[mask, "_w"].sum()) / total if total > 0 else float(mask.mean())
            out.append({"item": item, "source": source.tag, "party_id": party, "education": edu,
                        "age_band": age, "level": lv, "share": share, "n": int(len(grp))})
        return out

    rows: list[dict] = []
    for (party, edu, age), grp in d.groupby(["party_id", "education", "age_band"]):
        if len(grp) >= MIN_CELL_RESPONDENTS:
            rows += rows_for(grp, party, edu, age)
    for party, grp in d.groupby("party_id"):
        if len(grp) >= MIN_CELL_RESPONDENTS:
            rows += rows_for(grp, party, "*", "*")
    return rows


# ---------- draws (used by the sampler and stub personas) ----------

def unit_draw(persona_id: str, key: str) -> float:
    """A persona's fixed number in [0, 1) for one topic (or ideology)."""
    return stable_hash(f"{persona_id}|{key}") / 2**32


def choose_level(u: float, dist: dict, order: tuple[str, ...]) -> str:
    """The first level, in order, whose cumulative share exceeds u."""
    total = sum(dist.get(lv, 0.0) for lv in order)
    if total <= 0 or not math.isfinite(total):
        raise ValueError(f"empty answer distribution {dist!r}")
    cum = 0.0
    for lv in order:
        cum += dist.get(lv, 0.0) / total
        if u < cum:
            return lv
    return next(lv for lv in reversed(order) if dist.get(lv, 0.0) > 0)


def support_score(dist: dict) -> float:
    """P(support) + 0.5 * P(neither): the matched-items prior-only score."""
    total = sum(dist.get(lv, 0.0) for lv in LEVELS)
    if total <= 0:
        return 0.5
    return (dist.get("support", 0.0) + 0.5 * dist.get("neither", 0.0)) / total
