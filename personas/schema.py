"""Persona record schema and population specification.

A Persona is a frozen, hashable record. Determinism requires that the same population
spec + seed + source versions produces the same Persona records bit-for-bit.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


AgeBand = Literal["18-29", "30-44", "45-64", "65+"]
Sex = Literal["male", "female"]
RaceEthnicity = Literal[
    "white_nh",        # White, non-Hispanic
    "black_nh",        # Black, non-Hispanic
    "hispanic",
    "asian_nh",
    "other_nh",        # AIAN / NHPI / multiracial / other, non-Hispanic
]
Education = Literal[
    "lt_hs",           # Less than high school
    "hs",              # High school graduate
    "some_college",    # Some college, including associate's
    "bachelors",       # Bachelor's degree
    "graduate",        # Graduate or professional degree
]
IncomeBand = Literal[
    "lt_25k",
    "25_50k",
    "50_75k",
    "75_125k",
    "125k_plus",
]
PartyID = Literal["dem", "ind", "rep"]

# PUMA value for a k-anonymity-merged cell: thin PUMA-level cells are pooled
# into one statewide cell per demographic combination (personas/sample.py), so
# the persona's location within the state is deliberately not specified.
STATEWIDE_PUMA = "statewide"


class DemographicSkeleton(BaseModel):
    """Joint demographic attributes drawn from ACS PUMS."""

    model_config = {"frozen": True}

    age_band: AgeBand
    sex: Sex
    race_eth: RaceEthnicity
    education: Education
    income_band: IncomeBand
    puma: str  # 5-digit PUMA code, or STATEWIDE_PUMA for a merged cell
    state: str  # 2-letter state code


class ItemShare(BaseModel):
    """Answer distribution of one survey concept in the persona's cell
    (party x education x age band), weighted and citizens-only (ADR-003).
    Used for the matched-items prior-only baseline, never shown to agents."""

    model_config = {"frozen": True}

    item: str
    topic: str
    support: float = Field(ge=0.0, le=1.0)
    neither: float = Field(ge=0.0, le=1.0)
    oppose: float = Field(ge=0.0, le=1.0)


class IssuePriors(BaseModel):
    """Issue-position priors derived from ANES + CCES cross-tabs.

    The four scalar fields are the v0.1 cell averages, kept for the v0.1-item
    prior-only baseline; v0.2 no longer shows them to agents. item_shares holds
    the ADR-003 concepts' cell distributions. Conditioned on (party_id x
    education x age_band), the coarsening that keeps cells adequately sized.
    """

    model_config = {"frozen": True}

    party_id: PartyID
    p_climate_action_support: float = Field(ge=0.0, le=1.0)
    p_gun_restriction_support: float = Field(ge=0.0, le=1.0)
    p_tax_on_rich_support: float = Field(ge=0.0, le=1.0)
    ideology_score: float = Field(ge=-1.0, le=1.0)  # -1 liberal, +1 conservative
    item_shares: tuple[ItemShare, ...] = ()


class Attitude(BaseModel):
    """One view a persona holds: an ADR-003 concept (or its ideology) and the
    answer level it drew, e.g. ("firearms", "assault_rifle_ban", "oppose")."""

    model_config = {"frozen": True}

    topic: str
    item: str
    level: str


class Persona(BaseModel):
    """A single synthetic persona."""

    model_config = {"frozen": True}

    persona_id: str  # deterministic hash of (skeleton + seed + source versions)
    demographics: DemographicSkeleton
    priors: IssuePriors
    sampling_seed: int
    source_versions: dict[str, str]  # e.g., {"acs": "5yr_2018_2022", "anes": "2020_ts"}
    # Drawn individual views (ADR-003). Empty for libraries built before v0.2;
    # live runs refuse such personas.
    attitudes: tuple[Attitude, ...] = ()


class PopulationSpec(BaseModel):
    """Specification of a population to sample from."""

    model_config = {"frozen": True}

    name: str
    state: str
    citizen_only: bool = True  # exclude non-citizens (ACS CIT == 5)
    adult_only: bool = True    # the ACS skeleton only ever holds adults (18+)
    # Weight the pool by validated turnout propensity (CCES 2018) so the room
    # resembles the electorate, not all adults. Backtests turn this on.
    likely_voters: bool = False
    n: int  # number of personas to draw
    seed: int
    source_versions: dict[str, str]
