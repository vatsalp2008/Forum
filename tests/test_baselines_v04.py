"""ADR-005 D2 model-call baselines, on a fake model: the direct forecast reads
packet C, and the partisan lean maps a coded side to the 2024 share."""

import json

import pytest

from backtest.baselines import direct_forecast, partisan_forecast, partisan_side
from tests.test_rooms_v04 import _spec


class FakeAnalyst:
    citizen_model = "fake"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []
        self.repaired_replies = 0

    def generate(self, model, system, user, json_mode=False, temperature=0.7, seed=None):
        from forum.llm import LLMResponse
        self.prompts.append(user)
        return LLMResponse(text=json.dumps(self.reply(seed)), input_tokens=1, output_tokens=1)


def test_the_direct_forecast_reads_packet_c_and_averages_its_seeds():
    llm = FakeAnalyst(lambda seed: {"yes_pct": 50 + seed, "reason": "x"})
    out = direct_forecast(llm, _spec(), seeds=[1, 2, 3])
    assert out["values"] == [51, 52, 53] and out["mean"] == pytest.approx(52)
    assert all("Zedland Bar Association" in p and "Shall the probate court" in p for p in llm.prompts)


def test_the_partisan_side_is_parsed_and_mapped_to_the_2024_share():
    assert partisan_side(FakeAnalyst(lambda s: {"favored_by": "Republicans", "reason": "x"}), _spec()) == "republicans"
    assert partisan_forecast("democrats", 0.6, 55.0) == pytest.approx(60.0)
    assert partisan_forecast("republicans", 0.6, 55.0) == pytest.approx(40.0)
    assert partisan_forecast("neither", 0.6, 55.0) == 55.0
