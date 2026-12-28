"""Regression tests for the "only ever sells" bugs. Needs no Redis, network or API key.

Run from the project root:  .venv\\Scripts\\python.exe -m unittest tests/test_regressions.py
"""
import asyncio
import contextlib
import io
import json
import os
import sys
import time
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src")] + [
    os.path.join(ROOT, "src", folder) for folder in ("data_ingestion", "reasoning", "execution")
]
os.environ.setdefault("GEMINI_API_KEY", "unit-test-placeholder")

from ai_orchestrator import MoEOrchestrator
from bootstrapper import MarketBootstrapper
from context_builder import ContextBuilder
from memory_store import MemoryStore
from order_router import ExecutionEngine
from ta_engine import VectorizedTAEngine

ENTRY = ("LONG", "SHORT", "NEUTRAL")
PRICE = 50_000.0


def candles(count=1000, drift=0.0):
    rng = np.random.default_rng(7)
    close = PRICE + np.cumsum(rng.normal(drift, 20, count))
    open_ = np.concatenate([[PRICE], close[:-1]])
    return pd.DataFrame({"open": open_, "close": close,
                         "high": np.maximum(open_, close) + 10, "low": np.minimum(open_, close) - 10})


class ContextTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.builder = ContextBuilder()
        self.builder.redis = self.redis = MemoryStore()

    async def build(self, delta_per_bar, price_age=0):
        now = time.time()
        await self.redis.hset("btc_market_state:live", mapping={"current_price": PRICE, "updated_at": now - price_age})
        minute = int(now // 60) * 60
        for i in range(1, 60):  # same shape and score (epoch seconds) that nervous_system.py writes
            bar = {"timestamp": minute - i * 60, "volume_btc": 10.0, "net_volume_delta": delta_per_bar}
            await self.redis.zadd("btc_market_state:1m_history", {json.dumps(bar): minute - i * 60})
        return json.loads(await self.builder._fetch_and_compress())

    async def test_net_buying_is_bullish(self):
        ctx = await self.build(+2.0)
        self.assertEqual((ctx["primary_regime"], ctx["cvd_1h_trend"]), ("BULLISH_FLOW", "UP"))
        self.assertAlmostEqual(ctx["net_volume_delta_1h"], 118.0)

    async def test_net_selling_is_bearish(self):
        ctx = await self.build(-2.0)
        self.assertEqual((ctx["primary_regime"], ctx["cvd_1h_trend"]), ("BEARISH_FLOW", "DOWN"))

    async def test_balanced_flow_is_neutral(self):
        self.assertEqual((await self.build(0.1))["primary_regime"], "NEUTRAL_FLOW")

    async def test_missing_flow_is_unknown_not_bearish(self):
        await self.redis.hset("btc_market_state:live", mapping={"current_price": PRICE, "updated_at": time.time()})
        ctx = json.loads(await self.builder._fetch_and_compress())
        self.assertEqual(ctx["primary_regime"], "UNKNOWN")
        self.assertIsNone(ctx["ta_1h"]["nearest_resistance"])

    async def test_no_context_without_a_fresh_price(self):
        with self.assertRaises(RuntimeError):
            await self.builder._fetch_and_compress()
        with self.assertRaises(RuntimeError):
            await self.build(2.0, price_age=300)

    async def test_missing_bollinger_bands_are_not_overbought(self):
        state = self.builder._extract_ta_state({"ema_200": "49000"}, PRICE)
        self.assertEqual(state.bollinger_position, "UNKNOWN")


class IndicatorTests(unittest.TestCase):
    def test_bollinger_bands_are_read(self):
        for compute in (VectorizedTAEngine()._compute_ta, MarketBootstrapper().compute_technical_indicators):
            state = compute(candles())
            self.assertGreater(state["bb_lower"], 0)
            self.assertGreater(state["bb_upper"], state["bb_lower"])


class DecisionParsingTests(unittest.TestCase):
    def parse(self, text, allowed=ENTRY):
        with contextlib.redirect_stdout(io.StringIO()):
            return json.loads(MoEOrchestrator()._extract_json_from_response(text, allowed))

    def test_braces_in_scratchpad_do_not_lose_the_decision(self):
        reply = '<scratchpad>Zones {48000, 49000}</scratchpad>\n```json\n{"direction": "long", "conviction_score": 0.7}\n```'
        self.assertEqual(self.parse(reply)["direction"], "LONG")

    def test_unusable_replies_are_marked(self):
        for reply in (None, '{"direction": "LONG", "conviction_score": 0.75, "reas',
                      '{"direction": "LONG", "conviction_score": null}',
                      '{"direction": "LONG", "conviction_score": 75}',
                      '{"direction": "ABORT", "conviction_score": 0.5}'):
            result = self.parse(reply)
            self.assertEqual((result["direction"], result.get("parse_error")), ("NEUTRAL", True), reply)


class RouterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = ExecutionEngine()
        self.engine.redis = self.redis = MemoryStore()

    async def route(self, mandate, seconds=0.5):
        await self.redis.hset("btc_market_state:live", "current_price", PRICE)
        await self.redis.hset("btc_market_state:ta:dollar_bar", "atr_14", 200.0)
        await self.redis.hset("btc_market_state:ai_mandate", "latest_signal", json.dumps(mandate))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.engine.run_poller(), seconds)
        trade = await self.redis.hget("btc_market_state:portfolio", "active_trade")
        return json.loads(trade) if trade else None

    async def test_long_and_short_mandates_both_open_mirrored_trades(self):
        for side, sign in (("LONG", 1), ("SHORT", -1)):
            self.redis.flushall()
            trade = await self.route({"direction": side, "conviction_score": 0.8})
            self.assertEqual(trade["side"], side)
            self.assertAlmostEqual(trade["sl"], PRICE - sign * 300)
            self.assertAlmostEqual(trade["tp_banker"], PRICE + sign * 400)

    async def test_malformed_mandate_is_dropped(self):
        self.assertIsNone(await self.route({"direction": "LONG", "conviction_score": None}))
        self.assertIsNone(await self.redis.hget("btc_market_state:ai_mandate", "latest_signal"))

    async def test_ml_detector_output_cannot_touch_a_trade(self):
        for side, flags in (("LONG", {"markup_sweep": "BEARISH_SWEEP", "divergence": "DISTRIBUTION"}),
                            ("SHORT", {"markup_sweep": "BULLISH_SWEEP", "divergence": "ACCUMULATION"})):
            self.redis.flushall()
            chaotic = {**flags, "regime": "Q:0.00 | N:0.00 | C:1.00", "timestamp": time.time()}
            await self.redis.hset("btc_market_state:tick_ml_footprints", mapping=chaotic)
            trade = await self.route({"direction": side, "conviction_score": 0.8})
            self.assertEqual((trade["side"], trade["state"]), (side, "FULL"))

    def test_stop_only_ever_tightens(self):
        tighten = ExecutionEngine._tighten_stop
        self.assertEqual(tighten("LONG", 95, 98, 100), 98)
        self.assertEqual(tighten("LONG", 95, 90, 100), 95)    # would loosen
        self.assertEqual(tighten("LONG", 95, 100, 97), 95)    # breakeven while losing
        self.assertEqual(tighten("SHORT", 105, 102, 100), 102)
        self.assertEqual(tighten("SHORT", 105, 110, 100), 105)
        self.assertEqual(tighten("SHORT", 105, 100, 103), 105)


if __name__ == "__main__":
    unittest.main()
