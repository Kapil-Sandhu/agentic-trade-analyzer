"""Tests for the historical runner on made-up prices. Needs no Redis, network, data files or API key.

Run from the project root:  .venv\\Scripts\\python.exe -m unittest tests/test_backtest.py
"""
import asyncio
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "backtest"))
os.environ.setdefault("GEMINI_API_KEY", "unit-test-placeholder")

import run_backtest as bt

START = pd.Timestamp("2026-07-01", tz="UTC")
DAY = pd.Timedelta("1D")


def make_minutes(days=2):
    index = pd.date_range(START - bt.WARMUP, START + days * DAY, freq="1min", inclusive="left")
    rng = np.random.default_rng(3)
    close = 60_000 * np.exp(np.cumsum(rng.normal(0, 0.0004, len(index))))
    open_ = np.concatenate([[60_000], close[:-1]])
    volume = rng.uniform(5, 15, len(index))
    return pd.DataFrame({"open": open_, "close": close, "high": np.maximum(open_, close) * 1.0002,
                         "low": np.minimum(open_, close) * 0.9998, "volume": volume, "quote_volume": volume * close,
                         "buy_volume": volume * rng.uniform(0.2, 0.8, len(index))}, index=index)


MINUTES = make_minutes()


async def context_at(minutes, now):
    store = bt.MemoryStore()
    history = bt.History(minutes, START)
    await history.write_market_state(store, now)
    await bt.PaperEngine(store, history, now, 5).tick(minutes.at[now - bt.MINUTE, "close"], now)
    return await bt.ContextBuilder(store, clock=now.timestamp)._fetch_and_compress()


class NoLookAheadTests(unittest.IsolatedAsyncioTestCase):
    async def test_future_prices_do_not_change_the_context(self):
        for now in (START + pd.Timedelta("8h"), START + pd.Timedelta("13h37min")):  # on and inside a 4h candle
            changed = MINUTES.copy()
            changed.loc[now:] *= 3
            self.assertEqual(await context_at(MINUTES, now), await context_at(changed, now))
            changed.loc[now - bt.MINUTE:] *= 3  # the last closed minute must matter, or the test proves nothing
            self.assertNotEqual(await context_at(MINUTES, now), await context_at(changed, now))

    def test_candles(self):
        now = START + pd.Timedelta("5h30min")
        candles = bt.History(MINUTES, START).candles(240, now)
        self.assertEqual((len(candles), candles.index[-1]), (bt.CANDLES, START + pd.Timedelta("4h")))
        self.assertEqual(candles["close"].iloc[-1], MINUTES.at[now - bt.MINUTE, "close"])


class FillTests(unittest.IsolatedAsyncioTestCase):
    async def trade_through(self, side, bars):
        """Opens at 100 with a stop 3 away and a target 4 away (ATR 2), then walks (open, high, low, close) bars."""
        minutes = MINUTES.copy()
        for i, bar in enumerate(bars):
            minutes.loc[START + i * bt.MINUTE, ["open", "high", "low", "close"]] = bar
        store = bt.MemoryStore()
        engine = bt.PaperEngine(store, bt.History(minutes, START), START, fee_bps=10)
        await store.hset("btc_market_state:ta:dollar_bar", "atr_14", 2.0)
        await store.hset("btc_market_state:ai_mandate", "latest_signal", json.dumps({"direction": side, "conviction_score": 0.8}))
        await engine.tick(100.0, START)
        await engine.manage(START, START + len(bars) * bt.MINUTE)
        await engine.close_open_trade(bars[-1][3], START + len(bars) * bt.MINUTE)
        trade, = bt.trades_from_fills(engine.fills)
        self.assertAlmostEqual(trade["net"], engine.current_equity - engine.STARTING_EQUITY)  # two ways to count agree
        return [(f["reason"], round(f["price"], 6)) for f in engine.fills[1:]], trade

    async def test_long(self):
        self.assertEqual((await self.trade_through("LONG", [(100, 101, 96, 100)]))[0], [("stop", 97)])
        self.assertEqual((await self.trade_through("LONG", [(95, 96, 94, 95)]))[0], [("stop", 95)])      # gap: worse fill
        self.assertEqual((await self.trade_through("LONG", [(100, 105, 96, 104)]))[0], [("stop", 97)])   # both: stop first
        fills, trade = await self.trade_through("LONG", [(100, 105, 99, 104), (104, 106, 103, 106)])
        self.assertEqual(fills, [("take_profit_half", 104), ("end_of_run", 106)])
        self.assertGreater(trade["gross"], 0)

    async def test_short_is_the_mirror_image(self):
        self.assertEqual((await self.trade_through("SHORT", [(100, 104, 99, 100)]))[0], [("stop", 103)])
        fills, trade = await self.trade_through("SHORT", [(100, 101, 95, 96), (96, 97, 94, 94)])
        self.assertEqual(fills, [("take_profit_half", 96), ("end_of_run", 94)])
        self.assertGreater(trade["gross"], 0)


class WholeRunTests(unittest.TestCase):
    def run_with(self, reply, folder, **changes):
        calls = []

        async def fake_model(brain, system_prompt, user_prompt):
            calls.append(system_prompt)
            return reply(system_prompt)

        args = bt.parse_args(["--start", "2026-07-01", "--end", "2026-07-03", "--segment-days", "1", "--out", folder,
                              "--name", "t", "--every", "120"])
        vars(args).update(changes)
        original, bt.ai_orchestrator.MoEOrchestrator._query_llm = bt.ai_orchestrator.MoEOrchestrator._query_llm, fake_model
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return asyncio.run(bt.run(args, bt.History(MINUTES, START))), calls
        finally:
            bt.ai_orchestrator.MoEOrchestrator._query_llm = original

    def test_buys_sells_exits_and_resumes(self):
        entries = iter(["LONG", "SHORT"] * 50)

        def reply(system_prompt):
            if "Portfolio Manager" in system_prompt:
                return json.dumps({"direction": next(entries), "conviction_score": 0.7, "reasoning": "test"})
            if "Quantitative Risk Manager" in system_prompt:
                return json.dumps({"direction": "ABORT", "conviction_score": 0.7, "reasoning": "test"})
            return "text"

        with tempfile.TemporaryDirectory() as folder:
            summary, calls = self.run_with(reply, folder)
            self.assertEqual(sum(summary["decisions"].values()), 24)
            self.assertEqual(len(calls), 24 * 8)
            self.assertGreater(summary["long"]["trades"], 0)
            self.assertGreater(summary["short"]["trades"], 0)
            self.assertAlmostEqual(summary["net_usd"], summary["gross_usd"] - summary["fees_usd"], delta=0.02)
            self.assertTrue((Path(folder) / "t" / "trades.csv").exists())

            again, calls = self.run_with(reply, folder)
            self.assertEqual((again, calls), (summary, []))  # finished segments are not paid for twice
            with self.assertRaises(SystemExit):
                self.run_with(reply, folder, every=240)      # never mixes two different runs

    def test_dead_model_server_stops_the_run(self):
        def reply(_):
            raise ConnectionError("no server")

        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ConnectionError):
            self.run_with(reply, folder)


class ModelSettingsTests(unittest.TestCase):
    def test_gemini_key_is_never_sent_to_another_server(self):
        env = {**os.environ, "GEMINI_API_KEY": "gemini-secret", "LLM_BASE_URL": "http://127.0.0.1:8000/v1", "LLM_MODEL": "Qwen"}
        env.pop("LLM_API_KEY", None)
        code = "import ai_orchestrator as a; o = a.MoEOrchestrator(); print('|', o.llm_client.api_key, o.llm_client.base_url, o.model_name)"
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT / "src" / "reasoning", capture_output=True, text=True)
        self.assertEqual(out.stdout.split("|")[-1].split(), ["none", "http://127.0.0.1:8000/v1/", "Qwen"], out.stderr)


if __name__ == "__main__":
    unittest.main()
