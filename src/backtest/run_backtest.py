"""Runs the trading bot over saved 1-minute BTC history. Needs no Redis, exchange or market-data API.

It uses the bot's own indicator, context, AI-debate and risk code. Only the clock and the storage are replaced.

  python src/backtest/run_backtest.py --start 2026-07-01 --end 2026-07-08 --no-ai        # free check, no model
  python src/backtest/run_backtest.py --start 2026-07-01 --end 2026-07-08 --name gemini  # uses GEMINI_API_KEY

For another model set LLM_BASE_URL and LLM_MODEL. Rerun the same command to continue a run that was interrupted.
"""
import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")] + [str(ROOT / "src" / d) for d in ("data_ingestion", "reasoning", "execution")]

import ai_orchestrator
import order_router
from bootstrapper import MarketBootstrapper
from context_builder import ContextBuilder
from memory_store import MemoryStore
from ta_engine import VectorizedTAEngine

DEFAULT_DATA = ROOT.parent / "1_BTC" / "data" / "minute"
MINUTE = pd.Timedelta("1min")
TIMEFRAMES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240}
CANDLES = 1000                                     # per timeframe, same as ta_engine.py
WARMUP = CANDLES * pd.Timedelta("4h")
DOLLAR_BAR_WARMUP = pd.Timedelta(minutes=3000)     # same as bootstrapper.py
DOLLAR_BAR_USD = 1_000_000.0                       # same as nervous_system.py
FILL_DELAY = MINUTE                                # the debate takes time, so fill one minute after the decision
MAX_FAILURES_IN_A_ROW = 3


def _print_problems_only(*args, **kwargs):
    text = " ".join(map(str, args))
    if "ERROR" in text or "RATE LIMIT" in text:
        print(text, **kwargs)


order_router.print = ai_orchestrator.print = _print_problems_only


class History:
    """1-minute BTC bars. Every method takes a time and only uses minutes that had already closed by then."""

    def __init__(self, minutes: pd.DataFrame, start: pd.Timestamp):
        self.minutes = minutes
        self.ta = VectorizedTAEngine()
        recent = minutes.loc[start - DOLLAR_BAR_WARMUP:]
        epoch_ms = (recent.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")
        columns = ["open", "high", "low", "close", "volume", "quote_volume", "buy_volume"]
        rows = zip(epoch_ms, *(recent[c] for c in columns))
        self.dollar_bars = MarketBootstrapper.build_dollar_bars(rows, DOLLAR_BAR_USD)
        self.dollar_bar_closed_at = [int(bar["timestamp"]) // 1000 + 60 for bar in self.dollar_bars]

    @classmethod
    def load(cls, folder: Path, start: pd.Timestamp, end: pd.Timestamp) -> "History":
        first = start - WARMUP
        parts = []
        for month in pd.period_range(first.tz_localize(None), (end - MINUTE).tz_localize(None), freq="M"):
            path = Path(folder) / f"spot_1m_{month}.parquet"
            if not path.exists():
                raise SystemExit(f"No data file {path}. The run needs {first:%Y-%m-%d} to {end:%Y-%m-%d}.")
            parts.append(pd.read_parquet(path, columns=["ts", "open", "high", "low", "close",
                                                        "volume", "quote_volume", "buy_volume"]))
        minutes = pd.concat(parts).set_index("ts").loc[first:end - MINUTE]
        expected = int((end - first) / MINUTE)
        if len(minutes) != expected or not minutes.index.is_monotonic_increasing:
            raise SystemExit(f"Data has missing or unordered minutes: found {len(minutes)}, expected {expected}.")
        return cls(minutes, start)

    def candles(self, length: int, now: pd.Timestamp) -> pd.DataFrame:
        """The last CANDLES candles at `now`; the newest may still be forming, as it is on the live feed."""
        first = now.floor(f"{length}min") - (CANDLES - 1) * length * MINUTE
        rows = self.minutes.loc[first:now - MINUTE]
        if length == 1:
            return rows[["open", "high", "low", "close"]].copy()
        return rows.resample(f"{length}min").agg({"open": "first", "high": "max", "low": "min", "close": "last"})

    async def write_market_state(self, store: MemoryStore, now: pd.Timestamp):
        """Puts into the store what ta_engine.py and nervous_system.py would have written by `now`."""
        for name, length in TIMEFRAMES.items():
            await store.hset(f"btc_market_state:ta:{name}", mapping=self.ta._compute_ta(self.candles(length, now)))

        closed = sum(1 for t in self.dollar_bar_closed_at if t <= now.timestamp())
        dollar_state = self.ta._compute_ta(pd.DataFrame(self.dollar_bars[max(0, closed - CANDLES):closed]))
        if dollar_state:
            await store.hset("btc_market_state:ta:dollar_bar", mapping=dollar_state)

        await store.delete("btc_market_state:1m_history")
        for ts, row in self.minutes.loc[now - pd.Timedelta("1h"):now - MINUTE].iterrows():
            bar = {"timestamp": int(ts.timestamp()), "close": row["close"], "volume_btc": row["volume"],
                   "net_volume_delta": 2 * row["buy_volume"] - row["volume"]}
            await store.zadd("btc_market_state:1m_history", {json.dumps(bar): bar["timestamp"]})


class PaperEngine(order_router.ExecutionEngine):
    """The bot's risk engine, filled from minute bars and charged a fee per fill."""

    def __init__(self, store: MemoryStore, history: History, start: pd.Timestamp, fee_bps: float):
        super().__init__(store)
        self.history, self.now, self.fee_rate = history, start, fee_bps / 10_000
        self.fills = []
        self.bars_loaded = 0

    async def _execute_virtual_trade(self, side, amount_usdt, price, reason=""):
        fee = amount_usdt * self.fee_rate
        self.current_equity -= fee
        self.fills.append({"time": self.now.isoformat(), "side": side, "reason": reason,
                           "price": price, "usd": amount_usdt, "fee": fee})

    async def active_trade(self) -> str | None:
        return await self.redis.hget("btc_market_state:portfolio", "active_trade")

    async def tick(self, price: float, now: pd.Timestamp):
        """Shows the risk engine one price."""
        self.now = now
        closed_at = self.history.dollar_bar_closed_at
        while self.bars_loaded < len(closed_at) and closed_at[self.bars_loaded] <= now.timestamp():
            bar = self.history.dollar_bars[self.bars_loaded]
            await self.redis.zadd("btc_market_state:dollar_bars", {json.dumps(bar): closed_at[self.bars_loaded]})
            self.bars_loaded += 1
        await self.redis.hset("btc_market_state:live", mapping={"current_price": price, "updated_at": now.timestamp()})
        await self.step()

    async def manage(self, start: pd.Timestamp, end: pd.Timestamp):
        """Walks an open trade through each minute. If stop and target are both touched, the stop counts first."""
        if start >= end or not await self.active_trade():
            return
        window = self.history.minutes.loc[start:end - MINUTE]
        for ts, open_, high, low, close in window[["open", "high", "low", "close"]].itertuples(name=None):
            raw = await self.active_trade()
            if not raw or self.trading_halted:
                return
            trade = json.loads(raw)
            is_long, stop, target = trade["side"] == "LONG", trade["sl"], trade["tp_banker"]
            if low <= stop if is_long else high >= stop:
                await self.tick(min(open_, stop) if is_long else max(open_, stop), ts + MINUTE)
                continue
            if trade["state"] == "FULL" and (high >= target if is_long else low <= target):
                await self.tick(max(open_, target) if is_long else min(open_, target), ts + MINUTE)
            await self.tick(close, ts + MINUTE)

    async def close_open_trade(self, price: float, now: pd.Timestamp):
        """Books an open trade at the end of the run so its result is counted."""
        raw = await self.active_trade()
        if raw:
            self.now, trade = now, json.loads(raw)
            sign = 1 if trade["side"] == "LONG" else -1
            await self._execute_virtual_trade("sell" if sign > 0 else "buy", trade["notional_size"], price, "end_of_run")
            self.current_equity += trade["notional_size"] * sign * (price / trade["entry_price"] - 1)
            await self.redis.hdel("btc_market_state:portfolio", "active_trade")


def flow_rule(context: str, active_trade: str | None) -> dict:
    """The --no-ai stand-in: trades with the order-flow label. Also a baseline the AI should beat."""
    if active_trade:
        return {"direction": "HOLD", "conviction_score": 0.7}
    direction = {"BULLISH_FLOW": "LONG", "BEARISH_FLOW": "SHORT"}.get(json.loads(context)["primary_regime"], "NEUTRAL")
    return {"direction": direction, "conviction_score": 0.7}


async def run_segment(history: History, start: pd.Timestamp, end: pd.Timestamp, args, transcripts: Path) -> dict:
    """Runs one independent stretch of history, starting flat with $1,000."""
    store = MemoryStore()
    engine = PaperEngine(store, history, start, args.fee_bps)
    builder = ContextBuilder(store, clock=lambda: engine.now.timestamp())
    brain = None
    if not args.no_ai:
        brain = ai_orchestrator.MoEOrchestrator(store, log_dir=str(transcripts), call_gap_seconds=args.call_gap)

    decisions, failures, now = [], 0, start
    every = pd.Timedelta(minutes=args.every)
    while now < end and not engine.trading_halted:
        price = float(history.minutes.at[now - MINUTE, "close"])
        await history.write_market_state(store, now)
        await engine.tick(price, now)
        context, active = await builder._fetch_and_compress(), await engine.active_trade()
        try:
            if brain is None:
                decision = flow_rule(context, active)
            elif active:
                decision = json.loads(await brain._run_pipeline_b_exit(context, active))
            else:
                decision = json.loads(await brain._run_pipeline_a_entry(context))
            failures = 0
        except Exception as error:
            failures += 1
            if failures >= MAX_FAILURES_IN_A_ROW:
                raise
            decision = {"direction": "FAILED", "conviction_score": 0.0, "reasoning": f"{type(error).__name__}: {error}"}

        state = json.loads(context)
        decisions.append({"time": now.isoformat(), "price": price, "in_trade": json.loads(active)["side"] if active else "",
                          "decision": "UNREADABLE" if decision.get("parse_error") else decision["direction"],
                          "conviction": decision["conviction_score"], "flow": state["primary_regime"],
                          "flow_pct": state["net_volume_delta_pct_1h"], "trend_1h": state["ta_1h"]["trend_structure"],
                          "trend_4h": state["ta_4h"]["trend_structure"], "reasoning": decision.get("reasoning", "")})

        next_decision = min(now + every, end)
        fill_at = now + FILL_DELAY
        await engine.manage(now, fill_at)          # the trade stays protected while the AI is thinking
        if fill_at < next_decision:
            await store.hset("btc_market_state:ai_mandate", "latest_signal", json.dumps(decision))
            await engine.tick(float(history.minutes.at[fill_at, "open"]), fill_at)
            await engine.manage(fill_at, next_decision)
        now = next_decision

    closing_time = engine.now if engine.trading_halted else end
    await engine.close_open_trade(float(history.minutes.at[closing_time - MINUTE, "close"]), closing_time)
    return {"start": start.isoformat(), "end": end.isoformat(), "halted": engine.trading_halted,
            "pnl": engine.current_equity - engine.STARTING_EQUITY, "decisions": decisions, "fills": engine.fills,
            "tokens_in": brain.tokens_in if brain else 0, "tokens_out": brain.tokens_out if brain else 0}


def trades_from_fills(fills: list[dict]) -> list[dict]:
    trades = []
    for fill in fills:
        if fill["reason"] == "entry":
            trades.append({"opened": fill["time"], "side": "LONG" if fill["side"] == "buy" else "SHORT",
                           "entry": fill["price"], "usd": fill["usd"], "gross": 0.0, "fees": fill["fee"], "exits": []})
            continue
        trade = trades[-1]
        sign = 1 if trade["side"] == "LONG" else -1
        trade["gross"] += fill["usd"] * sign * (fill["price"] / trade["entry"] - 1)
        trade["fees"] += fill["fee"]
        trade["exits"].append(fill["reason"])
        trade["closed"] = fill["time"]
    for trade in trades:
        trade["net"] = trade["gross"] - trade["fees"]
        trade["minutes"] = (pd.Timestamp(trade["closed"]) - pd.Timestamp(trade["opened"])) / MINUTE
        trade["exits"] = "+".join(trade["exits"])
    return trades


def summarize(history: History, start: pd.Timestamp, end: pd.Timestamp, segments: list[dict], model: str) -> tuple:
    decisions = [d for s in segments for d in s["decisions"]]
    trades = [t for s in segments for t in trades_from_fills(s["fills"])]
    first, last = history.minutes.at[start, "open"], history.minutes.at[end - MINUTE, "close"]

    def side_stats(side):
        chosen = [t for t in trades if t["side"] == side]
        return {"trades": len(chosen), "won": sum(t["net"] > 0 for t in chosen),
                "net_usd": round(sum(t["net"] for t in chosen), 2)}

    summary = {
        "model": model, "start": start.isoformat(), "end": end.isoformat(),
        "decisions": {k: int(v) for k, v in pd.Series([d["decision"] for d in decisions]).value_counts().items()},
        "long": side_stats("LONG"), "short": side_stats("SHORT"),
        "gross_usd": round(sum(t["gross"] for t in trades), 2),
        "fees_usd": round(sum(t["fees"] for t in trades), 2),
        "net_usd": round(sum(t["net"] for t in trades), 2),
        "median_minutes_in_trade": float(pd.Series([t["minutes"] for t in trades], dtype=float).median()) if trades else None,
        "btc_change_pct": round((last / first - 1) * 100, 2),
        "stopped_by_drawdown_limit": sum(s["halted"] for s in segments),
        "tokens_in": sum(s["tokens_in"] for s in segments), "tokens_out": sum(s["tokens_out"] for s in segments),
    }
    return summary, decisions, trades


def write_csv(path: Path, rows: list[dict]):
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


async def run(args, history: History | None = None) -> dict:
    start, end = pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")
    if start >= end:
        raise SystemExit("--end must be after --start")
    model = "no-ai flow rule" if args.no_ai else ai_orchestrator.LLM_MODEL
    out = Path(args.out) / (args.name or ("no-ai" if args.no_ai else model.replace("/", "_")))
    settings = {"model": model, "start": str(start), "end": str(end), "every": args.every,
                "segment_days": args.segment_days, "fee_bps": args.fee_bps}
    settings_file = out / "settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise SystemExit(f"{out} holds a run with other settings. Choose another --name.")
    (out / "segments").mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps(settings, indent=2))

    history = history or History.load(args.data, start, end)
    step = pd.Timedelta(days=args.segment_days)
    windows = []
    while start + len(windows) * step < end:
        opening = start + len(windows) * step
        windows.append((opening, min(opening + step, end)))
    count = sum(-((a - b) // pd.Timedelta(minutes=args.every)) for a, b in windows)
    print(f"{model}: {count} decisions in {len(windows)} segments" + ("" if args.no_ai else f", about {count * 8} model calls"))
    slots = asyncio.Semaphore(args.parallel)

    async def segment(opening, closing):
        path = out / "segments" / f"{opening:%Y-%m-%dT%H%M}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        async with slots:
            result = await run_segment(history, opening, closing, args, out / "transcripts" / path.stem)
        path.write_text(json.dumps(result), encoding="utf-8")
        print(f"  finished {opening:%Y-%m-%d} to {closing:%Y-%m-%d}: {len(result['decisions'])} decisions, "
              f"net ${result['pnl']:.2f}", flush=True)
        return result

    segments = await asyncio.gather(*(segment(a, b) for a, b in windows))
    summary, decisions, trades = summarize(history, start, end, segments, model)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(out / "decisions.csv", decisions)
    write_csv(out / "trades.csv", trades)
    print(json.dumps(summary, indent=2))
    print(f"Saved in {out}")
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="first day, UTC, e.g. 2026-07-01")
    p.add_argument("--end", required=True, help="day after the last day, UTC")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="folder with spot_1m_YYYY-MM.parquet files")
    p.add_argument("--every", type=int, default=240, help="minutes between AI decisions (default 240)")
    p.add_argument("--no-ai", action="store_true", help="use a simple order-flow rule instead of a model")
    p.add_argument("--fee-bps", type=float, default=5.0, help="fee per fill in basis points (default 5 = 0.05%%)")
    p.add_argument("--segment-days", type=int, default=7, help="split the run into independent stretches of this length")
    p.add_argument("--parallel", type=int, default=4, help="stretches to run at the same time")
    p.add_argument("--call-gap", type=float, default=0.0, help="seconds between model calls; raise it if rate limited")
    p.add_argument("--name", help="result folder name (default: the model name)")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "backtests")
    args = p.parse_args(argv)
    if args.every < 2 or args.segment_days < 1 or args.parallel < 1:
        p.error("--every must be at least 2; --segment-days and --parallel at least 1")
    return args


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # an odd character in a model reply must not stop the run on Windows
    asyncio.run(run(parse_args()))
