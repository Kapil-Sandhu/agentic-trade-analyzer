# Project status: BTC hedge fund bot (MATAS version one)

Last updated: 29 December 2026. Read this first instead of going through the whole project again. Update it when something below changes.

## 1. Where we are

- The bot no longer says only SELL. The bugs behind that are fixed.
- It runs on saved BTC history. It needs no Redis, no exchange and no market-data key, only an AI model.
- Gemini works. It was tested on one historical day.
- The Qwen3.8-27B job for Bender is written, but it has never run there because Bender is down.
- **Next:** fix the stop loss (section 5), then run May to July 2026 on Gemini and Qwen and compare them (section 6).
- The work is on the `historical-backtest` branch, in a pull request into `main`.

## 2. How the bot works

1. Indicators are calculated on 1m, 5m, 15m, 1h and 4h candles, and on "dollar bars" (one bar per $1 million traded).
2. These become a short market summary, including whether buyers or sellers led the last hour.
3. A Bull agent and a Bear agent debate it for 3 rounds. A Master agent then decides LONG, SHORT or NEUTRAL. If a trade is open, it decides HOLD, REDUCE_EXPOSURE or ABORT.
4. The risk engine sets the trade size, stop and target, and manages the paper trade.

| File | What it does |
|---|---|
| `src/backtest/run_backtest.py` | **Main entry point.** Runs everything below over saved history |
| `src/data_ingestion/ta_engine.py` | Indicators |
| `src/data_ingestion/bootstrapper.py` | Dollar bars; also the warm-up for live mode |
| `src/reasoning/context_builder.py` | Market summary for the AI |
| `src/reasoning/ai_orchestrator.py` | The AI debate and the model settings |
| `src/execution/order_router.py` | Risk engine: size, stop, target, exits |
| `src/memory_store.py` | In-memory replacement for Redis |
| `bender/run_backtest.sbatch` | Bender job: Qwen and the bot on one GPU |
| `tests/test_regressions.py`, `tests/test_backtest.py` | The 20 tests that matter |

Not in use:
- `ml_algo_detector.py` is only an idea. It was never built and is disconnected from everything.
- `ai_orchestrator_old.py` is an old copy.
- `nervous_system.py` is only for live mode, which still needs Redis and is parked.

## 3. What we did

**Why it only said SELL**
- Order flow always came out as bearish. A seconds/minutes mix-up made the last hour look empty, and the code then defaulted to bearish.
- Price always looked overbought. The Bollinger Bands were read under the wrong name and came back as 0.
- One LONG was lost because its reply was cut off and it was saved as NEUTRAL.

**Other fixes**
- The 200 EMA now uses 1,000 candles instead of 250 to 500.
- The made-up $64,000 price, used when the live price was missing, is gone.
- A bad AI reply can no longer block the risk engine.
- "Tightening" a stop can no longer loosen it.
- Missing packages were added to the install list.

**New**
- The bot runs on history and only sees candles that had already closed. A test proves that future prices cannot leak in.
- The AI model can be switched with `LLM_BASE_URL` and `LLM_MODEL`.
- Gemini 2.5 Flash was retired on 1 December 2026, so the default is now `gemini-3.5-flash-lite`.
- The Bender job exists. It was rehearsed on this PC with a fake model server.

## 4. Results so far

| Run | Trades | Before fees | Fees | Net |
|---|---|---|---|---|
| Gemini, 1 July 2026 | 6 (5 short, 1 long) | +$0.50 | $5.99 | -$5.49 |
| Simple order-flow rule, no AI, July 2026 | 99 | -$49.66 | $97.39 | -$147.05 |

- Each week starts again with $1,000. The July rule run was made in two halves, so its weeks were split differently from a normal full-month run.
- One day is far too little to judge Gemini. These runs show that the system works, not that it makes money.
- The AI's exit debate was tested once with real Gemini. It correctly chose ABORT when the trade's own exit condition was met.

## 5. Open problem: the stop loss is too tight

**What happens.** The stop is 1.5 x ATR and the target is 2 x ATR, but the ATR comes from dollar bars. Those bars are tiny (about 530 to 630 a day), so the stop sits almost on top of the entry price.

| Month (2026) | Typical stop now | Typical target now | Stop with 1-hour ATR | Target with 1-hour ATR |
|---|---|---|---|---|
| May | 0.12% | 0.16% | 0.70% | 0.94% |
| June | 0.19% | 0.26% | 1.06% | 1.41% |
| July | 0.14% | 0.18% | 0.76% | 1.02% |

**Why it matters**
- Opening and closing a trade costs 0.10% in fees, which is most of the stop distance.
- **Even good trades can lose.** Half the trade is closed at the target and the stop moves to the entry price. In July that earns about 0.09% if the rest exits at the entry price, which is less than the 0.10% fee.
- In the July rule run, 36 of 99 trades made money before fees, and only 14 after fees.
- All six Gemini trades closed within 100 minutes, but the AI decides every 4 hours. So its HOLD / REDUCE / ABORT decision was never used.
- With this stop, a Gemini and Qwen comparison would mostly measure noise and fees.

**Suggested fix (not done, needs Kapil's OK)**, in `src/execution/order_router.py`:
1. Use the 1-hour ATR for the stop, the target and the trade size. All three use `atr_14`, which `step()` reads from `btc_market_state:ta:dollar_bar`.
2. Change the "50 dollar bars" rule in the same step. It halves a trade after about 2 hours, so it would cut the longer trades before the AI's next decision.
3. Check the 5% drawdown limit. With a stop near 0.8%, about six losses in a row would end that week's trading.

This fixes the fee problem. It does not promise a profit.

## 6. What is left

- [ ] Decide on the stop-loss fix, apply it and rerun the tests
- [ ] Commit the stop-loss fix, so both models run exactly the same version
- [ ] Run Gemini, May to July 2026
- [ ] When Bender is back: one-day Qwen test, then May to July 2026
- [ ] Run the no-AI rule on the same dates as a baseline (free)
- [ ] Compare the three runs. There is no comparison script yet
- [ ] Replace the Gemini API key
- [ ] Update `project_working_report.md`: its Tiers 2A and 2B no longer exist

### Commands

Run these in the project folder, in PowerShell. Tests first:

```powershell
.venv\Scripts\python.exe -m unittest tests/test_regressions.py tests/test_backtest.py
```

Gemini, 3 months. Roughly $11 and about 50 minutes, estimated from the one-day run (552 decisions, about 4,400 model calls):

```powershell
.venv\Scripts\python.exe src/backtest/run_backtest.py --start 2026-05-01 --end 2026-08-01 --name gemini-may-july
```

Baseline without AI, free:

```powershell
.venv\Scripts\python.exe src/backtest/run_backtest.py --start 2026-05-01 --end 2026-08-01 --no-ai --name no-ai-may-july
```

Bundle for Bender. Make it **after** the stop-loss fix, because it contains the code:

```powershell
tar -czf btc_backtest.tar.gz --exclude __pycache__ --exclude "perp_*" --exclude "_size*" --exclude "size_*" src bender -C ../1_BTC/data minute
```

```powershell
scp btc_backtest.tar.gz <user>@bender.hpc.uni-bonn.de:~/
```

On Bender (needs the university network or VPN), unpack it and run the one-day test:

```bash
mkdir -p ~/btc-backtest/data && cd ~/btc-backtest && tar -xzf ~/btc_backtest.tar.gz && mv minute data/
sbatch --partition=A100devel --time=0:59:00 bender/run_backtest.sbatch --start 2026-07-01 --end 2026-07-02 --name qwen-test
```

If that works, the full run. If the 8 hours run out, submit the same line again; finished weeks are kept:

```bash
sbatch bender/run_backtest.sbatch --start 2026-05-01 --end 2026-08-01 --name qwen-may-july
```

Copy the results back to this PC:

```powershell
scp -r <user>@bender.hpc.uni-bonn.de:~/btc-backtest/data/backtests/qwen-may-july data/backtests/
```

If a Bender job fails, look at `btc-backtest_<jobid>.out` and `vllm_<jobid>.log` in `~/btc-backtest`.

### How to compare

- Use the same dates, fees, decision interval and code version for every run.
- Compare net result, result before fees, number of LONG and SHORT trades, win rate, and unreadable or failed replies. They are in `summary.json`, `decisions.csv` and `trades.csv`.
- **Show each month separately and trust July most.** The models may remember May and June prices from training. We assume Qwen's knowledge ends around June 2026; Gemini's was not checked.
- Compare both models with the no-AI rule too. An AI that cannot beat it adds nothing.

## 7. Good to know

- **Data:** `../1_BTC/data/minute/spot_1m_YYYY-MM.parquet`, January 2024 to July 2026, no gaps. The bot needs 167 days of history before the start date.
- **Do not use August to December 2026.** That data is locked for the final MATAS test.
- **Results:** saved in `data/backtests/<name>/` and not uploaded to git. After any code change use a new `--name`, or old finished weeks are reused.
- **Fills:** the trade opens one minute after the decision and costs 0.05% per fill. If one minute touches both stop and target, the stop counts.
- **Qwen settings:** thinking is off, to match how Gemini runs. How long 3 months takes on Bender is not known yet; the one-day test will show it.
- **Gemini price** (checked 29 December 2026): $0.30 per million input tokens and $2.50 per million output tokens. Free-tier content is used to improve Google's products; paid-tier content is not.
- **Do not train on `data/training/distillation_dataset.jsonl`.** Its 19 decisions were made from the broken data.
- **Paper trading only.** No real orders are sent.
