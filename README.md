# MaBuy

MaBuy is a trader's assistant for cryptocurrency perpetual futures (BTC, ETH and SOL on Binance USD-M). It helps to size a position and to keep discipline. **It gives no price forecasts and no signals, and it cannot place orders.** It includes:
- a web assistant (risk calculator, paper account, trade journal);
- a Telegram bot (risk calculator, discipline journal, diary, habits, an LLM companion);
- a FastAPI backend (habits, journal, media lounge);
- an offline research library (models, risk services, backtests) that the assistant does not use.

**Status: research and development. No client capital is managed, and no profitability is claimed.**

## What this repository is, and what it is not

- **It is a working codebase:** a web page, a Telegram bot, an API and an offline research library, with a pytest suite.
- **It is not evidence of a profitable strategy.** No backtest or live result in this repository has been independently validated.
- **Earlier long-form documents were removed from this public version:** a research paper, a risk manual, investor and pitch materials, and a self-assigned "score". Their headline numbers could not be reproduced.

The "5-year" backtest script (`scripts/run_5y_deep_backtest.py`) is a concrete example. It fetches at most about 1,500 real 4-hour candles and fills the rest of the five years with **synthetic random-walk prices**. Its output therefore says nothing about real market history. The script is kept unmodified as an example of what *not* to rely on.

## Architecture

How the parts depend on each other. The diagram was drawn from the actual imports of the entry points.

```mermaid
flowchart LR
    BIN[("Binance public market data<br/>prices, candles, funding")] --> WEB["Web assistant<br/>public/index.html"]
    BOT["Telegram bot<br/>scripts/launch_aiogram_bot.py"] --> PLAN["Risk plan<br/>src/domain/services/risk_plan.py"]
    BOT --> LLM["LLM companion MaIA<br/>src/infrastructure/llm"]
    BOT --> DB[("SQLite<br/>src/infrastructure/persistence")]
    BOT -. "menu button" .-> WEB
    API["FastAPI backend<br/>src/presentation/api"] --> DB
    API --> PAGES["Habits, media lounge, 3D scene<br/>public/"]
    subgraph LIB["Offline research library, not connected to the assistant"]
        FETCH["Data fetchers"] --> ML["Models and MLOps<br/>gradient boosting, PyTorch LSTM"]
        FETCH --> RISK["Risk and microstructure services<br/>src/domain/services"]
        RUST["Rust core<br/>src/native"] --> RISK
    end
```

The web assistant reads market data directly from Binance's public API and does not use the FastAPI backend.

## Repository layout

| Path | Contents |
|---|---|
| `src/domain/` | The risk plan and discipline journal of the assistant, and the offline library of risk and microstructure services |
| `src/native/` | Standalone Rust microstructure crate (`engine_core.rs`, `Cargo.toml`, `rust_bridge.py`, `bin/engine_cli.rs`, `parity/`); zero default deps, builds `cdylib`+`rlib` offline, 20 Rust unit tests + Python `ctypes` bridge with transparent Python fallback |
| `src/infrastructure/` | SQLite persistence, LLM client, voice; offline library: Binance data fetchers, ML (gradient boosting, PyTorch LSTM), MLOps |
| `src/presentation/` | The FastAPI app (`src/presentation/api/main.py`) and the Telegram bot |
| `scripts/` | Bot launcher, site deployment, backtests, maintenance tools |
| `tests/` | pytest suite |
| `public/` | Web assistant and the pages of the API: habits, media lounge, 3D scene |

## Safety

The code that placed orders on Binance futures, the trading daemon and the storage of exchange keys were removed in December 2026, together with the forecasts, signals and subscriptions in the bot and the API. Nothing in the repository can open a position. The bot answers old commands such as `/predict` with a short note, and it does not read or store keys sent to it.

Databases created by an older version may still hold encrypted exchange keys in the table `user_api_keys`. Revoke such keys on the exchange.

Never commit real keys. All credentials are read from environment variables; see `.env.example`.

## Web assistant

`public/index.html` is the home page of the site (https://mabuy.vercel.app). It makes no forecasts, asks for no keys and cannot place orders. The interface is in Russian. It has three parts:
- **Risk calculator.** You enter a stop price or tap it on the price chart. It returns the position size at which hitting the stop costs no more than the chosen risk, with fees and slippage included. It refuses plans where liquidation comes before the stop.
- **Paper account.** Virtual money, live Binance USD-M prices. Entries and exits use the current bid and ask, plus fees, slippage and funding. When the page is opened again, stops and targets are checked against the candles for the time it was closed. If one candle touched both the stop and the target, the stop is counted.
- **Trade journal.** Closed paper trades and trades added by hand, with notes, statistics, a JSON backup and a CSV export.

Good to know:
- Data is stored only in the browser (`localStorage`). Clearing site data deletes the journal, so save a backup.
- The page sends only public GET requests to `fapi.binance.com`. If they fail, it says so and opens no positions.
- The liquidation price is approximate: it uses one maintenance margin rate per coin.
- After a break longer than three days, hourly candles are used for the middle of the gap.
- The minute in which a position was opened is checked only while the page is open.

The font is Onest (SIL Open Font License, `public/fonts/OFL.txt`), served from the site itself. The calculations are in `public/assistant-core.js`. Run their tests with `node --test tests/web/*.mjs`.

Earlier dashboard pages with signals and win rates were removed. The "signal" there was a plain indicator rule, and some pages showed hard-coded statistics when the server did not answer.

## Telegram bot

`python scripts/launch_aiogram_bot.py` starts it; it needs `TELEGRAM_BOT_TOKEN`.
- `/risk 60000 58800` returns the position size for an entry and a stop, with the same arithmetic as the web page. The risk in percent and a target can follow: `/risk 60000 58800 0.5 63000`.
- `/deposit`, `/discipline`, `/journal`, `/habits` and `/stats_habits` keep the deposit, the log of slips, the diary and the habits.
- `/ask` talks to MaIA, an LLM companion with several characters. It sees no prices or news, is instructed not to forecast, and says that it is unavailable when no provider answers. An LLM can still ignore its instructions, so do not trade on its words.

## Running locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # fill in only what you need
python -m pytest -q
```

Optional Rust core (offline, zero external dependencies, `cdylib` + `ctypes` bridge):

```bash
cargo test --manifest-path src/native/Cargo.toml --offline
cargo build --manifest-path src/native/Cargo.toml --release --offline
python -m pytest -q tests/unit/native/test_rust_bridge.py
python src/native/parity/bench_integration.py
python src/native/parity/check_parity.py --bench
```

`HurstRegimeService.calculate_hurst_rs` and `HurstRegimeDetector.calculate_hurst_from_prices` automatically use the compiled Rust `cdylib` when present and fall back transparently to pure Python if the shared library is missing or `MABUY_DISABLE_RUST=1` is set. For `OrderFlowImbalanceService.calculate_obi`, typical 20-level Python `list[list]` snapshots remain in pure Python (marshaling 20 rows across `ctypes` is slower than Python), while 2D `np.ndarray` inputs and high-frequency batched L2 + incremental OFI updates (`NativeMicrostructureSession.apply_l2_batch`) run in Rust.

Test status (Linux, Python 3.13, 27 December 2026, on a machine with no access to Binance and no trained weights):
- **366 passed, 16 failed** out of 382 collected tests. The tests of the risk calculator, the bot, the habits and the web page pass.

The 16 failures need things that are not in the repository or were not on that machine: trained weights, access to Binance, a compiled Rust core, the `edge_tts` package, news feeds and the film catalogue of the lounge.

Known gaps:
- The owner/admin Telegram ID is a placeholder (`100000001`) throughout the code. Set your own.
- **Trained weights are not in the repository.** Without them the offline model code reports that weights are missing. The assistant does not need them.
- `execution_shortfall_benchmarker`, `microstructure_ensemble` and `research_exploration_sleeve` in the offline library were rewritten from the way the removed daemon called them, and their thresholds are engineering defaults that were not calibrated on data.
- The habits and journal API trusts the `user_id` sent by the caller. Do not expose it to the internet as it is.
- The portfolio optimizer in the offline library uses built-in return assumptions, not forecasts.
- Several components call external services (Telegram, LLM APIs) and need your own credentials.

## How it was built

Most of this code was written with AI coding assistants, directed and reviewed by the author. Some of the documentation in `docs/` was generated in the same way. Read it as design notes, not as results.

## License

MIT; see [LICENSE](LICENSE). Provided for educational and research purposes only. Nothing here is financial advice.
