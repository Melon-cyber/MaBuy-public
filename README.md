# MaBuy

MaBuy is a personal research and engineering project on cryptocurrency perpetual futures (BTC, ETH and SOL on Binance USD-M). It includes:
- a Python trading and research codebase;
- a Telegram bot;
- a FastAPI backend;
- a web assistant (risk calculator, paper account, trade journal);
- an Expo mobile client.

**Status: research and development. No client capital is managed, and no profitability is claimed.**

## What this repository is, and what it is not

- **It is a working codebase:** feature engineering, risk gates, model-training code, a Telegram bot and an API, with a pytest suite.
- **It is not evidence of a profitable strategy.** No backtest or live result in this repository has been independently validated.
- **Earlier long-form documents were removed from this public version:** a research paper, a risk manual, investor and pitch materials, and a self-assigned "score". Their headline numbers could not be reproduced.

The "5-year" backtest script (`scripts/run_5y_deep_backtest.py`) is a concrete example. It fetches at most about 1,500 real 4-hour candles and fills the rest of the five years with **synthetic random-walk prices**. Its output therefore says nothing about real market history. The script is kept unmodified as an example of what *not* to rely on.

## Architecture

How the parts depend on each other. The diagram was drawn from the actual imports of the entry points. Dashed lines mark parts that are not working or not integrated.

```mermaid
flowchart LR
    BIN[("Binance public market data<br/>klines, funding")] --> FETCH["Data fetchers<br/>src/infrastructure/data_fetchers"]
    FETCH --> ML["Models<br/>gradient boosting, PyTorch attention LSTM<br/>src/infrastructure/ml"]
    FETCH --> RISK["Risk gates<br/>Hurst regime, funding crowding, volatility breaker,<br/>EVT tail risk, correlation<br/>src/domain/services"]
    MLOPS["MLOps<br/>retraining, drift checks, purged walk-forward CV<br/>src/infrastructure/mlops"] --> ML
    ML --> SIG["Signals and position sizing<br/>src/domain/services"]
    RISK --> SIG
    SIG --> BOT["Telegram bot<br/>scripts/launch_aiogram_bot.py"]
    SIG --> API["FastAPI backend<br/>src/presentation/api/main.py"]
    SIG --> DAEMON["Trading daemon<br/>scripts/auto_trader_daemon.py<br/>(paper trades by default)"]
    DAEMON -.-> EXEC["Order execution on Binance futures<br/>src/infrastructure/execution<br/>(real orders off by default)"]
    BOT --> LLM["LLM assistant<br/>src/infrastructure/llm"]
    API --> DB[("SQLite<br/>src/infrastructure/persistence")]
    BOT --> DB
    API --> MOB["Expo mobile client<br/>mobile/"]
    WEB["Web assistant<br/>public/assistant.html"] --> BIN
    RUST["Rust core src/native/engine_core.rs<br/>(cdylib + ctypes bridge; Hurst & L2/OFI accelerated with Python fallback)"]
    RUST --> RISK
```

The web assistant reads market data directly from Binance's public API and does not use the FastAPI backend.

## Repository layout

| Path | Contents |
|---|---|
| `src/domain/` | Entities and about 50 domain services: risk gates (Hurst regime, funding crowding, volatility circuit breaker, correlation), sizing, signal logic |
| `src/native/` | Standalone Rust microstructure crate (`engine_core.rs`, `Cargo.toml`, `rust_bridge.py`, `bin/engine_cli.rs`, `parity/`); zero default deps, builds `cdylib`+`rlib` offline, 20 Rust unit tests + Python `ctypes` bridge with transparent Python fallback |
| `src/infrastructure/` | Binance data fetchers, execution on Binance futures, SQLite persistence, ML (gradient boosting, PyTorch LSTM), MLOps, LLM client |
| `src/application/`, `src/presentation/` | Use cases, the FastAPI app (`src/presentation/api/main.py`), the Telegram bot |
| `scripts/` | Entry points: bot launcher, trading daemon, backtests, maintenance tools |
| `tests/` | pytest suite |
| `public/`, `api/` | Web assistant, older static pages and serverless functions (Vercel) |
| `mobile/` | Expo / React Native client |

## Safety

The codebase contains modules that **can place real orders on Binance futures**:
- `src/infrastructure/execution/binance_trader.py`;
- `scripts/auto_trader_daemon.py`;
- `scripts/emergency_close_all_binance.py`.

In this public version real orders are **off by default** and need `REAL_TRADING_ENABLED=true`. Do not enable it. The trading logic has not been validated, and losses on leveraged futures can be larger than you expect.

Never commit real keys. All credentials are read from environment variables; see `.env.example`.

## Web assistant

`public/assistant.html` is the home page of the site (https://mabuy.vercel.app). It makes no forecasts, asks for no keys and cannot place orders. The interface is in Russian. It has three parts:
- **Risk calculator.** You enter a stop price. It returns the position size at which hitting the stop costs no more than the chosen risk, with fees and slippage included. It refuses plans where liquidation comes before the stop.
- **Paper account.** Virtual money, live Binance USD-M prices. Entries and exits use the current bid and ask, plus fees, slippage and funding. When the page is opened again, stops and targets are checked against the candles for the time it was closed. If one candle touched both the stop and the target, the stop is counted.
- **Trade journal.** Closed paper trades and trades added by hand, with notes, statistics, a JSON backup and a CSV export.

Good to know:
- Data is stored only in the browser (`localStorage`). Clearing site data deletes the journal, so save a backup.
- The page sends only public GET requests to `fapi.binance.com`. If they fail, it says so and opens no positions.
- The liquidation price is approximate: it uses one maintenance margin rate per coin.
- After a break longer than three days, hourly candles are used for the middle of the gap.
- The minute in which a position was opened is checked only while the page is open.

The calculations are in `public/assistant-core.js`. Run their tests with `node --test tests/web/*.mjs`.

Earlier dashboard pages with signals and win rates were removed. The "signal" there was a plain indicator rule, and some pages showed hard-coded statistics when the server did not answer. The Telegram bot and the API still contain forecast features.

`api/maia.js` is a serverless function that forwards a question to the Groq LLM. The current page does not use it. It needs `GROQ_API_KEY` in the Vercel project settings and returns 503 without it.

## Running locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # fill in only what you need; leave REAL_TRADING_ENABLED=false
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

Test status (Linux, Python 3.13, 26 December 2026, on a machine with no access to Binance and no trained weights):
- **428 passed, 25 failed** out of 453 collected tests.

With synthetic candles, synthetic GBDT weights and a compiled Rust core, 21 of those 25 pass. The other 4 need the PyTorch weights, the `edge_tts` package, news feeds, and a film catalog that is not in the repository. This shows that the code runs, not that the models are any good.

Known gaps:
- The owner/admin Telegram ID is a placeholder (`100000001`) throughout the code. Set your own.
- **Trained weights are not in the repository.** Without `models/gbdt_model.pkl` and `models/feature_names.pkl` the bot, the API and the daemon report that weights are missing and give no forecast.
- `execution_shortfall_benchmarker`, `microstructure_ensemble` and `research_exploration_sleeve` were never committed. The versions here were rewritten from the way the daemon calls them, and their thresholds are engineering defaults that were not calibrated on data.
- The real-order path has been tested only against a mocked exchange.
- The portfolio optimizer and the DCA simulator use built-in return assumptions, not forecasts.
- Several components call external services (Binance, Telegram, LLM APIs) and need your own credentials.

## How it was built

Most of this code was written with AI coding assistants, directed and reviewed by the author. Some of the documentation in `docs/` was generated in the same way. Read it as design notes, not as results.

## License

MIT; see [LICENSE](LICENSE). Provided for educational and research purposes only. Nothing here is financial advice.
