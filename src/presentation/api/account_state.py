"""
Account and market numbers shared by the web dashboard and the mobile gateway.
A value that could not be read is None: these functions never substitute an example number.
"""

import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from src.domain.services.funding_rate_service import FundingRateService
from src.domain.services.hurst_regime_service import HurstRegimeService
from src.domain.services.order_flow_imbalance import OrderFlowImbalanceService
from src.infrastructure.data_fetchers.binance_fetcher import CryptoDataFetcher
from src.infrastructure.execution.binance_trader import real_trading_enabled
from src.infrastructure.execution.paper_trader import PaperTrader

logger = logging.getLogger("MaBuyAccountState")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PAPER_ACCOUNT_USER_ID = "100000001"  # OWNER_USER_ID of scripts/auto_trader_daemon.py
SYMBOLS = ("BTC", "ETH", "SOL")
CACHE_TTL_SECONDS = 15.0
HEARTBEAT_MAX_AGE_SECONDS = 180.0  # a scan that waits for slow exchanges can take over a minute

_fetcher = CryptoDataFetcher(max_cache_age_sec=60)
_funding_service = FundingRateService()
_hurst_service = HurstRegimeService()
_ofi_service = OrderFlowImbalanceService()

_cache: Dict[Any, Any] = {}
_cache_lock = threading.Lock()


def _cached(key: Any, compute: Callable[[], Any]) -> Any:
    with _cache_lock:
        hit = _cache.get(key)
        if hit and time.monotonic() - hit[0] < CACHE_TTL_SECONDS:
            return hit[1]
    value = compute()
    with _cache_lock:
        _cache[key] = (time.monotonic(), value)
    return value


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _first_existing(*paths: str) -> Optional[str]:
    return next((p for p in paths if os.path.exists(p)), None)


def resolve_db_path() -> str:
    local = os.path.join(BASE_DIR, "data", "mabuy_prod.db")
    return _first_existing("/root/mabuy2/data/mabuy_prod.db", local) or local


# --- Account -------------------------------------------------------------------------------------

def _position(
    exchange: str,
    symbol: str,
    is_long: bool,
    size: float,
    entry: float,
    mark: Optional[float],
    pnl: Optional[float],
    leverage: Optional[int],
    liquidation: Optional[float],
) -> Dict[str, Any]:
    move_pct = None
    if mark and entry > 0:
        move_pct = round((mark - entry) / entry * (100.0 if is_long else -100.0), 2)
    return {
        "position_id": f"{exchange.lower()}_{symbol.lower()}",
        "exchange": exchange,
        "symbol": symbol,
        "side": "LONG" if is_long else "SHORT",
        "size": size,
        "contracts": size,
        "entry_price": entry,
        "mark_price": mark,
        "unrealized_pnl": round(pnl, 4) if pnl is not None else None,
        "pnl_pct": move_pct,
        "pnl_str": None if pnl is None else f"{'+' if pnl >= 0 else '-'}${abs(pnl):.2f}",
        "leverage": leverage,
        "liquidation_price": liquidation,
        "liquidation_distance_pct": round(abs(mark - liquidation) / mark * 100.0, 1) if mark and liquidation else None,
    }


def _empty_account(source: str) -> Dict[str, Any]:
    return {"source": source, "balance": None, "equity": None, "free_margin": None, "margin_ratio": None, "positions": []}


def _binance_account(api_key: str, api_secret: str) -> Dict[str, Any]:
    import ccxt

    exchange = ccxt.binanceusdm({"apiKey": api_key, "secret": api_secret, "enableRateLimit": True, "timeout": 4000})
    info = exchange.fetch_balance()["info"]
    positions: List[Dict[str, Any]] = []
    for raw in exchange.fetch_positions():
        amount = float((raw.get("info") or {}).get("positionAmt") or 0.0)
        if amount == 0.0:
            continue
        positions.append(_position(
            exchange="BINANCE",
            symbol=str(raw.get("symbol", "")).replace("/USDT:USDT", "USDT"),
            is_long=amount > 0,
            size=abs(amount),
            entry=float(raw.get("entryPrice") or 0.0),
            mark=float(raw["markPrice"]) if raw.get("markPrice") else None,
            pnl=float(raw["unrealizedPnl"]) if raw.get("unrealizedPnl") is not None else None,
            leverage=int(raw["leverage"]) if raw.get("leverage") else None,
            liquidation=float(raw["liquidationPrice"]) if raw.get("liquidationPrice") else None,
        ))
    equity = float(info["totalMarginBalance"])
    free = float(info["availableBalance"])
    return {
        "source": "BINANCE_REST_LIVE",
        "balance": round(float(info["totalWalletBalance"]), 2),
        "equity": round(equity, 2),
        "free_margin": round(free, 2),
        "margin_ratio": round((equity - free) / equity, 3) if equity > 0 else None,
        "positions": positions,
    }


def _last_price(symbol: str) -> Optional[float]:
    try:
        return float(_fetcher.fetch_ohlcv(symbol, timeframe="1h", limit=2, require_fresh=True)["close"].iloc[-1])
    except Exception as err:
        logger.debug(f"No fresh price for {symbol}: {err}")
        return None


def _paper_account(db_path: str) -> Dict[str, Any]:
    if not os.path.exists(db_path):
        return _empty_account("NO_DATA")
    try:
        with sqlite3.connect(db_path, timeout=5.0) as conn:
            row = conn.execute(
                "SELECT usd_balance FROM virtual_balances WHERE user_id = ?", (PAPER_ACCOUNT_USER_ID,)
            ).fetchone()
            trades = conn.execute(
                "SELECT symbol, direction, entry_price, amount_usd FROM paper_trades "
                "WHERE user_id = ? AND status = 'OPEN' ORDER BY trade_id",
                (PAPER_ACCOUNT_USER_ID,),
            ).fetchall()
    except sqlite3.Error as err:
        logger.warning(f"Paper account cannot be read: {err}")
        return _empty_account("NO_DATA")
    if row is None:
        return _empty_account("NO_DATA")

    leverage = PaperTrader.DEFAULT_SAFE_LEVERAGE
    balance = float(row[0])
    positions = []
    for symbol, direction, entry, margin in trades:
        entry, notional = float(entry), float(margin) * leverage
        is_long = str(direction).upper() in ("BULLISH", "BUY", "LONG")
        mark = _last_price(symbol)
        pnl = None
        if mark is not None:
            move = (mark - entry) / entry * (1.0 if is_long else -1.0)
            pnl = notional * (move - PaperTrader.FEE_SLIPPAGE_ROUNDTRIP)
        positions.append(_position("PAPER", f"{symbol}USDT", is_long, round(notional / entry, 6), entry, mark, pnl, leverage, None))

    used_margin = sum(float(t[3]) for t in trades)
    pnls = [p["unrealized_pnl"] for p in positions]
    equity = None if None in pnls else balance + sum(pnls)
    return {
        "source": "PAPER",
        "balance": round(balance, 2),
        "equity": None if equity is None else round(equity, 2),
        "free_margin": None if equity is None else round(equity - used_margin, 2),
        "margin_ratio": round(used_margin / equity, 3) if equity else None,
        "positions": positions,
    }


def get_account_state(db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    The account the daemon trades: Binance when real trading is switched on, the paper account otherwise.
    A Binance error gives an empty UNAVAILABLE account, not the paper one.
    """
    path = db_path or resolve_db_path()
    if not real_trading_enabled():
        return _cached(("paper", path), lambda: _paper_account(path))

    api_key = os.environ.get("BINANCE_API_KEY")
    api_secret = os.environ.get("BINANCE_API_SECRET") or os.environ.get("BINANCE_SECRET_KEY")
    if not api_key or not api_secret:
        return _empty_account("UNAVAILABLE")

    def fetch() -> Dict[str, Any]:
        try:
            return _binance_account(api_key, api_secret)
        except Exception as err:
            logger.warning(f"Binance account cannot be read: {err}")
            return _empty_account("UNAVAILABLE")

    return _cached("binance", fetch)


# --- Market gates --------------------------------------------------------------------------------

def get_circuit_breaker() -> Dict[str, Any]:
    result = {"status": "NO_DATA", "reason": None, "cooldown_remaining_sec": None}
    path = _first_existing(
        os.environ.get("MABUY_CB_STATE_PATH", ""),
        "/root/mabuy2/data/circuit_breaker_state.json",
        os.path.join(BASE_DIR, "data", "circuit_breaker_state.json"),
    )
    if path:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                state = json.load(handle)
            remaining = int(max(0.0, float(state.get("cooldown_until_ts") or 0.0) - time.time()))
        except (OSError, ValueError) as err:
            logger.warning(f"Circuit breaker state cannot be read: {err}")
            return result
        result.update(
            status="COOLDOWN" if remaining else "ARMED",
            reason=state.get("last_trigger_reason") if remaining else None,
            cooldown_remaining_sec=remaining,
        )
    elif get_daemon_status()["alive"]:
        # The breaker writes its file only when it trips for the first time.
        result.update(status="ARMED", cooldown_remaining_sec=0)
    return result


def get_funding(symbol: str) -> Dict[str, Any]:
    def fetch() -> Dict[str, Any]:
        data = _funding_service.fetch_funding_rate(symbol)
        if not data.is_live:
            return {"value": None, "regime": None}
        return {
            "value": f"{data.funding_rate_pct:+.4f}%",
            "regime": _funding_service.classify_regime(data.funding_rate_pct).value,
        }

    return _cached(("funding", symbol), fetch)


def get_hurst(symbol: str) -> Dict[str, Any]:
    bounds = [HurstRegimeService.ANTI_PERSISTENT_THRESHOLD, HurstRegimeService.PERSISTENT_THRESHOLD]

    def fetch() -> Dict[str, Any]:
        data = _hurst_service.analyze_symbol(symbol)
        if not data.is_live:
            return {"value": None, "regime": None, "bounds": bounds}
        return {"value": round(data.hurst_exponent, 3), "regime": data.regime.value, "bounds": bounds}

    return _cached(("hurst", symbol), fetch)


def get_orderbook_imbalance(symbol: str) -> Dict[str, Any]:
    def fetch() -> Dict[str, Any]:
        depth = _fetcher.fetch_orderbook_depth(symbol, limit=20)
        if not depth.get("bids") or not depth.get("asks"):
            return {"value": None, "bias": None}
        score = round(float(_ofi_service.calculate_obi(depth["bids"], depth["asks"])["obi_score"]), 3)
        bias = "BUYER_DOMINANCE" if score > 0.25 else ("SELLER_DOMINANCE" if score < -0.25 else "NEUTRAL")
        return {"value": score, "bias": bias}

    return _cached(("obi", symbol), fetch)


def get_risk_gates(symbol: str = "BTC") -> Dict[str, Any]:
    return {
        "circuit_breaker": get_circuit_breaker(),
        "funding_rate": get_funding(symbol),
        "hurst": get_hurst(symbol),
        "ofi": get_orderbook_imbalance(symbol),
    }


def get_return_correlation(first: str, second: str, hours: int = 168) -> Optional[float]:
    """Correlation of hourly returns over the last week, or None without fresh candles."""
    def fetch() -> Optional[float]:
        try:
            closes = [
                _fetcher.fetch_ohlcv(s, timeframe="1h", limit=hours, require_fresh=True).set_index("timestamp")["close"]
                for s in (first, second)
            ]
            left, right = (c.pct_change() for c in closes)
            value = float(left.corr(right))
            return round(value, 2) if value == value else None
        except Exception as err:
            logger.debug(f"No correlation for {first}/{second}: {err}")
            return None

    return _cached(("corr", first, second), fetch)


# --- Daemon --------------------------------------------------------------------------------------

def get_daemon_status() -> Dict[str, Any]:
    """Reads logs/daemon_heartbeat.json, which the auto trader rewrites on every loop."""
    path = os.path.join(BASE_DIR, "logs", "daemon_heartbeat.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            beat = json.load(handle)
        age = max(0.0, time.time() - float(beat["timestamp"]))
    except (OSError, ValueError, KeyError, TypeError):
        return {"alive": False, "age_seconds": None, "mode": None, "model_ready": None, "feeds_online": {}}
    alive = age < HEARTBEAT_MAX_AGE_SECONDS
    return {
        "alive": alive,
        "age_seconds": round(age, 1),
        "mode": beat.get("mode"),
        "model_ready": beat.get("model_ready"),
        "feeds_online": (beat.get("feeds_online") or {}) if alive else {},
    }
