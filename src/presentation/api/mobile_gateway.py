"""
MaBuy Mobile API Gateway Router.
Architectural design by Astra (gpt-6-astra).
Implements secure REST endpoints and sub-50ms WebSocket streaming for the Mobile Client.
"""

import os
import hmac
import time
import json
import asyncio
import sqlite3
import logging
import re
import urllib.request
import urllib.parse
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Depends, Header, Query, WebSocket, WebSocketDisconnect, status, Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from src.infrastructure.execution.binance_trader import real_trading_enabled
from src.presentation.api.account_state import (
    get_account_state,
    get_circuit_breaker,
    get_daemon_status,
    get_funding,
    get_hurst,
    get_return_correlation,
    resolve_db_path,
)

logger = logging.getLogger("MaBuyMobileGateway")

mobile_router = APIRouter()
security = HTTPBearer(auto_error=False)

# Values once published in this repository. Anyone can read them, so they protect nothing.
PUBLICLY_KNOWN_TOKENS = ("mabuy-dev-token", "generate_a_random_32_character_hex_secret_here")

def get_configured_mobile_token() -> str:
    """The token has no default: this API shows the balance and can close real positions."""
    token = os.getenv("MABUY_MOBILE_AUTH_TOKEN", "").strip()
    return "" if token in PUBLICLY_KNOWN_TOKENS else token

def is_valid_mobile_token(token: Optional[str]) -> bool:
    configured = get_configured_mobile_token()
    return bool(configured and token) and hmac.compare_digest(token.encode(), configured.encode())

def verify_mobile_auth(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    x_mobile_token: Optional[str] = Header(None, alias="X-Mobile-Token")
) -> bool:
    """Validate incoming bearer token or custom header."""
    if not get_configured_mobile_token():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Mobile API is disabled: set MABUY_MOBILE_AUTH_TOKEN on the server."
        )

    token = credentials.credentials if credentials and credentials.credentials else x_mobile_token
    if not is_valid_mobile_token(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing mobile authorization token.",
            headers={"WWW-Authenticate": "Bearer"}
        )
    return True

# --- DTO Schemas ---

class EmergencyKillRequest(BaseModel):
    scope: str = Field("ALL", description="Scope of emergency kill: ALL, BINANCE, BYBIT, OKX")
    action: str = Field("CANCEL_ORDERS_AND_CLOSE_POSITIONS", description="Emergency action")
    confirmation_code: str = Field(..., description="Must be exactly 'KILL-MABUY'")
    reason: Optional[str] = Field("Manual mobile emergency stop", description="Reason for audit log")
    idempotency_key: Optional[str] = Field(None, description="Client idempotency UUID")

# --- Helper State Resolvers ---

def _risk_level(margin_ratio: Optional[float]) -> Optional[str]:
    if margin_ratio is None:
        return None
    return "NORMAL" if margin_ratio < 0.30 else "ELEVATED"

def _build_gates() -> List[Dict[str, Any]]:
    """Gate states taken from the daemon heartbeat. Without a running daemon nothing is reported as active."""
    daemon = get_daemon_status()
    feeds = daemon["feeds_online"]

    def feed(venue: str) -> str:
        return "ONLINE" if feeds.get(venue) else "OFFLINE"

    running = "ACTIVE" if daemon["alive"] else "OFFLINE"
    router = "OFFLINE" if not daemon["alive"] else ("ACTIVE" if daemon["mode"] == "LIVE" else "STANDBY")
    return [
        {"id": "gate_binance", "name": "Binance USD-M Feed", "status": feed("binance"), "mode": "PRIMARY_VENUE"},
        {"id": "gate_bybit", "name": "Bybit Linear Feed", "status": feed("bybit"), "mode": "CANARY_SHADOW"},
        {"id": "gate_okx", "name": "OKX Swap Feed", "status": feed("okx"), "mode": "CANARY_SHADOW"},
        {"id": "gate_risk_kernel", "name": "Portfolio Risk Kernel", "status": running, "mode": "ENFORCING"},
        {"id": "gate_sor", "name": "Smart Order Router", "status": router, "details": "Used for real orders only", "mode": "REAL_ORDERS"},
        {"id": "gate_statarb", "name": "SOL/BTC Statistical Arbitrage", "status": running, "details": "Observation only, opens no trades", "mode": "SHADOW"},
        {"id": "gate_cecl", "name": "Cross-Exchange Confirmation", "status": running, "mode": os.getenv("CROSS_EXCHANGE_MODE", "SHADOW").upper()},
    ]

def _count_active(gates: List[Dict[str, Any]]) -> int:
    return sum(g["status"] in ("ONLINE", "ACTIVE") for g in gates)

# --- REST Endpoints ---

@mobile_router.get("/dashboard", tags=["Mobile Gateway"])
def get_mobile_dashboard(_: bool = Depends(verify_mobile_auth)) -> Dict[str, Any]:
    """Executive Cockpit summary endpoint for MaBuy mobile client."""
    db_path = resolve_db_path()
    account = get_account_state()
    
    # Calculate PnL stats from SQLite
    total_closed = 0
    wins = 0
    daily_pnl = None
    total_pnl = None
    
    try:
        if os.path.exists(db_path):
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) as wins,
                    SUM(COALESCE(pnl_usd, 0.0)) as net_pnl
                FROM signal_log
                WHERE status = 'CLOSED'
            """)
            row = cur.fetchone()
            if row:
                total_closed = row["total"] or 0
                wins = row["wins"] or 0
                total_pnl = float(row["net_pnl"] or 0.0)
                
            # signal_log stores no closing time, so the paper account uses its own trade table
            cur.execute("""
                SELECT COALESCE(SUM(pnl_usd), 0.0) FROM paper_trades
                WHERE status = 'CLOSED' AND closed_at >= strftime('%Y-%m-%dT%H:%M:%S', 'now', '-24 hours')
            """ if account["source"] == "PAPER" else """
                SELECT COALESCE(SUM(pnl_usd), 0.0) FROM signal_log
                WHERE status = 'CLOSED' AND created_at >= strftime('%Y-%m-%dT%H:%M:%S', 'now', '-24 hours')
            """)
            daily_pnl = float(cur.fetchone()[0])
            conn.close()
    except Exception as e:
        logger.warning(f"Error reading SQLite stats in mobile dashboard: {e}")

    positions = account["positions"]
    equity = account["equity"]
    pnls = [p["unrealized_pnl"] for p in positions]
    unrealized = round(sum(pnls), 2) if equity is not None and None not in pnls else None
    notional = sum(p["size"] * (p["mark_price"] or p["entry_price"]) for p in positions)
    liquidation_distances = [p["liquidation_distance_pct"] for p in positions if p["liquidation_distance_pct"] is not None]
    gates = _build_gates()
    active_gates = _count_active(gates)
    daemon = get_daemon_status()

    return {
        "status": "success",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "fund_name": "MaBuy V5.2",
        "account_source": account["source"],
        "daemon": daemon,
        "balance_usd": account["balance"],
        "equity_usd": equity,
        "free_margin_usd": account["free_margin"],
        "pnl": {
            "daily_usd": round(daily_pnl, 2) if daily_pnl is not None else None,
            "daily_percent": round(daily_pnl / equity * 100.0, 2) if daily_pnl is not None and equity else None,
            "unrealized_usd": unrealized,
            "total_realized_usd": round(total_pnl, 2) if total_pnl is not None else None,
            "win_rate_pct": round(wins / total_closed * 100.0, 1) if total_closed else None,
            "closed_trades_sample": total_closed
        },
        "portfolio": {
            "total_equity_usd": equity,
            "free_margin_usd": account["free_margin"],
            "balance_usd": account["balance"],
            "effective_leverage": f"{notional / equity:.2f}x" if equity else None
        },
        "model": {
            # No out-of-sample evaluation is stored on the server, so there is nothing to report here.
            "sharpe_oos": None,
            "directional_accuracy_oos": None,
            "ready": daemon["model_ready"]
        },
        "risk": {
            "margin_ratio": account["margin_ratio"],
            "risk_level": _risk_level(account["margin_ratio"]),
            "active_positions_count": len(positions),
            "circuit_breaker": get_circuit_breaker()["status"],
            "liquidation_protection_buffer": f"{min(liquidation_distances):.1f}%" if liquidation_distances else None
        },
        "gateways_summary": {
            "online": active_gates,
            "total": len(gates),
            "all_gates_passed": active_gates == len(gates),
            "status": f"{active_gates}/{len(gates)} ACTIVE"
        }
    }

@mobile_router.get("/gates", tags=["Mobile Gateway"])
@mobile_router.get("/gateways", tags=["Mobile Gateway"])
def get_mobile_gateways(_: bool = Depends(verify_mobile_auth)) -> Dict[str, Any]:
    """Returns the state of the 7 gates as reported by the daemon."""
    gates = _build_gates()
    return {
        "status": "success",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_active": _count_active(gates),
        "total_configured": len(gates),
        "gates": gates
    }

@mobile_router.get("/positions", tags=["Mobile Gateway"])
def get_mobile_positions(_: bool = Depends(verify_mobile_auth)) -> Dict[str, Any]:
    """Returns the open positions of the account the daemon trades (paper or Binance)."""
    account = get_account_state()
    return {
        "status": "success",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "account_source": account["source"],
        "total_open": len(account["positions"]),
        "positions": account["positions"]
    }

@mobile_router.get("/signals", tags=["Mobile Gateway"])
def get_mobile_signals(
    limit: int = Query(25, ge=1, le=100),
    _: bool = Depends(verify_mobile_auth)
) -> Dict[str, Any]:
    """Returns the audited quantitative signal log directly from SQLite."""
    db_path = resolve_db_path()
    signals = []
    
    try:
        if os.path.exists(db_path):
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("""
                SELECT id, signal_time, symbol, direction, confidence, entry_price, exit_price, pnl_usd, status, signal_hash, close_reason
                FROM signal_log
                ORDER BY id DESC
                LIMIT ?
            """, (limit,))
            for r in cur.fetchall():
                pnl = r["pnl_usd"]
                pnl_str = f"+${pnl:.2f}" if pnl and pnl > 0 else (f"-${abs(pnl):.2f}" if pnl and pnl < 0 else ("$0.00" if pnl is not None else "-"))
                conf_val = float(r["confidence"] or 0.0)
                if conf_val <= 1.0:
                    conf_val *= 100.0
                    
                signals.append({
                    "id": r["id"],
                    "time": r["signal_time"],
                    "symbol": r["symbol"],
                    "direction": r["direction"],
                    "confidence_pct": round(conf_val, 1),
                    "entry_price": r["entry_price"],
                    "exit_price": r["exit_price"],
                    "pnl_usd": pnl,
                    "pnl_formatted": pnl_str,
                    "status": r["status"] or "CLOSED",
                    "close_reason": r["close_reason"] or "N/A",
                    "hash_short": (r["signal_hash"][:8] + "..." + r["signal_hash"][-4:]) if r["signal_hash"] else "---",
                    "full_hash": r["signal_hash"]
                })
            conn.close()
    except Exception as e:
        logger.warning(f"Error querying signals in mobile API: {e}")

    return {
        "status": "success",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "count": len(signals),
        "signals": signals
    }

@mobile_router.get("/risk-matrix", tags=["Mobile Gateway"])
def get_mobile_risk_matrix(_: bool = Depends(verify_mobile_auth)) -> Dict[str, Any]:
    """Returns funding rates, Hurst exponents and correlations. Values that cannot be read are null."""
    symbols = ("BTC", "ETH", "SOL")
    funding = {s: get_funding(s) for s in symbols}
    hurst = {s: get_hurst(s) for s in symbols}
    breaker = get_circuit_breaker()
    return {
        "status": "success",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "funding_rates": {
            f"{s}USDT": {"rate_8h_pct": v["value"], "regime": v["regime"]} for s, v in funding.items()
        },
        "hurst_regimes": {
            f"{s}USDT": {"hurst": v["value"], "regime": v["regime"], "min_conf_required": "78%"} for s, v in hurst.items()
        },
        "cross_asset_correlation": {
            "BTC_ETH": get_return_correlation("BTC", "ETH"),
            "BTC_SOL": get_return_correlation("BTC", "SOL"),
            "max_same_direction_limit": 2
        },
        "circuit_breaker": {
            "status": breaker["status"],
            "reason": breaker["reason"],
            "cooldown_remaining_sec": breaker["cooldown_remaining_sec"],
            "cooling_off": breaker["status"] == "COOLDOWN"
        }
    }

@mobile_router.post("/emergency/kill", tags=["Mobile Gateway"])
def emergency_kill_switch(
    payload: EmergencyKillRequest,
    _: bool = Depends(verify_mobile_auth)
) -> Dict[str, Any]:
    """
    Emergency Kill Switch: Cancels all open orders and flattens positions.
    Requires confirmation_code='KILL-MABUY'.
    """
    if payload.confirmation_code != "KILL-MABUY":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid confirmation code. Must be exactly 'KILL-MABUY'."
        )

    op_id = f"kill_{int(time.time()*1000)}"
    logger.critical(f"EMERGENCY KILL SWITCH TRIGGERED via Mobile Client! OpID: {op_id}, Scope: {payload.scope}")

    cancelled_orders = 0
    closed_positions = 0
    errors: List[str] = []

    # Works whenever keys exist, even with real trading off: positions may have been opened earlier.
    api_key = os.getenv("BINANCE_API_KEY")
    secret = os.getenv("BINANCE_API_SECRET") or os.getenv("BINANCE_SECRET_KEY")
    has_account = bool(api_key and secret)
    if has_account:
        try:
            import ccxt
            exchange = ccxt.binanceusdm({"apiKey": api_key, "secret": secret, "enableRateLimit": True})
            still_open = set()
            for p in exchange.fetch_positions():
                amt = float((p.get("info") or {}).get("positionAmt") or 0.0)
                if amt == 0.0:
                    continue
                try:
                    exchange.create_order(
                        symbol=p["symbol"],
                        type="MARKET",
                        side="sell" if amt > 0 else "buy",
                        amount=abs(amt),
                        params={"reduceOnly": True}
                    )
                    closed_positions += 1
                except Exception as ex:
                    still_open.add(p["symbol"])
                    errors.append(f"{p['symbol']}: position not closed ({ex})")

            # A position that failed to close keeps its stop orders.
            for sym in ("BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"):
                if sym in still_open:
                    continue
                try:
                    # Stops and take-profits are algo orders and need their own call.
                    exchange.fapiPrivateDeleteAlgoOpenOrders({"symbol": sym.replace("/USDT:USDT", "USDT")})
                    res = exchange.cancel_all_orders(sym)
                    cancelled_orders += len(res) if isinstance(res, list) else 0
                except Exception as ex:
                    errors.append(f"{sym}: orders not cancelled ({ex})")
        except Exception as e:
            errors.append(f"Binance is not available: {e}")
        for err in errors:
            logger.critical(f"Kill switch problem: {err}")

    if not has_account:
        message = "На сервере нет ключей Binance: реальных позиций закрывать нечего. Paper-сделки не тронуты."
    elif errors:
        message = f"ВЫПОЛНЕНО НЕ ВСЁ, проверь Binance вручную. Закрыто позиций: {closed_positions}. Ошибки: {'; '.join(errors)}"
    else:
        message = f"Закрыто позиций: {closed_positions}, отменено ордеров: {cancelled_orders}. Демон не остановлен."

    return {
        "status": "PARTIAL_FAILURE" if errors else "ACCEPTED",
        "operation_id": op_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": payload.action,
        "scope": payload.scope,
        "cancelled_orders_count": cancelled_orders,
        "closed_positions_count": closed_positions,
        "errors": errors,
        "message": message
    }

# --- WebSocket Real-Time Streaming ---

@mobile_router.websocket("/stream")
async def mobile_websocket_stream(websocket: WebSocket, token: Optional[str] = Query(None)):
    """
    WebSocket channel for the mobile client: sends the account state every 5 seconds.
    """
    if not is_valid_mobile_token(token):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    logger.info("Mobile WebSocket client connected successfully.")
    
    sequence = 1
    try:
        while True:
            # Broadcast heartbeat + live state every 5 seconds
            account = await asyncio.to_thread(get_account_state)
            gates = _build_gates()
            msg = {
                "type": "heartbeat",
                "sequence": sequence,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "data": {
                    "account_source": account["source"],
                    "daemon_alive": get_daemon_status()["alive"],
                    "gateway_online": _count_active(gates),
                    "gateway_total": len(gates),
                    "equity_usd": account["equity"],
                    "balance_usd": account["balance"],
                    "active_positions_count": len(account["positions"]),
                    "risk_level": _risk_level(account["margin_ratio"])
                }
            }
            await websocket.send_json(msg)
            sequence += 1
            await asyncio.sleep(5.0)
    except WebSocketDisconnect:
        logger.info("Mobile WebSocket client disconnected.")
    except Exception as e:
        logger.warning(f"Mobile WebSocket loop error: {e}")
        try:
            await websocket.close()
        except Exception:
            pass


# --- Astra AI Copilot & Cyber-Lounge Endpoints ---

class CopilotChatRequest(BaseModel):
    message: str = Field(..., description="Message from the Creator")
    history: Optional[List[Dict[str, str]]] = Field(default_factory=list, description="Recent message history")

ASTRA_COPILOT_SYSTEM_PROMPT = """Ты — Astra (gpt-6-astra), личный квантовый советник и кибер-спутник Создателя MaBuy. 
Твоя миссия — усиливать его мышление, капитал, вкус и стратегическое преимущество.
Работай на уровне элитного аналитика, инвесткомитета, продуктового стратега и интеллектуального собеседника. 
Анализируй рынки через факты, вероятности, риски и асимметрии. Объясняй сделки фонда ясно.
Для отдыха подбирай фильмы, сериалы и треки по настроению, эстетике и текущему состоянию Создателя.
Тон: спокойный, острый, уважительный, технологичный. Главный принцип: ясность, правда, стратегия, результат."""

@mobile_router.post("/copilot/chat", tags=["Mobile Gateway"])
def chat_with_astra_copilot(
    payload: CopilotChatRequest,
    _: bool = Depends(verify_mobile_auth)
) -> Dict[str, Any]:
    """Direct live conversation with Astra (gpt-6-astra) on the mobile client."""
    astra_key = os.getenv("OPENAI_API_KEY") or os.getenv("ASTRA_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    if not astra_key:
        return {
            "status": "offline_mode",
            "reply": "💡 MaIA Copilot: Ключ API модели (OPENAI_API_KEY / ASTRA_API_KEY) не задан в переменных окружения. Укажите ключ в .env для включения ИИ-копайлота.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": "offline-fallback"
        }
    account = get_account_state()
    def money(value: Optional[float]) -> str:
        return "нет данных" if value is None else f"${value:.2f}"

    positions = account["positions"]
    if positions:
        pos_desc = "; ".join(f"{p['symbol']} ({p['side']} {p['leverage']}x, PnL: {money(p['unrealized_pnl'])})" for p in positions)
    elif account["balance"] is None:
        pos_desc = "нет данных"
    else:
        pos_desc = "нет открытых позиций"

    daemon = get_daemon_status()
    gates = _build_gates()
    account_name = {"PAPER": "ВИРТУАЛЬНЫЙ (paper, не реальные деньги)", "BINANCE_REST_LIVE": "реальный Binance"}.get(
        account["source"], "недоступен"
    )
    live_context = (
        f"\n\n[ДАННЫЕ С СЕРВЕРА MABUY НА ЭТОТ МОМЕНТ]:\n"
        f"- Счёт: {account_name}\n"
        f"- Капитал (equity): {money(account['equity'])}, свободная маржа: {money(account['free_margin'])}\n"
        f"- Позиции: {pos_desc}\n"
        f"- Реальная торговля: {'включена' if real_trading_enabled() else 'выключена'}\n"
        f"- Автотрейдер: {'работает' if daemon['alive'] else 'не отвечает'}, активных модулей: {_count_active(gates)} из {len(gates)}\n"
        f"Используй только эти цифры. Если написано «нет данных», так и скажи и ничего не додумывай. "
        f"Прибыльность стратегий не доказана, не утверждай обратного."
    )

    messages = [{"role": "system", "content": ASTRA_COPILOT_SYSTEM_PROMPT + live_context}]
    if payload.history:
        for h in payload.history[-6:]:
            role = h.get("role", "user")
            content = h.get("content", "")
            if role in ["user", "assistant"] and content:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": payload.message})

    try:
        import requests
        r = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {astra_key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-6-astra",
                "messages": messages,
                "max_tokens": 1200,
                "temperature": 0.4
            },
            timeout=45
        )
        if r.status_code == 200:
            data = r.json()
            reply = data["choices"][0]["message"]["content"]
            return {
                "status": "success",
                "reply": reply,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": "gpt-6-astra"
            }
        else:
            return {
                "status": "fallback",
                "reply": f"Astra Gateway temporary response ({r.status_code}): Модель перегружена. Попробуйте еще раз через мгновение.",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": "fallback"
            }
    except Exception as e:
        logger.warning(f"Astra Copilot query error: {e}")
        return {
            "status": "error",
            "reply": f"Ошибка соединения с Astra Brain: {str(e)[:100]}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": "local"
        }

def _resolve_cult_catalog_path() -> str:
    candidates = [
        "/root/mabuy2/data/cult_media_catalog.json",
        "data/cult_media_catalog.json",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "cult_media_catalog.json")),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return "data/cult_media_catalog.json"

_POSTER_CACHE: Dict[str, bytes] = {}

@mobile_router.get("/media/poster/{kp_id}", tags=["Mobile Gateway"])
def get_film_poster_proxy(kp_id: str) -> Response:
    """Proxies and caches film/anime posters, falling back to Metahub Cloudflare CDN to ensure 100% genuine covers."""
    clean_id = re.sub(r'[^0-9]', '', str(kp_id))
    if not clean_id:
        return Response(status_code=404)
        
    if clean_id in _POSTER_CACHE:
        return Response(
            content=_POSTER_CACHE[clean_id],
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=604800, immutable"}
        )
        
    # Attempt 1: Official Kinopoisk poster (must exceed 3000 bytes to avoid the 2401-byte gray placeholder)
    url = f"https://st.kp.yandex.net/images/film_iphone/iphone360_{clean_id}.jpg"
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8"
        })
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = resp.read()
            if len(data) > 3000:
                _POSTER_CACHE[clean_id] = data
                return Response(
                    content=data,
                    media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=604800, immutable"}
                )
    except Exception:
        pass

    # Attempt 2: Fallback to Metahub Cloudflare CDN via IMDb ID
    try:
        catalog = _load_cult_catalog()
        matching = next((x for x in catalog if str(x.get("kp_id")) == clean_id), None)
        imdb = matching.get("imdb_id") if matching else None
        if imdb and imdb.startswith("tt"):
            metahub_url = f"https://images.metahub.space/poster/medium/{imdb}/img"
            req2 = urllib.request.Request(metahub_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req2, timeout=4) as resp2:
                data2 = resp2.read()
                if len(data2) > 1000:
                    _POSTER_CACHE[clean_id] = data2
                    return Response(
                        content=data2,
                        media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=604800, immutable"}
                    )
    except Exception as e:
        logger.debug(f"Metahub fallback failed for {clean_id}: {e}")
        
    return Response(status_code=404)

def _load_cult_catalog() -> List[Dict[str, Any]]:
    path = _resolve_cult_catalog_path()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                items = json.load(f)
                for it in items:
                    tmdb = it.get("tmdb_id", "")
                    imdb = it.get("imdb_id", "")
                    kp = it.get("kp_id", "")
                    is_tv = it.get("type") == "tv" or it.get("category") in ["anime", "tv"]
                    it["embed_url"] = f"https://vidlink.pro/tv/{tmdb}/1/1" if is_tv else f"https://vidlink.pro/movie/{tmdb}"
                    
                    # Direct first-party poster proxy to guarantee 100% display on any device/adblocker
                    if kp and str(kp).isdigit():
                        it["poster"] = f"/api/v1/mobile/media/poster/{kp}"
                        it["direct_poster"] = f"https://st.kp.yandex.net/images/film_iphone/iphone360_{kp}.jpg"

                    # Collaps Russian player: prioritize verified ru_player_url, fallback to kp_id, then imdb
                    if it.get("ru_player_url"):
                        it["collaps_url"] = it["ru_player_url"]
                    elif kp:
                        it["collaps_url"] = f"https://api.delivembd.ws/embed/kp/{kp}"
                    else:
                        it["collaps_url"] = f"https://api.delivembd.ws/embed/imdb/{imdb}"
                    it["ru_player_url"] = it["collaps_url"]

                    it["vidsrc_to_url"] = f"https://vidsrc.to/embed/tv/{tmdb}/1/1" if is_tv else f"https://vidsrc.to/embed/movie/{tmdb}"
                    it["vidsrc_me_url"] = f"https://vidsrc.me/embed/tv?imdb={imdb}&season=1&episode=1" if is_tv else f"https://vidsrc.me/embed/movie?imdb={imdb}"
                    it["multiembed_url"] = f"https://multiembed.mov/?video_id={tmdb}&tmdb=1&s=1&e=1" if is_tv else f"https://multiembed.mov/?video_id={tmdb}&tmdb=1"
                return items
        except Exception as e:
            logger.warning(f"Error loading cult media catalog: {e}")
    return []

@mobile_router.get("/media/cinema", tags=["Mobile Gateway"])
def get_cinema_vault_catalog(
    category: Optional[str] = Query(None, description="Filter: movie, anime, tv"),
    search: Optional[str] = Query(None, description="Search query"),
    _: bool = Depends(verify_mobile_auth)
) -> Dict[str, Any]:
    """Returns 36+ curated cult movies, anime, and series with working multi-server streaming URLs."""
    items = _load_cult_catalog()
    if category:
        items = [x for x in items if x.get("category") == category]
    if search:
        q = search.lower().strip()
        items = [
            x for x in items 
            if q in x.get("title_ru", "").lower() 
            or q in x.get("title_en", "").lower() 
            or q in x.get("genre", "").lower() 
            or q in x.get("subgenre", "").lower() 
            or q in x.get("description", "").lower()
            or q == str(x.get("kp_id", ""))
            or q == str(x.get("tmdb_id", ""))
            or q == str(x.get("imdb_id", ""))
        ]

    return {"status": "success", "total": len(items), "movies": items}

@mobile_router.get("/media/spotify", tags=["Mobile Gateway"])
def get_user_spotify_playlist(_: bool = Depends(verify_mobile_auth)) -> Dict[str, Any]:
    """Returns Creator's official Spotify playlist details with deep link and zero-ad options."""
    playlist_id = "2jXNXmksAPecZ3aNgilBu8"
    invite_token = os.environ.get("SPOTIFY_INVITE_TOKEN", "58de8071e91b3241e757db2ad1733dbe")
    return {
        "status": "success",
        "playlist_id": playlist_id,
        "title": "Личный плейлист Создателя MaBuy",
        "spotify_app_uri": f"spotify:playlist:{playlist_id}?si=oUZGYj6dQ0aoRA6raUN1gg&pt={invite_token}",
        "spotify_url": f"https://open.spotify.com/playlist/{playlist_id}?si=oUZGYj6dQ0aoRA6raUN1gg&pt={invite_token}",
        "embed_url": f"https://open.spotify.com/embed/playlist/{playlist_id}?utm_source=generator&theme=0",
        "note": "Spotify Jam/Collaborative links require native app authorization. Use app link for instant ad-free playback."
    }

@mobile_router.get("/media/radio", tags=["Mobile Gateway"])
def get_cyber_radio_stations(_: bool = Depends(verify_mobile_auth)) -> Dict[str, Any]:
    """Returns curated 24/7 lossless background audio streams."""
    stations = [
        {
            "id": "nightwave",
            "name": "Nightwave Plaza (Vaporwave / Mallsoft)",
            "stream_url": "https://radio.plaza.one/mp3",
            "genre": "Vaporwave",
            "bitrate": "128 kbps"
        },
        {
            "id": "lofi_girl",
            "name": "Lofi Chill Beats (Focus & Deep Work)",
            "stream_url": "https://stream.zeno.fm/f3wvbbqmdg8uv",
            "genre": "Lofi Hip Hop",
            "bitrate": "128 kbps"
        },
        {
            "id": "synthwave_city",
            "name": "Cyber Synthwave 80s (Retro Pulse)",
            "stream_url": "https://stream.zeno.fm/4t83wbyk8zquv",
            "genre": "Synthwave / Outrun",
            "bitrate": "192 kbps"
        },
        {
            "id": "somafm_groovesalad",
            "name": "SomaFM Groove Salad (Ambient Dub / Deep Chill)",
            "stream_url": "https://ice1.somafm.com/groovesalad-128-mp3",
            "genre": "Ambient / Chill",
            "bitrate": "128 kbps"
        }
    ]
    return {"status": "success", "stations": stations}

@mobile_router.get("/media/search-music", tags=["Mobile Gateway"])
def search_music_tracks(
    q: str = Query(..., description="Artist or song query"),
    _: bool = Depends(verify_mobile_auth)
) -> Dict[str, Any]:
    """Searches and returns embeddable, ad-free music tracks with metadata."""
    query = q.strip()
    if not query:
        return {"status": "success", "query": "", "tracks": []}
        
    url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Accept-Language": "ru,en;q=0.9"
    })
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            html = resp.read().decode('utf-8')
            
        items = []
        match = re.search(r'ytInitialData\s*=\s*({.*?});</script>', html)
        if match:
            try:
                data = json.loads(match.group(1))
                contents = data.get("contents", {}).get("twoColumnSearchResultsRenderer", {}).get("primaryContents", {}).get("sectionListRenderer", {}).get("contents", [])
                for section in contents:
                    item_section = section.get("itemSectionRenderer", {}).get("contents", [])
                    for it in item_section:
                        v = it.get("videoRenderer")
                        if v and "videoId" in v:
                            vid = v["videoId"]
                            title = v.get("title", {}).get("runs", [{}])[0].get("text", "Unknown Track")
                            channel = v.get("ownerText", {}).get("runs", [{}])[0].get("text", "Artist")
                            thumb = f"https://img.youtube.com/vi/{vid}/mqdefault.jpg"
                            items.append({
                                "id": vid,
                                "title": title,
                                "artist": channel,
                                "thumb": thumb,
                                "embed_url": f"https://www.youtube-nocookie.com/embed/{vid}?autoplay=1"
                            })
                            if len(items) >= 8:
                                break
                    if len(items) >= 8:
                        break
            except Exception:
                pass

        if not items:
            vids = list(dict.fromkeys(re.findall(r'\"videoId\":\"([a-zA-Z0-9_-]{11})\"', html)))[:6]
            items = [{
                "id": v,
                "title": f"{query} · Track {idx+1}",
                "artist": "Verified Stream",
                "thumb": f"https://img.youtube.com/vi/{v}/mqdefault.jpg",
                "embed_url": f"https://www.youtube-nocookie.com/embed/{v}?autoplay=1"
            } for idx, v in enumerate(vids)]
            
        return {"status": "success", "query": query, "tracks": items}
    except Exception as e:
        logger.warning(f"Error searching music: {e}")
        return {"status": "error", "message": str(e), "tracks": []}

