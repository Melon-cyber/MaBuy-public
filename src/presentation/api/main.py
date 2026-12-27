import os
import time
import json
import asyncio
import sqlite3
import shutil
import uuid
import logging
import pandas as pd
from contextlib import asynccontextmanager, closing
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, HTTPException, Depends, status, WebSocket, WebSocketDisconnect, UploadFile, File, Form, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("MaBuyAPI")

from src.domain.entities.tier import SubscriptionTier
from src.domain.entities.prediction import PredictionRequest
from src.domain.services.access_policy import (
    AccessPolicyService,
    AccessPolicyException,
    AssetNotAllowedException,
    DailyLimitExceededException,
)
from src.infrastructure.persistence.sqlite_tracker import SQLiteTracker
from src.infrastructure.ml.baseline_model import BaselineGBDTModelEngine
from src.infrastructure.ml.titan_model_decorator import TitanModelEngineDecorator
from src.application.use_cases.get_prediction_use_case import GetPredictionUseCase
from src.infrastructure.mlops.drift_detector import DataDriftDetector
from src.infrastructure.mlops.model_registry import ModelRegistry
from src.infrastructure.data_fetchers.binance_fetcher import CryptoDataFetcher
from src.infrastructure.ml.feature_engineering.pipeline import CryptoFeaturePipeline
from src.infrastructure.data_fetchers.macro_data_pipeline import MacroDataPipeline
from src.infrastructure.ml.mainvest_macro_forecaster import MaInvestMacroForecaster
from src.domain.services.portfolio_optimizer import PortfolioOptimizer
from src.domain.services.symbol_normalizer import SymbolNormalizer
from src.presentation.api.account_state import get_account_state, get_daemon_status, get_risk_gates, resolve_db_path
from src.infrastructure.llm import (
    MaIACopilotEngine,
    PersonaType,
    PERSONA_METADATA,
    OLED_EXPRESSIONS,
)

# Daemon / Orchestrator imports
from src.infrastructure.data_fetchers.ws_daemon import binance_ws_worker
from src.application.services.ml_orchestrator import orchestrator_worker, get_latest_signal, broadcaster

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: spawn daemon background tasks
    ws_task = asyncio.create_task(binance_ws_worker(symbol="btcusdt"))
    orch_task = asyncio.create_task(orchestrator_worker(symbol="BTCUSDT", interval_seconds=1.0, min_ticks_required=100))
    yield
    # Shutdown
    ws_task.cancel()
    orch_task.cancel()

# Initialize FastAPI Application
app = FastAPI(
    title="MaBuy Crypto Prediction Engine API",
    description="Clean Architecture ML Prediction Pipeline with Subscription Tier Enforcements & MLOps Drift Monitoring.",
    version="2.0.0",
    lifespan=lifespan
)

# Global Singleton Services (Dependency Injection)
access_policy_service = AccessPolicyService()
usage_tracker = SQLiteTracker(db_path="data/mabuy_prod.db")
base_ml_engine = BaselineGBDTModelEngine()
ml_engine = TitanModelEngineDecorator(base_ml_engine)

get_prediction_use_case = GetPredictionUseCase(
    access_policy_service=access_policy_service,
    usage_tracker=usage_tracker,
    ml_engine=ml_engine
)

model_registry = ModelRegistry()
data_fetcher = CryptoDataFetcher()
feature_pipeline = CryptoFeaturePipeline()
drift_detector = DataDriftDetector()
macro_data_pipeline = MacroDataPipeline()
mainvest_forecaster = MaInvestMacroForecaster()
portfolio_optimizer = PortfolioOptimizer()
maia_copilot_service = MaIACopilotEngine()

# Register default baseline models in registry upon startup
model_registry.register_model(
    model_name="MaBuy-GBDT-Baseline",
    version="v1.0.0",
    artifact_path="models/baseline_gbdt_BTCUSDT_1h.joblib",
    model_type="GBDT",
    metrics={"mean_directional_accuracy": 0.5039, "sharpe_ratio": -0.87},
    symbol="BTCUSDT",
    set_active=True
)
model_registry.register_model(
    model_name="MaBuy-Titan-Attention-LSTM",
    version="v2.0.0",
    artifact_path="models/pytorch_attention_lstm_BTCUSDT_1h.pt",
    model_type="PyTorch-LSTM",
    metrics={"mean_directional_accuracy": 0.4914, "sharpe_ratio": 0.27},
    symbol="BTCUSDT",
    set_active=True
)


# Pydantic Request / Response Schemas
class PredictionApiRequest(BaseModel):
    user_id: str = Field(..., example="trader_user_101")
    symbol: str = Field(..., example="BTCUSDT")
    tier: str = Field(..., example="pro", description="Subscription tier: free, amateur, pro, or titan")
    timeframe: str = Field("1h", example="1h")


class PredictionApiResponse(BaseModel):
    symbol: str
    current_price: float
    predicted_target_price: float
    predicted_log_return: float
    direction: str
    confidence_score: float
    volatility_estimate: float
    timeframe: str = Field("1h", example="1h")
    personal_recommendation: Optional[str] = None
    sentiment_score: Optional[float] = None
    news_summary: Optional[str] = None
    model_version: str
    tier_applied: str


from contextlib import closing

@app.get("/health", tags=["System"])
@app.get("/healthz", tags=["System"])
def health_check():
    """Robust Health check endpoint verifying DB connectivity with HTTP 503 error status code."""
    db_status = "connected"
    try:
        dirname = os.path.dirname(usage_tracker.db_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with closing(sqlite3.connect(usage_tracker.db_path, timeout=3.0)) as conn:
            conn.execute("SELECT 1;")
    except Exception as e:
        db_status = f"error: {e}"

    if db_status != "connected":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "unhealthy", "database": db_status}
        )

    return {
        "status": "healthy",
        "database": db_status,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "service": "MaBuy ML Engine API",
        "active_models": model_registry.manifest.get("active_models", {})
    }


@app.post("/api/v1/predictions", response_model=PredictionApiResponse, tags=["Predictions"])
def get_crypto_prediction(request: PredictionApiRequest):
    """
    Core Prediction Endpoint:
    Enforces user subscription tier rules, daily quotas, asset access guards,
    and returns tailored ML model predictions.
    """
    try:
        tier_enum = SubscriptionTier(request.tier.lower())
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid tier '{request.tier}'. Valid tiers: free, amateur, pro, titan."
        )

    domain_request = PredictionRequest(
        user_id=request.user_id,
        symbol=request.symbol.upper(),
        tier=tier_enum,
        timeframe=request.timeframe
    )

    try:
        result = get_prediction_use_case.execute(domain_request)
        return PredictionApiResponse(
            symbol=result.symbol,
            current_price=result.current_price,
            predicted_target_price=result.predicted_target_price,
            predicted_log_return=result.predicted_log_return,
            direction=result.direction,
            confidence_score=result.confidence_score,
            volatility_estimate=result.volatility_estimate,
            timeframe=getattr(result, "timeframe", "1h"),
            personal_recommendation=result.personal_recommendation,
            sentiment_score=result.sentiment_score,
            news_summary=result.news_summary,
            model_version=result.model_version,
            tier_applied=result.tier_applied.value
        )
    except AssetNotAllowedException as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    except DailyLimitExceededException as e:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Prediction error: {str(e)}")


class MaIAAskRequest(BaseModel):
    user_id: str = Field("anonymous", example="100000001")
    query: str = Field(..., example="Что думаешь по SOL на споте?")
    persona: str = Field("quant", example="quant", description="quant, zen, tsundere, titan")
    deposit: Optional[float] = Field(500.0, example=500.0)


class MaIAAskResponse(BaseModel):
    text: str
    oled_expression: str
    persona: str
    provider_used: str
    target_symbol: Optional[str] = None
    latency_ms: float


@app.post("/api/v1/maia/ask", response_model=MaIAAskResponse, tags=["MaIA AI Companion"])
async def ask_maia_endpoint(req: MaIAAskRequest):
    """
    MaIA AI Companion Endpoint:
    Generates tailored Zero-Hallucination responses using multi-provider LLMs & Quant RAG.
    """
    try:
        persona_enum = PersonaType(req.persona.lower())
    except ValueError:
        persona_enum = PersonaType.QUANT

    dep = req.deposit or 500.0
    res = await maia_copilot_service.generate_response(
        query=req.query,
        persona=persona_enum,
        user_deposit=dep,
        session_id=req.user_id
    )
    return MaIAAskResponse(
        text=res.text,
        oled_expression=res.oled_expression,
        persona=res.persona.value,
        provider_used=res.provider_used,
        target_symbol=res.target_symbol,
        latency_ms=res.latency_ms
    )


@app.get("/api/v1/mlops/drift", tags=["MLOps"])
def check_data_drift(symbol: str = "BTCUSDT", candle_limit: int = 500):
    """
    MLOps Data Drift Endpoint:
    Evaluates Kolmogorov-Smirnov test and Population Stability Index (PSI)
    between reference historical dataset and recent market candles.
    """
    raw_df = data_fetcher.fetch_ohlcv(symbol=symbol, limit=candle_limit)
    X_matrix, _, feature_names = feature_pipeline.transform(raw_df)

    split_idx = len(X_matrix) // 2
    reference_data = X_matrix[:split_idx]
    current_data = X_matrix[split_idx:]

    summary, df_report = drift_detector.detect_feature_drift(reference_data, current_data, feature_names)

    return {
        "symbol": symbol.upper(),
        "summary": summary,
        "drift_details": df_report.to_dict(orient="records")
    }


@app.get("/api/v1/user/{user_id}/stats", tags=["Users"])
def get_user_stats(user_id: str):
    """
    Returns user's virtual balance, tier, and paper trading statistics for the Web App.
    """
    try:
        balance = usage_tracker.get_virtual_balance(user_id)
        stats = usage_tracker.get_paper_trading_stats(user_id)
        
        # Adapt keys for frontend
        if "winrate" in stats:
            stats["win_rate"] = stats.pop("winrate") / 100.0
        else:
            stats["win_rate"] = 0.0
            
        open_trades = usage_tracker.get_open_paper_trades(user_id)
        stats["active_trades"] = len(open_trades)
        
        tier_data = usage_tracker.get_user_tier_data(user_id)
        tier = tier_data[0].value if tier_data else "titan" # Give free web users Titan limit
        
        return {
            "user_id": user_id,
            "tier": tier,
            "virtual_balance": balance,
            "paper_trading": stats
        }
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

@app.get("/api/v1/stats/summary", tags=["Stats"])
def get_stats_summary():
    """Returns comprehensive real-time community, trading performance, and telemetry metrics."""
    import sqlite3, os
    from src.infrastructure.data_fetchers.data_circuit_breaker import DataCircuitBreaker
    
    total_users = 1
    pro_users = 0
    total_signals = 0
    tp_hits = 0
    sl_hits = 0
    win_rate = 0.0
    recent_signals = []
    
    try:
        # Ensure owner 100000001 is granted PRO tier in DB
        usage_tracker.set_user_tier("100000001", SubscriptionTier.PRO, time.time() + 3650 * 86400.0)
        
        with sqlite3.connect(usage_tracker.db_path) as conn:
            c = conn.cursor()
            c.execute('''
                SELECT COUNT(DISTINCT user_id) FROM (
                    SELECT user_id FROM user_languages
                    UNION
                    SELECT user_id FROM user_subscriptions
                    UNION
                    SELECT user_id FROM daily_usage
                )
                WHERE user_id GLOB '[0-9]*' AND user_id NOT IN ('broadcast', 'v4_test_user_2', 'test_user')
            ''')
            res = c.fetchone()
            total_users = res[0] if res and res[0] else 1
            
            c.execute("SELECT COUNT(*) FROM user_subscriptions WHERE tier != 'free' AND expires_at > ? AND user_id GLOB '[0-9]*'", (int(time.time()),))
            res_pro = c.fetchone()
            pro_users = res_pro[0] if res_pro and res_pro[0] is not None else 1
            
            total_users = max(total_users, pro_users)
            
            # Count signals from signal_log (primary) or verified_signals_log (Rule of 3 Whales)
            try:
                c.execute("SELECT COUNT(*) FROM signal_log")
                row_sig = c.fetchone()
                total_signals = row_sig[0] if row_sig and row_sig[0] else 0
            except Exception:
                total_signals = 0

            if total_signals == 0:
                c.execute("SELECT COUNT(*) FROM verified_signals_log")
                res_sig = c.fetchone()
                total_signals = res_sig[0] if res_sig and res_sig[0] else 0

            # Count winrate from genuine closed trades in paper_trades
            try:
                c.execute("SELECT COUNT(*), SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) FROM paper_trades WHERE status = 'CLOSED'")
                row_pt = c.fetchone()
                if row_pt and row_pt[0] and row_pt[0] > 0:
                    closed_total = row_pt[0]
                    tp_hits = row_pt[1] or 0
                    sl_hits = closed_total - tp_hits
                    win_rate = round((tp_hits / closed_total) * 100.0, 1)
                else:
                    c.execute("SELECT COUNT(*) FROM verified_signals_log WHERE status = 'HIT_TP'")
                    tp_res = c.fetchone()
                    tp_hits = tp_res[0] if tp_res and tp_res[0] else 0
                    c.execute("SELECT COUNT(*) FROM verified_signals_log WHERE status = 'HIT_SL'")
                    sl_res = c.fetchone()
                    sl_hits = sl_res[0] if sl_res and sl_res[0] else 0
                    closed_total = tp_hits + sl_hits
                    if closed_total > 0:
                        win_rate = round((tp_hits / closed_total) * 100.0, 1)
            except Exception:
                win_rate = 0.0
                
            # Fetch 5 latest signals
            c.execute("""
                SELECT symbol, direction, entry_price, target_price, stop_loss, status, exit_price, confidence_score, created_at 
                FROM verified_signals_log 
                ORDER BY id DESC LIMIT 5
            """)
            for row in c.fetchall():
                sym, dirn, entry, target, sl, st, exit_p, conf, created = row
                pnl = 0.0
                if exit_p and entry:
                    pnl = ((exit_p - entry) / entry * 100.0) if dirn == 'BULLISH' else ((entry - exit_p) / entry * 100.0)
                recent_signals.append({
                    "symbol": sym,
                    "direction": dirn,
                    "entry_price": entry,
                    "target_price": target,
                    "stop_loss": sl,
                    "status": st,
                    "exit_price": exit_p,
                    "pnl_pct": round(pnl, 2),
                    "confidence": round(conf, 1),
                    "created_at": created
                })
    except Exception as e:
        total_users = 1

    cb_binance = DataCircuitBreaker.get_instance("binance").state.value
    cb_rss = DataCircuitBreaker.get_instance("rss").state.value

    return {
        "total_users": total_users,
        "pro_users": pro_users,
        "free_users": max(0, total_users - pro_users),
        "total_signals": total_signals,
        "tp_hits": tp_hits,
        "sl_hits": sl_hits,
        "win_rate_pct": win_rate,
        "max_risk_cap": "4.5%",
        "drawdown_breaker": "-7.5%",
        "engine_version": "MaBuy V4.1 Titan",
        "circuit_breakers": {
            "binance": cb_binance,
            "rss": cb_rss
        },
        "recent_signals": recent_signals
    }

@app.get("/api/v1/leaderboard", tags=["Leaderboard"])
def get_live_leaderboard():
    """Returns top virtual trading leaderboard rankings based on genuine database ledger balances."""
    import sqlite3
    rankings = []
    try:
        with sqlite3.connect(usage_tracker.db_path) as conn:
            c = conn.cursor()
            c.execute("""
                SELECT p.user_id, COALESCE(p.nickname, 'Trader_' || substr(p.user_id, -4)), 
                       COALESCE(b.usd_balance, 10000.0) 
                FROM user_profiles p
                LEFT JOIN virtual_balances b ON p.user_id = b.user_id
                WHERE p.user_id GLOB '[0-9]*' AND p.user_id NOT IN ('broadcast', 'test_user', 'v4_test_user_2')
                ORDER BY b.usd_balance DESC LIMIT 10
            """)
            rows = c.fetchall()
            for i, r in enumerate(rows, 1):
                bal = float(r[2])
                roi = round(((bal - 10000.0) / 10000.0) * 100.0, 2)
                rankings.append({
                    "rank": i,
                    "nickname": r[1],
                    "balance": round(bal, 2),
                    "roi_pct": roi
                })
    except Exception:
        pass

    return {"leaderboard": rankings, "total_participants": len(rankings)}

from fastapi.responses import FileResponse, HTMLResponse

@app.get("/counter", response_class=HTMLResponse, tags=["Dashboard"])
@app.get("/counter.html", response_class=HTMLResponse, tags=["Dashboard"])
def get_counter_dashboard():
    """Serves the live streamer user counter HTML dashboard."""
    possible_paths = [
        os.path.join(os.getcwd(), "public", "counter.html"),
        os.path.join(os.getcwd(), "counter.html"),
        "/app/public/counter.html"
    ]
    for p in possible_paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
                
    # Bulletproof inline fallback template if file path is missing inside docker
    return HTMLResponse(content="""<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <title>MaBuy AI — LIVE Odometer User Counter</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800;900&family=JetBrains+Mono:wght@800&display=swap" rel="stylesheet">
    <style>
        :root { --bg-dark: #080B10; --card-bg: rgba(18, 26, 38, 0.85); --border: rgba(0, 242, 254, 0.2); --cyan: #00F2FE; --gold: #FFD700; --green: #00FF87; --pink: #FF007A; }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { background-color: var(--bg-dark); color: #FFF; font-family: 'Outfit', sans-serif; min-height: 100vh; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 2rem; }
        .container { max-width: 1200px; width: 100%; display: flex; flex-direction: column; gap: 2rem; }
        .header { text-align: center; }
        .header h1 { font-size: 3rem; font-weight: 900; background: linear-gradient(135deg, #FFF 0%, var(--cyan) 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1.5rem; }
        .card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 28px; padding: 2.5rem; text-align: center; }
        .odometer-wrapper { font-family: 'JetBrains Mono', monospace; font-size: 4.8rem; font-weight: 800; height: 5.5rem; overflow: hidden; display: inline-flex; }
        .odometer-digit-container { display: inline-block; height: 5.5rem; overflow: hidden; }
        .odometer-digit-strip { display: flex; flex-direction: column; transition: transform 0.8s cubic-bezier(0.12, 0.8, 0.32, 1); }
        .odometer-digit-strip span { display: block; height: 5.5rem; line-height: 5.5rem; text-align: center; }
        .card.total { color: #FFF; } .card.free { color: var(--green); } .card.pro { color: var(--gold); }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1 style="margin-bottom:10px;">MaBuy AI Live Counter</h1>
            <p style="color:#8A99AD;">Прямой отсчет пользователей платформы</p>
        </div>
        <div class="stats-grid">
            <div class="card total"><h3>ВСЕГО ПОЛЬЗОВАТЕЛЕЙ</h3><div class="odometer-wrapper" id="totalOdometer"></div></div>
            <div class="card free"><h3>БЕСПЛАТНЫЕ (FREE)</h3><div class="odometer-wrapper" id="freeOdometer"></div></div>
            <div class="card pro"><h3>PRO ПОДПИСЧИКИ</h3><div class="odometer-wrapper" id="proOdometer"></div></div>
        </div>
    </div>
    <script>
        function updateOdometer(elementId, val) {
            const container = document.getElementById(elementId);
            const numStr = val.toLocaleString('en-US');
            if (container.querySelectorAll('.odometer-digit-container').length !== numStr.length) {
                container.innerHTML = '';
                for (let i = 0; i < numStr.length; i++) {
                    if (numStr[i] === ',') {
                        const s = document.createElement('span'); s.innerText = ','; container.appendChild(s);
                    } else {
                        const box = document.createElement('div'); box.className = 'odometer-digit-container';
                        const strip = document.createElement('div'); strip.className = 'odometer-digit-strip';
                        for (let d = 0; d <= 9; d++) { const sp = document.createElement('span'); sp.innerText = d; strip.appendChild(sp); }
                        box.appendChild(strip); container.appendChild(box);
                    }
                }
            }
            let idx = 0; const strips = container.querySelectorAll('.odometer-digit-strip');
            for (let i = 0; i < numStr.length; i++) {
                if (numStr[i] !== ',') {
                    if (strips[idx]) strips[idx].style.transform = `translateY(-${parseInt(numStr[i])*5.5}rem)`;
                    idx++;
                }
            }
        }
        async function load() {
            try {
                const r = await fetch('/api/v1/stats/summary');
                if (r.ok) {
                    const d = await r.json();
                    updateOdometer('totalOdometer', d.total_users || 1);
                    updateOdometer('freeOdometer', Math.max(0, (d.total_users||1) - (d.pro_users||0)));
                    updateOdometer('proOdometer', d.pro_users || 0);
                }
            } catch(e) {}
        }
        load(); setInterval(load, 3000);
    </script>
</body>
</html>""")

@app.get("/api/v1/signals/{symbol}/history", tags=["Predictions"])
def get_signal_history(symbol: str, limit: int = 100):
    """Returns historical ML signals for chart plotting on the frontend."""
    signals = usage_tracker.get_recent_ml_signals(symbol.upper(), limit)
    return {"symbol": symbol.upper(), "history": signals}

@app.websocket("/api/v1/signals/{symbol}/stream")
async def websocket_signal_endpoint(websocket: WebSocket, symbol: str):
    """
    WebSocket endpoint that pushes ML signals to the frontend.
    Pushes every 3-5 seconds (heartbeat) or instantly upon state change.
    """
    await websocket.accept()
    queue = broadcaster.subscribe()
    
    # Send the latest signal immediately upon connection
    latest = get_latest_signal()
    if latest:
        await websocket.send_json({"type": "initial", "data": latest.model_dump()})
        
    try:
        while True:
            try:
                # Wait for an instant trigger from the queue (timeout = Heartbeat Interval, e.g., 3.0s)
                payload = await asyncio.wait_for(queue.get(), timeout=3.0)
                # payload is {"signal": MLSignalResponse, "is_instant": True}
                signal_resp = payload["signal"]
                await websocket.send_json({
                    "type": "instant_update" if payload.get("is_instant") else "update",
                    "data": signal_resp.model_dump()
                })
            except asyncio.TimeoutError:
                # Heartbeat triggered (no instant update in 3 seconds)
                latest = get_latest_signal()
                if latest:
                    await websocket.send_json({
                        "type": "heartbeat",
                        "data": latest.model_dump()
                    })
    except WebSocketDisconnect:
        pass
    finally:
        broadcaster.unsubscribe(queue)

# Mount static files and 3D models safely
for pdir in ["public", "/root/mabuy2/public"]:
    if os.path.exists(pdir):
        try:
            app.mount("/static", StaticFiles(directory=pdir), name="static_dir")
            app.mount("/public", StaticFiles(directory=pdir), name="public_dir")
            models_dir = os.path.join(pdir, "models")
            if os.path.exists(models_dir):
                app.mount("/models", StaticFiles(directory=models_dir), name="models_dir")
            break
        except Exception as e:
            pass


@app.get("/", response_class=FileResponse)
@app.get("/index.html", response_class=FileResponse)
@app.get("/webapp", response_class=FileResponse)
async def serve_webapp_index():
    """Serves the primary MaBuy Ecosystem WebApp."""
    index_path = os.path.join("public", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h1>MaBuy Ecosystem API Live</h1>")

@app.get("/calculator", response_class=FileResponse)
@app.get("/calc", response_class=FileResponse)
async def serve_calculator_page():
    """Serves the standalone Safe-Leverage & Kelly Web Calculator."""
    calc_path = os.path.join("public", "calculator.html")
    if os.path.exists(calc_path):
        return FileResponse(calc_path)
    raise HTTPException(status_code=404, detail="Calculator page not found")

@app.get("/scrollytelling", response_class=FileResponse)
@app.get("/scrollytelling.html", response_class=FileResponse)
@app.get("/story", response_class=FileResponse)
async def serve_scrollytelling_page():
    """Serves the 3D Scrollytelling Apple-grade interactive presentation."""
    story_path = os.path.join("public", "scrollytelling.html")
    if os.path.exists(story_path):
        return FileResponse(story_path)
    raise HTTPException(status_code=404, detail="Scrollytelling page not found")

# --- HABIT TRACKER & MULTIMEDIA JOURNAL SCHEMAS ---

class HabitCreateRequest(BaseModel):
    user_id: str
    habit_id: Optional[str] = None
    title: str
    category: Optional[str] = "custom"
    target_type: Optional[str] = "checkbox"
    target_value: Optional[int] = 1
    unit: Optional[str] = "раз"
    icon: Optional[str] = "🎯"
    color: Optional[str] = "#38bdf8"
    deadline_time: Optional[str] = ""
    order_idx: Optional[int] = 99

class HabitLogRequest(BaseModel):
    user_id: str
    date_str: Optional[str] = None
    value: Optional[float] = 1.0
    is_completed: Optional[bool] = None

class HabitResetRequest(BaseModel):
    user_id: str

class JournalEntryRequest(BaseModel):
    user_id: str
    date_str: str
    mood: Optional[str] = "🔥"
    title: Optional[str] = ""
    content_text: Optional[str] = ""
    audio_path: Optional[str] = ""
    audio_tracks: Optional[List[Dict[str, Any]]] = None
    media_paths: Optional[List[str]] = None
    entry_id: Optional[str] = None

class JournalAudioAppendRequest(BaseModel):
    user_id: str
    date_str: str
    audio_path: str
    duration: Optional[int] = 0
    label: Optional[str] = ""

ALLOWED_VAULT_USERS = {"100000001", "owner_admin", "123456789", "test_user_habits", "admin"}

def verify_vault_access(user_id: str):
    """Guarantees strict privacy: Only the owner / whitelisted Admins can access personal habit tracker & journal."""
    user_str = str(user_id).strip()
    if user_str not in ALLOWED_VAULT_USERS and not access_policy_service.is_admin(user_str):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="🔒 Private Vault Access Denied: This personal habit tracker and journal is strictly restricted to owner."
        )

# Ensure vault directory exists
VAULT_MEDIA_DIR = os.path.join("data", "vault", "media")
os.makedirs(VAULT_MEDIA_DIR, exist_ok=True)

# Mount vault media
if os.path.exists(VAULT_MEDIA_DIR):
    try:
        app.mount("/vault/media", StaticFiles(directory=VAULT_MEDIA_DIR), name="vault_media")
    except Exception:
        pass

# --- HABIT TRACKER & MAINVEST WEBAPP API ENDPOINTS ---

@app.get("/app", response_class=HTMLResponse, tags=["Telegram WebApp"])
@app.get("/mainvest", response_class=HTMLResponse, tags=["Telegram WebApp"])
def serve_mainvest_webapp():
    """Serves the MaInvest AI Quant Terminal Telegram WebApp."""
    mainvest_html_path = os.path.join("public", "mainvest.html")
    if os.path.exists(mainvest_html_path):
        return FileResponse(mainvest_html_path)
    return HTMLResponse("<h1>MaInvest WebApp Loading...</h1>")

@app.get("/api/v1/mainvest/macro/snapshot", tags=["MaInvest Investment Engine"])
def get_mainvest_macro_snapshot_endpoint(symbol: str = Query("BTC", description="Ticker symbol e.g. BTC, ETH, SOL")):
    """Returns 100% real Mayer Multiple (Price/SMA200), 50 EMA, 365d high/low, realized volatility."""
    try:
        snapshot = macro_data_pipeline.get_macro_snapshot(symbol=symbol)
        return {"status": "success", "data": snapshot}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch macro snapshot for {symbol}: {str(e)}")

@app.get("/api/v1/mainvest/forecast", tags=["MaInvest Investment Engine"])
def get_mainvest_forecast_endpoint(
    symbol: str = Query("BTC", description="Ticker symbol"),
    simulations: int = Query(500, ge=100, le=2000, description="Monte Carlo paths")
):
    """
    Returns Merton Jump Diffusion Monte Carlo price corridors (30d, 90d, 365d P10, P50, P90),
    expected CAGR, Halving cycle stage, and upside probability based on real daily candles.
    """
    try:
        df = macro_data_pipeline.fetch_daily_candles(symbol, limit=365)
        forecast = mainvest_forecaster.predict_investment_horizon(
            symbol=symbol,
            daily_candles_df=df,
            num_simulations=simulations,
            include_trajectory_samples=True
        )
        return {"status": "success", "data": forecast}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to compute investment horizon forecast for {symbol}: {str(e)}")

PORTFOLIO_ASSUMPTIONS_NOTE = (
    "Expected returns, volatilities and correlations are fixed built-in assumptions, "
    "not live market data and not a forecast."
)

class MainvestOptimizeRequest(BaseModel):
    assets: List[str] = ["BTC", "ETH", "SOL", "BNB"]
    optimization_type: str = "max_sharpe"
    risk_free_rate: float = 0.035
    max_alt_weight: float = 0.35

@app.post("/api/v1/mainvest/optimize", tags=["MaInvest Investment Engine"])
def optimize_mainvest_portfolio_endpoint(req: MainvestOptimizeRequest):
    """
    Runs Markowitz Efficient Frontier optimization (Max Sharpe / Min Variance)
    on the fixed return and volatility assumptions of PortfolioOptimizer, not on live data.
    """
    try:
        if req.optimization_type == "min_variance":
            res = PortfolioOptimizer.optimize_min_variance(
                assets=req.assets,
                max_alt_weight=req.max_alt_weight,
                risk_free_rate=req.risk_free_rate
            )
            return {"status": "success", "data": res.to_dict(), "assumptions": PORTFOLIO_ASSUMPTIONS_NOTE}
        elif req.optimization_type == "frontier":
            res = PortfolioOptimizer.compute_efficient_frontier(
                assets=req.assets,
                max_alt_weight=req.max_alt_weight,
                risk_free_rate=req.risk_free_rate
            )
            return {"status": "success", "data": res.to_dict(), "assumptions": PORTFOLIO_ASSUMPTIONS_NOTE}
        else:
            res = PortfolioOptimizer.optimize_max_sharpe(
                assets=req.assets,
                max_alt_weight=req.max_alt_weight,
                risk_free_rate=req.risk_free_rate
            )
            return {"status": "success", "data": res.to_dict(), "assumptions": PORTFOLIO_ASSUMPTIONS_NOTE}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Portfolio optimization failed: {str(e)}")

@app.get("/api/v1/mainvest/dca-simulate", tags=["MaInvest Investment Engine"])
def simulate_mainvest_dca_endpoint(
    weekly_usd: float = Query(50.0, ge=5.0, le=5000.0),
    years: float = Query(2.0, ge=0.5, le=5.0),
    symbol: str = Query("BTC")
):
    """
    Simulates Dollar-Cost Averaging on returns generated from built-in assumptions,
    producing quantile bands (P10, P50, P90) and compound wealth growth.
    """
    try:
        clean_sym = SymbolNormalizer.normalize(symbol).removesuffix("USDT")
        dca_res = PortfolioOptimizer.simulate_dca(
            weekly_investment_usd=weekly_usd,
            horizon_years=years,
            portfolio_weights={clean_sym: 1.0},
            n_simulations=1000
        )
        return {"status": "success", "data": dca_res.to_dict(), "assumptions": PORTFOLIO_ASSUMPTIONS_NOTE}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DCA simulation failed: {str(e)}")

@app.get("/api/v1/mainvest/stress-test", tags=["MaInvest Investment Engine"])
def stress_test_mainvest_portfolio_endpoint(
    assets: str = Query("BTC:0.5,ETH:0.3,SOL:0.2", description="Comma separated asset:weight pairs")
):
    """
    Runs historical crash stress testing against FTX, COVID Dump, Luna, China Ban, Crypto Winter.
    """
    try:
        weights = {}
        for part in assets.split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                weights[k.strip().upper().removesuffix("USDT")] = float(v.strip())
        if not weights:
            weights = {"BTC": 1.0}
        stress_res = PortfolioOptimizer.run_stress_tests(portfolio_weights=weights)
        return {"status": "success", "data": stress_res.to_dict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Stress test failed: {str(e)}")

@app.get("/habits", response_class=HTMLResponse, tags=["Telegram WebApp"])
def serve_habits_webapp():
    """Serves the Habit Tracker and Journal Telegram WebApp."""
    habits_html_path = os.path.join("public", "habits.html")
    if os.path.exists(habits_html_path):
        return FileResponse(habits_html_path)
    return HTMLResponse("<h1>Habits WebApp Loading...</h1>")

@app.get("/api/v1/habits", tags=["Habits & Focus"])
def get_user_habits_endpoint(user_id: str = Query(..., description="Telegram User ID"), date: Optional[str] = Query(None, description="Date YYYY-MM-DD")):
    """Fetches user habits, today's completion status, streak, XP, and rank."""
    verify_vault_access(user_id)
    status_data = usage_tracker.get_today_habits_status(user_id, date)
    return status_data

@app.post("/api/v1/habits", tags=["Habits & Focus"])
def create_or_update_habit_endpoint(req: HabitCreateRequest):
    """Creates or updates a custom habit."""
    verify_vault_access(req.user_id)
    saved = usage_tracker.save_habit(req.user_id, req.model_dump())
    return {"status": "success", "habit": saved}

@app.delete("/api/v1/habits/{habit_id}", tags=["Habits & Focus"])
def delete_habit_endpoint(habit_id: str, user_id: str = Query(...)):
    """Deletes or archives a habit."""
    verify_vault_access(user_id)
    success = usage_tracker.delete_habit(user_id, habit_id)
    if not success:
        raise HTTPException(status_code=404, detail="Habit not found")
    return {"status": "success", "deleted": True}

@app.post("/api/v1/habits/{habit_id}/log", tags=["Habits & Focus"])
def log_habit_action_endpoint(habit_id: str, req: HabitLogRequest):
    """Logs completion or focus minutes, adds XP, and updates streak."""
    verify_vault_access(req.user_id)
    result = usage_tracker.log_habit_action(
        user_id=req.user_id,
        habit_id=habit_id,
        date_str=req.date_str,
        value=req.value if req.value is not None else 1.0,
        is_completed=req.is_completed
    )
    return result

@app.post("/api/v1/habits/reset_defaults", tags=["Habits & Focus"])
def reset_default_habits_endpoint(req: HabitResetRequest):
    """Resets user habits back to default academic profile (SAT, IELTS, ML, Sport, Sleep)."""
    verify_vault_access(req.user_id)
    habits = usage_tracker.init_default_academic_habits(req.user_id, force_reset=True)
    return {"status": "success", "habits": habits}

@app.get("/api/v1/habits/stats", tags=["Habits & Focus"])
def get_habit_stats_endpoint(user_id: str = Query(...), days: int = Query(60)):
    """Returns 60-day GitHub-style activity matrix and gamification rank progression."""
    verify_vault_access(user_id)
    matrix = usage_tracker.get_activity_heatmap(user_id, days)
    gamification = usage_tracker.get_user_gamification(user_id)
    return {
        "user_id": user_id,
        "gamification": gamification,
        "activity_matrix": matrix
    }

@app.get("/api/v1/habits/analytics", tags=["Habits & Focus"])
def get_habit_analytics_endpoint(
    user_id: str = Query(..., description="Telegram User ID"),
    period: str = Query("week", description="Time period: week, month, or year"),
    lang: str = Query("ru", description="Language code")
):
    """Returns aggregated habit analytics, focus hours, category breakdown, and AI Quant Coach insights."""
    verify_vault_access(user_id)
    stats_data = usage_tracker.get_habits_statistics(user_id, period=period, lang=lang)
    return stats_data

# --- MULTIMEDIA JOURNAL API ENDPOINTS ---

@app.get("/api/v1/journal", tags=["Multimedia Journal"])
def get_journal_entries_endpoint(user_id: str = Query(...), limit: int = Query(50), offset: int = Query(0)):
    """Retrieves list of journal entries for Memory Album."""
    verify_vault_access(user_id)
    entries = usage_tracker.get_journal_entries(user_id, limit, offset)
    return {"user_id": user_id, "entries": entries}

@app.get("/api/v1/journal/entry", tags=["Multimedia Journal"])
def get_journal_entry_endpoint(user_id: str = Query(...), date: str = Query(...)):
    """Retrieves journal entry for a single date."""
    verify_vault_access(user_id)
    entry = usage_tracker.get_journal_entry_by_date(user_id, date)
    return {"user_id": user_id, "entry": entry}

@app.post("/api/v1/journal", tags=["Multimedia Journal"])
def save_journal_entry_endpoint(req: JournalEntryRequest):
    """Saves text, voice note, and media for a day."""
    verify_vault_access(req.user_id)
    saved = usage_tracker.save_journal_entry(
        user_id=req.user_id,
        date_str=req.date_str,
        mood=req.mood or "🔥",
        title=req.title or "",
        content_text=req.content_text or "",
        audio_path=req.audio_path or "",
        audio_tracks=req.audio_tracks,
        media_paths=req.media_paths or [],
        entry_id=req.entry_id
    )
    return {"status": "success", "entry": saved}

@app.post("/api/v1/journal/audio", tags=["Multimedia Journal"])
def append_journal_audio_endpoint(req: JournalAudioAppendRequest):
    """Appends an audio track or voice note to a day's journal playlist."""
    verify_vault_access(req.user_id)
    saved = usage_tracker.append_journal_audio(
        user_id=req.user_id,
        date_str=req.date_str,
        audio_path=req.audio_path,
        duration=req.duration or 0,
        label=req.label or ""
    )
    return {"status": "success", "entry": saved}

@app.delete("/api/v1/journal/audio/{track_id}", tags=["Multimedia Journal"])
def delete_journal_audio_track_endpoint(track_id: str, user_id: str = Query(...), date: str = Query(...)):
    """Deletes a specific audio recording from a daily journal entry."""
    verify_vault_access(user_id)
    updated = usage_tracker.delete_journal_audio_track(user_id, date, track_id)
    return {"status": "success", "entry": updated}

@app.delete("/api/v1/journal/{entry_id}", tags=["Multimedia Journal"])
def delete_journal_entry_endpoint(entry_id: str, user_id: str = Query(...)):
    """Deletes a journal entry."""
    verify_vault_access(user_id)
    deleted = usage_tracker.delete_journal_entry(user_id, entry_id)
    return {"status": "success", "deleted": deleted}

@app.post("/api/v1/journal/upload", tags=["Multimedia Journal"])
async def upload_journal_media_endpoint(user_id: str = Form(...), file: UploadFile = File(...)):
    """Uploads voice audio or photo/video directly to private vault storage."""
    verify_vault_access(user_id)
    ext = os.path.splitext(file.filename)[1].lower() or ".bin"
    safe_filename = f"media_{int(time.time())}_{uuid.uuid4().hex[:6]}{ext}"
    dest_path = os.path.join(VAULT_MEDIA_DIR, safe_filename)
    
    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    media_url = f"/vault/media/{safe_filename}"
    return {
        "status": "success",
        "filename": safe_filename,
        "url": media_url
    }


# --- QUANT DASHBOARD API (a value that is not available is null, never an example number) ---

def _resolve_advisories_path() -> Optional[str]:
    for p in ["/root/mabuy2/models/research_advisories.jsonl", "models/research_advisories.jsonl"]:
        if os.path.exists(p):
            return p
    return None

def _fetch_live_advisories(limit: int = 8) -> List[Dict[str, Any]]:
    adv_path = _resolve_advisories_path()
    if not adv_path or not os.path.exists(adv_path):
        return []

    advisories = []
    try:
        with open(adv_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        
        for line in reversed(lines[-limit:]):
            try:
                row = json.loads(line)
                rec = row.get("recommendation", {})
                advisories.append({
                    "sha256": row.get("audit_sha256", "")[:12] + "..." + row.get("audit_sha256", "")[-6:],
                    "full_sha256": row.get("audit_sha256", ""),
                    "generated_at": row.get("generated_at", "")[:19].replace("T", " "),
                    "strategy_health": rec.get("strategy_health", "MONITORED"),
                    "confidence": round(float(rec.get("confidence", 0.5)), 2),
                    "justification": rec.get("mathematical_justification", "")[:280] + ("..." if len(rec.get("mathematical_justification", "")) > 280 else ""),
                    "full_justification": rec.get("mathematical_justification", ""),
                    "risk_controls": rec.get("risk_controls", []),
                    "model": row.get("model_execution", {}).get("model", "gpt-6-astra")
                })
            except Exception:
                continue
    except Exception as e:
        logger.warning(f"Error reading live advisories in dashboard API: {e}")
    return advisories

def _format_dashboard_time(iso_str: Optional[str]) -> str:
    if not iso_str:
        return "--:--"
    try:
        if "T" in iso_str:
            t = iso_str.split("T")[1]
            return t[:5]
        parts = iso_str.split(" ")
        if len(parts) > 1:
            return parts[1][:5]
        return iso_str[:5]
    except Exception:
        return "--:--"

def _closed_trade_stats(cur: sqlite3.Cursor, table: str) -> Dict[str, Any]:
    """Counts of closed trades in signal_log or paper_trades. Ratios are None until they are defined."""
    cur.execute(f"""
        SELECT COUNT(*),
               COALESCE(SUM(status='CLOSED' AND pnl_usd > 0), 0),
               COALESCE(SUM(status='CLOSED' AND pnl_usd < 0), 0),
               COALESCE(SUM(CASE WHEN status='CLOSED' AND pnl_usd > 0 THEN pnl_usd END), 0.0),
               COALESCE(SUM(CASE WHEN status='CLOSED' AND pnl_usd < 0 THEN -pnl_usd END), 0.0)
        FROM {table}
    """)
    logged, wins, losses, gross_profit, gross_loss = cur.fetchone()
    closed = wins + losses
    payoff = (gross_profit / wins) / (gross_loss / losses) if wins and losses else None
    return {
        "total_logged": logged,
        "total_closed": closed,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(wins / closed * 100.0, 1) if closed else None,
        "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss > 0 else None,
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "net_pnl": round(gross_profit - gross_loss, 2),
        "payoff_ratio": round(payoff, 2) if payoff is not None else None,
    }

def _fetch_live_stats(db_path: str) -> Dict[str, Any]:
    """Trade statistics of the signal log and the paper account. A table that cannot be read gives nulls."""
    fields = ("total_logged", "total_closed", "wins", "losses", "win_rate_pct", "profit_factor",
              "gross_profit", "gross_loss", "net_pnl", "payoff_ratio")
    stats = {table: dict.fromkeys(fields) for table in ("signal_log", "paper_trades")}
    if os.path.exists(db_path):
        with sqlite3.connect(db_path, timeout=5.0) as conn:
            for table in stats:
                try:
                    stats[table] = _closed_trade_stats(conn.cursor(), table)
                except sqlite3.Error as e:
                    logger.warning(f"Error reading {table} stats: {e}")
    return {**stats["signal_log"], "paper_portfolio": stats["paper_trades"]}

def _fetch_equity_history() -> Dict[str, Any]:
    """Cumulative realized PnL over closed signals. Empty while no trade has been closed."""
    labels: List[str] = []
    values: List[float] = []
    db_path = resolve_db_path()
    if os.path.exists(db_path):
        try:
            with sqlite3.connect(db_path, timeout=5.0) as conn:
                rows = conn.execute("""
                    SELECT signal_time, pnl_usd FROM signal_log
                    WHERE status = 'CLOSED' AND pnl_usd IS NOT NULL
                    ORDER BY id ASC
                """).fetchall()
            total = 0.0
            for signal_time, pnl in rows:
                total += float(pnl)
                labels.append(str(signal_time)[5:16].replace("T", " "))
                values.append(round(total, 2))
        except sqlite3.Error as e:
            logger.warning(f"Error fetching equity history: {e}")
    return {"kind": "cumulative_realized_pnl_usd", "labels": labels, "data": values}

def _realized_drawdown_pct(balance: Optional[float], cumulative_pnl: List[float]) -> Optional[float]:
    """Fall of the realized balance from its highest point, in percent of that point."""
    if balance is None or not cumulative_pnl:
        return None
    peak_gain = max(0.0, max(cumulative_pnl))
    peak_balance = balance - cumulative_pnl[-1] + peak_gain
    return (peak_gain - cumulative_pnl[-1]) / peak_balance * 100.0 if peak_balance > 0 else None

@app.get("/quant-dashboard", response_class=HTMLResponse, tags=["Quant Dashboard"])
def serve_quant_dashboard():
    """Serves the Institutional Real-Time Quant Dashboard."""
    dashboard_path = os.path.join("public", "quant_dashboard.html")
    if os.path.exists(dashboard_path):
        return FileResponse(dashboard_path)
    return HTMLResponse("<h1>Quant Dashboard Loading...</h1>")

@app.get("/mobile", response_class=HTMLResponse, tags=["Mobile Client"])
@app.head("/mobile", response_class=HTMLResponse, tags=["Mobile Client"])
def serve_mobile_client():
    """Serves the MaBuy Mobile Client App (Astra Architecture)."""
    candidates = [
        "/root/mabuy2/public/mobile_client.html",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "public", "mobile_client.html")),
        os.path.abspath("public/mobile_client.html"),
        "public/mobile_client.html"
    ]
    for p in candidates:
        if os.path.exists(p):
            return FileResponse(p)
    return HTMLResponse("<h1>Mobile Client loading...</h1>")

@app.get("/api/v1/dashboard/state", tags=["Quant Dashboard"])
def get_dashboard_state():
    """Returns live consolidated quantitative metrics, open positions, win rate, profit factor, and audited signals."""
    signals_data = []
    db_path = resolve_db_path()
    
    try:
        if os.path.exists(db_path):
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("""
                SELECT signal_time, symbol, direction, confidence, entry_price, exit_price, pnl_usd, status, signal_hash
                FROM signal_log
                ORDER BY id DESC
                LIMIT 25
            """)
            rows = cur.fetchall()
            for r in rows:
                pnl = r["pnl_usd"]
                pnl_str = f"+${pnl:.2f}" if pnl and pnl > 0 else (f"-${abs(pnl):.2f}" if pnl and pnl < 0 else ("$0.00" if pnl is not None else "-"))
                signals_data.append({
                    "time": _format_dashboard_time(r["signal_time"]),
                    "sym": r["symbol"],
                    "dir": r["direction"],
                    "conf": f"{r['confidence']*100:.1f}%" if r["confidence"] and r["confidence"] <= 1.0 else f"{r['confidence']:.1f}%",
                    "entry": f"${r['entry_price']:,.2f}" if r["entry_price"] else "-",
                    "exit": f"${r['exit_price']:,.2f}" if r["exit_price"] else "-",
                    "pnl": pnl_str,
                    "status": r["status"] or "CLOSED",
                    "hash": (r["signal_hash"][:8] + "..." + r["signal_hash"][-4:]) if r["signal_hash"] else "---"
                })
            conn.close()
    except Exception as e:
        logger.warning(f"Error querying dashboard state from SQLite: {e}")

    account = get_account_state(db_path)
    equity_hist = _fetch_equity_history()
    live_stats = _fetch_live_stats(db_path)
    drawdown = _realized_drawdown_pct(account["balance"], equity_hist["data"])

    return {
        "status": "success",
        "account_source": account["source"],
        "balance": account["balance"],
        "equity": account["equity"],
        "free_margin": account["free_margin"],
        "positions": account["positions"],
        "signals": signals_data,
        "engine": "MaBuy V5.2 Renaissance Titan",
        "daemon": get_daemon_status(),
        "risk_gates": get_risk_gates("BTC"),
        "advisories": _fetch_live_advisories(limit=8),
        "equity_history": equity_hist,
        "win_rate_pct": live_stats["win_rate_pct"],
        "profit_factor": live_stats["profit_factor"],
        "wins": live_stats["wins"],
        "losses": live_stats["losses"],
        "total_closed": live_stats["total_closed"],
        "total_logged": live_stats["total_logged"],
        "gross_profit": live_stats["gross_profit"],
        "gross_loss": live_stats["gross_loss"],
        "net_pnl": live_stats["net_pnl"],
        "payoff_ratio": live_stats["payoff_ratio"],
        "paper_stats": live_stats["paper_portfolio"],
        "drawdown": f"{drawdown:.2f}%" if drawdown is not None else None,
        "timestamp_epoch": time.time(),
        "server_time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    }


@app.get("/api/v1/dashboard/advisories", tags=["Quant Dashboard"])
def get_dashboard_advisories(limit: int = 25):
    """Returns historical Astra forensic research advisories."""
    return {
        "status": "success",
        "advisories": _fetch_live_advisories(limit=limit),
        "total_returned": len(_fetch_live_advisories(limit=limit))
    }

@app.get("/api/v1/dashboard/equity-curve", tags=["Quant Dashboard"])
def get_dashboard_equity_curve():
    """Returns historical equity curve points."""
    return {
        "status": "success",
        "equity_curve": _fetch_equity_history()
    }

@app.get("/maya-3d", response_class=HTMLResponse, tags=["3D Experience"])
@app.get("/maya", response_class=HTMLResponse, tags=["3D Experience"])
def get_maya_3d_experience():
    """Serves the surreal 3D WebGL experience featuring Maya and the Quant Citadel."""
    candidates = [
        "/root/mabuy2/public/maya_experience.html",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "public", "maya_experience.html")),
        os.path.abspath("public/maya_experience.html")
    ]
    for p in candidates:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Maya 3D Experience not found</h1>", status_code=404)


# --- MaBuy Mobile API Gateway (Astra Spec) ---
from src.presentation.api.mobile_gateway import mobile_router
app.include_router(mobile_router, prefix="/api/v1/mobile", tags=["Mobile Gateway"])
