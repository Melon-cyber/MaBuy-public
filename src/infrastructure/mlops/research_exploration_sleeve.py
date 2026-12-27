"""
Shadow observations for model research.

Records what the model said below the trading threshold and what the price did next, using
a stop, a target and a time limit. Nothing here opens a trade, and the results describe
hypothetical entries: they are data for study, not a track record.
"""

import json
import math
import os
import sqlite3
import time
from contextlib import closing
from threading import Lock
from typing import Any, Dict, Optional

ROUND_TRIP_COST: float = 0.0012  # same cost assumption as PaperTrader


class ResearchExplorationSleeve:
    TARGET_PCT: float = 0.035
    MIN_STOP_PCT: float = 0.018
    MAX_STOP_PCT: float = 0.032
    ATR_STOP_MULTIPLIER: float = 1.8
    MAX_HOLDING_SECONDS: float = 24 * 3600.0

    def __init__(self, db_path: str):
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._lock = Lock()
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS research_explorations (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    opened_at      REAL    NOT NULL,
                    symbol         TEXT    NOT NULL,
                    direction      TEXT    NOT NULL CHECK(direction IN ('BULLISH','BEARISH')),
                    confidence     REAL    NOT NULL,
                    entry_price    REAL    NOT NULL,
                    target_price   REAL    NOT NULL,
                    stop_price     REAL    NOT NULL,
                    market_regime  TEXT,
                    hurst_exponent REAL,
                    funding_rate   REAL,
                    ofi_score      REAL,
                    atr_pct        REAL,
                    model_version  TEXT,
                    features_json  TEXT    NOT NULL,
                    status         TEXT    NOT NULL DEFAULT 'OPEN'
                                           CHECK(status IN ('OPEN','TARGET','STOP','EXPIRED')),
                    closed_at      REAL,
                    exit_price     REAL,
                    net_return_pct REAL
                )
            """)
            # One open observation per symbol and direction: the scan runs every minute and
            # would otherwise store hundreds of copies of the same signal.
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_research_one_open
                ON research_explorations(symbol, direction) WHERE status = 'OPEN'
            """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def log_exploration_candidate(
        self,
        symbol: str,
        direction: str,
        confidence: float,
        current_price: float,
        features: Optional[Dict[str, Any]] = None,
        market_regime: Optional[str] = None,
        hurst_exponent: Optional[float] = None,
        funding_rate: Optional[float] = None,
        ofi_score: Optional[float] = None,
        atr_pct: Optional[float] = None,
        model_version: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Optional[int]:
        """Returns the new row id, or None when the same observation is already open."""
        side = str(direction or "").upper()
        price = float(current_price or 0.0)
        if side not in ("BULLISH", "BEARISH") or not math.isfinite(price) or price <= 0:
            return None

        stop_pct = max(self.MIN_STOP_PCT, min(self.MAX_STOP_PCT, self.ATR_STOP_MULTIPLIER * float(atr_pct or 0.0)))
        sign = 1.0 if side == "BULLISH" else -1.0
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO research_explorations
                    (opened_at, symbol, direction, confidence, entry_price, target_price, stop_price,
                     market_regime, hurst_exponent, funding_rate, ofi_score, atr_pct, model_version, features_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time() if now is None else now, symbol.upper(), side, float(confidence), price,
                    price * (1.0 + sign * self.TARGET_PCT), price * (1.0 - sign * stop_pct),
                    market_regime, hurst_exponent, funding_rate, ofi_score, atr_pct, model_version,
                    json.dumps(features or {}, ensure_ascii=False, default=str),
                ),
            )
            return int(cur.lastrowid) if cur.rowcount == 1 else None

    def update_open_explorations(self, prices: Dict[str, float], now: Optional[float] = None) -> int:
        """Closes observations that reached the target, the stop or the time limit. Returns how many."""
        ts = time.time() if now is None else now
        closed = 0
        with self._lock, closing(self._connect()) as conn, conn:
            for row in conn.execute("SELECT * FROM research_explorations WHERE status = 'OPEN'").fetchall():
                price = float(prices.get(row["symbol"]) or 0.0)
                if price <= 0:
                    continue
                sign = 1.0 if row["direction"] == "BULLISH" else -1.0
                if sign * (price - row["stop_price"]) <= 0:
                    status = "STOP"
                elif sign * (price - row["target_price"]) >= 0:
                    status = "TARGET"
                elif ts - row["opened_at"] >= self.MAX_HOLDING_SECONDS:
                    status = "EXPIRED"
                else:
                    continue
                net = sign * (price - row["entry_price"]) / row["entry_price"] - ROUND_TRIP_COST
                conn.execute(
                    "UPDATE research_explorations SET status=?, closed_at=?, exit_price=?, net_return_pct=? WHERE id=?",
                    (status, ts, price, net * 100.0, row["id"]),
                )
                closed += 1
        return closed

    def get_stats(self) -> Dict[str, Any]:
        """win_rate_pct is None until at least one observation has closed."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("""
                SELECT COUNT(*) AS total,
                       COALESCE(SUM(status != 'OPEN'), 0) AS closed,
                       COALESCE(SUM(net_return_pct > 0), 0) AS wins,
                       AVG(net_return_pct) AS mean_return
                FROM research_explorations
            """).fetchone()
        closed = int(row["closed"])
        return {
            "total_explorations": int(row["total"]),
            "open_explorations": int(row["total"]) - closed,
            "closed_explorations": closed,
            "winning_explorations": int(row["wins"]),
            "win_rate_pct": round(row["wins"] / closed * 100.0, 1) if closed else None,
            "mean_net_return_pct": row["mean_return"],
        }
