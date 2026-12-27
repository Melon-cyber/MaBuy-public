"""
Microstructure gate for a proposed trade.

Combines the order book, trade flow, derivatives positioning and liquidations into one
decision. The weights and the penalty are engineering defaults, NOT calibrated on data,
so the gate is deliberately one-sided: it can veto a trade or lower its confidence, but it
never raises confidence. Missing or stale inputs are skipped and named in the result.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

LONG_DIRECTIONS = ("BULLISH", "LONG", "BUY")
SHORT_DIRECTIONS = ("BEARISH", "SHORT", "SELL")


@dataclass(frozen=True)
class MicrostructureEnsembleResult:
    symbol: str
    direction: str
    raw_confidence: float
    modulated_confidence: float
    is_vetoed: bool
    veto_reason: Optional[str]
    alignment_score: float  # -1 = everything against the trade, +1 = everything for it
    sources_used: List[str] = field(default_factory=list)
    sources_missing: List[str] = field(default_factory=list)
    dvol: Optional[float] = None

    @property
    def summary_badge(self) -> str:
        if not self.sources_used:
            return "[НЕТ ДАННЫХ: уверенность не изменена]"
        parts = [f"поток {self.alignment_score:+.2f}", f"источники: {', '.join(self.sources_used)}"]
        if self.sources_missing:
            parts.append(f"нет данных: {', '.join(self.sources_missing)}")
        if self.dvol is not None:
            parts.append(f"DVOL {self.dvol:.1f}%")
        return "[" + " | ".join(parts) + "]"


class MicrostructureEnsembleEngine:
    # Same level at which LiveMicrostructureCollector vetoes an opposing direction.
    OBI_VETO_THRESHOLD: float = 0.45
    MAX_INPUT_AGE_SECONDS: float = 120.0
    MAX_CONFIDENCE_PENALTY: float = 0.05
    WEIGHTS: Dict[str, float] = {"стакан": 0.4, "тейкеры": 0.3, "CVD": 0.3}

    def evaluate(
        self,
        symbol: str,
        proposed_direction: str,
        raw_confidence: float,
        obi_data: Optional[Dict[str, Any]] = None,
        derivatives_data: Optional[Dict[str, Any]] = None,
        liquidation_metrics: Optional[Dict[str, Any]] = None,
        cvd_5m: Optional[float] = None,
        dvol_value: Optional[float] = None,
        dvol_timestamp: Optional[float] = None,
    ) -> MicrostructureEnsembleResult:
        """
        cvd_5m: signed trade flow; only its sign is used because its units differ by source.
        dvol_value: shown in the summary only, it does not affect the decision.
        """
        direction = str(proposed_direction or "").upper()
        if direction in LONG_DIRECTIONS:
            sign = 1.0
        elif direction in SHORT_DIRECTIONS:
            sign = -1.0
        else:
            raise ValueError(f"proposed_direction must be directional, got {proposed_direction!r}")

        now = time.time()
        scores: Dict[str, float] = {}
        missing: List[str] = []
        veto_reason: Optional[str] = None

        obi = self._number((obi_data or {}).get("obi_score")) if self._fresh(obi_data, now) else None
        if obi is None:
            missing.append("стакан")
        else:
            scores["стакан"] = sign * self._clip(obi)
            if sign * obi <= -self.OBI_VETO_THRESHOLD:
                veto_reason = f"Стакан против сделки: дисбаланс {obi:+.2f}"

        derivatives = derivatives_data if self._fresh(derivatives_data, now) else None
        if derivatives is not None and not derivatives.get("is_live_binance", True):
            derivatives = None
        taker_ratio = self._number((derivatives or {}).get("taker_buy_sell_ratio"))
        if taker_ratio is None or taker_ratio < 0:
            missing.append("тейкеры")
        else:
            # buy/sell ratio r -> (buy - sell) / (buy + sell)
            scores["тейкеры"] = sign * (taker_ratio - 1.0) / (taker_ratio + 1.0)
        squeeze_risk = (derivatives or {}).get("bias")
        if veto_reason is None and (
            (sign > 0 and squeeze_risk == "LONG_SQUEEZE_RISK")
            or (sign < 0 and squeeze_risk == "SHORT_SQUEEZE_RISK")
        ):
            veto_reason = f"Позиции переполнены в сторону сделки: {squeeze_risk}"

        cvd = self._number(cvd_5m)
        if not cvd:
            missing.append("CVD")
        else:
            scores["CVD"] = sign * math.copysign(1.0, cvd)

        liquidated_sign, has_liquidations = self._liquidation_spike(liquidation_metrics)
        if not has_liquidations:
            missing.append("ликвидации")
        elif veto_reason is None and liquidated_sign == sign:
            side = "лонгов" if sign > 0 else "шортов"
            veto_reason = f"Каскад ликвидаций {side} (z={float(liquidation_metrics['z_score']):.1f})"

        total_weight = sum(self.WEIGHTS[name] for name in scores)
        alignment = sum(self.WEIGHTS[name] * value for name, value in scores.items()) / total_weight if total_weight else 0.0
        penalty = self.MAX_CONFIDENCE_PENALTY * max(0.0, -alignment)

        used = list(scores)
        if has_liquidations:
            used.append("ликвидации")

        dvol = self._number(dvol_value)
        if dvol is not None and dvol_timestamp is not None and now - float(dvol_timestamp) > 3600:
            dvol = None

        return MicrostructureEnsembleResult(
            symbol=str(symbol).upper(),
            direction="BULLISH" if sign > 0 else "BEARISH",
            raw_confidence=float(raw_confidence),
            modulated_confidence=max(0.0, float(raw_confidence) - penalty),
            is_vetoed=veto_reason is not None,
            veto_reason=veto_reason,
            alignment_score=round(alignment, 4),
            sources_used=used,
            sources_missing=missing,
            dvol=dvol,
        )

    @classmethod
    def _fresh(cls, payload: Optional[Dict[str, Any]], now: float) -> bool:
        if not payload:
            return False
        timestamp = cls._number(payload.get("timestamp"))
        return timestamp is not None and now - timestamp <= cls.MAX_INPUT_AGE_SECONDS

    @classmethod
    def _liquidation_spike(cls, metrics: Optional[Dict[str, Any]]) -> Tuple[float, bool]:
        """Returns (sign of the side being liquidated during a spike or 0, whether data exists)."""
        if not metrics or not metrics.get("volume_5m_usd"):
            return 0.0, False
        if not metrics.get("is_capitulation_spike"):
            return 0.0, True
        longs = float(metrics.get("long_vol_5m") or 0.0)
        shorts = float(metrics.get("short_vol_5m") or 0.0)
        if longs > shorts * 1.5:
            return 1.0, True
        if shorts > longs * 1.5:
            return -1.0, True
        return 0.0, True

    @staticmethod
    def _number(value: Any) -> Optional[float]:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @staticmethod
    def _clip(value: float) -> float:
        return max(-1.0, min(1.0, value))
