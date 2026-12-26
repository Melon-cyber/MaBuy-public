"""
Execution cost arithmetic: how far a fill was from the reference price, and what the same
order would have cost on another venue. Pure calculation, sends nothing to any exchange.
"""

from dataclasses import dataclass
from typing import Dict, Optional

BUY_SIDES = ("BUY", "BULLISH", "LONG")
SELL_SIDES = ("SELL", "BEARISH", "SHORT")


@dataclass(frozen=True)
class ExecutionShortfallRecord:
    symbol: str
    side: str
    arrival_price: float
    fill_price: float
    amount: float
    slippage_bps: float  # positive = the fill was worse than the reference
    slippage_usd: float
    fee_bps: float
    fee_usd: float
    implementation_shortfall_bps: float  # slippage + fee


@dataclass(frozen=True)
class ShadowVenueComparison:
    symbol: str
    side: str
    best_counterfactual_venue: str
    gross_savings_usd: float  # price improvement only
    net_savings_usd: float    # after the fee difference and the transfer cost
    verdict: str


class ExecutionShortfallBenchmarker:
    MAKER_FEE_BPS: Dict[str, float] = {"binance": 2.0, "bybit": 1.0, "okx": 2.0}
    TAKER_FEE_BPS: Dict[str, float] = {"binance": 5.0, "bybit": 5.5, "okx": 5.0}

    def __init__(self, transfer_friction_usd: float = 1.00):
        if transfer_friction_usd < 0:
            raise ValueError("transfer_friction_usd must be non-negative")
        self.transfer_friction_usd = float(transfer_friction_usd)

    @staticmethod
    def _side_sign(side: str) -> float:
        """+1 for a buy order (a higher fill is worse), -1 for a sell order."""
        clean = str(side or "").upper()
        if clean in BUY_SIDES:
            return 1.0
        if clean in SELL_SIDES:
            return -1.0
        raise ValueError(f"Unknown order side: {side!r}")

    @staticmethod
    def _positive(value: float, name: str) -> float:
        number = float(value)
        if not number > 0:
            raise ValueError(f"{name} must be positive, got {value!r}")
        return number

    def benchmark_execution(
        self,
        symbol: str,
        side: str,
        arrival_price: float,
        fill_price: float,
        amount: float,
        is_maker: bool = False,
    ) -> ExecutionShortfallRecord:
        """side is the side of the ORDER: closing a long is a SELL."""
        sign = self._side_sign(side)
        arrival = self._positive(arrival_price, "arrival_price")
        fill = self._positive(fill_price, "fill_price")
        qty = self._positive(amount, "amount")

        slippage_bps = sign * (fill - arrival) / arrival * 10_000.0
        fee_bps = (self.MAKER_FEE_BPS if is_maker else self.TAKER_FEE_BPS)["binance"]
        return ExecutionShortfallRecord(
            symbol=symbol,
            side="BUY" if sign > 0 else "SELL",
            arrival_price=arrival,
            fill_price=fill,
            amount=qty,
            slippage_bps=slippage_bps,
            slippage_usd=sign * (fill - arrival) * qty,
            fee_bps=fee_bps,
            fee_usd=fill * qty * fee_bps / 10_000.0,
            implementation_shortfall_bps=slippage_bps + fee_bps,
        )

    def evaluate_shadow_sor(
        self,
        symbol: str,
        side: str,
        amount: float,
        binance_fill_price: float,
        bybit_quote: Optional[float] = None,
        okx_quote: Optional[float] = None,
        is_maker: bool = False,
    ) -> ShadowVenueComparison:
        """Compares the Binance fill with the best net alternative among the supplied quotes."""
        sign = self._side_sign(side)
        fill = self._positive(binance_fill_price, "binance_fill_price")
        qty = self._positive(amount, "amount")
        fees = self.MAKER_FEE_BPS if is_maker else self.TAKER_FEE_BPS
        binance_fee_usd = fill * qty * fees["binance"] / 10_000.0

        candidates = []
        for venue, quote in (("bybit", bybit_quote), ("okx", okx_quote)):
            if quote is None or not float(quote) > 0:
                continue
            price = float(quote)
            gross = sign * (fill - price) * qty
            fee_difference = price * qty * fees[venue] / 10_000.0 - binance_fee_usd
            candidates.append((gross - fee_difference - self.transfer_friction_usd, gross, venue))
        if not candidates:
            raise ValueError("At least one alternative quote is required")

        net, gross, venue = max(candidates)
        return ShadowVenueComparison(
            symbol=symbol,
            side="BUY" if sign > 0 else "SELL",
            best_counterfactual_venue=venue,
            gross_savings_usd=gross,
            net_savings_usd=net,
            verdict=f"{venue} был бы дешевле" if net > 0 else "Binance не хуже",
        )
