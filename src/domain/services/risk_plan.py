"""Position size from an entry, a stop and an acceptable loss. No market data and no forecasts.

The same arithmetic as plan() in public/assistant-core.js.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

TAKER_FEE = 0.0005          # one side, share of the position value
SLIPPAGE = 0.0003           # one side, always against the trader
MAINTENANCE_MARGIN = 0.01   # cautious value for small BTC, ETH and SOL positions
MAX_LEVERAGE = 125


@dataclass(frozen=True)
class RiskPlan:
    side: str
    deposit: float
    risk_percent: float
    entry: float
    stop: float
    target: Optional[float]
    quantity: float
    notional: float
    loss: float
    costs: float
    break_even: float
    min_leverage: float
    max_leverage: int
    profit: Optional[float] = None
    ratio: Optional[float] = None
    required_win_rate: Optional[float] = None
    warnings: List[str] = field(default_factory=list)


def _net(sign: int, entry_fill: float, exit_fill: float, fee: float) -> float:
    """Result of one coin: price move minus the fees of both sides."""
    return sign * (exit_fill - entry_fill) - fee * (entry_fill + exit_fill)


def build_risk_plan(
    deposit: float,
    entry: float,
    stop: float,
    risk_percent: float = 1.0,
    target: Optional[float] = None,
    fee: float = TAKER_FEE,
    slippage: float = SLIPPAGE,
) -> RiskPlan:
    """Raises ValueError with the reason code when no sensible position exists."""
    numbers = [deposit, entry, stop, risk_percent] + ([target] if target is not None else [])
    if not all(math.isfinite(n) and n > 0 for n in numbers):
        raise ValueError("not_positive")
    if risk_percent > 100:
        raise ValueError("risk_too_high")
    if entry == stop:
        raise ValueError("stop_equals_entry")
    sign = 1 if stop < entry else -1
    if target is not None and sign * (target - entry) <= 0:
        raise ValueError("target_on_the_wrong_side")

    entry_fill = entry * (1 + sign * slippage)
    stop_fill = stop * (1 - sign * slippage)
    loss_per_coin = -_net(sign, entry_fill, stop_fill, fee)
    loss = deposit * risk_percent / 100
    quantity = loss / loss_per_coin
    notional = quantity * entry_fill

    # The exchange must not close the position before the stop does.
    distance = sign * (entry_fill - stop) / entry_fill
    max_leverage = min(MAX_LEVERAGE, math.ceil(1 / (distance + MAINTENANCE_MARGIN)) - 1)
    min_leverage = notional / deposit
    if max_leverage < 1 or min_leverage > max_leverage:
        raise ValueError("liquidation_before_stop")

    if sign > 0:
        break_even = entry_fill * (1 + fee) / ((1 - fee) * (1 - slippage))
    else:
        break_even = entry_fill * (1 - fee) / ((1 + fee) * (1 + slippage))

    profit = ratio = required_win_rate = None
    warnings = []
    if target is not None:
        profit = quantity * _net(sign, entry_fill, target, fee)
        ratio = profit / loss
        if profit > 0:
            required_win_rate = 1 / (1 + ratio)
        else:
            warnings.append("target_too_close")
    costs = loss - quantity * abs(entry - stop)
    if risk_percent > 2:
        warnings.append("high_risk")
    if costs / loss > 0.25:
        warnings.append("high_costs")

    return RiskPlan(
        side="long" if sign > 0 else "short", deposit=deposit, risk_percent=risk_percent, entry=entry, stop=stop,
        target=target, quantity=quantity, notional=notional, loss=loss, costs=costs, break_even=break_even,
        min_leverage=min_leverage, max_leverage=max_leverage, profit=profit, ratio=ratio,
        required_win_rate=required_win_rate, warnings=warnings,
    )
