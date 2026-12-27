"""
The switch that keeps real orders off, and the check that a position really has a stop.
Every exchange here is a mock: nothing is sent anywhere.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

from src.domain.services.hurst_regime_service import HurstAnalysisResult
from src.infrastructure.execution import binance_trader
from src.infrastructure.execution.binance_trader import BinanceAutoTrader, is_protective_stop, real_trading_enabled
from src.infrastructure.execution.smart_order_router import BinanceVenueAdapter


def _environment(**values):
    env = {k: v for k, v in os.environ.items() if k not in ("REAL_TRADING_ENABLED", "REAL_AUTOTRADE_PAUSED")}
    return patch.dict(os.environ, {**env, **values}, clear=True)


class TestRealTradingSwitch(unittest.TestCase):
    def test_only_an_explicit_yes_enables_it(self):
        with _environment():
            self.assertFalse(real_trading_enabled())
        for value, expected in (("false", False), ("", False), ("0", False), ("off", False), ("True", True), ("1", True)):
            with self.subTest(value=value), _environment(REAL_TRADING_ENABLED=value):
                self.assertEqual(real_trading_enabled(), expected)

    def test_trade_never_reaches_the_exchange_when_off(self):
        trader = BinanceAutoTrader(api_key="k", api_secret="s")
        for values in ({}, {"REAL_TRADING_ENABLED": "false"}, {"REAL_TRADING_ENABLED": "true", "REAL_AUTOTRADE_PAUSED": "true"}):
            with self.subTest(values=values), _environment(**values), \
                    patch.object(trader, "_create_isolated_session") as session:
                self.assertIsNone(trader.execute_trade(symbol="BTC", direction="BUY"))
                session.assert_not_called()

    def test_router_does_not_use_binance_when_off(self):
        keys = {"BINANCE_API_KEY": "k", "BINANCE_API_SECRET": "s"}
        with _environment(**keys):
            self.assertFalse(BinanceVenueAdapter(BinanceAutoTrader(api_key="k", api_secret="s")).is_configured())


class TestProtectiveStop(unittest.TestCase):
    def test_take_profit_is_not_a_stop(self):
        algo = {"algoType": "CONDITIONAL", "side": "SELL", "triggerPrice": "110"}
        self.assertTrue(is_protective_stop({**algo, "orderType": "STOP_MARKET"}, "sell"))
        self.assertFalse(is_protective_stop({**algo, "orderType": "TAKE_PROFIT_MARKET"}, "sell"))
        self.assertFalse(is_protective_stop(algo, "sell"))

    def test_raw_exchange_type_wins_over_the_ccxt_type(self):
        self.assertTrue(is_protective_stop({"type": "market", "side": "sell", "info": {"type": "STOP_MARKET"}}, "sell"))
        self.assertFalse(is_protective_stop({"type": "market", "side": "sell", "info": {"type": "TAKE_PROFIT_MARKET"}}, "sell"))

    def test_stop_on_the_wrong_side_does_not_count(self):
        self.assertFalse(is_protective_stop({"orderType": "STOP_MARKET", "side": "BUY"}, "sell"))


class TestNakedPosition(unittest.TestCase):
    def setUp(self):
        binance_trader.ACTIVE_STOP_PRICES.clear()
        binance_trader.TRAILING_STATES.clear()
        self.exchange = MagicMock()
        self.exchange.fetch_positions.return_value = [{
            "symbol": "BTC/USDT:USDT", "side": "long", "contracts": 0.01, "entryPrice": 60000.0, "markPrice": 60010.0,
            "info": {"positionAmt": "0.01", "entryPrice": "60000.0", "markPrice": "60010.0"},
        }]
        self.exchange.fetch_open_orders.return_value = []
        self.exchange.price_to_precision.side_effect = lambda s, p: f"{float(p):.2f}"
        self.exchange.create_order.return_value = {"id": "new_stop"}

    def _manage(self, orders, **kwargs):
        self.exchange.fapiPrivateGetOpenAlgoOrders.return_value = orders
        trader = BinanceAutoTrader(api_key="k", api_secret="s")
        with patch.object(trader, "_create_isolated_session", return_value=self.exchange):
            trader.manage_open_positions(**kwargs)
        return [c for c in self.exchange.create_order.call_args_list if "STOP" in str(c).upper()]

    def test_position_with_only_a_take_profit_gets_a_stop(self):
        take_profit = {"algoId": 1, "algoType": "CONDITIONAL", "orderType": "TAKE_PROFIT_MARKET", "side": "SELL", "triggerPrice": "62000"}
        self.assertTrue(self._manage([take_profit]))

    def test_position_with_a_stop_is_left_alone(self):
        stop = {"algoId": 2, "algoType": "CONDITIONAL", "orderType": "STOP_MARKET", "side": "SELL", "triggerPrice": "58920"}
        self.assertFalse(self._manage({"orders": [stop]}))

    def test_accepts_what_the_daemon_passes(self):
        hurst = MagicMock(spec=HurstAnalysisResult, hurst_exponent=0.61)
        self._manage([], hurst_values={"BTC": hurst}, current_atrs={"BTC": 0.01})


if __name__ == "__main__":
    unittest.main()
