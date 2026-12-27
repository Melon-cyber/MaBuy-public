"""The API shows measured values or null. It never fills a gap with an example number."""

import json
import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.presentation.api import account_state
from src.presentation.api import main as api_main
from src.presentation.api.main import app

TOKEN = "unit-test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
SECRET_NAMES = ("REAL_TRADING_ENABLED", "BINANCE_API_KEY", "BINANCE_API_SECRET", "BINANCE_SECRET_KEY")


class HonestDataCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        env = {k: v for k, v in os.environ.items() if k not in SECRET_NAMES}
        db_path = os.path.join(self.folder, "missing.db")
        for patcher in (
            patch.dict(os.environ, {**env, "MABUY_MOBILE_AUTH_TOKEN": TOKEN}, clear=True),
            patch.object(account_state, "BASE_DIR", self.folder),
            patch.object(account_state, "resolve_db_path", return_value=db_path),
            patch.object(api_main, "resolve_db_path", return_value=db_path),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        account_state.clear_cache()
        self.addCleanup(account_state.clear_cache)
        self.client = TestClient(app)


class TestWithoutData(HonestDataCase):
    def test_dashboard_has_no_numbers_without_an_account(self):
        data = self.client.get("/api/v1/dashboard/state").json()
        self.assertEqual(data["account_source"], "NO_DATA")
        self.assertEqual((data["positions"], data["signals"]), ([], []))
        for name in ("balance", "equity", "free_margin", "win_rate_pct", "profit_factor", "drawdown"):
            self.assertIsNone(data[name], name)
        self.assertFalse(data["daemon"]["alive"])

    def test_mobile_app_has_no_numbers_without_an_account(self):
        data = self.client.get("/api/v1/mobile/dashboard", headers=HEADERS).json()
        self.assertIsNone(data["equity_usd"])
        self.assertIsNone(data["balance_usd"])
        self.assertIsNone(data["pnl"]["win_rate_pct"])
        self.assertEqual(self.client.get("/api/v1/mobile/positions", headers=HEADERS).json()["positions"], [])

    def test_gates_are_active_only_while_the_daemon_runs(self):
        os.makedirs(os.path.join(self.folder, "logs"))
        active = {}
        for name, age in (("fresh", 0), ("stale", 3600)):
            with open(os.path.join(self.folder, "logs", "daemon_heartbeat.json"), "w", encoding="utf-8") as handle:
                json.dump({"timestamp": time.time() - age, "mode": "PAPER", "model_ready": True}, handle)
            active[name] = self.client.get("/api/v1/mobile/gateways", headers=HEADERS).json()["total_active"]
        self.assertGreater(active["fresh"], 0)
        self.assertEqual(active["stale"], 0)


class TestPortfolioEndpoints(HonestDataCase):
    def test_valid_requests_do_not_fail(self):
        for url in (
            "/api/v1/mainvest/dca-simulate?symbol=BTC",
            "/api/v1/mainvest/dca-simulate?symbol=ETHUSDT&weekly_usd=10&years=1",
            "/api/v1/mainvest/stress-test",
            "/api/v1/mainvest/stress-test?assets=BTCUSDT:0.6,ETHUSDT:0.4",
        ):
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["status"], "success")


class TestKillSwitch(HonestDataCase):
    BODY = {"scope": "ALL", "action": "CANCEL_ORDERS_AND_CLOSE_POSITIONS", "confirmation_code": "KILL-MABUY"}

    def _press(self, exchange=None):
        keys = {"BINANCE_API_KEY": "k", "BINANCE_API_SECRET": "s"} if exchange else {}
        with patch.dict(os.environ, keys), patch("ccxt.binanceusdm", return_value=exchange):
            return self.client.post("/api/v1/mobile/emergency/kill", json=self.BODY, headers=HEADERS).json()

    @staticmethod
    def _exchange():
        exchange = MagicMock()
        exchange.fetch_positions.return_value = [
            {"symbol": "BTC/USDT:USDT", "info": {"positionAmt": "0.01"}},
            {"symbol": "ETH/USDT:USDT", "info": {"positionAmt": "-0.5"}},
        ]
        exchange.cancel_all_orders.return_value = []
        return exchange

    def test_says_so_when_there_is_no_account(self):
        data = self._press()
        self.assertEqual(data["closed_positions_count"], 0)
        self.assertIn("нет ключей", data["message"])

    def test_closes_both_sides_and_cancels_stops(self):
        exchange = self._exchange()
        data = self._press(exchange)
        self.assertEqual((data["status"], data["closed_positions_count"]), ("ACCEPTED", 2))
        self.assertEqual([c.kwargs["side"] for c in exchange.create_order.call_args_list], ["sell", "buy"])
        self.assertTrue(all(c.kwargs["params"] == {"reduceOnly": True} for c in exchange.create_order.call_args_list))
        exchange.fapiPrivateDeleteAlgoOpenOrders.assert_any_call({"symbol": "BTCUSDT"})

    def test_position_that_failed_to_close_keeps_its_stop(self):
        exchange = self._exchange()

        def create_order(symbol, **_):
            if symbol.startswith("BTC"):
                raise RuntimeError("rejected")

        exchange.create_order.side_effect = create_order
        data = self._press(exchange)
        self.assertEqual((data["status"], data["closed_positions_count"]), ("PARTIAL_FAILURE", 1))
        self.assertIn("ВЫПОЛНЕНО НЕ ВСЁ", data["message"])
        cancelled = [c.args[0]["symbol"] for c in exchange.fapiPrivateDeleteAlgoOpenOrders.call_args_list]
        self.assertNotIn("BTCUSDT", cancelled)
        self.assertIn("ETHUSDT", cancelled)


if __name__ == "__main__":
    unittest.main()
