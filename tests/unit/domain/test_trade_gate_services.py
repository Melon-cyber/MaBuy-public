import time
import unittest

from src.domain.services.execution_shortfall_benchmarker import ExecutionShortfallBenchmarker
from src.domain.services.microstructure_ensemble import MicrostructureEnsembleEngine


class TestMicrostructureEnsemble(unittest.TestCase):
    def setUp(self):
        self.engine = MicrostructureEnsembleEngine()

    def _obi(self, score, age=0.0):
        return {"obi_score": score, "timestamp": time.time() - age}

    def test_without_data_confidence_is_unchanged(self):
        res = self.engine.evaluate("BTC", "BULLISH", 0.80)
        self.assertEqual(res.modulated_confidence, 0.80)
        self.assertFalse(res.is_vetoed)
        self.assertIn("НЕТ ДАННЫХ", res.summary_badge)

    def test_opposing_order_book_vetoes(self):
        self.assertTrue(self.engine.evaluate("BTC", "BULLISH", 0.80, obi_data=self._obi(-0.6)).is_vetoed)
        self.assertTrue(self.engine.evaluate("BTC", "BEARISH", 0.80, obi_data=self._obi(0.6)).is_vetoed)
        self.assertFalse(self.engine.evaluate("BTC", "BULLISH", 0.80, obi_data=self._obi(0.6)).is_vetoed)

    def test_never_raises_confidence_and_limits_the_penalty(self):
        support = self.engine.evaluate("BTC", "BULLISH", 0.80, obi_data=self._obi(1.0), cvd_5m=100.0)
        self.assertEqual(support.modulated_confidence, 0.80)
        against = self.engine.evaluate("BTC", "BULLISH", 0.80, obi_data=self._obi(-0.4), cvd_5m=-100.0)
        self.assertLess(against.modulated_confidence, 0.80)
        self.assertGreaterEqual(against.modulated_confidence, 0.75)

    def test_stale_data_is_ignored(self):
        res = self.engine.evaluate("BTC", "BULLISH", 0.80, obi_data=self._obi(-0.9, age=600))
        self.assertFalse(res.is_vetoed)
        self.assertIn("стакан", res.sources_missing)

    def test_liquidation_cascade_of_the_same_side_vetoes(self):
        spike = {"volume_5m_usd": 9e6, "is_capitulation_spike": True, "long_vol_5m": 8e6, "short_vol_5m": 1e6, "z_score": 4.0}
        self.assertTrue(self.engine.evaluate("BTC", "BULLISH", 0.80, liquidation_metrics=spike).is_vetoed)
        self.assertFalse(self.engine.evaluate("BTC", "BEARISH", 0.80, liquidation_metrics=spike).is_vetoed)

    def test_direction_is_required(self):
        with self.assertRaises(ValueError):
            self.engine.evaluate("BTC", "NEUTRAL", 0.80)


class TestExecutionShortfall(unittest.TestCase):
    def setUp(self):
        self.bench = ExecutionShortfallBenchmarker()

    def test_worse_fill_is_positive_for_both_sides(self):
        buy = self.bench.benchmark_execution("BTC", "BUY", arrival_price=100.0, fill_price=100.1, amount=2.0)
        sell = self.bench.benchmark_execution("BTC", "SELL", arrival_price=100.0, fill_price=99.9, amount=2.0)
        for record in (buy, sell):
            self.assertAlmostEqual(record.slippage_bps, 10.0, places=6)
            self.assertAlmostEqual(record.slippage_usd, 0.2, places=6)
            self.assertAlmostEqual(record.implementation_shortfall_bps, 15.0, places=6)

    def test_transfer_cost_can_cancel_a_better_quote(self):
        small = self.bench.evaluate_shadow_sor("BTC", "BUY", amount=1.0, binance_fill_price=100.0, okx_quote=99.5)
        self.assertGreater(small.gross_savings_usd, 0.0)
        self.assertLess(small.net_savings_usd, 0.0)
        large = self.bench.evaluate_shadow_sor("BTC", "BUY", amount=100.0, binance_fill_price=100.0, okx_quote=99.5)
        self.assertEqual(large.best_counterfactual_venue, "okx")
        self.assertGreater(large.net_savings_usd, 0.0)

    def test_bad_input_is_rejected(self):
        with self.assertRaises(ValueError):
            self.bench.benchmark_execution("BTC", "BUY", arrival_price=0.0, fill_price=100.0, amount=1.0)
        with self.assertRaises(ValueError):
            self.bench.evaluate_shadow_sor("BTC", "BUY", amount=1.0, binance_fill_price=100.0)


if __name__ == "__main__":
    unittest.main()
