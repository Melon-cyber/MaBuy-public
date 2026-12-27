import unittest

from src.domain.services.portfolio_auditor import PortfolioRiskAuditorService


class TestPortfolioAuditor(unittest.TestCase):
    def setUp(self):
        self.auditor = PortfolioRiskAuditorService

    def test_portfolio_auditor_covariance_and_var(self):
        """Verifies correlation-aware risk audit, VaR (95%) and diversification score."""
        classic = self.auditor.PRESETS["classic"]
        degen = self.auditor.PRESETS["degen"]
        balanced = self.auditor.PRESETS["balanced"]

        res_classic = self.auditor.audit_portfolio(classic, lang="ru")
        res_degen = self.auditor.audit_portfolio(degen, lang="ru")
        res_balanced = self.auditor.audit_portfolio(balanced, lang="ru")

        # Basic validity checks
        for res in (res_classic, res_degen, res_balanced):
            self.assertIn("portfolio_volatility_pct", res)
            self.assertIn("annual_volatility_pct", res)
            self.assertIn("diversification_score", res)
            self.assertIn("var_95_usd_per_100", res)
            self.assertIn("advice", res)
            self.assertGreater(res["diversification_score"], 0)
            self.assertLessEqual(res["diversification_score"], 100)

        # Degen (SOL, NEAR, TON) must have higher volatility than Balanced (BTC, ETH, SOL, USDT)
        self.assertGreater(res_degen["portfolio_volatility_pct"], res_balanced["portfolio_volatility_pct"])
        self.assertGreater(res_degen["var_95_usd_per_100"], res_balanced["var_95_usd_per_100"])

    def test_weight_normalization_and_edge_cases(self):
        """Verifies arbitrary weight sums (e.g. 150%) normalize to 100% strictly."""
        # Non-normalized input: 50 + 50 + 50 = 150
        raw_alloc = {"BTC": 50.0, "ETH": 50.0, "SOL": 50.0}
        res = self.auditor.audit_portfolio(raw_alloc, lang="ru")
        
        sum_weights = sum(res["weights"].values())
        self.assertAlmostEqual(sum_weights, 1.0, places=5)
        self.assertAlmostEqual(res["weights"]["BTC"], 1.0 / 3.0, places=4)

        # Single coin 100% BTC
        single_alloc = {"BTC": 100.0}
        res_single = self.auditor.audit_portfolio(single_alloc, lang="ru")
        self.assertEqual(res_single["weights"]["BTC"], 1.0)
        self.assertIn("Критическая концентрация", res_single["advice"])

        # Empty dictionary fallback
        res_empty = self.auditor.audit_portfolio({}, lang="ru")
        self.assertIn("BTC", res_empty["weights"])

if __name__ == "__main__":
    unittest.main()
