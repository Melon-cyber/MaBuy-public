import unittest
from src.domain.entities.prediction import PredictionRequest
from src.domain.entities.tier import SubscriptionTier, TIER_CONFIGURATIONS
from src.infrastructure.ml.baseline_model import BaselineGBDTModelEngine
from src.infrastructure.ml.titan_model_decorator import TitanModelEngineDecorator


class TestOfflineModelEngines(unittest.TestCase):
    """The offline model library. The product does not use it."""

    def test_titan_decorator_over_baseline(self):
        engine = TitanModelEngineDecorator(BaselineGBDTModelEngine())
        result = engine.predict(
            PredictionRequest(user_id="u1", symbol="BTC", tier=SubscriptionTier.PRO), TIER_CONFIGURATIONS[SubscriptionTier.PRO]
        )

        self.assertEqual(result.symbol, "BTC")
        self.assertGreater(result.current_price, 0)
        self.assertIn(result.direction, ["BULLISH", "BEARISH", "NEUTRAL"])


if __name__ == "__main__":
    unittest.main()
