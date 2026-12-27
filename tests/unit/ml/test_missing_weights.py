import tempfile
import unittest
from unittest.mock import patch

from src.domain.entities.prediction import PredictionRequest
from src.domain.entities.tier import TIER_CONFIGURATIONS, SubscriptionTier
from src.infrastructure.ml import baseline_model
from src.infrastructure.ml.baseline_model import BaselineGBDTModelEngine, ModelWeightsMissingError


class TestMissingWeights(unittest.TestCase):
    def test_no_weights_means_no_prediction(self):
        """A model fitted on random numbers used to answer here as if it had been trained."""
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(baseline_model.os.path, "dirname", return_value=folder):
            engine = BaselineGBDTModelEngine()
        self.assertIsNone(engine.model)
        tier = SubscriptionTier.PRO
        with self.assertRaises(ModelWeightsMissingError):
            engine.predict(PredictionRequest("test", "BTC", tier), TIER_CONFIGURATIONS[tier])


if __name__ == "__main__":
    unittest.main()
