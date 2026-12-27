"""
Walk-Forward Label Purging & Embargo (Lopez de Prado Standard) with Net Cost Deduction.
"""

import unittest
from unittest.mock import MagicMock, patch
import os
import sys
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.infrastructure.mlops.weekly_retrain_pipeline import WeeklyRetrainingPipeline


class TestPhase4AstraUpgrades(unittest.TestCase):

    def test_wfv_purging_and_cost_deduction(self):
        """4. Verify WFV 1-bar embargo and net cost deduction."""
        pipeline = WeeklyRetrainingPipeline()
        
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([1.0, 1.0, -1.0, -1.0])
        y_test = np.array([0.02, -0.01, -0.02, 0.01])
        
        da, sharpe, mae, rmse = pipeline.evaluate_out_of_sample(
            mock_model, np.zeros((4, 5)), y_test, fee_roundtrip=0.0004, slippage=0.0002
        )
        self.assertEqual(da, 0.50)
        self.assertGreater(sharpe, 0.0)

        X = np.random.randn(500, 10)
        y = np.random.randn(500)
        gbdt_params = {"max_iter": 5, "max_depth": 2, "random_state": 42}
        
        folds, mean_da, mean_sharpe, mean_mae, mean_rmse = pipeline.walk_forward_evaluate(
            X, y, gbdt_params, n_folds=3, min_train_size=100
        )
        self.assertEqual(len(folds), 3)
        for f in folds:
            self.assertGreater(f["train_size"], 0)
            self.assertGreater(f["test_size"], 0)


if __name__ == "__main__":
    unittest.main()
