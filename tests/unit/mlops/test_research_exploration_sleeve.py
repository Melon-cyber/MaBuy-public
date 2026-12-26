import os
import tempfile
import unittest

from src.infrastructure.mlops.research_exploration_sleeve import ResearchExplorationSleeve


class TestResearchExplorationSleeve(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.sleeve = ResearchExplorationSleeve(os.path.join(folder.name, "research.db"))

    def _log(self, symbol="BTC", direction="BULLISH", now=0.0):
        return self.sleeve.log_exploration_candidate(symbol, direction, 0.6, 100.0, now=now)

    def test_same_signal_is_stored_once(self):
        self.assertIsNotNone(self._log())
        self.assertIsNone(self._log())
        self.assertIsNotNone(self._log(direction="BEARISH"))
        self.assertIsNone(self._log(symbol="ETH", direction="NEUTRAL"))

    def test_target_stop_and_time_limit(self):
        self._log("BTC")
        self._log("ETH")
        self._log("SOL")
        self.assertEqual(self.sleeve.update_open_explorations({"BTC": 104.0, "ETH": 97.0, "SOL": 100.5}, now=60.0), 2)
        self.assertEqual(self.sleeve.update_open_explorations({"SOL": 100.5}, now=25 * 3600.0), 1)
        stats = self.sleeve.get_stats()
        self.assertEqual((stats["closed_explorations"], stats["winning_explorations"]), (3, 2))

    def test_no_win_rate_before_the_first_result(self):
        self._log()
        self.assertIsNone(self.sleeve.get_stats()["win_rate_pct"])

    def test_small_gain_below_costs_is_not_a_win(self):
        self._log()
        self.sleeve.update_open_explorations({"BTC": 100.05}, now=25 * 3600.0)
        self.assertEqual(self.sleeve.get_stats()["winning_explorations"], 0)


if __name__ == "__main__":
    unittest.main()
