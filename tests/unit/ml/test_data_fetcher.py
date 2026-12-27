import os
import shutil
import unittest
from unittest.mock import patch
from src.infrastructure.data_fetchers.binance_fetcher import CryptoDataFetcher


class TestCryptoDataFetcher(unittest.TestCase):

    def setUp(self):
        self.test_cache_dir = ".test_data_cache"
        self.fetcher = CryptoDataFetcher(cache_dir=self.test_cache_dir)

    def tearDown(self):
        if os.path.exists(self.test_cache_dir):
            shutil.rmtree(self.test_cache_dir, ignore_errors=True)

    def test_fetch_ohlcv_shape_and_columns(self):
        df = self.fetcher.fetch_ohlcv(symbol="BTCUSDT", limit=100)
        self.assertEqual(len(df), 100)
        expected_cols = ["timestamp", "open", "high", "low", "close", "volume"]
        for col in expected_cols:
            self.assertIn(col, df.columns)

    def test_cache_creation(self):
        _ = self.fetcher.fetch_ohlcv(symbol="ETHUSDT", limit=50)
        cache_path = self.fetcher._get_cache_path("ETHUSDT", "1h")
        self.assertTrue(os.path.exists(cache_path))

    @staticmethod
    def _klines(symbol, timeframe, limit, end_time):
        return [[1_700_000_000_000 + i * 3_600_000, "1", "2", "0.5", str(i), "10"] for i in range(limit)]

    def test_small_request_does_not_shorten_the_cache(self):
        """The paper trader asks for 30 candles every few seconds; the model needs 150 of the same file."""
        with patch.object(self.fetcher, "_fetch_from_network", side_effect=self._klines) as network:
            self.assertEqual(len(self.fetcher.fetch_ohlcv("BTCUSDT", limit=30)), 30)
            df = self.fetcher.fetch_ohlcv("BTCUSDT", limit=150)
        self.assertEqual(len(df), 150)
        self.assertEqual(df["close"].nunique(), 150)
        self.assertEqual(network.call_count, 1)

    def test_cache_shorter_than_the_request_is_refetched(self):
        with patch.object(self.fetcher, "_fetch_from_network", side_effect=self._klines):
            self.fetcher.fetch_ohlcv("BTCUSDT", limit=30)
            self.assertEqual(len(self.fetcher.fetch_ohlcv("BTCUSDT", limit=900)), 900)

    def test_historical_slice_is_not_cached_as_current_data(self):
        with patch.object(self.fetcher, "_fetch_from_network", side_effect=self._klines):
            self.fetcher.fetch_ohlcv("BTCUSDT", limit=40, end_time=1_600_000_000_000)
        self.assertFalse(os.path.exists(self.fetcher._get_cache_path("BTCUSDT", "1h")))


if __name__ == "__main__":
    unittest.main()
