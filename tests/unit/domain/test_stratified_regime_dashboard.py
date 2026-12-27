import pytest
from src.domain.services.stratified_regime_tracker import StratifiedRegimeQuotaTracker


class TestStratifiedRegimeDashboard:
    def test_stratified_regime_quota_math(self):
        tracker = StratifiedRegimeQuotaTracker()

        # 1. Initially unfulfilled
        readiness_empty = tracker.evaluate_live_readiness()
        assert readiness_empty["is_qualified_for_live_capital"] is False
        assert readiness_empty["total_trades"] == 0

        # 2. Record trades in BULL_TREND (20 trades: 15 wins, 5 losses)
        for i in range(15):
            tracker.record_shadow_trade("BULL_TREND", is_win=True, pnl_usd=10.0)
        for i in range(5):
            tracker.record_shadow_trade("BULL_TREND", is_win=False, pnl_usd=-4.0)

        # Record trades in SQUEEZE (25 trades: 20 wins, 5 losses)
        for i in range(20):
            tracker.record_shadow_trade("SQUEEZE", is_win=True, pnl_usd=8.0)
        for i in range(5):
            tracker.record_shadow_trade("SQUEEZE", is_win=False, pnl_usd=-3.0)

        eval_mid = tracker.evaluate_live_readiness()
        assert eval_mid["regimes_breakdown"]["BULL_TREND"]["trades_count"] == 20
        assert eval_mid["regimes_breakdown"]["BULL_TREND"]["is_quota_fulfilled"] is True
        assert eval_mid["regimes_breakdown"]["BULL_TREND"]["win_rate_pct"] == 75.0
        assert eval_mid["regimes_breakdown"]["SQUEEZE"]["is_quota_fulfilled"] is True
        assert eval_mid["is_qualified_for_live_capital"] is False # BEAR and VOLATILITY still 0
