"""The bot and the web page must give the same position size."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.domain.services.risk_plan import build_risk_plan

CORE = Path(__file__).resolve().parents[3] / "public" / "assistant-core.js"
CASES = [
    dict(deposit=1000, entry=100, stop=95, risk_percent=1, target=110),
    dict(deposit=250, entry=60000, stop=61000, risk_percent=2, target=57000),
    dict(deposit=5000, entry=150, stop=149.5, risk_percent=0.5, target=None),
    dict(deposit=1000, entry=100, stop=95, risk_percent=5, target=100.05),
]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("case", CASES)
def test_same_numbers_as_the_web_page(case):
    ours = build_risk_plan(**case)
    request = {
        "deposit": case["deposit"], "riskPercent": case["risk_percent"], "side": ours.side, "entry": case["entry"],
        "stop": case["stop"], "target": case["target"], "leverage": max(1, ours.min_leverage * 1.0001),
        "fee": 0.0005, "slippage": 0.0003, "symbol": "BTCUSDT", "rules": None,
    }
    script = f"{CORE.read_text(encoding='utf-8')}; console.log(JSON.stringify(MaBuyCore.plan({json.dumps(request)})))"
    page = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)

    assert page["ok"], page["errors"]
    for name, theirs in (
        ("quantity", "quantity"), ("notional", "notional"), ("loss", "loss"), ("costs", "costs"),
        ("break_even", "breakEven"), ("profit", "profit"), ("ratio", "ratio"), ("required_win_rate", "requiredWinRate"),
    ):
        expected = page[theirs]
        assert getattr(ours, name) == (expected if expected is None else pytest.approx(expected)), name


def test_stop_costs_no_more_than_the_chosen_risk():
    plan = build_risk_plan(deposit=1000, entry=100, stop=95, risk_percent=1)
    assert plan.loss == pytest.approx(10)
    assert plan.quantity * 5 < 10 < plan.quantity * 5 + plan.costs + 1e-9


@pytest.mark.parametrize("case, reason", [
    (dict(deposit=0, entry=100, stop=95), "not_positive"),
    (dict(deposit=1000, entry=float("nan"), stop=95), "not_positive"),
    (dict(deposit=1000, entry=100, stop=100), "stop_equals_entry"),
    (dict(deposit=1000, entry=100, stop=95, risk_percent=101), "risk_too_high"),
    (dict(deposit=1000, entry=100, stop=95, target=90), "target_on_the_wrong_side"),
    (dict(deposit=1000, entry=100, stop=99.9, risk_percent=100), "liquidation_before_stop"),
])
def test_impossible_plans_are_refused(case, reason):
    with pytest.raises(ValueError, match=reason):
        build_risk_plan(**case)
