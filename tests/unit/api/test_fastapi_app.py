import pytest
from fastapi.testclient import TestClient

from src.presentation.api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@pytest.mark.parametrize("path", ["/", "/app", "/mainvest"])
def test_assistant_is_the_home_page(path):
    response = client.get(path)
    assert response.status_code == 200
    assert "Помощник не предсказывает цену" in response.text


def test_assistant_calculations_are_served():
    script = client.get("/assistant-core.js")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert client.get("/fonts/onest-cyrillic.woff2").status_code == 200


@pytest.mark.parametrize("path", ["/habits", "/mobile", "/maya"])
def test_kept_pages_open(path):
    assert client.get(path).status_code == 200


def test_no_route_gives_forecasts_or_trades():
    removed = (
        "prediction", "signal", "forecast", "mainvest/", "mlops", "leaderboard", "stats/summary", "dashboard",
        "positions", "emergency", "copilot", "risk-matrix", "gate", "stream", "maia", "calculator",
    )
    paths = [route.path for route in app.routes if hasattr(route, "path")]
    assert "/api/v1/habits" in paths
    assert [path for path in paths if any(word in path for word in removed)] == []
