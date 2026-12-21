"""The simulator's error answers carry a reference id, never the text of an unexpected exception."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("flask")

from tools.simulation import web_simulator as sim  # noqa: E402
from tools.simulation.exceptions import SessionNotFoundError  # noqa: E402

DETAIL = "secret-detail /opt/private/model.pt"


def _fail(*args, **kwargs):
    raise RuntimeError(DETAIL)


@pytest.fixture
def client():
    return sim.app.test_client()


@pytest.mark.parametrize(
    ("method", "path", "target"),
    [
        ("post", "/api/init", "global_rate_limiter.check_rate_limit"),
        ("post", "/api/process", "global_rate_limiter.check_rate_limit"),
        ("post", "/api/session/abort", "require_session"),
        ("get", "/api/health", "get_health_status"),
        ("post", "/api/sample", "require_session"),
        ("get", "/api/metrics", "metrics.get_summary"),
    ],
)
def test_unexpected_errors_are_not_described_to_the_client(
    monkeypatch, client, method, path, target
):
    monkeypatch.setattr(f"{sim.__name__}.{target}", _fail)

    response = getattr(client, method)(path, json={}) if method == "post" else client.get(path)

    assert response.status_code == 500
    assert "secret-detail" not in response.get_data(as_text=True)
    assert response.get_json()["error_id"]


def test_errors_outside_a_route_handler_are_answered_the_same_way(monkeypatch, client):
    # /api/stats catches only ValueError, so this reaches the application's own 500 handler.
    monkeypatch.setattr(sim, "require_session", _fail)
    monkeypatch.setitem(sim.app.config, "PROPAGATE_EXCEPTIONS", False)

    response = client.get("/api/stats")

    assert response.status_code == 500
    assert "secret-detail" not in response.get_data(as_text=True)
    assert response.get_json()["error_id"]


def test_other_value_errors_are_not_described_to_the_client(monkeypatch, client):
    def broken():
        raise ValueError(DETAIL)

    monkeypatch.setattr(sim, "require_session", broken)

    response = client.get("/api/stats")

    assert response.status_code == 500
    assert "secret-detail" not in response.get_data(as_text=True)


def test_metrics_endpoint_answers(client):
    response = client.get("/api/metrics")

    assert response.status_code == 200
    assert "system_metrics" in response.get_json()


def test_validation_messages_still_reach_the_client(monkeypatch, client):
    def no_session():
        raise SessionNotFoundError("Session ID required")

    monkeypatch.setattr(sim, "require_session", no_session)

    response = client.get("/api/stats")

    assert (response.status_code, response.get_json()) == (400, {"error": "Session ID required"})
