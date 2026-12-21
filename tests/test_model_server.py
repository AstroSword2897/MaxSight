"""The endpoint container's HTTP server: GET /ping and POST /invocations."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("flask")

from ml.infra import serve  # noqa: E402
from ml.middleware.error_sanitizer import ModelInferenceError, ModelLoadError  # noqa: E402


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "model_fn", lambda model_dir: {"model": None, "dir": model_dir})
    monkeypatch.setattr(serve, "predict_fn", lambda data, pack: {"echo": data, "dir": pack["dir"]})
    return serve.create_app(str(tmp_path)).test_client()


def test_ping_answers_once_the_model_is_loaded(client):
    assert client.get("/ping").status_code == 200


def test_server_does_not_start_without_a_model(tmp_path):
    with pytest.raises(ModelLoadError):
        serve.create_app(str(tmp_path))


def test_model_folder_defaults_to_the_sagemaker_path(monkeypatch):
    seen = []
    monkeypatch.delenv("SM_MODEL_DIR", raising=False)
    monkeypatch.setattr(serve, "model_fn", lambda model_dir: seen.append(model_dir) or {})

    serve.create_app()

    assert seen == ["/opt/ml/model"]


def test_invocation_returns_the_prediction(client, tmp_path):
    response = client.post("/invocations", json={"image_b64": "aGk="})

    assert response.status_code == 200
    assert response.content_type == "application/json"
    assert response.get_json() == {"echo": {"image_b64": "aGk="}, "dir": str(tmp_path)}


@pytest.mark.parametrize(
    ("body", "content_type"),
    [(b"{not json", "application/json"), (b"[1]", "application/json"), (b"x", "text/plain")],
)
def test_bad_requests_are_client_errors(client, body, content_type):
    response = client.post("/invocations", data=body, content_type=content_type)

    assert response.status_code == 400
    assert response.get_json()["error_id"]


@pytest.mark.parametrize("content_type", ["application/json; charset=utf-8", "Application/JSON"])
def test_content_type_parameters_and_case_are_ignored(client, content_type):
    assert client.post("/invocations", data=b"{}", content_type=content_type).status_code == 200


@pytest.mark.parametrize("error", [ModelInferenceError("secret /opt/path"), KeyError("secret")])
def test_failures_do_not_leak_details(monkeypatch, client, error):
    def fail(data, pack):
        raise error

    monkeypatch.setattr(serve, "predict_fn", fail)

    response = client.post("/invocations", json={})

    assert response.status_code == 500
    assert "secret" not in json.dumps(response.get_json())


def test_oversized_bodies_are_refused(monkeypatch, client):
    client.application.config["MAX_CONTENT_LENGTH"] = 10

    assert (
        client.post("/invocations", data=b"x" * 11, content_type="application/json").status_code
        == 413
    )
