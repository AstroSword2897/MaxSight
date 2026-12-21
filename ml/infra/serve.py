"""HTTP server for the SageMaker endpoint container: GET /ping and POST /invocations.

A thin layer over ml/infra/inference_handler.py. gunicorn starts it from infra/sagemaker/serve.
"""

from __future__ import annotations

import os

from flask import Flask, Response, jsonify, request
from werkzeug.exceptions import HTTPException

from ml.infra.inference_handler import input_fn, model_fn, output_fn, predict_fn
from ml.middleware.error_sanitizer import AppError, error_context, log_error, sanitize_error

DEFAULT_MODEL_DIR = "/opt/ml/model"
MAX_REQUEST_BYTES = 25 * 1024 * 1024  # SageMaker's limit for a real-time request


def create_app(model_dir: str | None = None) -> Flask:
    """Load the model, then serve it. A model that cannot load stops the server from starting."""
    model_pack = model_fn(model_dir or os.environ.get("SM_MODEL_DIR", DEFAULT_MODEL_DIR))
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES

    @app.get("/ping")
    def ping() -> Response:
        return Response(status=200)

    @app.post("/invocations")
    def invocations() -> Response:
        data = input_fn(request.get_data(), request.mimetype)
        return Response(output_fn(predict_fn(data, model_pack)), mimetype="application/json")

    @app.errorhandler(Exception)
    def failed(error: Exception):
        if isinstance(error, HTTPException):
            return jsonify({"error": error.name}), error.code
        with error_context():
            log_error(error, context={"stage": "invocations"})
            status = error.http_status if isinstance(error, AppError) else 500
            return jsonify(sanitize_error(error)), status

    return app
