#!/usr/bin/env python3
"""Send real requests to a model server on localhost:8080. Standard library and Pillow only."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request

from PIL import Image

URL = "http://127.0.0.1:8080"
START_TIMEOUT_S = 180


def send(path: str, body: bytes | None = None, content_type: str = "application/json"):
    request = urllib.request.Request(URL + path, body, {"Content-Type": content_type})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def wait_until_ready() -> None:
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            if send("/ping")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    raise SystemExit(f"/ping did not answer within {START_TIMEOUT_S} s")


def expect(condition: bool, detail: object) -> None:
    if not condition:
        raise SystemExit(f"server smoke test failed: {detail}")


def main() -> None:
    wait_until_ready()
    buffer = io.BytesIO()
    Image.new("RGB", (224, 224), (90, 120, 60)).save(buffer, format="PNG")
    picture = buffer.getvalue()

    as_json = json.dumps({"image_b64": base64.b64encode(picture).decode()}).encode()
    for body, content_type in (
        (as_json, "application/json"),
        (picture, "application/octet-stream"),
    ):
        status, answer = send("/invocations", body, content_type)
        expect(status == 200, (content_type, status, answer[:300]))
        expect("therapy_feedback" in json.loads(answer), "not a model response")

    status, answer = send("/invocations", b"{not json")
    expect(status == 400, (status, answer[:300]))
    print("server smoke test passed")


if __name__ == "__main__":
    main()
