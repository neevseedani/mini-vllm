import pytest
from fastapi.testclient import TestClient

from minivllm.server import create_app

pytestmark = pytest.mark.slow


def test_health_and_completion():
    app = create_app(model_name="tiny", device="cpu", mode="continuous")
    client = TestClient(app)
    assert client.get("/health").json()["ok"] is True
    resp = client.post(
        "/v1/completions",
        json={
            "model": "tiny",
            "prompt": "hi",
            "max_tokens": 4,
            "stream": False,
            "temperature": 0.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "choices" in body
    assert len(body["choices"][0]["text"]) >= 1
