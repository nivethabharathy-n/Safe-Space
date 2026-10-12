from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

client = TestClient(app)
URL = "/api/v1/analyze/message"


def test_health():
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_empty_message_rejected():
    r = client.post(URL, json={"text": ""})
    assert r.status_code == 422
    assert r.json()["status"] == "error"


def test_whitespace_message_rejected():
    assert client.post(URL, json={"text": "    "}).status_code == 422


def test_missing_text_rejected():
    assert client.post(URL, json={}).status_code == 422


def test_too_long_message_rejected():
    long_text = "a" * (settings.MAX_MESSAGE_CHARS + 1)
    assert client.post(URL, json={"text": long_text}).status_code == 422


def test_validation_error_does_not_echo_input():
    secret = "x" * (settings.MAX_MESSAGE_CHARS + 1)
    r = client.post(URL, json={"text": secret})
    assert secret not in r.text


def test_valid_message_reaches_model_stage():
    r = client.post(URL, json={"text": "Hello there"})
    assert r.status_code == 503
    assert r.json()["status"] == "model_not_ready"