def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["model_ready"] is True


def test_health_without_model(client_no_model):
    assert client_no_model.get("/health").json()["model_ready"] is False


def test_503_when_model_missing(client_no_model):
    r = client_no_model.post("/api/analyze", json={"text": "hello"})
    assert r.status_code == 503 and r.json()["detail"] == "model_not_ready"


def test_benign_message(client):
    r = client.post("/api/analyze", json={"text": "See you at lunch"})
    j = r.json()
    assert r.status_code == 200 and j["category"] == "non_harassing" and j["severity"] == "none"
    assert j["show_warning"] is False and j["guidance"]["steps"] == []


def test_threat_message_is_high_with_guidance(client):
    j = client.post("/api/analyze", json={"text": "I will kill you"}).json()
    assert j["category"] == "threat" and j["severity"] == "high" and j["show_warning"] is True
    assert any("emergency" in s.lower() for s in j["guidance"]["steps"])
    assert j["event_id"] >= 1


def test_each_category_has_a_severity_level(client):
    levels = {}
    for text in ["you idiot", "your kind is awful", "send nude pics", "I will kill you"]:
        j = client.post("/api/analyze", json={"text": text}).json()
        levels[j["category"]] = j["severity"]
    assert levels == {"insult": "low", "identity_abuse": "medium", "sexual": "medium", "threat": "high"}


def test_validation_rejects_empty_and_long_without_echo(client):
    secret = "   "
    r = client.post("/api/analyze", json={"text": secret})
    assert r.status_code == 422 and r.json()["error"] == "invalid_request"
    r = client.post("/api/analyze", json={"text": "x" * 5001})
    assert r.status_code == 422 and "xxxx" not in r.text
    r = client.post("/api/analyze", json={})
    assert r.status_code == 422


def test_conversation_context(client):
    msgs = [{"text": "hello"}, {"text": "you idiot"}, {"text": "you stupid idiot"},
            {"text": "your kind is awful"}, {"text": "I will kill you"}]
    j = client.post("/api/analyze-conversation", json={"messages": msgs}).json()
    c = j["context"]
    assert c["threat_after_abuse"] is True and c["sustained_pattern"] is True and c["escalation"] is True
    assert j["overall_severity"] == "high" and j["overall_score"] <= 100
    assert len(j["messages"]) == 5 and [m["index"] for m in j["messages"]] == [0, 1, 2, 3, 4]


def test_conversation_repetition_and_burst(client):
    msgs = [{"text": "you idiot", "sender": "a", "sent_at": 1000 + i * 60} for i in range(3)]
    c = client.post("/api/analyze-conversation", json={"messages": msgs}).json()["context"]
    assert c["repetition"] is True and c["burst"] is True


def test_conversation_limits(client):
    assert client.post("/api/analyze-conversation", json={"messages": []}).status_code == 422
    big = [{"text": "hi"}] * 201
    assert client.post("/api/analyze-conversation", json={"messages": big}).status_code == 422


def test_feedback_and_admin_stats(client):
    eid = client.post("/api/analyze", json={"text": "you idiot"}).json()["event_id"]
    assert client.post("/api/feedback", json={"event_id": eid, "is_correct": False,
                                              "suggested_category": "non_harassing"}).json() == {"status": "saved"}
    assert client.post("/api/feedback", json={"event_id": 9999, "is_correct": True}).status_code == 404
    assert client.get("/api/admin/stats").status_code == 401
    assert client.get("/api/admin/stats", headers={"X-Admin-Key": "wrong"}).status_code == 401
    s = client.get("/api/admin/stats", headers={"X-Admin-Key": "secret"}).json()
    assert s["total_events"] == 1 and s["by_category"] == {"insult": 1}
    assert s["feedback_count"] == 1 and s["feedback_agree_rate"] == 0.0
    assert s["suggested_corrections"] == {"non_harassing": 1}


def test_admin_disabled_without_key(settings):
    from fastapi.testclient import TestClient
    from app.main import create_app
    from tests.conftest import FakeClassifier
    settings.admin_api_key = ""
    with TestClient(create_app(settings, classifier=FakeClassifier())) as c:
        assert c.get("/api/admin/stats", headers={"X-Admin-Key": "x"}).status_code == 403


def test_no_message_text_is_stored(client, settings):
    import sqlite3
    client.post("/api/analyze", json={"text": "unique-secret-phrase idiot"})
    con = sqlite3.connect(str(settings.db_path))
    dump = " ".join(str(r) for t in ("events", "feedback") for r in con.execute(f"select * from {t}"))
    assert "unique-secret-phrase" not in dump


def test_admin_page_served(client):
    r = client.get("/admin")
    assert r.status_code == 200 and "Safe Space administration" in r.text


def test_home_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Show the message anyway" in r.text
