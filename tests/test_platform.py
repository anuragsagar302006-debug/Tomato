from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def create_team(rpm=60, budget=1000, blocked=None):
    response = client.post("/api/eval/team", json={
        "rpm": rpm, "budget_inr": budget,
        "blocked_topics": blocked or [],
    })
    assert response.status_code == 200
    return response.json()["api_key"]


def test_eval_contract_and_unknown_model():
    providers = client.get("/api/eval/providers")
    assert providers.status_code == 200
    names = providers.json()["providers"]
    assert {"openai", "anthropic", "mock"} == set(names)

    key = create_team()
    response = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}",
                 "X-Tomato-Chaos": "fail-provider=openai"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]})
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"]


def test_streaming_and_pii():
    key = create_team()
    response = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}",
                 "X-Tomato-Chaos": "fail-provider=anthropic"},
        json={"model": "unknown-model",
              "messages": [{"role": "user", "content": "email a@b.com phone 9876543210"}],
              "stream": True})
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]


def test_blocked_topic_and_rate_limit():
    key = create_team(rpm=1, blocked=["casino"])
    blocked = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "casino bonus"}]})
    assert blocked.status_code == 400

    allowed = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "refund status"}]})
    assert allowed.status_code == 200
    limited = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "other request"}]})
    assert limited.status_code == 429


def test_tools_and_dashboard():
    key = create_team()
    response = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "auto",
              "messages": [{"role": "user", "content": "look up order"}],
              "tools": [{"type": "function", "function": {"name": "get_order",
                        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}]})
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["tool_calls"]
    assert client.get("/api/dashboard").status_code == 200
