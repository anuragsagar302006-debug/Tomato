from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def create_team(rpm=60, budget=1000, blocked=None, token_budget=1000000):
    response = client.post("/api/eval/team", json={
        "rpm": rpm, "budget_inr": budget,
        "blocked_topics": blocked or [], "token_budget": token_budget,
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


def test_chat_errors_use_openai_error_envelope():
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert response.status_code == 401
    assert response.json()["error"]["type"] == "authentication_error"


def test_json_schema_output_gets_one_repair_attempt(monkeypatch):
    from app import main

    key = create_team()
    outputs = iter([
        '{"ok":"yes"}',
        '{"ok":true}',
    ])
    calls = []

    async def fake_call_provider(provider, messages, **kwargs):
        calls.append((provider, messages, kwargs))
        return {
            "content": next(outputs),
            "tool_calls": None,
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "provider": provider,
            "model": "test-model",
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "return a boolean"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "result",
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                },
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == '{"ok":true}'
    assert len(calls) == 2
    assert calls[1][2]["temperature"] == 0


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
    assert "data: [DONE]" in response.text
    assert '"object":"chat.completion.chunk"' in response.text
    from app import main
    from app.database import connect, lookup_team_by_key

    assert main.pipeline.flush(timeout=2)
    team = lookup_team_by_key(key)
    with connect() as con:
        trace = con.execute(
            "SELECT provider_latency_ms,gateway_overhead_ms FROM traces "
            "WHERE team_id=? ORDER BY id DESC LIMIT 1",
            (team["id"],),
        ).fetchone()
    assert trace["provider_latency_ms"] is not None
    assert trace["gateway_overhead_ms"] is not None


def test_blocked_topic_and_rate_limit():
    key = create_team(blocked=["casino"])
    blocked = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "casino bonus"}]})
    assert blocked.status_code == 400

    key = create_team(rpm=1)
    allowed = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "refund status"}]})
    assert allowed.status_code == 200
    limited = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "other request"}]})
    assert limited.status_code == 429


def test_token_budget_is_enforced_across_minutes():
    from datetime import datetime, timedelta, timezone

    from app.database import connect, hash_api_key

    key = create_team(token_budget=5)
    with connect() as con:
        team = con.execute(
            "SELECT id FROM teams WHERE id=(SELECT team_id FROM api_keys "
            "WHERE key_hash=? AND revoked_at IS NULL)",
            (hash_api_key(key),),
        ).fetchone()
        now = datetime.now(timezone.utc)
        previous_minute = (now - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")
        if previous_minute[:7] != now.strftime("%Y-%m"):
            previous_minute = now.replace(
                day=1, hour=0, minute=0, second=0, microsecond=0
            ).strftime("%Y-%m-%dT%H:%M")
        con.execute(
            "INSERT INTO usage_windows(team_id,minute,tokens,cost_inr) VALUES(?,?,5,0)",
            (team["id"], previous_minute),
        )

    response = client.post("/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]})
    assert response.status_code == 429


def test_restart_recovery_releases_unfinished_reservations():
    from app.database import (
        connect,
        lookup_team_by_key,
        recover_usage_reservations,
        reserve_usage_window,
    )
    from app.main import minute_window

    team = lookup_team_by_key(create_team())
    reservation = reserve_usage_window(
        team["id"], minute_window(), tokens=10, cost_inr=0.25,
    )
    assert reservation

    assert recover_usage_reservations() == 1
    with connect() as con:
        usage = con.execute(
            "SELECT requests,tokens,cost_inr FROM usage_windows WHERE team_id=?",
            (team["id"],),
        ).fetchone()
        status = con.execute(
            "SELECT status FROM usage_reservations WHERE id=?", (reservation,),
        ).fetchone()["status"]
    assert (usage["requests"], usage["tokens"], usage["cost_inr"]) == (1, 0, 0)
    assert status == "abandoned"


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


def test_production_control_plane_requires_admin_key(monkeypatch):
    monkeypatch.setenv("TOMATO_ENV", "production")
    monkeypatch.setenv("TOMATO_ADMIN_KEY", "test-admin-secret")

    denied = client.get("/api/teams")
    assert denied.status_code == 401

    allowed = client.get(
        "/api/teams", headers={"X-Tomato-Admin-Key": "test-admin-secret"},
    )
    assert allowed.status_code == 200
    assert client.get("/api/eval/providers").status_code == 401


def test_shadow_comparison_persists_only_hashes_and_aggregate_metrics(monkeypatch):
    import asyncio

    from app import main
    from app.database import connect, lookup_team_by_key

    team = lookup_team_by_key(create_team())
    monkeypatch.setattr(main, "SHADOW_PROVIDER", "mock")

    async def fake_call_provider(provider, messages, **kwargs):
        assert provider == "mock"
        assert messages[0]["content"] == "Summarize order TMO-1001"
        return {
            "content": "Order eligible for a human-reviewed refund.",
            "usage": {"prompt_tokens": 12, "completion_tokens": 8},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)
    asyncio.run(main._run_shadow_comparison(
        team_id=team["id"],
        primary_provider="openai",
        primary_output="Order eligible for a human-reviewed refund.",
        messages=[{"role": "user", "content": "Summarize order TMO-1001"}],
        tools=None,
        temperature=0,
        tool_choice=None,
        max_tokens=128,
    ))

    with connect() as con:
        row = con.execute(
            "SELECT * FROM shadow_comparisons WHERE team_id=? ORDER BY id DESC LIMIT 1",
            (team["id"],),
        ).fetchone()
    assert row["status"] == "completed"
    assert row["similarity"] == 1
    assert row["primary_hash"] == row["candidate_hash"]
    assert "output" not in row.keys()
    report = client.get("/api/shadow/report")
    assert report.status_code == 200
    assert report.json()["groups"][0]["candidate_provider"] == "mock"
