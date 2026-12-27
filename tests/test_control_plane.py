import hashlib
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import database
from app.control_plane import router
from app.models import TeamCreate, TeamUpdate


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "tomato-test.db"
    monkeypatch.setenv("DB_PATH", str(path))
    monkeypatch.setattr(database, "DB_PATH", path)
    database.init_db()
    return path


@pytest.fixture
def client(db_path):
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_model_validation_and_optional_team_fields():
    assert TeamCreate().rpm == 60
    assert TeamCreate(name="Acme", token_budget=0, budget_inr=0).policy == "cheapest"
    for payload in (
        {"rpm": 0},
        {"budget_inr": -0.01},
        {"token_budget": -1},
        {"policy": "random"},
    ):
        with pytest.raises(ValidationError):
            TeamCreate(**payload)
    with pytest.raises(ValidationError):
        TeamUpdate(rpm=0)
    with pytest.raises(ValidationError):
        TeamUpdate(policy="unknown")


def test_team_management_never_lists_raw_keys(client):
    created = client.post("/api/teams", json={
        "name": "Acme", "rpm": 12, "budget_inr": 45.5,
        "token_budget": 200, "blocked_topics": ["casino"],
    })
    assert created.status_code == 200
    team = created.json()
    raw_key = team["api_key"]
    assert database.lookup_team_by_key(raw_key)["id"] == team["team_id"]

    listed = client.get("/api/teams")
    assert listed.status_code == 200
    entry = listed.json()["teams"][0]
    assert entry["name"] == "Acme"
    assert entry["api_keys"][0]["active"] is True
    assert raw_key not in listed.text
    assert "key_hash" not in listed.text

    updated = client.patch(f"/api/teams/{team['team_id']}", json={
        "rpm": 30, "policy": "fastest", "blocked_topics": ["spam"],
    })
    assert updated.status_code == 200
    assert updated.json()["rpm"] == 30
    assert updated.json()["policy"] == "fastest"
    assert updated.json()["blocked_topics"] == ["spam"]
    assert client.post(f"/api/teams/{team['team_id']}/policy",
                       json={"policy": "best_quality"}).json()["policy"] == "best_quality"

    rotated = client.post(f"/api/teams/{team['team_id']}/keys/rotate")
    assert rotated.status_code == 200
    new_key = rotated.json()["api_key"]
    assert database.lookup_team_by_key(raw_key) is None
    assert database.lookup_team_by_key(new_key)["id"] == team["team_id"]

    revoked = client.post(
        f"/api/teams/{team['team_id']}/keys/{rotated.json()['key_id']}/revoke"
    )
    assert revoked.status_code == 200
    assert database.lookup_team_by_key(new_key) is None
    assert client.get("/api/teams").status_code == 200
    assert new_key not in client.get("/api/teams").text


def test_rpm_is_enforced_per_active_api_key(client):
    team = client.post("/api/teams", json={"name": "multi-key", "rpm": 1}).json()
    team_id = team["team_id"]
    first_key = team["api_key"]
    second_response = client.post(f"/api/teams/{team_id}/keys")
    assert second_response.status_code == 200
    second_key = second_response.json()["api_key"]
    first_id = database.lookup_team_by_key(first_key)["api_key_id"]
    second_id = database.lookup_team_by_key(second_key)["api_key_id"]
    minute = "2026-12-27T12:00"

    first_reservation = database.reserve_usage_window(
        team_id, minute, key_id=first_id,
    )
    assert first_reservation
    assert database.settle_usage_reservation(
        first_reservation, actual_tokens=0, actual_cost_inr=0,
    )
    assert database.reserve_usage_window(team_id, minute, key_id=first_id) is None

    second_reservation = database.reserve_usage_window(
        team_id, minute, key_id=second_id,
    )
    assert second_reservation
    assert database.settle_usage_reservation(
        second_reservation, actual_tokens=0, actual_cost_inr=0,
    )


def test_prompt_required_fields(client):
    assert client.post("/api/prompts", json={}).status_code == 422
    assert client.post("/api/prompts", json={"name": "refund"}).status_code == 422
    created = client.post("/api/prompts", json={
        "name": "refund", "template": "Refund {order_id}", "variables": {"order_id": "string"},
    })
    assert created.status_code == 200
    assert created.json() == {"name": "refund", "version": 1}


def test_legacy_plaintext_key_migration_and_main_sql_compatibility(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    monkeypatch.setenv("DB_PATH", str(path))
    monkeypatch.setattr(database, "DB_PATH", path)
    raw_key = "tomato_sk_legacy-secret"

    # Reproduce the old shipped SQLite schema and data.
    con = sqlite3.connect(path)
    con.execute("""
        CREATE TABLE teams (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, rpm INTEGER NOT NULL,
            budget_inr REAL NOT NULL, blocked_topics TEXT NOT NULL,
            policy TEXT NOT NULL DEFAULT 'cheapest',
            token_budget INTEGER NOT NULL DEFAULT 1000000
        )
    """)
    con.execute(
        "INSERT INTO teams VALUES(?,?,?,?,?,?,?)",
        ("team-old", "Legacy team", 4, 10.0, '["old-topic"]', "cheapest", 100),
    )
    con.execute("""
        CREATE TABLE api_keys (
            key TEXT PRIMARY KEY, team_id TEXT NOT NULL,
            FOREIGN KEY(team_id) REFERENCES teams(id)
        )
    """)
    con.execute("INSERT INTO api_keys(key,team_id) VALUES(?,?)", (raw_key, "team-old"))
    con.commit()
    con.close()

    database.init_db()
    assert database.lookup_team_by_key(raw_key)["name"] == "Legacy team"
    with database.connect() as migrated:
        key_row = migrated.execute(
            "SELECT key,key_hash FROM api_keys WHERE team_id='team-old'"
        ).fetchone()
        assert key_row["key"] is None
        assert key_row["key_hash"] == hashlib.sha256(raw_key.encode()).hexdigest()

        # main.py's existing lookup SQL is safely rewritten to the digest field.
        resolved = migrated.execute("""
            SELECT t.* FROM teams t JOIN api_keys k ON k.team_id=t.id
            WHERE k.key=?
        """, (raw_key,)).fetchone()
        assert resolved["id"] == "team-old"


def test_legacy_team_hook_insert_is_hashed_before_storage(db_path):
    raw_key = "tomato_sk_legacy-hook"
    with database.connect() as con:
        con.execute(
            "INSERT INTO teams(id,name,rpm,budget_inr,blocked_topics,policy) "
            "VALUES(?,?,?,?,?,?)",
            ("team-hook", "team-hook", 60, 1000, "[]", "cheapest"),
        )
        # This is precisely the INSERT retained by main.py's eval-team hook.
        con.execute(
            "INSERT INTO api_keys(key,team_id) VALUES(?,?)", (raw_key, "team-hook")
        )
        stored = con.execute("SELECT key,key_hash FROM api_keys").fetchone()
    assert stored["key"] is None
    assert stored["key_hash"] == database.hash_api_key(raw_key)
    assert database.lookup_team_by_key(raw_key)["id"] == "team-hook"


def test_atomic_usage_reservations_and_settlement(db_path):
    with database.connect() as con:
        con.execute(
            "INSERT INTO teams(id,name,rpm,budget_inr,blocked_topics,policy,token_budget) "
            "VALUES(?,?,?,?,?,?,?)",
            ("team-usage", "Usage", 1, 0.5, "[]", "cheapest", 20),
        )

    reservation = database.reserve_usage_window(
        "team-usage", "2026-12-27T12:00", tokens=8, cost_inr=0.2
    )
    assert reservation
    # Capacity is consumed immediately, before provider work completes.
    assert database.reserve_usage_window(
        "team-usage", "2026-12-27T12:00", tokens=1, cost_inr=0.1
    ) is None
    assert database.settle_usage_reservation(
        reservation, actual_tokens=9, actual_cost_inr=0.3
    )
    assert not database.settle_usage_reservation(
        reservation, actual_tokens=9, actual_cost_inr=0.3
    )
    with database.connect() as con:
        usage = con.execute(
            "SELECT * FROM usage_windows WHERE team_id='team-usage'"
        ).fetchone()
    assert (usage["requests"], usage["tokens"], usage["cost_inr"]) == (1, 9, 0.3)

    cancelled = database.reserve_usage_window(
        "team-usage", "2026-12-27T12:01", tokens=5, cost_inr=0.1
    )
    assert cancelled
    assert database.cancel_usage_reservation(cancelled)
    assert not database.cancel_usage_reservation(cancelled)
    with database.connect() as con:
        usage = con.execute(
            "SELECT * FROM usage_windows WHERE team_id='team-usage' "
            "AND minute='2026-12-27T12:01'"
        ).fetchone()
    assert (usage["requests"], usage["tokens"], usage["cost_inr"]) == (0, 0, 0)
