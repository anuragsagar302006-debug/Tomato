import sys
from pathlib import Path

import pytest


TOMATO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOMATO_ROOT))

from app import cache  # noqa: E402
from app.database import connect, init_db  # noqa: E402


@pytest.fixture
def cache_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "cache.sqlite3"))
    monkeypatch.delenv("TOMATO_EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("TOMATO_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("TOMATO_EMBEDDING_MODEL", raising=False)
    monkeypatch.setenv("TOMATO_CACHE_TTL", "300")
    monkeypatch.setenv("TOMATO_CACHE_THRESHOLD", "0.88")
    cache.reset_cache_stats()
    init_db()
    yield


def _message(text):
    return [{"role": "user", "content": text}]


def _enable_embeddings(monkeypatch):
    monkeypatch.setenv("TOMATO_EMBEDDING_BASE_URL", "https://embeddings.example/v1")
    monkeypatch.setenv("TOMATO_EMBEDDING_API_KEY", "test-key")
    monkeypatch.setenv("TOMATO_EMBEDDING_MODEL", "test-embedding-model")


def test_exact_hit_and_request_text_is_not_persisted(cache_db):
    messages = _message("sanitized: [REDACTED]")
    response = {"answer": "hello"}
    cache.cache_put("team-a", messages, response)

    assert cache.cache_get("team-a", messages) == (response, True)
    with connect() as con:
        row = con.execute("SELECT request_text FROM cache").fetchone()
    assert row["request_text"] == ""


def test_semantic_hit_uses_configured_embedding_vectors(cache_db, monkeypatch):
    _enable_embeddings(monkeypatch)

    def mock_embedding(text):
        if "first question" in text:
            return [1.0, 0.0]
        if "similar question" in text:
            return [0.99, 0.01]
        return None

    monkeypatch.setattr(cache, "_embedding", mock_embedding)
    cache.cache_put("team-a", _message("first question"), {"answer": "found"})

    assert cache.cache_get("team-a", _message("similar question")) == (
        {"answer": "found"}, True
    )
    assert cache.cache_stats()["semantic_hits"] == 1


def test_cache_isolated_between_teams(cache_db):
    messages = _message("same question")
    cache.cache_put("team-a", messages, {"answer": "private"})

    assert cache.cache_get("team-b", messages) == (None, False)


def test_expired_entries_are_not_returned(cache_db, monkeypatch):
    monkeypatch.setenv("TOMATO_CACHE_TTL", "1")
    monkeypatch.setattr(cache.time, "time", lambda: 100.0)
    messages = _message("short-lived")
    cache.cache_put("team-a", messages, {"answer": "old"})

    monkeypatch.setattr(cache.time, "time", lambda: 102.0)
    assert cache.cache_get("team-a", messages) == (None, False)


def test_database_initialization_scrubs_legacy_plaintext_cache_text(cache_db):
    with connect() as con:
        con.execute(
            "INSERT INTO cache(team_id,request_key,request_text,response,expires_at) "
            "VALUES(?,?,?,?,?)",
            ("team-a", "legacy-key", "raw customer prompt", "{}", 9999999999),
        )
    init_db()
    with connect() as con:
        row = con.execute(
            "SELECT request_text FROM cache WHERE request_key='legacy-key'"
        ).fetchone()
    assert row["request_text"] == ""


def test_inference_context_separates_exact_and_semantic_keys(cache_db, monkeypatch):
    messages = _message("question")
    cache.cache_put("team-a", messages, {"answer": "model one"}, model="model-one")

    assert cache.cache_get("team-a", messages, model="model-two") == (None, False)
    assert cache.cache_get("team-a", messages, model="model-one") == (
        {"answer": "model one"}, True
    )


def test_embedding_provider_failure_degrades_to_exact_only(cache_db, monkeypatch):
    _enable_embeddings(monkeypatch)

    def fail_request(*args, **kwargs):
        raise TimeoutError("simulated timeout")

    monkeypatch.setattr(cache, "urlopen", fail_request)
    original = _message("original sanitized question")
    response = {"answer": "exact only"}
    cache.cache_put("team-a", original, response)

    assert cache.cache_get("team-a", _message("similar sanitized question")) == (
        None, False
    )
    assert cache.cache_get("team-a", original) == (response, True)
    stats = cache.cache_stats()
    assert stats["embedding_failures"] >= 1
    assert stats["semantic_enabled"] is True


def test_tool_and_structured_calls_bypass_cache_unless_opted_in(cache_db):
    messages = _message("question")
    tool_context = {"tools": [{"type": "function", "function": {"name": "lookup"}}]}
    cache.cache_put("team-a", messages, {"answer": "unsafe"}, inference_context=tool_context)
    assert cache.cache_get("team-a", messages, inference_context=tool_context) == (None, False)

    structured = {"type": "json_schema", "json_schema": {"name": "answer"}}
    cache.cache_put(
        "team-a", messages, {"answer": {"ok": True}},
        response_format=structured,
    )
    assert cache.cache_get("team-a", messages, response_format=structured) == (None, False)

    cache.cache_put(
        "team-a", messages, {"answer": {"ok": True}},
        response_format=structured, allow_structured_output=True,
    )
    assert cache.cache_get(
        "team-a", messages, response_format=structured, allow_structured_output=True
    ) == ({"answer": {"ok": True}}, True)
