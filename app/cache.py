"""Team-scoped exact and embedding-backed response cache.

Callers must pass the same sanitized messages they send to inference. Request
text is never persisted: semantic entries store only an embedding vector and a
hash of the inference context. If no compatible embedding endpoint is
configured (or it fails), the cache remains exact-match only.
"""

import hashlib
import json
import math
import os
import threading
import time
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from app.database import connect


_EMBEDDING_RECORD_PREFIX = "tomato-embedding-v1:"
_STATS_LOCK = threading.Lock()
_STATS = {
    "exact_hits": 0,
    "semantic_hits": 0,
    "misses": 0,
    "puts": 0,
    "skipped_unsafe": 0,
    "embedding_requests": 0,
    "embedding_successes": 0,
    "embedding_failures": 0,
}


def _count(name: str):
    with _STATS_LOCK:
        _STATS[name] += 1


def _json(value) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


def _context(
    inference_context: dict | None = None,
    *,
    model=None,
    tools=None,
    temperature=None,
    response_format=None,
    max_tokens=None,
) -> dict:
    """Build stable context used by both exact and semantic cache lookup."""
    context = dict(inference_context or {})
    for name, value in (
        ("model", model),
        ("tools", tools),
        ("temperature", temperature),
        ("response_format", response_format),
        ("max_tokens", max_tokens),
    ):
        if value is not None:
            context[name] = value
    return context


def exact_key(team_id: str, messages: list[dict], inference_context: dict | None = None) -> str:
    payload = _json({
        "team": str(team_id),
        "messages": messages,
        "inference_context": inference_context or {},
    })
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cosine(a, b) -> float:
    """Cosine similarity for dense vectors (also retains legacy dict support)."""
    if not a or not b:
        return 0.0
    if isinstance(a, dict) and isinstance(b, dict):
        dot = sum(value * b.get(key, 0.0) for key, value in a.items())
        norm_a = math.sqrt(sum(value * value for value in a.values()))
        norm_b = math.sqrt(sum(value * value for value in b.values()))
    else:
        if len(a) != len(b):
            return 0.0
        dot = sum(left * right for left, right in zip(a, b))
        norm_a = math.sqrt(sum(value * value for value in a))
        norm_b = math.sqrt(sum(value * value for value in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def _embedding_settings():
    base_url = os.getenv("TOMATO_EMBEDDING_BASE_URL", "").strip()
    model = os.getenv("TOMATO_EMBEDDING_MODEL", "").strip()
    api_key = os.getenv("TOMATO_EMBEDDING_API_KEY", "")
    if not base_url or not model:
        return None

    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    if parsed.username or parsed.password or parsed.fragment:
        return None
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/embeddings"):
        endpoint += "/embeddings"

    try:
        timeout = float(os.getenv("TOMATO_EMBEDDING_TIMEOUT", "3"))
    except (TypeError, ValueError):
        timeout = 3.0
    if not math.isfinite(timeout) or timeout <= 0:
        timeout = 3.0
    timeout = min(timeout, 30.0)
    return endpoint, model, api_key, timeout


def _embedding(text: str) -> list[float] | None:
    """Request one OpenAI-compatible embedding; fail closed to exact-only."""
    settings = _embedding_settings()
    if settings is None:
        return None
    endpoint, model, api_key, timeout = settings
    body = _json({"model": model, "input": text}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(endpoint, data=body, headers=headers, method="POST")

    _count("embedding_requests")
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(5 * 1024 * 1024 + 1)
        if len(raw) > 5 * 1024 * 1024:
            raise ValueError("embedding response too large")
        payload = json.loads(raw.decode("utf-8"))
        data = payload["data"]
        if not isinstance(data, list) or len(data) != 1:
            raise ValueError("expected exactly one embedding")
        vector = data[0]["embedding"]
        if (not isinstance(vector, list) or not vector or len(vector) > 65536
                or any(isinstance(item, bool) or not isinstance(item, (int, float))
                       or not math.isfinite(float(item)) for item in vector)):
            raise ValueError("invalid embedding vector")
        result = [float(item) for item in vector]
        if not any(result):
            raise ValueError("zero embedding vector")
    except (URLError, TimeoutError, OSError, ValueError, TypeError, KeyError,
            IndexError, UnicodeError, json.JSONDecodeError):
        _count("embedding_failures")
        return None
    except Exception:
        # Provider-specific failures must never break completion or cache use.
        _count("embedding_failures")
        return None
    _count("embedding_successes")
    return result


def _request_text(messages: list[dict]) -> str:
    # The input is provided by the caller after its PII-sanitization pass.
    return _json(messages)


def _embedding_record(value: str):
    if not value.startswith(_EMBEDDING_RECORD_PREFIX):
        return None
    try:
        record = json.loads(value[len(_EMBEDDING_RECORD_PREFIX):])
        vector = record.get("vector")
        if (record.get("version") != 1 or not isinstance(vector, list)
                or not vector or len(vector) > 65536
                or any(isinstance(item, bool) or not isinstance(item, (int, float))
                       or not math.isfinite(float(item)) for item in vector)):
            return None
        return record
    except (ValueError, TypeError, AttributeError, json.JSONDecodeError):
        return None


def _is_unsafe_request(messages, inference_context, allow_tool_calls, allow_structured_output):
    has_tools = bool(inference_context.get("tools"))
    has_tool_history = any(
        isinstance(message, dict)
        and (message.get("tool_calls") or message.get("function_call")
             or message.get("role") in ("tool", "function"))
        for message in messages
    )
    has_response_format = inference_context.get("response_format") is not None
    return (
        ((has_tools or has_tool_history) and not allow_tool_calls)
        or (has_response_format and not allow_structured_output)
    )


def _contains_tool_call(value) -> bool:
    if isinstance(value, dict):
        if value.get("tool_calls") or value.get("function_call"):
            return True
        return any(_contains_tool_call(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_tool_call(item) for item in value)
    return False


def _cache_policy(inference_context, messages, allow_tool_calls, allow_structured_output):
    return not _is_unsafe_request(
        messages, inference_context, allow_tool_calls, allow_structured_output
    )


def _threshold() -> float:
    try:
        value = float(os.getenv("TOMATO_CACHE_THRESHOLD", "0.88"))
    except (TypeError, ValueError):
        value = 0.88
    return min(1.0, max(0.0, value)) if math.isfinite(value) else 0.88


def _ttl() -> int:
    try:
        return max(0, int(os.getenv("TOMATO_CACHE_TTL", "300")))
    except (TypeError, ValueError):
        return 300





def cache_get(
    team_id: str,
    messages: list[dict],
    *,
    inference_context: dict | None = None,
    model=None,
    tools=None,
    temperature=None,
    response_format=None,
    max_tokens=None,
    allow_tool_calls: bool = False,
    allow_structured_output: bool = False,
):
    """Return ``(response, hit)``; semantic reuse requires a configured provider.

    ``inference_context`` may contain any provider-specific inference options.
    The named fields are conveniences and override matching dictionary keys.
    Tool-enabled and constrained-format calls bypass cache lookup by default.
    """
    context = _context(
        inference_context, model=model, tools=tools, temperature=temperature,
        response_format=response_format, max_tokens=max_tokens,
    )
    if not _cache_policy(context, messages, allow_tool_calls, allow_structured_output):
        _count("misses")
        _count("skipped_unsafe")
        return None, False

    context_hash = hashlib.sha256(_json(context).encode("utf-8")).hexdigest()
    key = exact_key(team_id, messages, context)
    now = time.time()
    with connect() as con:
        row = con.execute(
            "SELECT response FROM cache WHERE team_id=? AND request_key=? AND expires_at>?",
            (team_id, key, now),
        ).fetchone()
        if row:
            _count("exact_hits")
            return json.loads(row["response"]), True
        rows = con.execute(
            "SELECT request_text,response FROM cache WHERE team_id=? AND expires_at>?",
            (team_id, now),
        ).fetchall()

    # Do not call the embedding service for an exact-only deployment or when
    # there are no candidate entries to compare against.
    candidates = []
    for row in rows:
        record = _embedding_record(row["request_text"] or "")
        if record and record.get("context_hash") == context_hash:
            candidates.append((record["vector"], row["response"]))
    if not candidates:
        _count("misses")
        return None, False

    vector = _embedding(_request_text(messages))
    if vector is None:
        _count("misses")
        return None, False
    threshold = _threshold()
    best_score = -1.0
    best_response = None
    for candidate_vector, response in candidates:
        score = cosine(vector, candidate_vector)
        if score > best_score:
            best_score, best_response = score, response
    if best_response is not None and best_score >= threshold:
        _count("semantic_hits")
        return json.loads(best_response), True
    _count("misses")
    return None, False


def cache_put(
    team_id: str,
    messages: list[dict],
    response: dict,
    *,
    inference_context: dict | None = None,
    model=None,
    tools=None,
    temperature=None,
    response_format=None,
    max_tokens=None,
    allow_tool_calls: bool = False,
    allow_structured_output: bool = False,
):
    """Store a response while retaining only the request's embedding, not text."""
    context = _context(
        inference_context, model=model, tools=tools, temperature=temperature,
        response_format=response_format, max_tokens=max_tokens,
    )
    if (not _cache_policy(context, messages, allow_tool_calls, allow_structured_output)
            or (not allow_tool_calls and _contains_tool_call(response))):
        _count("skipped_unsafe")
        return

    ttl = _ttl()
    if ttl <= 0:
        return
    context_hash = hashlib.sha256(_json(context).encode("utf-8")).hexdigest()
    key = exact_key(team_id, messages, context)
    vector = _embedding(_request_text(messages))
    request_text = ""
    if vector is not None:
        request_text = _EMBEDDING_RECORD_PREFIX + _json({
            "version": 1,
            "context_hash": context_hash,
            "vector": vector,
        })

    with connect() as con:
        con.execute("DELETE FROM cache WHERE expires_at <= ?", (time.time(),))
        con.execute("""
        INSERT INTO cache(team_id,request_key,request_text,response,expires_at)
        VALUES(?,?,?,?,?)
        ON CONFLICT(team_id,request_key) DO UPDATE SET
        request_text=excluded.request_text, response=excluded.response,
        expires_at=excluded.expires_at
        """, (team_id, key, request_text, _json(response), time.time() + ttl))
    _count("puts")


def cache_stats() -> dict:
    """Return process-local cache and embedding counters without payload data."""
    with _STATS_LOCK:
        stats = dict(_STATS)
    settings = _embedding_settings()
    stats.update({
        "embedding_configured": settings is not None,
        "semantic_enabled": settings is not None,
        "ttl_seconds": _ttl(),
        "similarity_threshold": _threshold(),
    })
    return stats


def get_cache_stats() -> dict:
    """Alias for callers that prefer an explicit getter name."""
    return cache_stats()


def reset_cache_stats():
    """Reset process-local metrics; useful for tests and operational resets."""
    with _STATS_LOCK:
        for name in _STATS:
            _STATS[name] = 0
