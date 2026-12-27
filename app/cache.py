import hashlib
import json
import math
import os
import time

from app.database import connect


def _embedding(text: str) -> dict[str, float]:
    text = text.lower()
    grams = [text[i:i + 3] for i in range(max(0, len(text) - 2))]
    counts: dict[str, float] = {}
    for gram in grams:
        counts[gram] = counts.get(gram, 0) + 1
    norm = math.sqrt(sum(value * value for value in counts.values()))
    return {key: value / norm for key, value in counts.items()} if norm else {}


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(value * b.get(key, 0.0) for key, value in a.items())
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def exact_key(team_id: str, messages: list[dict]) -> str:
    payload = json.dumps({"team": team_id, "messages": messages}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def cache_get(team_id: str, messages: list[dict]):
    threshold = float(os.getenv("TOMATO_CACHE_THRESHOLD", "0.88"))
    key = exact_key(team_id, messages)
    now = time.time()
    with connect() as con:
        con.execute("DELETE FROM cache WHERE expires_at <= ?", (now,))
        row = con.execute(
            "SELECT response FROM cache WHERE team_id=? AND request_key=?", (team_id, key)
        ).fetchone()
        if row:
            return json.loads(row["response"]), True
        text = " ".join(str(m.get("content", "")) for m in messages)
        embedding = _embedding(text)
        rows = con.execute(
            "SELECT request_text,response FROM cache WHERE team_id=? AND expires_at>?",
            (team_id, now),
        ).fetchall()
    for candidate in rows:
        candidate_text = candidate["request_text"]
        if cosine(embedding, _embedding(candidate_text)) >= threshold:
            return json.loads(candidate["response"]), True
    return None, False


def cache_put(team_id: str, messages: list[dict], response: dict):
    ttl = int(os.getenv("TOMATO_CACHE_TTL", "300"))
    key = exact_key(team_id, messages)
    with connect() as con:
        con.execute("""
        INSERT INTO cache(team_id,request_key,request_text,response,expires_at)
        VALUES(?,?,?,?,?)
        ON CONFLICT(team_id,request_key) DO UPDATE SET
        request_text=excluded.request_text, response=excluded.response,
        expires_at=excluded.expires_at
        """, (team_id, key,
              " ".join(str(m.get("content", "")) for m in messages),
              json.dumps(response), time.time() + ttl))
