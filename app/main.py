import asyncio
import json
import os
import secrets
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from app.database import init_db, connect
from app.models import TeamCreate, ChatRequest
from app.guardrails import redact_pii, blocked_topic, validate_json_schema_output
from app.providers import PROVIDERS, provider_order, call_provider, breaker
from app.cache import cache_get, cache_put
from app.trace_pipeline import TracePipeline
from app.control_plane import router as control_router
from app.evals import router as eval_router
import app.agent as agent

init_db()
pipeline = TracePipeline()
app = FastAPI(title="Tomato AI Platform", version="1.0")
app.include_router(control_router)
app.include_router(eval_router)
app.include_router(agent.router)


def team_by_key(api_key: str):
    with connect() as con:
        row = con.execute("""
        SELECT t.* FROM teams t JOIN api_keys k ON k.team_id=t.id
        WHERE k.key=?""", (api_key,)).fetchone()
    return dict(row) if row else None


def minute_window(team_id: str):
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def check_limits(team_id: str, rpm: int):
    with connect() as con:
        team = con.execute("SELECT * FROM teams WHERE id=?", (team_id,)).fetchone()
        minute = minute_window(team_id)
        usage = con.execute(
            "SELECT * FROM usage_windows WHERE team_id=? AND minute=?",
            (team_id, minute),
        ).fetchone()
        request_count = usage["requests"] if usage else 0
        if request_count >= rpm:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        if (usage["cost_inr"] if usage else 0) > team["budget_inr"]:
            raise HTTPException(status_code=429, detail="Team budget exhausted")
        if (usage["tokens"] if usage else 0) > team["token_budget"]:
            raise HTTPException(status_code=429, detail="Team token budget exhausted")


def account_usage(team_id: str, cost_inr: float = 0,
                  prompt_tokens: int = 0, completion_tokens: int = 0):
    with connect() as con:
        team = con.execute("SELECT * FROM teams WHERE id=?", (team_id,)).fetchone()
        minute = minute_window(team_id)
        usage = con.execute(
            "SELECT * FROM usage_windows WHERE team_id=? AND minute=?", (team_id, minute)
        ).fetchone()
        spend = (usage["cost_inr"] if usage else 0) + cost_inr
        tokens = (usage["tokens"] if usage else 0) + prompt_tokens + completion_tokens
        if spend > team["budget_inr"]:
            raise HTTPException(status_code=429, detail="Team budget exhausted")
        if tokens > team["token_budget"]:
            raise HTTPException(status_code=429, detail="Team token budget exhausted")
        con.execute("""
        INSERT INTO usage_windows(team_id,minute,requests,tokens,cost_inr)
        VALUES(?,?,?,?,?)
        ON CONFLICT(team_id,minute) DO UPDATE SET
        requests=requests+excluded.requests,tokens=tokens+excluded.tokens,
        cost_inr=cost_inr+excluded.cost_inr
        """, (team_id, minute, 1, prompt_tokens + completion_tokens, cost_inr))


@app.get("/", response_class=HTMLResponse)
def root():
    return HTMLResponse(Path(__file__).with_name("static") .joinpath("index.html").read_text())


@app.post("/api/eval/team")
def eval_create_team(body: TeamCreate):
    if os.getenv("TOMATO_ENABLE_EVAL_HOOKS", "true").lower() not in ("true", "1", "yes"):
        raise HTTPException(status_code=404, detail="Eval hooks disabled")
    team_id = f"team-{uuid.uuid4().hex[:10]}"
    api_key = f"tomato_sk_{secrets.token_urlsafe(24)}"
    with connect() as con:
        con.execute(
            "INSERT INTO teams(id,name,rpm,budget_inr,blocked_topics,policy) VALUES(?,?,?,?,?,?)",
            (team_id, team_id, body.rpm, body.budget_inr,
             json.dumps(body.blocked_topics), "cheapest"),
        )
        con.execute("INSERT INTO api_keys(key,team_id) VALUES(?,?)", (api_key, team_id))
    return {"api_key": api_key}


@app.get("/api/eval/providers")
def eval_providers():
    return {"providers": PROVIDERS}


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatRequest,
    authorization: str = Header(default=""),
    x_tomato_chaos: str = Header(default="", alias="X-Tomato-Chaos"),
):
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer API key")
    api_key = authorization[7:].strip()
    team = team_by_key(api_key)
    if not team:
        raise HTTPException(status_code=401, detail="Invalid API key")

    check_limits(team["id"], team["rpm"])
    messages = [m.model_dump(exclude_none=True) for m in request.messages]
    plain_text = "\n".join(str(m.get("content", "")) for m in messages)
    topic = blocked_topic(plain_text, json.loads(team["blocked_topics"]))
    if topic:
        raise HTTPException(status_code=400, detail=f"Blocked topic: {topic}")

    sanitized_messages, pii = redact_pii(messages)
    cached, cache_hit = cache_get(team["id"], sanitized_messages)
    if cache_hit:
        start = time.perf_counter()
        account_usage(team["id"])
        pipeline.emit({
            "team_id": team["id"], "route": team["policy"], "provider": "cache",
            "model": request.model, "prompt_tokens": 0, "completion_tokens": 0,
            "cost_inr": 0, "latency_ms": round((time.perf_counter() - start) * 1000),
            "cache_hit": True, "fallback": False, "status": 200,
        })
        if request.stream:
            async def cached_stream():
                yield "data: " + json.dumps({"choices": [{"delta": {"content":
                    cached["choices"][0]["message"]["content"]}, "finish_reason": None}]}) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(cached_stream(), media_type="text/event-stream")
        return cached

    chaos_provider = x_tomato_chaos[len("fail-provider="):] if x_tomato_chaos.startswith("fail-provider=") else ""
    start = time.perf_counter()
    fallback = False
    provider_used = None
    result = None
    attempted = []
    last_error = None
    for index, provider in enumerate(provider_order(team["policy"])):
        if provider == chaos_provider:
            attempted.append(provider)
            breaker.failure(provider)
            continue
        if breaker.open(provider):
            continue
        attempted.append(provider)
        try:
            result = await call_provider(provider, sanitized_messages, request.tools,
                                         request.temperature)
            provider_used = provider
            if index > 0:
                fallback = True
            break
        except Exception as exc:
            breaker.failure(provider)
            last_error = str(exc)
            await asyncio.sleep(min(0.05 * (2 ** index), 0.25))
    if result is None:
        latency = round((time.perf_counter() - start) * 1000)
        pipeline.emit({"team_id": team["id"], "route": team["policy"], "provider": None,
                       "model": request.model, "latency_ms": latency, "cache_hit": False,
                       "fallback": fallback, "status": 503, "error": last_error or "all providers failed"})
        raise HTTPException(status_code=503, detail="All providers failed")

    usage = result["usage"]
    prompt_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
    completion_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)))
    cost_inr = round(prompt_tokens * 0.0001 + completion_tokens * 0.0003, 6)
    account_usage(team["id"], cost_inr, prompt_tokens, completion_tokens)

    valid, validation_error = validate_json_schema_output(
        result["content"], request.response_format
    )
    if not valid:
        repair_messages = sanitized_messages + [
            {"role": "assistant", "content": result["content"]},
            {"role": "user", "content": "Repair: return only valid JSON matching the requested schema."},
        ]
        try:
            result = await call_provider(provider_used, repair_messages, request.tools,
                                         request.temperature)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"JSON repair failed: {exc}")

    output = redacted_output = result["content"]
    response = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": redacted_output,
                        "tool_calls": result["tool_calls"]},
            "finish_reason": "tool_calls" if result["tool_calls"] else "stop",
        }],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
        "_tomato": {"provider": provider_used, "fallback": fallback,
                    "pii_redacted": pii, "attempted": attempted},
    }
    if not result["tool_calls"]:
        cache_put(team["id"], sanitized_messages, response)

    latency = round((time.perf_counter() - start) * 1000)
    pipeline.emit({
        "team_id": team["id"], "route": team["policy"], "provider": provider_used,
        "model": request.model, "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens, "cost_inr": cost_inr,
        "latency_ms": latency, "cache_hit": False, "fallback": fallback,
        "status": 200,
    })

    if request.stream:
        async def stream():
            if result["tool_calls"]:
                yield "data: " + json.dumps({"choices": [{"delta":
                    {"tool_calls": result["tool_calls"]}, "finish_reason": None}]}) + "\n\n"
            else:
                yield "data: " + json.dumps({"choices": [{"delta":
                    {"content": redacted_output}, "finish_reason": None}]}) + "\n\n"
            yield "data: " + json.dumps({"choices": [{"delta": {},
                "finish_reason": "tool_calls" if result["tool_calls"] else "stop"}]}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(stream(), media_type="text/event-stream")
    return response


@app.get("/api/traces")
def traces(limit: int = 100):
    with connect() as con:
        rows = con.execute("SELECT * FROM traces ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return {"traces": [dict(row) for row in rows]}


@app.get("/api/dashboard")
def dashboard():
    with connect() as con:
        total = con.execute("SELECT COUNT(*) n, AVG(latency_ms) p50, SUM(cost_inr) spend FROM traces").fetchone()
        ordered = con.execute("SELECT latency_ms FROM traces ORDER BY latency_ms").fetchall()
        errors = con.execute("SELECT COUNT(*) n FROM traces WHERE status>=400").fetchone()["n"]
        count = con.execute("SELECT COUNT(*) n FROM traces").fetchone()["n"]
        cache_count = con.execute("SELECT COUNT(*) n FROM traces WHERE cache_hit=1").fetchone()["n"]
        team_rows = con.execute("""
        SELECT team_id,SUM(cost_inr) spend,COUNT(*) requests,
        AVG(latency_ms) avg_latency FROM traces GROUP BY team_id
        """).fetchall()
    latencies = [row["latency_ms"] for row in ordered]
    def percentile(values, fraction):
        if not values:
            return 0
        return values[min(len(values) - 1, int((len(values) - 1) * fraction))]
    return {
        "requests": count,
        "p50_latency_ms": percentile(latencies, 0.50),
        "p95_latency_ms": percentile(latencies, 0.95),
        "error_rate": (errors / count) if count else 0,
        "spend_inr": round(total["spend"] or 0, 6),
        "cache_hit_rate": (cache_count / count) if count else 0,
        "by_team": [dict(row) for row in team_rows],
    }


@app.get("/api/teams")
def teams():
    with connect() as con:
        rows = con.execute("""
        SELECT t.id,t.name,t.rpm,t.budget_inr,t.blocked_topics,t.policy,
        k.key FROM teams t LEFT JOIN api_keys k ON k.team_id=t.id
        """).fetchall()
    return {"teams": [dict(row) for row in rows]}
