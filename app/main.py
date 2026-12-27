import asyncio
import difflib
import hashlib
import hmac
import json
import logging
import os
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, StreamingResponse
from starlette.responses import JSONResponse

from app.database import (
    connect,
    increase_usage_reservation,
    init_db,
    lookup_team_by_key,
    recover_usage_reservations,
    reserve_usage_window,
    settle_usage_reservation,
)
from app.models import ChatRequest, TeamCreate
from app.guardrails import (
    blocked_topic,
    redact_pii,
    validate_json_schema_output,
    validate_response_format,
)
from app.providers import (
    PROVIDERS,
    ProviderError,
    breaker,
    call_provider,
    provider_order,
    stream_provider,
)
from app.pricing import price_per_million, request_cost
from app.cache import cache_get, cache_put, cache_stats
from app.trace_pipeline import TracePipeline
from app.shadow import ShadowRunner
from app.control_plane import router as control_router
from app.control_plane import create_team as create_team_for_hook
from app.evals import router as eval_router
import app.evals as evals
import app.agent as agent


logger = logging.getLogger("tomato.gateway")
PRODUCTION_MODES = {"production", "prod"}


def _production_mode():
    return os.getenv("TOMATO_ENV", "development").lower() in PRODUCTION_MODES


def _eval_hooks_enabled():
    return os.getenv("TOMATO_ENABLE_EVAL_HOOKS", "false").lower() in {
        "1", "true", "yes",
    }


try:
    MAX_REQUEST_BODY_BYTES = int(os.getenv("TOMATO_MAX_BODY_BYTES", "1048576"))
except ValueError as exc:
    raise RuntimeError("TOMATO_MAX_BODY_BYTES must be a positive integer") from exc
if MAX_REQUEST_BODY_BYTES <= 0:
    raise RuntimeError("TOMATO_MAX_BODY_BYTES must be a positive integer")
for _provider in PROVIDERS:
    price_per_million(_provider, "input")
    price_per_million(_provider, "output")
SHADOW_PROVIDER = os.getenv("TOMATO_SHADOW_PROVIDER", "").strip().lower()
if SHADOW_PROVIDER and SHADOW_PROVIDER not in PROVIDERS:
    raise RuntimeError("TOMATO_SHADOW_PROVIDER must be a configured provider name")
if SHADOW_PROVIDER and SHADOW_PROVIDER != "mock" and not os.getenv(
    f"{SHADOW_PROVIDER.upper()}_API_KEY"
):
    raise RuntimeError("TOMATO_SHADOW_PROVIDER requires that provider's API key")
try:
    SHADOW_SAMPLE_RATE = float(os.getenv("TOMATO_SHADOW_SAMPLE_RATE", "1"))
except ValueError as exc:
    raise RuntimeError("TOMATO_SHADOW_SAMPLE_RATE must be between 0 and 1") from exc
if not 0 <= SHADOW_SAMPLE_RATE <= 1:
    raise RuntimeError("TOMATO_SHADOW_SAMPLE_RATE must be between 0 and 1")
if _production_mode():
    _admin_key = os.getenv("TOMATO_ADMIN_API_KEY") or os.getenv("TOMATO_ADMIN_KEY")
    if not _admin_key or len(_admin_key) < 32:
        raise RuntimeError("Production requires an admin API key of at least 32 characters")

init_db()
recover_usage_reservations()
pipeline = TracePipeline()
shadow_runner = ShadowRunner()


@asynccontextmanager
async def lifespan(_app):
    io_executor = ThreadPoolExecutor(max_workers=64, thread_name_prefix="tomato-io")
    asyncio.get_running_loop().set_default_executor(io_executor)
    try:
        yield
    finally:
        await shadow_runner.close(timeout=5.0)
        if os.getenv("TOMATO_ENV", "development").lower() != "test":
            await asyncio.to_thread(pipeline.close, timeout=5.0)
        io_executor.shutdown(wait=True)


app = FastAPI(
    title="Tomato AI Platform",
    version="1.0",
    docs_url=None if _production_mode() else "/docs",
    redoc_url=None if _production_mode() else "/redoc",
    lifespan=lifespan,
)
app.include_router(control_router)
app.include_router(eval_router)
app.include_router(agent.router)


@app.middleware("http")
async def protect_control_plane(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/eval/"):
        if not _eval_hooks_enabled():
            return JSONResponse(status_code=404, content={"detail": "Not found"})
    if path.startswith("/api/agent/"):
        return await call_next(request)
    if path.startswith("/api/"):
        expected = os.getenv("TOMATO_ADMIN_API_KEY") or os.getenv("TOMATO_ADMIN_KEY")
        if not expected:
            if _production_mode():
                return JSONResponse(
                    status_code=503,
                    content={"detail": "Control plane admin key is not configured"},
                )
        else:
            supplied = request.headers.get("X-Tomato-Admin-Key", "")
            if not supplied or not hmac.compare_digest(supplied, expected):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing admin API key"},
                )
    return await call_next(request)


@app.middleware("http")
async def limit_request_body(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            body_size = int(content_length)
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length"})
        if body_size < 0:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length"})
        if body_size > MAX_REQUEST_BODY_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Request body too large"})
    return await call_next(request)


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    if request.url.path.startswith("/v1/"):
        error_type = {
            401: "authentication_error",
            429: "rate_limit_error",
        }.get(exc.status_code, (
            "invalid_request_error" if exc.status_code < 500 else "server_error"
        ))
        message = exc.detail if isinstance(exc.detail, str) else "Request failed"
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"message": message, "type": error_type}},
            headers=exc.headers,
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    if request.url.path.startswith("/v1/"):
        return JSONResponse(
            status_code=422,
            content={"error": {
                "message": "Invalid request",
                "type": "invalid_request_error",
            }},
        )
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()},
    )


@app.exception_handler(Exception)
async def internal_error_handler(request: Request, exc: Exception):
    logger.error("Unhandled request error (%s)", type(exc).__name__)
    if request.url.path.startswith("/v1/"):
        return JSONResponse(
            status_code=500,
            content={"error": {
                "message": "Internal server error",
                "type": "server_error",
            }},
        )
    return JSONResponse(
        status_code=500,
        content={"error": {"message": "Internal server error", "type": "server_error"}},
    )


def minute_window():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def _request_cost(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    return request_cost(provider, prompt_tokens, completion_tokens)


def _trace_timing(
    started: float, provider_seconds: float, first_provider_started: float | None = None,
):
    total_ms = max(0, round((time.perf_counter() - started) * 1000))
    provider_ms = max(0, round(provider_seconds * 1000))
    pre_provider_ms = max(
        0,
        round(((first_provider_started or started) - started) * 1000),
    )
    return {
        "latency_ms": total_ms,
        "provider_latency_ms": provider_ms,
        "gateway_overhead_ms": max(0, total_ms - provider_ms),
        "pre_provider_ms": pre_provider_ms,
        "post_provider_ms": max(0, total_ms - provider_ms - pre_provider_ms),
    }


def _estimate_prompt_tokens(messages: list[dict]) -> int:
    serialized = json.dumps(messages, ensure_ascii=False, separators=(",", ":"), default=str)
    return max(1, len(serialized.encode("utf-8")))


def _emit_trace(**trace):
    try:
        pipeline.emit(trace)
    except Exception as exc:
        logger.error("Trace enqueue failed (%s)", type(exc).__name__)


def _set_usage(reservation_id, usage, provider):
    prompt_tokens = max(0, int(usage.get("prompt_tokens", 0) or 0))
    completion_tokens = max(0, int(usage.get("completion_tokens", 0) or 0))
    cost = _request_cost(provider, prompt_tokens, completion_tokens)
    return settle_usage_reservation(
        reservation_id,
        actual_tokens=prompt_tokens + completion_tokens,
        actual_cost_inr=cost,
    )


async def _db_call(function, *args, **kwargs):
    return await asyncio.to_thread(function, *args, **kwargs)


def _shadow_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def _run_shadow_comparison(
    *, team_id, primary_provider, primary_output, messages, tools,
    temperature, tool_choice, max_tokens,
):
    started = time.perf_counter()
    status = "failed"
    cost = 0.0
    similarity = None
    primary_hash = _shadow_hash(primary_output)
    candidate_hash = None
    try:
        result = await call_provider(
            SHADOW_PROVIDER,
            messages,
            tools=tools,
            temperature=temperature,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
        )
        output = result.get("content") or ""
        candidate_output, _ = redact_pii(output)
        usage = result.get("usage") or {}
        prompt_tokens = max(0, int(usage.get("prompt_tokens", 0) or 0))
        completion_tokens = max(0, int(usage.get("completion_tokens", 0) or 0))
        cost = _request_cost(SHADOW_PROVIDER, prompt_tokens, completion_tokens)
        candidate_hash = _shadow_hash(candidate_output)
        primary_sample = " ".join(primary_output.casefold().split())[:4000]
        candidate_sample = " ".join(candidate_output.casefold().split())[:4000]
        similarity = difflib.SequenceMatcher(
            None, primary_sample, candidate_sample, autojunk=False,
        ).ratio()
        status = "completed"
    except Exception as exc:
        logger.error("Shadow comparison failed (%s)", type(exc).__name__)

    latency_ms = max(0, round((time.perf_counter() - started) * 1000))

    def persist():
        with connect() as con:
            con.execute("""
                INSERT INTO shadow_comparisons(
                    team_id,primary_provider,candidate_provider,status,latency_ms,
                    cost_inr,similarity,primary_hash,candidate_hash
                ) VALUES(?,?,?,?,?,?,?,?,?)
            """, (
                team_id, primary_provider, SHADOW_PROVIDER, status, latency_ms,
                cost, similarity, primary_hash, candidate_hash,
            ))

    await _db_call(persist)


def _submit_shadow(**comparison):
    if (not SHADOW_PROVIDER or SHADOW_SAMPLE_RATE <= 0
            or comparison["primary_provider"] == SHADOW_PROVIDER
            or random.random() >= SHADOW_SAMPLE_RATE):
        return False
    return shadow_runner.submit(_run_shadow_comparison(**comparison))


async def _cache_lookup(team_id, messages, request, policy):
    return await asyncio.to_thread(
        cache_get,
        team_id,
        messages,
        model=request.model,
        tools=request.tools,
        temperature=request.temperature,
        response_format=request.response_format,
        max_tokens=request.max_tokens,
        inference_context={"policy": policy},
    )


async def _cache_store(team_id, messages, response, request, policy):
    await asyncio.to_thread(
        cache_put,
        team_id,
        messages,
        response,
        model=request.model,
        tools=request.tools,
        temperature=request.temperature,
        response_format=request.response_format,
        max_tokens=request.max_tokens,
        inference_context={"policy": policy},
    )


@app.get("/health/live")
def liveness():
    return {"status": "ok"}


@app.get("/health/ready")
def readiness():
    try:
        with connect() as con:
            con.execute("SELECT 1").fetchone()
    except Exception as exc:
        logger.error("Readiness database check failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    if not pipeline.status_snapshot()["worker_alive"]:
        raise HTTPException(status_code=503, detail="Trace worker unavailable")
    return {"status": "ready"}


@app.get("/", response_class=HTMLResponse)
def root():
    index = Path(__file__).with_name("static").joinpath("index.html")
    return HTMLResponse(index.read_text(encoding="utf-8"))


@app.post("/api/eval/team")
def eval_create_team(body: TeamCreate):
    if not _eval_hooks_enabled():
        raise HTTPException(status_code=404, detail="Not found")
    return create_team_for_hook(body)


@app.get("/api/eval/providers")
def eval_providers():
    if not _eval_hooks_enabled():
        raise HTTPException(status_code=404, detail="Not found")
    return {"providers": PROVIDERS}


@app.get("/api/cache")
def cache_metrics():
    return cache_stats()


@app.get("/api/evals/worker")
def eval_worker_status():
    return evals.job_manager.status()


@app.get("/api/shadow/status")
def shadow_status():
    return {
        "provider": SHADOW_PROVIDER or None,
        "sample_rate": SHADOW_SAMPLE_RATE,
        **shadow_runner.status(),
    }


@app.get("/api/shadow/report")
def shadow_report(limit: Annotated[int, Query(ge=1, le=1000)] = 100):
    with connect() as con:
        rows = con.execute("""
            SELECT primary_provider,candidate_provider,status,COUNT(*) comparisons,
                   AVG(similarity) avg_similarity,AVG(latency_ms) avg_latency_ms,
                   SUM(cost_inr) total_cost_inr,MAX(created_at) latest_at
            FROM (
                SELECT * FROM shadow_comparisons ORDER BY id DESC LIMIT ?
            )
            GROUP BY primary_provider,candidate_provider,status
            ORDER BY latest_at DESC
        """, (limit,)).fetchall()
        count = con.execute(
            "SELECT COUNT(*) AS comparisons FROM shadow_comparisons"
        ).fetchone()["comparisons"]
    return {
        "provider": SHADOW_PROVIDER or None,
        "sample_rate": SHADOW_SAMPLE_RATE,
        "total_comparisons": count,
        "groups": [dict(row) for row in rows],
        "runtime": shadow_runner.status(),
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatRequest,
    authorization: str = Header(default=""),
    x_tomato_chaos: str = Header(default="", alias="X-Tomato-Chaos"),
):
    started = time.perf_counter()
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer API key")
    api_key = authorization[7:].strip()
    team = await _db_call(lookup_team_by_key, api_key)
    if not team:
        raise HTTPException(status_code=401, detail="Invalid API key")
    format_valid, format_error = validate_response_format(request.response_format)
    if not format_valid:
        raise HTTPException(status_code=400, detail=format_error)

    minute = minute_window()
    messages = [m.model_dump(exclude_none=True) for m in request.messages]
    sanitized_messages, _pii = redact_pii(messages)
    try:
        blocked_topics = json.loads(team["blocked_topics"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Invalid team policy configuration") from exc

    plain_text = json.dumps(sanitized_messages, ensure_ascii=False, default=str)
    topic = blocked_topic(plain_text, blocked_topics)
    if topic:
        reservation_id = await _db_call(
            reserve_usage_window, team["id"], minute, key_id=team["api_key_id"],
        )
        if not reservation_id:
            _emit_trace(
                team_id=team["id"], route=team["policy"], provider=None,
                model=request.model, prompt_tokens=0, completion_tokens=0,
                cost_inr=0, latency_ms=round((time.perf_counter() - started) * 1000),
                cache_hit=False, fallback=False, status=429, error="request_limit",
            )
            raise HTTPException(status_code=429, detail="Rate limit or team budget exceeded")
        await _db_call(
            settle_usage_reservation, reservation_id,
            actual_tokens=0, actual_cost_inr=0,
        )
        _emit_trace(
            team_id=team["id"], route=team["policy"], provider=None,
            model=request.model,
            latency_ms=round((time.perf_counter() - started) * 1000),
            cache_hit=False, fallback=False, status=400, error="blocked_topic",
        )
        raise HTTPException(status_code=400, detail=f"Blocked topic: {topic}")

    if request.tools and request.response_format:
        raise HTTPException(
            status_code=400,
            detail="tools and response_format cannot be combined in one request",
        )

    candidates_for_request = provider_order(team["policy"])
    preferred_provider = candidates_for_request[0] if candidates_for_request else None
    chaos_provider = ""
    if _eval_hooks_enabled() and x_tomato_chaos:
        prefix = "fail-provider="
        if not x_tomato_chaos.startswith(prefix):
            raise HTTPException(status_code=400, detail="Invalid chaos header")
        chaos_provider = x_tomato_chaos[len(prefix):].strip()
        if chaos_provider not in PROVIDERS:
            raise HTTPException(status_code=400, detail="Unknown chaos provider")
        candidates_for_request = provider_order(
            team["policy"], excluded={chaos_provider},
        )
    if not candidates_for_request:
        raise HTTPException(status_code=503, detail="No providers available for this route")

    if request.temperature <= 0.2:
        cached, cache_hit = await _cache_lookup(
            team["id"], sanitized_messages, request, team["policy"],
        )
    else:
        cached, cache_hit = None, False
    if cache_hit:
        reservation_id = await _db_call(
            reserve_usage_window, team["id"], minute, key_id=team["api_key_id"],
        )
        if not reservation_id:
            _emit_trace(
                team_id=team["id"], route=team["policy"], provider=None,
                model=request.model, prompt_tokens=0, completion_tokens=0,
                cost_inr=0, latency_ms=round((time.perf_counter() - started) * 1000),
                cache_hit=False, fallback=False, status=429, error="request_limit",
            )
            raise HTTPException(status_code=429, detail="Rate limit or team budget exceeded")
        await _db_call(
            settle_usage_reservation, reservation_id,
            actual_tokens=0, actual_cost_inr=0,
        )
        cached["id"] = f"chatcmpl-{uuid.uuid4().hex}"
        cached["created"] = int(time.time())
        cached["model"] = request.model
        cached["usage"] = {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        }
        cached.pop("_tomato", None)
        _emit_trace(
            team_id=team["id"], route=team["policy"], provider="cache",
            model=request.model, prompt_tokens=0, completion_tokens=0,
            cost_inr=0, latency_ms=round((time.perf_counter() - started) * 1000),
            cache_hit=True, fallback=False, status=200,
        )
        if request.stream:
            return StreamingResponse(
                _cached_stream(cached),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return cached

    if request.response_format:
        schema_instruction = (
            "Return a JSON value that conforms exactly to this response format: "
            + json.dumps(request.response_format, ensure_ascii=False, separators=(",", ":"))
        )
        sanitized_messages = [
            {"role": "system", "content": schema_instruction},
            *sanitized_messages,
        ]

    estimated_input = _estimate_prompt_tokens(sanitized_messages)
    estimated_tokens = estimated_input + request.max_tokens
    estimated_cost = max(
        _request_cost(provider, estimated_input, request.max_tokens)
        for provider in candidates_for_request
    )
    reservation_id = await _db_call(
        reserve_usage_window,
        team["id"],
        minute,
        key_id=team["api_key_id"],
        tokens=estimated_tokens,
        cost_inr=estimated_cost,
    )
    if not reservation_id:
        _emit_trace(
            team_id=team["id"], route=team["policy"], provider=None,
            model=request.model, prompt_tokens=0, completion_tokens=0,
            cost_inr=0, latency_ms=round((time.perf_counter() - started) * 1000),
            cache_hit=False, fallback=False, status=429, error="team_budget",
        )
        raise HTTPException(status_code=429, detail="Team token or INR budget exceeded")

    if request.stream and not request.response_format:
        return await _start_streaming_completion(
            request=request,
            team=team,
            messages=sanitized_messages,
            reservation_id=reservation_id,
            candidates=candidates_for_request,
            preferred_provider=preferred_provider,
            started=started,
        )

    attempted = []
    provider_used = None
    result = None
    provider_seconds = 0.0
    first_provider_started = None
    for provider in candidates_for_request:
        if breaker.open(provider):
            continue
        attempted.append(provider)
        provider_started = time.perf_counter()
        if first_provider_started is None:
            first_provider_started = provider_started
        try:
            result = await call_provider(
                provider,
                sanitized_messages,
                tools=request.tools,
                temperature=request.temperature,
                tool_choice=request.tool_choice,
                max_tokens=request.max_tokens,
            )
        except ProviderError:
            provider_seconds += time.perf_counter() - provider_started
            continue
        provider_seconds += time.perf_counter() - provider_started
        provider_used = provider
        break

    if result is None:
        await _db_call(
            settle_usage_reservation,
            reservation_id, actual_tokens=0, actual_cost_inr=0,
        )
        _emit_trace(
            team_id=team["id"], route=team["policy"], provider=None,
            model=request.model, prompt_tokens=0, completion_tokens=0,
            cost_inr=0, latency_ms=round((time.perf_counter() - started) * 1000),
            cache_hit=False, fallback=len(attempted) > 1, status=503,
            error="providers_unavailable",
        )
        raise HTTPException(status_code=503, detail="All providers failed")

    usage = result.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    completion_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    accumulated_input = prompt_tokens
    accumulated_output = completion_tokens
    output = result.get("content") or ""

    valid, _validation_error = validate_json_schema_output(
        output, request.response_format,
    )
    if not valid:
        extra_tokens = estimated_input + request.max_tokens
        extra_cost = _request_cost(
            provider_used, estimated_input, request.max_tokens,
        )
        if not await _db_call(
            increase_usage_reservation,
            reservation_id,
            additional_tokens=extra_tokens,
            additional_cost_inr=extra_cost,
        ):
            await _db_call(
                settle_usage_reservation,
                reservation_id,
                actual_tokens=accumulated_input + accumulated_output,
                actual_cost_inr=_request_cost(
                    provider_used, accumulated_input, accumulated_output,
                ),
            )
            raise HTTPException(status_code=429, detail="Team budget exceeded during JSON repair")
        repair_messages = sanitized_messages + [
            {"role": "assistant", "content": output},
            {
                "role": "user",
                "content": (
                    "Repair the previous answer. Return only valid JSON matching "
                    + json.dumps(request.response_format, ensure_ascii=False, separators=(",", ":"))
                ),
            },
        ]
        provider_started = time.perf_counter()
        if first_provider_started is None:
            first_provider_started = provider_started
        try:
            repaired = await call_provider(
                provider_used,
                repair_messages,
                temperature=0,
                max_tokens=request.max_tokens,
                tool_choice="none",
            )
        except ProviderError as exc:
            provider_seconds += time.perf_counter() - provider_started
            repaired = None
            repair_error = exc
        else:
            provider_seconds += time.perf_counter() - provider_started
            repair_error = None
        if repaired is None:
            await _db_call(
                settle_usage_reservation,
                reservation_id,
                actual_tokens=accumulated_input + accumulated_output,
                actual_cost_inr=_request_cost(
                    provider_used, accumulated_input, accumulated_output,
                ),
            )
            _emit_trace(
                team_id=team["id"], route=team["policy"], provider=provider_used,
                model=result.get("model"), prompt_tokens=accumulated_input,
                completion_tokens=accumulated_output,
                cost_inr=_request_cost(provider_used, accumulated_input, accumulated_output),
                **_trace_timing(started, provider_seconds, first_provider_started),
                cache_hit=False, fallback=provider_used != preferred_provider,
                status=502, error="json_repair_failed",
            )
            raise HTTPException(
                status_code=502,
                detail="Provider could not repair the response to the requested schema",
            ) from repair_error
        repaired_usage = repaired.get("usage") or {}
        accumulated_input += int(
            repaired_usage.get("prompt_tokens", repaired_usage.get("input_tokens", 0)) or 0
        )
        accumulated_output += int(
            repaired_usage.get("completion_tokens", repaired_usage.get("output_tokens", 0)) or 0
        )
        output = repaired.get("content") or ""
        valid, _validation_error = validate_json_schema_output(
            output, request.response_format,
        )
        if not valid:
            settled_cost = _request_cost(
                provider_used, accumulated_input, accumulated_output,
            )
            await _db_call(
                settle_usage_reservation,
                reservation_id,
                actual_tokens=accumulated_input + accumulated_output,
                actual_cost_inr=settled_cost,
            )
            _emit_trace(
                team_id=team["id"], route=team["policy"], provider=provider_used,
                model=repaired.get("model"), prompt_tokens=accumulated_input,
                completion_tokens=accumulated_output, cost_inr=settled_cost,
                **_trace_timing(started, provider_seconds, first_provider_started),
                cache_hit=False, fallback=provider_used != preferred_provider,
                status=502, error="json_schema_invalid",
            )
            raise HTTPException(
                status_code=502,
                detail="Provider response did not match the requested JSON schema",
            )
        result = repaired

    settled_cost = _request_cost(provider_used, accumulated_input, accumulated_output)
    within_budget = await _db_call(
        _set_usage,
        reservation_id,
        {"prompt_tokens": accumulated_input, "completion_tokens": accumulated_output},
        provider_used,
    )
    if not within_budget:
        _emit_trace(
            team_id=team["id"], route=team["policy"], provider=provider_used,
            model=result.get("model"), prompt_tokens=accumulated_input,
            completion_tokens=accumulated_output, cost_inr=settled_cost,
            **_trace_timing(started, provider_seconds, first_provider_started),
            cache_hit=False, fallback=provider_used != preferred_provider,
            status=429, error="team_budget_exceeded",
        )
        raise HTTPException(status_code=429, detail="Team usage budget exceeded")
    safe_tool_calls, _tool_pii = redact_pii(result.get("tool_calls") or [])
    safe_content = output
    if not request.response_format:
        safe_content, _content_pii = redact_pii(output)
    response = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result.get("model") or request.model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": safe_content,
                **({"tool_calls": safe_tool_calls} if safe_tool_calls else {}),
            },
            "finish_reason": "tool_calls" if safe_tool_calls else "stop",
        }],
        "usage": {
            "prompt_tokens": accumulated_input,
            "completion_tokens": accumulated_output,
            "total_tokens": accumulated_input + accumulated_output,
        },
    }
    fallback = provider_used != preferred_provider
    if not safe_tool_calls and not request.response_format:
        await _cache_store(
            team["id"], sanitized_messages, response, request, team["policy"],
        )

    shadow_output = safe_content or json.dumps(
        safe_tool_calls, ensure_ascii=False, separators=(",", ":"),
    )
    _submit_shadow(
        team_id=team["id"],
        primary_provider=provider_used,
        primary_output=shadow_output,
        messages=sanitized_messages,
        tools=request.tools,
        temperature=request.temperature,
        tool_choice=request.tool_choice,
        max_tokens=request.max_tokens,
    )
    _emit_trace(
        team_id=team["id"], route=team["policy"], provider=provider_used,
        model=result.get("model"), prompt_tokens=accumulated_input,
        completion_tokens=accumulated_output, cost_inr=settled_cost,
        **_trace_timing(started, provider_seconds, first_provider_started),
        cache_hit=False, fallback=fallback, status=200,
    )
    if request.stream:
        return StreamingResponse(
            _buffered_stream(response),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return response


async def _cached_stream(response):
    yield _sse_chunk(response["id"], response["model"], {
        "role": "assistant",
    }, created=response["created"])
    message = response["choices"][0]["message"]
    if message.get("content"):
        yield _sse_chunk(response["id"], response["model"], {
            "content": message["content"],
        }, created=response["created"])
    yield _sse_chunk(
        response["id"], response["model"], {},
        finish_reason=response["choices"][0].get("finish_reason"),
        created=response["created"],
    )
    yield _sse_chunk(
        response["id"], response["model"], {},
        usage=response["usage"], created=response["created"],
    )
    yield "data: [DONE]\n\n"


def _sse_chunk(response_id, model, delta, *, finish_reason=None, usage=None, created=None):
    payload = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": created or int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }
    if usage is not None:
        payload["choices"] = []
        payload["usage"] = usage
    return "data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n"


async def _buffered_stream(response):
    async for event in _cached_stream(response):
        yield event


async def _start_streaming_completion(
    *, request, team, messages, reservation_id, candidates, preferred_provider, started,
):
    attempted = []
    provider_used = None
    provider_events = None
    first_event = None
    provider_seconds = 0.0
    active_provider_started = None
    for provider in candidates:
        if breaker.open(provider):
            continue
        attempted.append(provider)
        events = stream_provider(
            provider,
            messages,
            tools=request.tools,
            temperature=request.temperature,
            tool_choice=request.tool_choice,
            max_tokens=request.max_tokens,
        )
        provider_started = time.perf_counter()
        try:
            first_event = await anext(events)
        except StopAsyncIteration:
            provider_seconds += time.perf_counter() - provider_started
            continue
        except ProviderError:
            provider_seconds += time.perf_counter() - provider_started
            continue
        provider_used = provider
        provider_events = events
        active_provider_started = provider_started
        break

    if provider_events is None:
        await _db_call(
            settle_usage_reservation,
            reservation_id, actual_tokens=0, actual_cost_inr=0,
        )
        _emit_trace(
            team_id=team["id"], route=team["policy"], provider=None,
            model=request.model, prompt_tokens=0, completion_tokens=0,
            cost_inr=0, latency_ms=round((time.perf_counter() - started) * 1000),
            cache_hit=False, fallback=len(attempted) > 1, status=503,
            error="stream_providers_unavailable",
        )
        raise HTTPException(status_code=503, detail="All providers failed")

    response_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    fallback = provider_used != preferred_provider

    async def stream_body():
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        tool_calls = {}
        content_parts = []
        model = request.model
        provider_model = request.model
        succeeded = False
        status_code = 200
        yield _sse_chunk(response_id, model, {"role": "assistant"}, created=created)
        try:
            events = _prepend_event(first_event, provider_events)
            async for event in events:
                event_type = event.get("type")
                if event_type == "identity":
                    provider_model = event.get("model") or provider_model
                elif event_type == "usage":
                    incoming = event.get("usage") or {}
                    usage["prompt_tokens"] = max(
                        usage["prompt_tokens"], int(incoming.get("prompt_tokens", 0) or 0),
                    )
                    usage["completion_tokens"] = max(
                        usage["completion_tokens"], int(incoming.get("completion_tokens", 0) or 0),
                    )
                    usage["total_tokens"] = (
                        usage["prompt_tokens"] + usage["completion_tokens"]
                    )
                elif event_type == "content":
                    text = event.get("content") or ""
                    if text:
                        content_parts.append(text)
                        yield _sse_chunk(
                            response_id, model, {"content": text}, created=created,
                        )
                elif event_type == "tool_call":
                    index = int(event.get("index", 0) or 0)
                    current = tool_calls.setdefault(index, {"index": index})
                    if event.get("id"):
                        current["id"] = event["id"]
                    if event.get("name"):
                        current.setdefault("function", {})["name"] = event["name"]
                    arguments = event.get("arguments")
                    if arguments is not None:
                        current.setdefault("function", {}).setdefault("arguments", "")
                        current["function"]["arguments"] += arguments
                    delta = {"index": index}
                    if event.get("id"):
                        delta["id"] = event["id"]
                        delta["type"] = "function"
                    if event.get("name"):
                        delta.setdefault("function", {})["name"] = event["name"]
                    if arguments is not None:
                        delta.setdefault("function", {})["arguments"] = arguments
                    yield _sse_chunk(
                        response_id, model, {"tool_calls": [delta]}, created=created,
                    )
                elif event_type == "done":
                    succeeded = True
        except ProviderError:
            status_code = 502
            yield "data: " + json.dumps({
                "error": {
                    "message": "Provider stream interrupted",
                    "type": "server_error",
                    "code": "provider_stream_error",
                },
            }, separators=(",", ":")) + "\n\n"
        finally:
            await provider_events.aclose()
            active_provider_seconds = time.perf_counter() - active_provider_started
            total_provider_seconds = provider_seconds + active_provider_seconds
            actual_cost = _request_cost(
                provider_used, usage["prompt_tokens"], usage["completion_tokens"],
            )
            settled = await _db_call(
                settle_usage_reservation,
                reservation_id,
                actual_tokens=usage["total_tokens"],
                actual_cost_inr=actual_cost,
            )
            if not settled:
                status_code = 502
                logger.error("Could not settle stream usage reservation")
            _emit_trace(
                team_id=team["id"], route=team["policy"], provider=provider_used,
                model=provider_model, prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"], cost_inr=actual_cost,
                **_trace_timing(
                    started, total_provider_seconds, active_provider_started,
                ),
                cache_hit=False, fallback=fallback,
                status=status_code if succeeded or status_code != 200 else 499,
                error=None if succeeded else "stream_interrupted",
            )
            if succeeded:
                primary_output = "".join(content_parts)
                if tool_calls and not primary_output:
                    primary_output = json.dumps(
                        tool_calls, ensure_ascii=False, separators=(",", ":"),
                    )
                primary_output, _ = redact_pii(primary_output)
                _submit_shadow(
                    team_id=team["id"],
                    primary_provider=provider_used,
                    primary_output=primary_output,
                    messages=messages,
                    tools=request.tools,
                    temperature=request.temperature,
                    tool_choice=request.tool_choice,
                    max_tokens=request.max_tokens,
                )

        if succeeded:
            finish_reason = "tool_calls" if tool_calls else "stop"
            yield _sse_chunk(
                response_id, model, {}, finish_reason=finish_reason, created=created,
            )
            yield _sse_chunk(
                response_id, model, {}, usage=usage, created=created,
            )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        stream_body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _prepend_event(first_event, events):
    yield first_event
    async for event in events:
        yield event


@app.get("/api/traces")
def traces(limit: Annotated[int, Query(ge=1, le=500)] = 100):
    with connect() as con:
        rows = con.execute("SELECT * FROM traces ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return {"traces": [dict(row) for row in rows]}


@app.get("/api/dashboard")
def dashboard():
    with connect() as con:
        total = con.execute("SELECT SUM(cost_inr) spend FROM traces").fetchone()
        ordered = con.execute("SELECT latency_ms FROM traces ORDER BY latency_ms").fetchall()
        overheads = con.execute(
            "SELECT gateway_overhead_ms FROM traces "
            "WHERE gateway_overhead_ms IS NOT NULL ORDER BY gateway_overhead_ms"
        ).fetchall()
        errors = con.execute("SELECT COUNT(*) n FROM traces WHERE status>=400").fetchone()["n"]
        count = con.execute("SELECT COUNT(*) n FROM traces").fetchone()["n"]
        cache_count = con.execute("SELECT COUNT(*) n FROM traces WHERE cache_hit=1").fetchone()["n"]
        team_rows = con.execute("""
        SELECT team_id,SUM(cost_inr) spend,COUNT(*) requests,
        AVG(latency_ms) avg_latency FROM traces GROUP BY team_id
        """).fetchall()
    latencies = [row["latency_ms"] for row in ordered]
    gateway_overheads = [row["gateway_overhead_ms"] for row in overheads]
    def percentile(values, fraction):
        if not values:
            return 0
        position = (len(values) - 1) * fraction
        lower = int(position)
        upper = min(len(values) - 1, lower + 1)
        return values[lower] + (values[upper] - values[lower]) * (position - lower)
    return {
        "requests": count,
        "p50_latency_ms": percentile(latencies, 0.50),
        "p95_latency_ms": percentile(latencies, 0.95),
        "p95_gateway_overhead_ms": percentile(gateway_overheads, 0.95),
        "error_rate": (errors / count) if count else 0,
        "spend_inr": round(total["spend"] or 0, 6),
        "cache_hit_rate": (cache_count / count) if count else 0,
        "by_team": [dict(row) for row in team_rows],
    }
