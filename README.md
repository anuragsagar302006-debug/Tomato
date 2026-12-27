# Tomato Internal AI Platform

Tomato is an OpenAI-compatible internal LLM gateway with a control plane, asynchronous tracing, eval runner, semantic cache, guardrails, and a refund-resolution reference agent.

## Architecture

```text
Refund Agent / Product Teams
          |
          v
OpenAI-compatible Gateway (:8000) ---- real OpenAI / Anthropic providers
          |  |  |                         + deterministic mock provider
          |  |  +--> SQLite usage/cache/trace store
          |  +------> in-process async trace queue
          +--------- > PII, blocked topics, budgets, RPM, circuit breaker

Control Plane/API + Admin Dashboard     Eval Worker
Prompt Registry                         Prompt/model comparison
```

- **Gateway:** `POST /v1/chat/completions`, Bearer keys, streaming SSE, tools, unknown models route by team policy.
- **Control plane:** teams, API keys, budgets, policies, prompts, promotions.
- **Trace pipeline:** non-blocking in-process queue; replace with Redis Streams/Kafka in production.
- **Cache:** team-isolated, cosine-similarity embedding cache with configurable TTL and threshold.
- **Guardrails:** email, phone, Aadhaar, PAN redaction; topic blocking; JSON repair retry.
- **Evals:** background prompt-v1/v2 comparisons over two models.

## Run locally

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/` for the dashboard.

Set real provider credentials in `.env` or the shell:

```powershell
$env:OPENAI_API_KEY="..."
$env:ANTHROPIC_API_KEY="..."
```

Without credentials, the mock provider proves routing and resilience.

## Docker

```powershell
docker compose up --build
```

Gateway: `http://127.0.0.1:8000`; refund agent: `http://127.0.0.1:8001`.

## Required test hooks

Create a team:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/eval/team -H "Content-Type: application/json" -d "{\"rpm\":60,\"budget_inr\":1000,\"blocked_topics\":[\"casino\"]}"
```

List providers:

```powershell
curl.exe http://127.0.0.1:8000/api/eval/providers
```

The accepted chaos header is:

```text
X-Tomato-Chaos: fail-provider=openai
X-Tomato-Chaos: fail-provider=anthropic
X-Tomato-Chaos: fail-provider=mock
```

The header forces fallback for that provider on the request.

## Reference agent

```powershell
$team = curl.exe -X POST http://127.0.0.1:8000/api/eval/team -H "Content-Type: application/json" -d "{}" | ConvertFrom-Json
curl.exe -X POST http://127.0.0.1:8000/api/agent/refund -H "Content-Type: application/json" -d (@{api_key=$team.api_key;order_id="TMO-1001"} | ConvertTo-Json)
```

Look up traces at `/api/traces` and metrics at `/api/dashboard`.

## Prompt registry and evals

```text
POST /api/prompts
POST /api/prompts/{name}/{version}/promote
POST /api/evals/runs
GET  /api/evals/runs/{run_id}
```

## Load test

With the server running:

```powershell
python load_test.py
```

The script sends 50 concurrent streams. Report the measured p95; it is not a provider-side SLA.
Measured local 50-stream probe: p95 end-to-end 1178.17 ms, median 648.93 ms.

## Test suite

```powershell
pytest -q
```
