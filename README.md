# Tomato Internal AI Platform

Tomato is an OpenAI-compatible LLM gateway with a team control plane, provider routing, usage budgets, guardrails, caching, prompt evaluations, traces, and a refund-resolution reference agent.

## Features

- `POST /v1/chat/completions` supports OpenAI-style chat messages, tools, JSON-schema validation with one repair attempt, and server-sent streaming.
- Team API keys are returned once and stored as SHA-256 verifiers. RPM is enforced per key; token/INR budgets and blocked topics are shared within each team.
- Configurable cheapest, fastest, and best-quality provider rankings; retries, per-provider circuit breakers, fallback, and an opt-in chaos-test header.
- PII redaction before provider calls, team-scoped exact and optional embedding-based cache, and asynchronous traces with observable queue status.
- Versioned prompt registry, bounded background evaluation jobs with configured provider pricing, dashboard, and a tool-using refund demo that never executes a refund.
- Optional bounded shadow traffic compares a candidate provider asynchronously; the report stores redacted-output hashes and aggregate metrics, not prompt or response text.

## Local development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:TOMATO_ENV = "development"
$env:TOMATO_ADMIN_KEY = "replace-with-a-long-random-secret"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`. The admin console keeps the admin key in tab-scoped session storage and sends it only to the same origin. Control-plane requests use `X-Tomato-Admin-Key`; production startup requires `TOMATO_ADMIN_KEY` (or `TOMATO_ADMIN_API_KEY`) with at least 32 characters.

To try the dummy refund agent, create a team in the console, copy its one-time key, and use the **Refund assistant demo** panel with sample orders `TMO-1001`, `TMO-1002`, or `TMO-1003`. The agent sends requests through the gateway and only returns a recommendation; it never executes a refund. Without provider credentials, the mock provider supports local testing.

Set provider credentials in the process environment before starting the gateway:

```powershell
$env:OPENAI_API_KEY = "..."
$env:ANTHROPIC_API_KEY = "..."
```

Without provider credentials, the deterministic mock provider can be used for development and tests.

## API and configuration

Create teams through the authenticated control plane (`POST /api/teams`). The one-time `api_key` in the response is the credential for the gateway:

```powershell
$headers = @{ "X-Tomato-Admin-Key" = $env:TOMATO_ADMIN_KEY }
$team = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/teams `
  -Headers $headers -ContentType "application/json" `
  -Body (@{ name = "support"; rpm = 60; budget_inr = 1000; token_budget = 100000 } | ConvertTo-Json)
```

Send chat requests with `Authorization: Bearer <team-api-key>`. `X-Tomato-Chaos: fail-provider=<name>` is ignored unless `TOMATO_ENABLE_EVAL_HOOKS=true`; in production, enabled eval hooks also require the admin key.

Budget and routing notes:

- RPM is enforced per UTC minute. Token and INR budgets aggregate over the UTC calendar month.
- Each active API key has an independent RPM counter. Additional keys can be created for a team without rotating existing keys; all keys remain under the team's shared monthly budgets and policies.
- Cost is calculated from the configured per-million-token rates. `TOMATO_OPENAI_INPUT_INR_PER_MILLION`, `TOMATO_OPENAI_OUTPUT_INR_PER_MILLION`, `TOMATO_ANTHROPIC_INPUT_INR_PER_MILLION`, and `TOMATO_ANTHROPIC_OUTPUT_INR_PER_MILLION` have illustrative defaults; set rates that match the deployed provider models and contract.
- Optional provider ranking overrides are `TOMATO_PROVIDER_ORDER_CHEAPEST`, `TOMATO_PROVIDER_ORDER_FASTEST`, and `TOMATO_PROVIDER_ORDER_BEST_QUALITY`.
- Semantic caching requires an OpenAI-compatible embeddings endpoint (`TOMATO_EMBEDDING_BASE_URL` and `TOMATO_EMBEDDING_MODEL`). If it is absent or unavailable, the cache falls back to exact matches.
- Request size, cache TTL, and cache similarity threshold are configurable with `TOMATO_MAX_BODY_BYTES`, `TOMATO_CACHE_TTL`, and `TOMATO_CACHE_THRESHOLD`.
- Shadow comparisons are disabled by default. Set `TOMATO_SHADOW_PROVIDER` to `openai`, `anthropic`, or `mock`, and optionally set `TOMATO_SHADOW_SAMPLE_RATE` from `0` to `1`. Real candidates require their provider API key. The bounded background runner drops new comparisons at capacity rather than delaying gateway requests. Candidate costs are reported separately from team usage and budgets.
- SQLite WAL synchronous mode defaults to `NORMAL`; set `TOMATO_SQLITE_SYNCHRONOUS` to `FULL` or `EXTRA` for stronger power-loss durability, with a possible write-throughput cost. `NORMAL` preserves transaction consistency and process-crash safety, but the most recent commits may be lost on sudden power loss.

Health endpoints are `/health/live` and `/health/ready`. Admin APIs include `/api/teams`, `/api/prompts`, `/api/evals/runs`, `/api/traces`, `/api/dashboard`, `/api/cache`, and `/api/shadow/report`. Request traces include total latency, provider-call duration, and derived gateway overhead. Dashboard gateway overhead excludes measured provider-call duration; total request latency continues to include it.

## Eval hooks and chaos testing

Eval team-creation and provider-list test endpoints are disabled by default. For local test runs, set `TOMATO_ENABLE_EVAL_HOOKS=true` before starting the server. The test hook routes are `/api/eval/team` and `/api/eval/providers`; the supported chaos values are `openai`, `anthropic`, and `mock`.

## Refund agent

The separate agent app is `app.agent_app:app`; it accepts a gateway API key and order ID, calls `get_order` through the gateway tool-call flow, and does not issue refunds. Its liveness/readiness routes are `/health/live` and `/health/ready`.

## Docker Compose

Copy `.env.example` to `.env`, replace `TOMATO_ADMIN_KEY` with a strong random value, and set provider credentials and cost rates before running:

```powershell
docker compose up --build
```

Compose binds gateway and agent ports to loopback, runs as non-root, and persists the gateway SQLite database in the `tomato-data` volume. Back up that volume and protect `.env` as a secret.

## Deployment boundary

This deployment is intentionally single-instance: SQLite is the persistence layer, traces use a bounded in-process queue, and eval jobs use an in-process bounded executor. It is not horizontally scalable or a substitute for a durable distributed job/trace queue. For multi-replica production, replace SQLite and in-process workers with shared transactional storage and a durable queue, and put the services behind a TLS-terminating ingress with appropriate network access controls.

Configure and verify provider pricing before relying on INR limits. The cost cap is enforced using estimated reservation followed by reported chat-provider usage; provider-reported usage and configured rates determine final accounting. Optional embedding-provider calls are not included in team INR usage yet, so account for them separately or use a self-hosted embedding endpoint.

## Load probe and tests

`load_test.py` sends 50 concurrent streaming requests to a running gateway. It defaults to `http://127.0.0.1:8000`; set `TOMATO_LOAD_TEST_URL` to target another local test port. Run it against the intended deployment and use its measured results; latency depends on the selected providers and network.

```powershell
.\.venv\Scripts\python.exe load_test.py
.\.venv\Scripts\python.exe -m pytest -q
```

The load probe requires `TOMATO_ENABLE_EVAL_HOOKS=true` and an otherwise idle test deployment. It reports gateway overhead as request-path latency minus time awaiting provider calls, alongside end-to-end stream latency. A local Windows run with the mock provider, SQLite WAL `NORMAL`, and 50 concurrent streams measured p50 gateway overhead of **397 ms**, p95 gateway overhead of **1,116 ms**, and p95 end-to-end latency of **1,317.82 ms**. This does **not** meet the G2 target of <50 ms p95 overhead. SQLite's serialized write path for budget reservations and settlement is the current bottleneck; achieving that target requires moving hot-path accounting to a shared low-latency store such as Redis/Postgres and re-running the probe in the deployment environment. Treat the local result as a measured baseline, not a hardware-independent guarantee.
