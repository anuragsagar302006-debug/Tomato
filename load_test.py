import asyncio
import math
import httpx
import os
import statistics
import time


async def one(client, key, index):
    started = time.perf_counter()
    async with client.stream(
        "POST", "/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}",
                 "X-Tomato-Chaos": "fail-provider=openai"},
        json={"model": "auto", "messages": [{"role": "user", "content": f"load test {index}"}],
              "stream": True},
    ) as response:
        response.raise_for_status()
        async for _ in response.aiter_lines():
            pass
    return (time.perf_counter() - started) * 1000


def percentile(values, fraction):
    if not values:
        raise ValueError("Cannot calculate a percentile without measurements")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1)]


async def main():
    base_url = os.getenv("TOMATO_LOAD_TEST_URL", "http://127.0.0.1:8000")
    admin_key = os.getenv("TOMATO_ADMIN_API_KEY") or os.getenv("TOMATO_ADMIN_KEY")
    admin_headers = {"X-Tomato-Admin-Key": admin_key} if admin_key else {}
    async with httpx.AsyncClient(base_url=base_url, timeout=30) as client:
        previous = await client.get("/api/traces?limit=1", headers=admin_headers)
        previous.raise_for_status()
        old_traces = previous.json().get("traces", [])
        baseline_id = max((trace["id"] for trace in old_traces), default=0)

        team = await client.post(
            "/api/eval/team", headers=admin_headers,
            json={"rpm": 500, "budget_inr": 10000},
        )
        team.raise_for_status()
        key = team.json()["api_key"]
        latencies = await asyncio.gather(*(one(client, key, i) for i in range(50)))
        traces = []
        for _ in range(100):
            response = await client.get("/api/traces?limit=500", headers=admin_headers)
            response.raise_for_status()
            traces = [
                trace for trace in response.json().get("traces", [])
                if trace["id"] > baseline_id
            ]
            if len(traces) >= 50:
                break
            await asyncio.sleep(0.05)

    measurements = [
        trace["gateway_overhead_ms"] for trace in traces
        if trace.get("gateway_overhead_ms") is not None
    ]
    pre_provider = [
        trace["pre_provider_ms"] for trace in traces
        if trace.get("pre_provider_ms") is not None
    ]
    post_provider = [
        trace["post_provider_ms"] for trace in traces
        if trace.get("post_provider_ms") is not None
    ]
    if len(measurements) < 50:
        raise RuntimeError(
            f"Expected 50 completed gateway timing traces; found {len(measurements)}. "
            "Run this probe against an otherwise idle test deployment."
        )
    print({
        "streams": 50,
        "p95_gateway_overhead_ms": percentile(measurements[:50], 0.95),
        "p50_gateway_overhead_ms": percentile(measurements[:50], 0.50),
        "p95_pre_provider_ms": percentile(pre_provider[:50], 0.95),
        "p95_post_provider_ms": percentile(post_provider[:50], 0.95),
        "p95_end_to_end_ms": round(percentile(latencies, 0.95), 2),
        "median_end_to_end_ms": round(statistics.median(latencies), 2),
        "gateway_overhead_measurement": "route latency minus provider-call duration",
    })


if __name__ == "__main__":
    asyncio.run(main())
