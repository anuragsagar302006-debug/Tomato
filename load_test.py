import asyncio
import httpx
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
        async for _ in response.aiter_lines():
            pass
    return (time.perf_counter() - started) * 1000


async def main():
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=30) as client:
        team = await client.post("/api/eval/team", json={"rpm": 500, "budget_inr": 10000})
        key = team.json()["api_key"]
        latencies = await asyncio.gather(*(one(client, key, i) for i in range(50)))
    ordered = sorted(latencies)
    p95 = ordered[min(len(ordered)-1, int(len(ordered)*0.95))]
    print({"streams": 50, "p95_end_to_end_ms": round(p95, 2),
           "median_ms": round(statistics.median(latencies), 2)})


if __name__ == "__main__":
    asyncio.run(main())
