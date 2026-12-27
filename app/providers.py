import os
import time
import httpx
from typing import AsyncIterator


class CircuitBreaker:
    def __init__(self, threshold=3, reset_seconds=30):
        self.failures: dict[str, int] = {}
        self.open_until: dict[str, float] = {}
        self.threshold = threshold
        self.reset_seconds = reset_seconds

    def open(self, name: str) -> bool:
        return time.time() < self.open_until.get(name, 0)

    def failure(self, name: str):
        self.failures[name] = self.failures.get(name, 0) + 1
        if self.failures[name] >= self.threshold:
            self.open_until[name] = time.time() + self.reset_seconds

    def success(self, name: str):
        self.failures[name] = 0
        self.open_until.pop(name, None)


breaker = CircuitBreaker()
PROVIDERS = ["openai", "anthropic", "mock"]


def provider_order(policy: str) -> list[str]:
    if policy == "fastest":
        return ["mock", "openai", "anthropic"]
    if policy == "best_quality":
        return ["anthropic", "openai", "mock"]
    return ["openai", "mock", "anthropic"]


async def call_provider(name: str, messages: list[dict], tools=None,
                        temperature=None, stream=False) -> dict:
    if breaker.open(name):
        raise RuntimeError(f"provider {name} circuit is open")

    if name == "openai" and os.getenv("OPENAI_API_KEY"):
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"},
                json={"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                      "messages": messages, "tools": tools, "temperature": temperature,
                      "stream": False},
            )
            if r.status_code >= 400:
                raise RuntimeError(f"openai HTTP {r.status_code}: {r.text[:200]}")
            data = r.json()
            choice = data["choices"][0]
            breaker.success(name)
            return {
                "content": choice["message"].get("content") or "",
                "tool_calls": choice["message"].get("tool_calls"),
                "usage": data.get("usage", {}),
            }

    if name == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
        system = ""
        user_messages = []
        for message in messages:
            if message["role"] == "system":
                system += str(message["content"]) + "\n"
            else:
                user_messages.append({"role": message["role"], "content": str(message["content"])})
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": os.getenv("ANTHROPIC_API_KEY"),
                         "anthropic-version": "2023-06-01"},
                json={"model": os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
                      "max_tokens": 800, "system": system,
                      "messages": user_messages},
            )
            if r.status_code >= 400:
                raise RuntimeError(f"anthropic HTTP {r.status_code}: {r.text[:200]}")
            data = r.json()
            breaker.success(name)
            text = "".join(block.get("text", "") for block in data.get("content", [])
                           if block.get("type") == "text")
            usage = data.get("usage", {})
            return {
                "content": text,
                "tool_calls": None,
                "usage": {"prompt_tokens": usage.get("input_tokens", 0),
                          "completion_tokens": usage.get("output_tokens", 0)},
            }

    # Deterministic local provider keeps the platform useful without credentials.
    time.sleep(0.05)
    breaker.success(name)
    prompt = " ".join(str(m.get("content", "")) for m in messages)
    if tools:
        tool_call = {
            "id": "call_refund_1",
            "type": "function",
            "function": {"name": tools[0]["function"]["name"],
                         "arguments": "{}"},
        }
        content = ""
    else:
        tool_call = None
        content = f"Tomato AI [{name}] processed: {prompt[:240]}"
    return {
        "content": content,
        "tool_calls": [tool_call] if tool_call else None,
        "usage": {"prompt_tokens": max(1, len(prompt.split())),
                  "completion_tokens": max(1, len(content.split()) or 8)},
    }
