"""Provider adapters for OpenAI-compatible and Anthropic chat APIs."""

import asyncio
import json
import os
import re
import threading
import time
from typing import AsyncIterator, Optional

import httpx


class ProviderError(RuntimeError):
    """Sanitized provider error; deliberately excludes upstream response bodies."""


class CircuitBreaker:
    """Thread-safe per-provider circuit state."""

    def __init__(self, threshold=3, reset_seconds=30):
        self.failures: dict[str, int] = {}
        self.open_until: dict[str, float] = {}
        self.threshold = threshold
        self.reset_seconds = reset_seconds
        self._lock = threading.RLock()

    def open(self, name: str) -> bool:
        with self._lock:
            return time.monotonic() < self.open_until.get(name, 0)

    def failure(self, name: str):
        with self._lock:
            failures = self.failures.get(name, 0) + 1
            self.failures[name] = failures
            if failures >= self.threshold:
                self.open_until[name] = time.monotonic() + self.reset_seconds

    def success(self, name: str):
        with self._lock:
            self.failures[name] = 0
            self.open_until.pop(name, None)

    def reset(self, name: Optional[str] = None):
        """Reset state, primarily useful when isolating tests or deployments."""
        with self._lock:
            if name is None:
                self.failures.clear()
                self.open_until.clear()
            else:
                self.failures.pop(name, None)
                self.open_until.pop(name, None)


breaker = CircuitBreaker()
PROVIDERS = ["openai", "anthropic", "mock"]
MAX_RETRIES = 2
BASE_BACKOFF_SECONDS = 0.05
MAX_BACKOFF_SECONDS = 0.25
REQUEST_TIMEOUT_SECONDS = 20
MAX_OUTPUT_TOKENS = 32768


def _configured(name: str) -> bool:
    return bool(os.getenv(f"{name.upper()}_API_KEY"))


def provider_order(policy: str, excluded=None) -> list[str]:
    """Return deterministic policy order, always placing mock last.

    Unconfigured real providers are omitted; ``excluded`` lets the caller apply
    chaos/failover policy without changing a provider request contract.
    """
    excluded = set(excluded or ())
    defaults = {
        "cheapest": ("openai", "anthropic"),
        "fastest": ("anthropic", "openai"),
        "best_quality": ("anthropic", "openai"),
    }
    policy_name = policy if policy in defaults else "cheapest"
    configured = {provider for provider in ("openai", "anthropic")
                  if _configured(provider) and provider not in excluded}
    configured_order = os.getenv(
        f"TOMATO_PROVIDER_ORDER_{policy_name.upper()}", "")
    preferred = [name.strip().lower() for name in configured_order.split(",")
                 if name.strip().lower() in ("openai", "anthropic")]
    # Include configured providers omitted from an override using policy defaults.
    ranked = preferred + [provider for provider in defaults[policy_name]
                          if provider not in preferred]
    ordered = []
    for provider in ranked:
        if provider in configured and provider not in ordered:
            ordered.append(provider)
    if "mock" not in excluded:
        ordered.append("mock")
    return ordered


def _normalize_max_tokens(value):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("max_tokens must be a positive integer")
    try:
        normalized = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("max_tokens must be a positive integer") from None
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("max_tokens must be a positive integer")
    if normalized <= 0:
        raise ValueError("max_tokens must be a positive integer")
    return min(normalized, MAX_OUTPUT_TOKENS)


def provider_attempts(policy: str, excluded=None):
    """Reusable iterator for caller-side failover, including chaos exclusions."""
    return iter(provider_order(policy, excluded=excluded))


def _model(name: str) -> str:
    if name == "openai":
        return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if name == "anthropic":
        return os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")
    return "tomato-deterministic-v1"


def _usage(usage=None, provider=""):
    usage = usage or {}
    prompt = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
    completion = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
    try:
        prompt, completion = max(0, int(prompt)), max(0, int(completion))
    except (TypeError, ValueError):
        prompt, completion = 0, 0
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _canonical_tool_call(call, fallback_index=0):
    """Return OpenAI-compatible tool-call shape with safe JSON arguments."""
    function = call.get("function") or {}
    arguments = function.get("arguments", "{}")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, separators=(",", ":"))
    else:
        try:
            parsed = json.loads(arguments)
            arguments = json.dumps(parsed, separators=(",", ":"))
        except (TypeError, ValueError):
            arguments = "{}"
    return {
        "id": str(call.get("id") or f"call_{fallback_index}"),
        "type": "function",
        "function": {
            "name": str(function.get("name") or ""),
            "arguments": arguments,
        },
    }


def _openai_tools(tools):
    if not tools:
        return None
    converted = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if not isinstance(function, dict) or not function.get("name"):
            continue
        converted.append({
            "type": "function",
            "function": {
                "name": str(function["name"]),
                "description": str(function.get("description", "")),
                "parameters": function.get("parameters") or {"type": "object", "properties": {}},
            },
        })
    return converted or None


def _anthropic_messages(messages):
    system = []
    converted = []
    for message in messages or []:
        role = message.get("role", "user")
        content = message.get("content", "")
        if role == "system":
            if content:
                system.append(str(content))
            continue
        if role == "tool":
            converted.append({
                "role": "user",
                "content": [{"type": "tool_result",
                             "tool_use_id": str(message.get("tool_call_id", "")),
                             "content": str(content)}],
            })
            continue
        if role == "assistant" and message.get("tool_calls"):
            blocks = []
            if content:
                blocks.append({"type": "text", "text": str(content)})
            for index, call in enumerate(message["tool_calls"]):
                canonical = _canonical_tool_call(call, index)
                try:
                    arguments = json.loads(canonical["function"]["arguments"])
                except ValueError:
                    arguments = {}
                blocks.append({
                    "type": "tool_use",
                    "id": canonical["id"],
                    "name": canonical["function"]["name"],
                    "input": arguments,
                })
            converted.append({"role": "assistant", "content": blocks})
            continue
        converted.append({"role": "assistant" if role == "assistant" else "user",
                          "content": str(content)})
    return "\n".join(system), converted


def _anthropic_tools(tools):
    converted = []
    for tool in tools or []:
        function = tool.get("function", {}) if isinstance(tool, dict) else {}
        if function.get("name"):
            converted.append({
                "name": str(function["name"]),
                "description": str(function.get("description", "")),
                "input_schema": function.get("parameters") or {
                    "type": "object", "properties": {},
                },
            })
    return converted or None


def _anthropic_tool_choice(tool_choice):
    if tool_choice is None:
        return None
    if tool_choice == "required":
        return {"type": "any"}
    if tool_choice == "auto":
        return {"type": "auto"}
    if tool_choice == "none":
        return None
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function") or {}
        function_name = function.get("name")
        if function_name:
            return {"type": "tool", "name": str(function_name)}
        choice_type = tool_choice.get("type")
        if choice_type in ("any", "auto", "tool"):
            return {key: value for key, value in tool_choice.items()
                    if key in ("type", "name")}
    return None


def _request_data(name, messages, tools, temperature, stream=False,
                  tool_choice=None, max_tokens=None):
    if name == "openai":
        payload = {
            "model": _model(name),
            "messages": messages,
            "tools": _openai_tools(tools),
            "temperature": temperature,
            "stream": stream,
            **({"stream_options": {"include_usage": True}} if stream else {}),
        }
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return payload
    system, converted_messages = _anthropic_messages(messages)
    payload = {
        "model": _model(name),
        "max_tokens": max_tokens if max_tokens is not None else 800,
        "messages": converted_messages,
        "stream": stream,
    }
    if system:
        payload["system"] = system
    anthropic_tools = _anthropic_tools(tools)
    if anthropic_tools:
        payload["tools"] = anthropic_tools
        converted_choice = _anthropic_tool_choice(tool_choice)
        if converted_choice is not None:
            payload["tool_choice"] = converted_choice
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def _headers(name):
    if name == "openai":
        return {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}"}
    return {
        "x-api-key": os.getenv("ANTHROPIC_API_KEY", ""),
        "anthropic-version": "2023-06-01",
    }


def _url(name):
    return ("https://api.openai.com/v1/chat/completions" if name == "openai"
            else "https://api.anthropic.com/v1/messages")


def _retryable_status(status):
    return status == 429 or 500 <= status <= 599


async def _post_json(name, payload):
    for attempt in range(MAX_RETRIES + 1):
        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
                response = await client.post(_url(name), headers=_headers(name), json=payload)
            if _retryable_status(response.status_code):
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(min(BASE_BACKOFF_SECONDS * (2 ** attempt),
                                            MAX_BACKOFF_SECONDS))
                    continue
                raise ProviderError(f"{name} request failed (HTTP {response.status_code})")
            if response.status_code >= 400:
                raise ProviderError(f"{name} request failed (HTTP {response.status_code})")
            try:
                return response.json()
            except (ValueError, TypeError):
                raise ProviderError(f"{name} returned an invalid response")
        except (httpx.TimeoutException, TimeoutError):
            if attempt < MAX_RETRIES:
                await asyncio.sleep(min(BASE_BACKOFF_SECONDS * (2 ** attempt),
                                        MAX_BACKOFF_SECONDS))
                continue
            raise ProviderError(f"{name} request timed out") from None
        except httpx.TransportError:
            if attempt < MAX_RETRIES:
                await asyncio.sleep(min(BASE_BACKOFF_SECONDS * (2 ** attempt),
                                        MAX_BACKOFF_SECONDS))
                continue
            raise ProviderError(f"{name} transport failed") from None
    raise ProviderError(f"{name} request failed")


def _result_from_json(name, data):
    model = data.get("model") or _model(name)
    if name == "openai":
        choices = data.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        tool_calls = message.get("tool_calls") or []
        tool_calls = [_canonical_tool_call(call, i) for i, call in enumerate(tool_calls)]
        usage = _usage(data.get("usage"))
        content = message.get("content") or ""
    else:
        blocks = data.get("content") or []
        content = "".join(block.get("text", "") for block in blocks
                          if block.get("type") == "text")
        tool_calls = []
        for index, block in enumerate(blocks):
            if block.get("type") == "tool_use":
                tool_calls.append(_canonical_tool_call({
                    "id": block.get("id"),
                    "function": {
                        "name": block.get("name"),
                        "arguments": block.get("input") or {},
                    },
                }, index))
        usage = _usage(data.get("usage"))
    return {
        "content": content,
        "tool_calls": tool_calls or None,
        "usage": usage,
        "provider": name,
        "model": model,
    }


def _mock_order_id(messages):
    text = " ".join(str(message.get("content", "")) for message in messages or []
                    if message.get("role") == "user")
    match = re.search(
        r"\border(?:\s+(?:id|number))?\s*(?:is\s+|[:#-]\s*)?"
        r"([A-Za-z0-9][A-Za-z0-9_-]*)",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1) if match else ""


def _mock_selected_tool(tools, tool_choice):
    requested = None
    if isinstance(tool_choice, dict):
        requested = (tool_choice.get("function") or {}).get("name")
        requested = requested or tool_choice.get("name")
    for tool in tools or []:
        function = tool.get("function", {}) if isinstance(tool, dict) else {}
        if function.get("name") and (requested is None or function["name"] == requested):
            return function
    return {}


async def _mock_result(name, messages, tools, tool_choice=None):
    await asyncio.sleep(0.05)
    prompt = " ".join(str(message.get("content", "")) for message in messages or [])
    tool_calls = None
    has_tool_result = any(message.get("role") == "tool" for message in messages or [])
    tool_disabled = tool_choice == "none"
    if tools and not has_tool_result and not tool_disabled:
        function = _mock_selected_tool(tools, tool_choice)
        if function.get("name"):
            arguments = {}
            if function["name"] == "get_order":
                order_id = _mock_order_id(messages)
                if order_id:
                    arguments["order_id"] = order_id
            elif tool_choice == "required":
                schema = function.get("parameters") or {}
                properties = schema.get("properties") or {}
                required = schema.get("required") or []
                arguments = {key: "" for key in required if key in properties}
            tool_calls = [_canonical_tool_call({
                "id": "call_refund_1",
                "function": {"name": function["name"], "arguments": arguments},
            })]
    if tool_calls:
        content = ""
    elif has_tool_result:
        tool_output = " ".join(
            str(message.get("content", "")) for message in messages or []
            if message.get("role") == "tool"
        )
        content = f"Tomato AI [{name}] processed tool result: {tool_output[:240]}"
    else:
        content = f"Tomato AI [{name}] processed: {prompt[:240]}"
    return {
        "content": content,
        "tool_calls": tool_calls,
        "usage": _usage({
            "prompt_tokens": max(1, len(prompt.split())),
            "completion_tokens": max(1, len(content.split()) or 8),
        }),
        "provider": name,
        "model": _model(name),
    }


async def call_provider(name: str, messages: list[dict], tools=None,
                        temperature=None, stream=False,
                        tool_choice=None, max_tokens=None) -> dict:
    """Call one provider and return a normalized completion (or collect its stream)."""
    if name not in PROVIDERS:
        raise ProviderError(f"Unknown provider: {name}")
    max_tokens = _normalize_max_tokens(max_tokens)
    if breaker.open(name):
        raise ProviderError(f"{name} circuit is open")
    try:
        if name == "mock" or not _configured(name):
            result = await _mock_result(name, messages, tools, tool_choice)
        elif stream:
            result = _empty_result(name)
            async for event in stream_provider(
                    name, messages, tools, temperature, tool_choice=tool_choice,
                    max_tokens=max_tokens):
                _append_stream_event(result, event)
        else:
            data = await _post_json(
                name, _request_data(name, messages, tools, temperature,
                                    tool_choice=tool_choice, max_tokens=max_tokens))
            result = _result_from_json(name, data)
        breaker.success(name)
        return result
    except ProviderError:
        breaker.failure(name)
        raise
    except Exception:
        breaker.failure(name)
        raise ProviderError(f"{name} request failed") from None


def _empty_result(name):
    return {"content": "", "tool_calls": None, "usage": _usage(),
            "provider": name, "model": _model(name)}


def _append_stream_event(result, event):
    if event.get("type") == "content":
        result["content"] += event.get("content", "")
    elif event.get("type") == "tool_call":
        calls = result.setdefault("tool_calls", [])
        index = event.get("index", len(calls))
        while len(calls) <= index:
            calls.append({"id": f"call_{len(calls)}", "type": "function",
                          "function": {"name": "", "arguments": ""}})
        call = calls[index]
        if event.get("id"):
            call["id"] = event["id"]
        if event.get("name"):
            call["function"]["name"] += event["name"]
        call["function"]["arguments"] += event.get("arguments", "")
    elif event.get("type") == "usage":
        result["usage"] = _usage(event.get("usage"))
    elif event.get("type") == "identity":
        result["model"] = event.get("model") or result["model"]
    if result.get("tool_calls") == []:
        result["tool_calls"] = None


def _sse_payload(line):
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return payload
    try:
        return json.loads(payload)
    except (TypeError, ValueError):
        return None


async def _iter_sse(response):
    async for line in response.aiter_lines():
        payload = _sse_payload(line)
        if payload is not None:
            yield payload


async def _open_sse(name, payload):
    """Open a streaming request with retries before any upstream event is emitted."""
    for attempt in range(MAX_RETRIES + 1):
        client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS)
        try:
            response = await client.send(
                client.build_request("POST", _url(name), headers=_headers(name), json=payload),
                stream=True,
            )
            if _retryable_status(response.status_code):
                await response.aclose()
                await client.aclose()
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(min(BASE_BACKOFF_SECONDS * (2 ** attempt),
                                            MAX_BACKOFF_SECONDS))
                    continue
                raise ProviderError(f"{name} request failed (HTTP {response.status_code})")
            if response.status_code >= 400:
                await response.aclose()
                await client.aclose()
                raise ProviderError(f"{name} request failed (HTTP {response.status_code})")
            return client, response
        except (httpx.TimeoutException, TimeoutError):
            await client.aclose()
            if attempt < MAX_RETRIES:
                await asyncio.sleep(min(BASE_BACKOFF_SECONDS * (2 ** attempt),
                                        MAX_BACKOFF_SECONDS))
                continue
            raise ProviderError(f"{name} request timed out") from None
        except httpx.TransportError:
            await client.aclose()
            if attempt < MAX_RETRIES:
                await asyncio.sleep(min(BASE_BACKOFF_SECONDS * (2 ** attempt),
                                        MAX_BACKOFF_SECONDS))
                continue
            raise ProviderError(f"{name} transport failed") from None
    raise ProviderError(f"{name} request failed")


async def stream_provider(name: str, messages: list[dict], tools=None,
                          temperature=None, tool_choice=None,
                          max_tokens=None) -> AsyncIterator[dict]:
    """Yield normalized content/tool/usage events from real SSE or deterministic mock.

    Events have ``type`` values ``content``, ``tool_call``, ``usage``,
    ``identity`` and ``done``. Tool argument fragments are JSON text fragments,
    as in OpenAI's streaming protocol; consumers should assemble before parsing.
    """
    if name not in PROVIDERS:
        raise ProviderError(f"Unknown provider: {name}")
    max_tokens = _normalize_max_tokens(max_tokens)
    if breaker.open(name):
        raise ProviderError(f"{name} circuit is open")
    if name == "mock" or not _configured(name):
        result = await _mock_result(name, messages, tools, tool_choice)
        if result["tool_calls"]:
            call = result["tool_calls"][0]
            yield {"type": "tool_call", "index": 0, "id": call["id"],
                   "name": call["function"]["name"],
                   "arguments": call["function"]["arguments"]}
        else:
            text = result["content"]
            for start in range(0, len(text), 24):
                yield {"type": "content", "content": text[start:start + 24]}
        yield {"type": "usage", "usage": result["usage"]}
        yield {"type": "identity", "provider": name, "model": result["model"]}
        yield {"type": "done"}
        breaker.success(name)
        return

    client = None
    response = None
    emitted = False
    try:
        client, response = await _open_sse(
            name, _request_data(name, messages, tools, temperature, stream=True,
                                tool_choice=tool_choice, max_tokens=max_tokens))
        if name == "openai":
            async for event in _iter_sse(response):
                if event == "[DONE]":
                    break
                model = event.get("model")
                if model:
                    yield {"type": "identity", "provider": name, "model": model}
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        emitted = True
                        yield {"type": "content", "content": content}
                    for tool in delta.get("tool_calls") or []:
                        function = tool.get("function") or {}
                        emitted = True
                        yield {
                            "type": "tool_call",
                            "index": tool.get("index", 0),
                            "id": tool.get("id"),
                            "name": function.get("name", ""),
                            "arguments": function.get("arguments", ""),
                        }
                if event.get("usage") is not None:
                    yield {"type": "usage", "usage": _usage(event["usage"])}
        else:
            current_tools = {}
            async for event in _iter_sse(response):
                if not isinstance(event, dict):
                    continue
                event_type = event.get("type")
                if event_type == "message_start":
                    message = event.get("message") or {}
                    yield {"type": "identity", "provider": name,
                           "model": message.get("model") or _model(name)}
                    if message.get("usage"):
                        yield {"type": "usage", "usage": _usage(message["usage"])}
                elif event_type == "content_block_start":
                    index = event.get("index", 0)
                    block = event.get("content_block") or {}
                    if block.get("type") == "tool_use":
                        current_tools[index] = block
                        emitted = True
                        yield {"type": "tool_call", "index": index,
                               "id": block.get("id"), "name": block.get("name", ""),
                               "arguments": ""}
                    elif block.get("type") == "text" and block.get("text"):
                        emitted = True
                        yield {"type": "content", "content": block["text"]}
                elif event_type == "content_block_delta":
                    index = event.get("index", 0)
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        emitted = True
                        yield {"type": "content", "content": delta["text"]}
                    elif delta.get("type") == "input_json_delta":
                        emitted = True
                        yield {"type": "tool_call", "index": index,
                               "arguments": delta.get("partial_json", "")}
                elif event_type == "message_delta":
                    usage = event.get("usage")
                    if usage:
                        yield {"type": "usage", "usage": _usage(usage)}
        breaker.success(name)
        yield {"type": "done"}
    except ProviderError:
        breaker.failure(name)
        raise
    except (httpx.TimeoutException, TimeoutError):
        breaker.failure(name)
        raise ProviderError(f"{name} stream timed out") from None
    except httpx.TransportError:
        breaker.failure(name)
        # Retrying after yielding data could duplicate output; fail safely.
        raise ProviderError(f"{name} stream transport failed") from None
    except Exception:
        breaker.failure(name)
        raise ProviderError(f"{name} stream failed") from None
    finally:
        if response is not None:
            await response.aclose()
        if client is not None:
            await client.aclose()


async def call_provider_stream(name: str, messages: list[dict], tools=None,
                               temperature=None,
                               tool_choice=None,
                               max_tokens=None) -> AsyncIterator[dict]:
    """Alias with an explicit name for callers preferring the call_provider API family."""
    async for event in stream_provider(
            name, messages, tools, temperature, tool_choice=tool_choice,
            max_tokens=max_tokens):
        yield event
