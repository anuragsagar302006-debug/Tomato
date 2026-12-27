import asyncio
import json
import threading

import httpx
import pytest

from app import providers


class JsonResponse:
    def __init__(self, status_code, data=None, text=""):
        self.status_code = status_code
        self._data = data
        self.text = text

    def json(self):
        return self._data


class JsonClient:
    outcomes = []
    requests = []

    def __init__(self, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, headers=None, json=None):
        type(self).requests.append((url, headers, json))
        outcome = type(self).outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class StreamResponse:
    def __init__(self, status_code, lines):
        self.status_code = status_code
        self.lines = lines
        self.closed = False

    async def aiter_lines(self):
        for line in self.lines:
            yield line

    async def aclose(self):
        self.closed = True


class StreamClient:
    responses = []
    requests = []

    def __init__(self, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        type(self).requests.append((method, url, kwargs))
        return (method, url, kwargs)

    async def send(self, request, stream=False):
        return type(self).responses.pop(0)

    async def aclose(self):
        pass


@pytest.fixture(autouse=True)
def reset_provider_state(monkeypatch):
    providers.breaker.reset()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("TOMATO_PROVIDER_ORDER_CHEAPEST", raising=False)
    monkeypatch.delenv("TOMATO_PROVIDER_ORDER_FASTEST", raising=False)
    monkeypatch.delenv("TOMATO_PROVIDER_ORDER_BEST_QUALITY", raising=False)
    monkeypatch.setattr(providers.asyncio, "sleep", _no_sleep)
    yield
    providers.breaker.reset()


async def _no_sleep(_):
    return None


def test_retry_on_rate_limit_and_sanitized_errors(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    JsonClient.outcomes = [
        JsonResponse(429, text="body with test-secret"),
        JsonResponse(200, {
            "model": "gpt-test",
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }),
    ]
    JsonClient.requests = []
    monkeypatch.setattr(providers.httpx, "AsyncClient", JsonClient)
    result = asyncio.run(providers.call_provider(
        "openai", [{"role": "user", "content": "hello"}]))
    assert len(JsonClient.requests) == 2
    assert result["content"] == "ok"
    assert result["provider"] == "openai"
    assert result["model"] == "gpt-test"
    assert result["usage"] == {
        "prompt_tokens": 3, "completion_tokens": 2, "input_tokens": 3,
        "output_tokens": 2, "total_tokens": 5,
    }

    JsonClient.outcomes = [JsonResponse(503, text="do not leak secret") for _ in range(3)]
    with pytest.raises(providers.ProviderError) as error:
        asyncio.run(providers.call_provider("openai", []))
    assert "503" in str(error.value)
    assert "do not leak" not in str(error.value)
    assert "test-secret" not in str(error.value)


def test_retry_timeout_and_thread_safe_breaker(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    JsonClient.outcomes = [
        httpx.ReadTimeout("secret payload"),
        JsonResponse(200, {"choices": [{"message": {"content": "recovered"}}]}),
    ]
    JsonClient.requests = []
    monkeypatch.setattr(providers.httpx, "AsyncClient", JsonClient)
    assert asyncio.run(providers.call_provider("openai", []))["content"] == "recovered"
    assert len(JsonClient.requests) == 2

    breaker = providers.CircuitBreaker(threshold=12, reset_seconds=30)
    threads = [threading.Thread(target=lambda: [breaker.failure("mock") for _ in range(100)])
               for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert breaker.failures["mock"] == 800
    assert breaker.open("mock")
    breaker.success("mock")
    assert not breaker.open("mock")
    assert breaker.failures["mock"] == 0


def test_provider_order_and_exclusions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    assert providers.provider_order("cheapest") == ["openai", "anthropic", "mock"]
    assert providers.provider_order("fastest") == ["anthropic", "openai", "mock"]
    assert providers.provider_order("best_quality") == ["anthropic", "openai", "mock"]
    assert providers.provider_order("best_quality", excluded={"anthropic"}) == [
        "openai", "mock"]
    assert list(providers.provider_attempts("cheapest", {"openai"})) == [
        "anthropic", "mock"]


def test_policy_order_overrides_filter_configured_providers_and_exclusions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    monkeypatch.setenv("TOMATO_PROVIDER_ORDER_CHEAPEST", "anthropic,openai")
    monkeypatch.setenv("TOMATO_PROVIDER_ORDER_FASTEST", "openai,anthropic")
    monkeypatch.setenv("TOMATO_PROVIDER_ORDER_BEST_QUALITY", "openai,unknown")
    assert providers.provider_order("cheapest") == ["anthropic", "openai", "mock"]
    assert providers.provider_order("fastest") == ["openai", "anthropic", "mock"]
    # Configured providers omitted by an override retain their default rank.
    assert providers.provider_order("best_quality") == ["openai", "anthropic", "mock"]
    assert providers.provider_order("fastest", excluded={"anthropic", "mock"}) == [
        "openai"]

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert providers.provider_order("cheapest") == ["openai", "mock"]
    monkeypatch.delenv("OPENAI_API_KEY")
    assert providers.provider_order("fastest") == ["mock"]


def test_max_tokens_validation_clamping_and_payload_mapping(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(providers.httpx, "AsyncClient", JsonClient)
    JsonClient.requests = []
    JsonClient.outcomes = [JsonResponse(200, {"choices": [{"message": {"content": "ok"}}]})]
    asyncio.run(providers.call_provider("openai", [], max_tokens=40000))
    assert JsonClient.requests[-1][2]["max_tokens"] == providers.MAX_OUTPUT_TOKENS

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    JsonClient.outcomes = [JsonResponse(200, {"content": []})]
    asyncio.run(providers.call_provider("anthropic", [], max_tokens=321))
    assert JsonClient.requests[-1][2]["max_tokens"] == 321
    JsonClient.outcomes = [JsonResponse(200, {"content": []})]
    asyncio.run(providers.call_provider("anthropic", []))
    assert JsonClient.requests[-1][2]["max_tokens"] == 800

    for invalid in (0, -1, 2.5, True, "not-a-number"):
        with pytest.raises(ValueError, match="positive integer"):
            asyncio.run(providers.call_provider("mock", [], max_tokens=invalid))


def test_max_tokens_forwarded_through_stream_apis(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(providers.httpx, "AsyncClient", StreamClient)
    empty_stream = [StreamResponse(200, ["data: [DONE]"])]
    StreamClient.requests = []
    StreamClient.responses = list(empty_stream)
    asyncio.run(_collect(providers.stream_provider("openai", [], max_tokens=42)))
    assert StreamClient.requests[-1][2]["json"]["max_tokens"] == 42

    StreamClient.responses = list(empty_stream)
    asyncio.run(_collect(providers.call_provider_stream(
        "openai", [], max_tokens=43)))
    assert StreamClient.requests[-1][2]["json"]["max_tokens"] == 43

    StreamClient.responses = list(empty_stream)
    asyncio.run(providers.call_provider("openai", [], stream=True, max_tokens=44))
    assert StreamClient.requests[-1][2]["json"]["max_tokens"] == 44


def test_openai_and_anthropic_tool_conversion(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    tools = [{"type": "function", "function": {
        "name": "lookup", "parameters": {"type": "object"}}}]
    JsonClient.requests = []
    JsonClient.outcomes = [JsonResponse(200, {
        "model": "openai-model",
        "choices": [{"message": {"content": None, "tool_calls": [{
            "id": "call_a", "type": "function",
            "function": {"name": "lookup", "arguments": '{"id":1}'},
        }]}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    })]
    monkeypatch.setattr(providers.httpx, "AsyncClient", JsonClient)
    openai_result = asyncio.run(providers.call_provider(
        "openai", [{"role": "user", "content": "find"}], tools))
    assert openai_result["tool_calls"][0]["function"]["arguments"] == '{"id":1}'
    assert JsonClient.requests[0][2]["tools"][0]["function"]["name"] == "lookup"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    JsonClient.requests = []
    JsonClient.outcomes = [JsonResponse(200, {
        "model": "claude-test",
        "content": [
            {"type": "text", "text": "checking"},
            {"type": "tool_use", "id": "tool_1", "name": "lookup",
             "input": {"id": 1}},
        ],
        "usage": {"input_tokens": 4, "output_tokens": 5},
    })]
    anthropic_result = asyncio.run(providers.call_provider(
        "anthropic", [
            {"role": "system", "content": "be careful"},
            {"role": "user", "content": "find"},
            {"role": "assistant", "tool_calls": [{
                "id": "prior", "function": {"name": "lookup", "arguments": '{"id":2}'}}],
             "content": ""},
            {"role": "tool", "tool_call_id": "prior", "content": "found"},
        ], tools))
    sent = JsonClient.requests[0][2]
    assert sent["system"] == "be careful"
    assert sent["tools"][0]["name"] == "lookup"
    assert sent["messages"][1]["content"][0]["type"] == "tool_use"
    assert sent["messages"][2]["content"][0]["type"] == "tool_result"
    assert anthropic_result["content"] == "checking"
    assert anthropic_result["tool_calls"][0]["function"]["arguments"] == '{"id":1}'
    assert anthropic_result["usage"]["prompt_tokens"] == 4


def test_tool_choice_mapping_preserves_call_compatibility(monkeypatch):
    tools = [{"type": "function", "function": {
        "name": "get_order", "parameters": {"type": "object"}}}]
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    JsonClient.requests = []
    JsonClient.outcomes = [JsonResponse(200, {
        "choices": [{"message": {"content": "ok"}}],
    })]
    monkeypatch.setattr(providers.httpx, "AsyncClient", JsonClient)

    # Original five positional arguments remain stream=False.
    asyncio.run(providers.call_provider(
        "openai", [{"role": "user", "content": "hello"}], tools, 0.2, False))
    assert "tool_choice" not in JsonClient.requests[-1][2]

    JsonClient.outcomes = [JsonResponse(200, {
        "choices": [{"message": {"content": "ok"}}],
    })]
    asyncio.run(providers.call_provider(
        "openai", [{"role": "user", "content": "hello"}],
        tools=tools, tool_choice="required"))
    assert JsonClient.requests[-1][2]["tool_choice"] == "required"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    JsonClient.outcomes = [JsonResponse(200, {"content": []})]
    asyncio.run(providers.call_provider(
        "anthropic", [{"role": "user", "content": "hello"}],
        tools=tools, tool_choice="required"))
    assert JsonClient.requests[-1][2]["tool_choice"] == {"type": "any"}

    JsonClient.outcomes = [JsonResponse(200, {"content": []})]
    asyncio.run(providers.call_provider(
        "anthropic", [{"role": "user", "content": "hello"}],
        tools=tools, tool_choice={
            "type": "function", "function": {"name": "get_order"}}))
    assert JsonClient.requests[-1][2]["tool_choice"] == {
        "type": "tool", "name": "get_order"}


def test_required_mock_order_tool_and_tool_result_final_answer():
    tools = [{"type": "function", "function": {
        "name": "get_order",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    }}]
    request_messages = [{"role": "user", "content": "Please check order ID ORD-4821"}]
    initial = asyncio.run(providers.call_provider(
        "mock", request_messages, tools, tool_choice="required"))
    assert initial["content"] == ""
    assert initial["tool_calls"][0]["function"]["name"] == "get_order"
    assert json.loads(initial["tool_calls"][0]["function"]["arguments"]) == {
        "order_id": "ORD-4821"}

    followup = request_messages + [
        {"role": "assistant", "content": "", "tool_calls": initial["tool_calls"]},
        {"role": "tool", "tool_call_id": initial["tool_calls"][0]["id"],
         "content": "Order ORD-4821 is out for delivery."},
    ]
    final = asyncio.run(providers.call_provider(
        "mock", followup, tools, tool_choice="required"))
    assert final["tool_calls"] is None
    assert "out for delivery" in final["content"]

    streamed = asyncio.run(_collect(providers.call_provider_stream(
        "mock", request_messages, tools, tool_choice="required")))
    assert any(event.get("name") == "get_order" for event in streamed)


def test_openai_real_sse_stream(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    StreamClient.responses = [StreamResponse(200, [
        _data_line({"model": "gpt-stream", "choices": [{"delta": {"content": "Hi "}}]}),
        _data_line({"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "c1", "function": {"name": "lookup", "arguments": '{"x"'},
        }]}}]}),
        _data_line({"choices": [{"delta": {"tool_calls": [{
            "index": 0, "function": {"arguments": ":1}"},
        }]}}]}),
        _data_line({"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 3}}),
        "data: [DONE]",
    ])]
    StreamClient.requests = []
    monkeypatch.setattr(providers.httpx, "AsyncClient", StreamClient)
    events = asyncio.run(_collect(providers.stream_provider(
        "openai", [{"role": "user", "content": "hi"}])))
    text = "".join(event.get("content", "") for event in events
                   if event["type"] == "content")
    assert text == "Hi "
    assert any(event.get("model") == "gpt-stream" for event in events)
    calls = [event for event in events if event["type"] == "tool_call"]
    assert "".join(event.get("arguments", "") for event in calls) == '{"x":1}'
    usage = next(event["usage"] for event in events if event["type"] == "usage")
    assert usage["total_tokens"] == 5
    assert StreamClient.requests[0][2]["json"]["stream"] is True


def test_anthropic_real_sse_stream(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    StreamClient.responses = [StreamResponse(200, [
        _data_line({"type": "message_start", "message": {
            "model": "claude-stream", "usage": {"input_tokens": 3}}}),
        _data_line({"type": "content_block_start", "index": 0,
                    "content_block": {"type": "text", "text": "Hello"}}),
        _data_line({"type": "content_block_delta", "index": 0,
                    "delta": {"type": "text_delta", "text": "!"}}),
        _data_line({"type": "content_block_start", "index": 1,
                    "content_block": {"type": "tool_use", "id": "t1",
                                      "name": "lookup", "input": {}}}),
        _data_line({"type": "content_block_delta", "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": '{"a":1}'}}),
        _data_line({"type": "message_delta", "usage": {"output_tokens": 2}}),
        _data_line({"type": "message_stop"}),
    ])]
    StreamClient.requests = []
    monkeypatch.setattr(providers.httpx, "AsyncClient", StreamClient)
    events = asyncio.run(_collect(providers.stream_provider(
        "anthropic", [{"role": "user", "content": "hi"}])))
    assert "".join(e.get("content", "") for e in events if e["type"] == "content") == "Hello!"
    assert any(e.get("model") == "claude-stream" for e in events)
    assert any(e.get("arguments") == '{"a":1}' for e in events
               if e["type"] == "tool_call")
    assert StreamClient.requests[0][2]["json"]["stream"] is True


def test_mock_stream_is_deterministic_and_tool_aware():
    messages = [{"role": "user", "content": "hello tomato"}]
    first = asyncio.run(_collect(providers.stream_provider("mock", messages)))
    second = asyncio.run(_collect(providers.stream_provider("mock", messages)))
    assert first == second
    assert "".join(e.get("content", "") for e in first if e["type"] == "content") == (
        "Tomato AI [mock] processed: hello tomato")
    assert first[-1] == {"type": "done"}
    tool_events = asyncio.run(_collect(providers.stream_provider(
        "mock", messages, [{"type": "function", "function": {"name": "lookup"}}])))
    assert any(event.get("name") == "lookup" for event in tool_events)
    assert not any(event["type"] == "content" for event in tool_events)


async def _collect(async_iterator):
    return [item async for item in async_iterator]


def _data_line(data):
    return "data: " + json.dumps(data)
