import asyncio
import json

import pytest
from fastapi import HTTPException

import app.agent as agent


def _response(message, response_id):
    return {
        "id": response_id,
        "choices": [{"message": message}],
    }


def test_refund_agent_executes_tool_round_trip(monkeypatch):
    requests = []

    async def fake_gateway_chat(gateway_url, api_key, payload, chaos=""):
        requests.append((gateway_url, api_key, payload, chaos))
        if len(requests) == 1:
            return _response({
                "role": "assistant",
                "tool_calls": [{
                    "id": "call-order",
                    "type": "function",
                    "function": {
                        "name": "get_order",
                        "arguments": json.dumps({"order_id": "TMO-1001"}),
                    },
                }],
            }, "chatcmpl-1")
        assert requests[1][2]["messages"][-1]["role"] == "tool"
        assert json.loads(requests[1][2]["messages"][-1]["content"])["eligible"] is True
        return _response({
            "role": "assistant",
            "content": "Order is eligible for a refund recommendation; human review is required.",
        }, "chatcmpl-2")

    monkeypatch.setattr(agent, "_gateway_chat", fake_gateway_chat)
    monkeypatch.setenv("TOMATO_GATEWAY_URL", "http://gateway.test")
    monkeypatch.setenv("TOMATO_ENABLE_EVAL_HOOKS", "false")

    result = asyncio.run(agent.refund_agent(
        agent.RefundRequest(order_id="TMO-1001"),
        authorization="Bearer tomato_test_key",
    ))

    assert result["order"]["eligible"] is True
    assert result["tool_calls_executed"] == 1
    assert result["refund_issued"] is False
    assert requests[0][2]["tool_choice"] == "required"
    assert requests[1][1] == "tomato_test_key"


def test_refund_agent_rejects_gateway_tool_call_for_another_order(monkeypatch):
    async def fake_gateway_chat(*args, **kwargs):
        return _response({
            "tool_calls": [{
                "id": "call-other",
                "function": {
                    "name": "get_order",
                    "arguments": '{"order_id":"TMO-1002"}',
                },
            }],
        }, "chatcmpl-1")

    monkeypatch.setattr(agent, "_gateway_chat", fake_gateway_chat)
    monkeypatch.setenv("TOMATO_ENABLE_EVAL_HOOKS", "false")

    with pytest.raises(HTTPException) as exc:
        asyncio.run(agent.refund_agent(
            agent.RefundRequest(order_id="TMO-1001"),
            authorization="Bearer tomato_test_key",
        ))

    assert exc.value.status_code == 502


def test_refund_agent_never_accepts_body_key_when_eval_hooks_disabled(monkeypatch):
    monkeypatch.setenv("TOMATO_ENABLE_EVAL_HOOKS", "false")

    with pytest.raises(HTTPException) as exc:
        asyncio.run(agent.refund_agent(
            agent.RefundRequest(order_id="TMO-1001", api_key="tomato_test_key"),
            authorization="",
        ))

    assert exc.value.status_code == 401


def test_refund_agent_allows_legacy_body_key_only_with_eval_hooks(monkeypatch):
    calls = 0

    async def fake_gateway_chat(gateway_url, api_key, payload, chaos=""):
        nonlocal calls
        calls += 1
        if calls > 1:
            return _response({
                "role": "assistant",
                "content": "Eligible for human review.",
            }, "chatcmpl-2")
        return _response({
            "role": "assistant",
            "tool_calls": [{
                "id": "call-order",
                "function": {
                    "name": "get_order",
                    "arguments": '{"order_id":"TMO-1001"}',
                },
            }],
        }, "chatcmpl-1")

    monkeypatch.setattr(agent, "_gateway_chat", fake_gateway_chat)
    monkeypatch.setenv("TOMATO_ENABLE_EVAL_HOOKS", "true")

    result = asyncio.run(agent.refund_agent(
        agent.RefundRequest(order_id="TMO-1001", api_key="tomato_test_key"),
        authorization="",
    ))
    assert result["tool_calls_executed"] == 1
    assert result["refund_issued"] is False
