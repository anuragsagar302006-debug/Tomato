import json
import os
import re
from typing import Any

import httpx
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

ORDERS = {
    "TMO-1001": {"status": "delivered", "amount": 499.0, "eligible": True},
    "TMO-1002": {"status": "processing", "amount": 899.0, "eligible": False},
    "TMO-1003": {"status": "delivered", "amount": 1499.0, "eligible": True},
}

router = APIRouter(prefix="/api/agent", tags=["reference-agent"])
_ORDER_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_MAX_TOOL_ROUNDS = 3


class RefundRequest(BaseModel):
    order_id: str = Field(min_length=1, max_length=64)
    api_key: str | None = Field(default=None, min_length=12, max_length=512)
    chaos: str = Field(default="", max_length=100)


def get_order(order_id: str) -> dict[str, Any]:
    return ORDERS.get(
        order_id,
        {"status": "not_found", "amount": 0, "eligible": False},
    )


@router.get("/orders/{order_id}")
def order_lookup(order_id: str):
    if not _ORDER_ID.fullmatch(order_id):
        raise HTTPException(status_code=422, detail="Invalid order ID")
    return {"order_id": order_id, **get_order(order_id)}


async def _gateway_chat(
    gateway_url: str,
    api_key: str,
    payload: dict[str, Any],
    chaos: str = "",
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"}
    if chaos:
        headers["X-Tomato-Chaos"] = chaos
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=3.0)) as client:
            response = await client.post(
                f"{gateway_url.rstrip('/')}/v1/chat/completions",
                headers=headers,
                json=payload,
            )
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Gateway connection failed") from exc

    if response.status_code >= 400:
        raise HTTPException(
            status_code=502,
            detail=f"Gateway request failed with status {response.status_code}",
        )
    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Gateway returned an invalid response") from exc


@router.post("/refund")
async def refund_agent(
    body: RefundRequest,
    authorization: str = Header(default=""),
):
    if not _ORDER_ID.fullmatch(body.order_id):
        raise HTTPException(status_code=422, detail="Invalid order ID")

    api_key = authorization[7:].strip() if authorization.startswith("Bearer ") else ""
    eval_hooks_enabled = os.getenv("TOMATO_ENABLE_EVAL_HOOKS", "false").lower() in {
        "1", "true", "yes",
    }
    if not api_key and eval_hooks_enabled:
        api_key = body.api_key or ""
    if not api_key:
        raise HTTPException(status_code=401, detail="A gateway Bearer API key is required")

    chaos = body.chaos if eval_hooks_enabled else ""
    gateway_url = os.getenv("TOMATO_GATEWAY_URL", "http://127.0.0.1:8000")
    tools = [{
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up a Tomato order by its order ID",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    }]
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are Tomato's refund-resolution assistant. Before making a "
                "recommendation, look up the order with get_order. Use only the "
                "returned order facts. Never claim that a refund was issued or "
                "perform an irreversible action; provide a recommendation for "
                "human review."
            ),
        },
        {
            "role": "user",
            "content": f"Review refund eligibility for order {body.order_id}.",
        },
    ]
    tool_calls_executed = 0
    last_response: dict[str, Any] | None = None

    for _ in range(_MAX_TOOL_ROUNDS + 1):
        payload = {
            "model": "auto",
            "messages": messages,
            "tools": tools,
            "tool_choice": "required" if tool_calls_executed == 0 else "auto",
            "stream": False,
        }
        last_response = await _gateway_chat(
            gateway_url,
            api_key,
            payload,
            chaos=chaos,
        )
        choices = last_response.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise HTTPException(status_code=502, detail="Gateway returned no assistant choice")
        assistant = choices[0].get("message") or {}
        tool_calls = assistant.get("tool_calls") or []
        if not tool_calls:
            if tool_calls_executed == 0:
                raise HTTPException(
                    status_code=502,
                    detail="Refund assistant did not perform the required order lookup",
                )
            order = get_order(body.order_id)
            return {
                "order_id": body.order_id,
                "order": order,
                "recommendation": assistant.get("content") or "",
                "gateway_request_id": last_response.get("id"),
                "tool_calls_executed": tool_calls_executed,
                "refund_issued": False,
            }

        messages.append({
            "role": "assistant",
            "content": assistant.get("content"),
            "tool_calls": tool_calls,
        })
        for call in tool_calls:
            if tool_calls_executed >= _MAX_TOOL_ROUNDS:
                raise HTTPException(status_code=502, detail="Refund assistant exceeded tool-call limit")
            function = call.get("function") or {}
            if function.get("name") != "get_order":
                raise HTTPException(status_code=502, detail="Refund assistant requested an unsupported tool")
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except (TypeError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=502, detail="Refund assistant sent invalid tool arguments") from exc
            requested_order_id = arguments.get("order_id")
            if requested_order_id != body.order_id:
                raise HTTPException(status_code=502, detail="Refund assistant requested a different order")

            messages.append({
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "name": "get_order",
                "content": json.dumps(
                    {"order_id": requested_order_id, **get_order(requested_order_id)},
                    separators=(",", ":"),
                ),
            })
            tool_calls_executed += 1

    raise HTTPException(status_code=502, detail="Refund assistant did not finish after tool execution")
