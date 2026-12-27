import httpx
from fastapi import APIRouter

ORDERS = {
    "TMO-1001": {"status": "delivered", "amount": 499.0, "eligible": True},
    "TMO-1002": {"status": "processing", "amount": 899.0, "eligible": False},
    "TMO-1003": {"status": "delivered", "amount": 1499.0, "eligible": True},
}

router = APIRouter(prefix="/api/agent", tags=["reference-agent"])


def get_order(order_id: str):
    return ORDERS.get(order_id, {"status": "not_found", "amount": 0, "eligible": False})


@router.get("/orders/{order_id}")
def order_lookup(order_id: str):
    return {"order_id": order_id, **get_order(order_id)}


@router.post("/refund")
async def refund_agent(body: dict):
    api_key = body["api_key"]
    order_id = body.get("order_id", "")
    order = get_order(order_id)
    tools = [{
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up a Tomato order",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                            "required": ["order_id"]},
        }
    }]
    payload = {
        "model": "auto",
        "messages": [
            {"role": "system", "content": "You are Tomato's refund resolution agent. Use order data only. Never expose PII."},
            {"role": "user", "content": f"Resolve refund for order {order_id}. Order state: {order}"},
        ],
        "tools": tools,
        "stream": False,
    }
    base_url = body.get("gateway_url", "http://127.0.0.1:8000")
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}",
                     "X-Tomato-Chaos": body.get("chaos", "")},
            json=payload,
        )
    return {"order": order, "gateway_status": response.status_code,
            "gateway_response": response.json()}
