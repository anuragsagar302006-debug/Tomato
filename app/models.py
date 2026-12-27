from pydantic import BaseModel, Field
from typing import Any, Optional


class TeamCreate(BaseModel):
    rpm: int = 60
    budget_inr: float = 1000.0
    blocked_topics: list[str] = Field(default_factory=list)


class ChatMessage(BaseModel):
    role: str
    content: Any = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[list[Any]] = None


class ChatRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage]
    stream: bool = False
    tools: Optional[list[Any]] = None
    tool_choice: Optional[Any] = None
    temperature: Optional[float] = None
    response_format: Optional[Any] = None
