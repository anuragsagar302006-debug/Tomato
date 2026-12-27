from typing import Any, Literal, Optional

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)


PolicyName = Literal["cheapest", "fastest", "best_quality"]


class TeamCreate(BaseModel):
    # Preserve the original evaluation-hook defaults and request fields.
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    rpm: int = Field(default=60, gt=0, strict=True)
    budget_inr: FiniteFloat = Field(default=1000.0, ge=0)
    blocked_topics: list[str] = Field(default_factory=list)
    policy: PolicyName = "cheapest"
    token_budget: int = Field(default=1_000_000, ge=0, strict=True)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):
        if value is not None and not value.strip():
            raise ValueError("team name must not be blank")
        return value

    @field_validator("blocked_topics")
    @classmethod
    def validate_blocked_topics(cls, value):
        if any(not topic.strip() for topic in value):
            raise ValueError("blocked topics must be non-empty strings")
        return value


class TeamUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    rpm: Optional[int] = Field(default=None, gt=0, strict=True)
    budget_inr: Optional[FiniteFloat] = Field(default=None, ge=0)
    blocked_topics: Optional[list[str]] = None
    policy: Optional[PolicyName] = None
    token_budget: Optional[int] = Field(default=None, ge=0, strict=True)

    @field_validator("blocked_topics")
    @classmethod
    def validate_blocked_topics(cls, value):
        if value is not None and any(not topic.strip() for topic in value):
            raise ValueError("blocked topics must be non-empty strings")
        return value

    @model_validator(mode="before")
    @classmethod
    def reject_null_updates(cls, value):
        if isinstance(value, dict) and any(item is None for item in value.values()):
            raise ValueError("team update fields cannot be null")
        return value


class TeamPolicyUpdate(BaseModel):
    policy: PolicyName


class PromptCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    template: str = Field(min_length=1)
    variables: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name", "template")
    @classmethod
    def validate_required_text(cls, value):
        if not value.strip():
            raise ValueError("value must not be blank")
        return value


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Any = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[list[Any]] = Field(default=None, max_length=128)


class ChatRequest(BaseModel):
    model: str = Field(default="auto", min_length=1, max_length=200)
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    stream: bool = False
    tools: Optional[list[Any]] = Field(default=None, max_length=128)
    tool_choice: Optional[Any] = None
    temperature: FiniteFloat = Field(default=0.2, ge=0, le=2)
    response_format: Optional[Any] = None
    max_tokens: int = Field(
        default=800,
        gt=0,
        le=8192,
        validation_alias=AliasChoices("max_tokens", "max_completion_tokens"),
    )

    @model_validator(mode="after")
    def validate_tool_choice(self):
        if self.tool_choice is not None and not self.tools:
            raise ValueError("tool_choice requires a non-empty tools list")
        return self
