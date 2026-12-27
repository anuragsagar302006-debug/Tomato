import math
import os


_DEFAULTS = {
    "openai": {"input": 13.0, "output": 52.0},
    "anthropic": {"input": 70.0, "output": 350.0},
    "mock": {"input": 0.0, "output": 0.0},
}


def price_per_million(provider: str, direction: str) -> float:
    key = f"TOMATO_{provider.upper()}_{direction.upper()}_INR_PER_MILLION"
    raw = os.getenv(key)
    value = _DEFAULTS[provider][direction] if raw is None else float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be a finite nonnegative number")
    return value


def request_cost(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens * price_per_million(provider, "input")
        + completion_tokens * price_per_million(provider, "output")
    ) / 1_000_000
