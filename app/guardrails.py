import re
import json
from typing import Any


PII_PATTERNS = {
    "phone": re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", re.I),
    "aadhaar": re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I),
}


def redact_pii(value: Any) -> tuple[Any, list[str]]:
    found = set()

    def scrub(text: str) -> str:
        for name, pattern in PII_PATTERNS.items():
            if pattern.search(text):
                found.add(name)
                text = pattern.sub(f"[REDACTED_{name.upper()}]", text)
        return text

    if isinstance(value, str):
        return scrub(value), sorted(found)
    if isinstance(value, list):
        return [redact_pii(item)[0] for item in value], sorted(found)
    if isinstance(value, dict):
        return {key: redact_pii(item)[0] for key, item in value.items()}, sorted(found)
    return value, []


def blocked_topic(text: str, topics: list[str]) -> str | None:
    lowered = text.lower()
    for topic in topics:
        if topic and topic.lower() in lowered:
            return topic
    return None


def validate_json_schema_output(text: str, response_format: Any) -> tuple[bool, str | None]:
    if not response_format:
        return True, None
    try:
        json.loads(text)
        return True, None
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc}"
