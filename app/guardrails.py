import json
import re
import unicodedata
from typing import Any

try:
    import jsonschema
except ImportError:  # Keep non-schema guardrails usable in minimal installations.
    jsonschema = None


PII_PATTERNS = {
    "email": re.compile(
        r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![\w.-])",
        re.IGNORECASE,
    ),
    "aadhaar": re.compile(
        r"(?<!\d)\d{4}(?:[\s-]?\d{4}){2}(?!\d)"
    ),
    # Indian mobile numbers, optionally prefixed with +91, 91, or a trunk 0.
    # Common spaces, hyphens, dots, and parentheses are accepted as separators.
    "phone": re.compile(
        r"(?<!\d)(?:(?:\+?91|0)[\s().-]*)?[6-9](?:[\s().-]*\d){9}(?!\d)"
    ),
    "pan": re.compile(r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])", re.IGNORECASE),
}


def redact_pii(value: Any) -> tuple[Any, list[str]]:
    """Recursively redact common Indian identifiers and return found categories.

    The category list is safe to use in diagnostics: it never contains the
    matched identifier itself. One shared set ensures identifiers found in
    nested content parts and tool-call arguments are reported to the caller.
    """
    found: set[str] = set()

    def scrub_text(text: str) -> str:
        for name, pattern in PII_PATTERNS.items():
            if pattern.search(text):
                found.add(name)
                text = pattern.sub(f"[REDACTED_{name.upper()}]", text)
        return text

    def scrub(item: Any) -> Any:
        if isinstance(item, str):
            return scrub_text(item)
        if isinstance(item, list):
            return [scrub(child) for child in item]
        if isinstance(item, tuple):
            return tuple(scrub(child) for child in item)
        if isinstance(item, dict):
            return {
                scrub_text(key) if isinstance(key, str) else key: scrub(child)
                for key, child in item.items()
            }
        return item

    return scrub(value), sorted(found)


def _normalize_text(text: str) -> str:
    """Normalize compatibility characters, case, accents, and separators."""
    normalized = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text))
    normalized = "".join(
        char for char in normalized
        if not unicodedata.combining(char)
    ).casefold()
    # Treat punctuation and whitespace equivalently, so e.g. "high-risk" and
    # "high risk" follow the same policy rule.
    return " ".join(
        "".join(" " if unicodedata.category(char)[0] in {"P", "Z"} else char
                for char in normalized).split()
    )


def blocked_topic(text: str, topics: list[str]) -> str | None:
    normalized_text = _normalize_text(text)
    for topic in topics:
        normalized_topic = _normalize_text(topic) if isinstance(topic, str) else ""
        if normalized_topic and normalized_topic in normalized_text:
            return topic
    return None


def _safe_schema_error(error: Any) -> str:
    """Build a useful validation message without echoing any output value."""
    path = "$"
    for part in error.absolute_path:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            # A property name is schema metadata, but scrub it too in case an
            # incorrectly configured schema embeds an identifier in a key.
            safe_part, _ = redact_pii(str(part))
            path += f".{safe_part}"

    messages = {
        "required": "add the required property",
        "type": "provide a value of the required type",
        "enum": "use one of the values allowed by the schema",
        "const": "use the value required by the schema",
        "additionalProperties": "remove properties not allowed by the schema",
        "minLength": "provide a longer string",
        "maxLength": "provide a shorter string",
        "minimum": "increase the number to the permitted minimum",
        "maximum": "reduce the number to the permitted maximum",
        "minItems": "add more array items",
        "maxItems": "remove excess array items",
        "format": "provide a value in the required format",
        "pattern": "provide a string matching the required pattern",
    }
    action = messages.get(error.validator, "correct the value to satisfy the schema")
    return f"JSON output does not match schema at {path}: {action}."


def validate_response_format(response_format: Any) -> tuple[bool, str | None]:
    """Validate response-format configuration before making a provider call."""
    if response_format is None:
        return True, None
    if not isinstance(response_format, dict):
        return False, "Invalid response_format; expected a JSON object."
    format_type = response_format.get("type")
    if format_type == "json_object":
        return True, None
    if format_type != "json_schema":
        return False, "Unsupported response_format type; use 'json_object' or 'json_schema'."
    if jsonschema is None:
        return False, "JSON Schema validation is unavailable; install the jsonschema package."
    schema_config = response_format.get("json_schema")
    schema = schema_config.get("schema") if isinstance(schema_config, dict) else None
    if not isinstance(schema, dict):
        return False, "Invalid json_schema response_format; provide json_schema.schema."
    try:
        jsonschema.Draft202012Validator.check_schema(schema)
    except jsonschema.exceptions.SchemaError:
        return False, "Invalid JSON Schema configuration; correct the schema definition."
    return True, None


def validate_json_schema_output(
    text: str, response_format: Any
) -> tuple[bool, str | None]:
    """Validate JSON output against supported OpenAI response-format forms.

    Supported forms are ``json_object`` and ``json_schema``. Error details are
    intentionally value-free so invalid output cannot leak PII into diagnostics.
    """
    if not response_format:
        return True, None

    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, "Output is not valid JSON; return a complete JSON value."

    format_valid, format_error = validate_response_format(response_format)
    if not format_valid:
        return False, format_error
    format_type = response_format["type"]
    if format_type == "json_object":
        if not isinstance(parsed, dict):
            return False, "JSON object mode requires the output to be a JSON object."
        return True, None

    if format_type == "json_schema":
        schema_config = response_format.get("json_schema")
        schema = schema_config.get("schema") if isinstance(schema_config, dict) else None
        errors = list(jsonschema.Draft202012Validator(schema).iter_errors(parsed))
        if errors:
            return False, _safe_schema_error(errors[0])
        return True, None
