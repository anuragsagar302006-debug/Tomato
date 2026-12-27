import pytest

from app.guardrails import (
    blocked_topic,
    redact_pii,
    validate_json_schema_output,
    validate_response_format,
)


def test_redacts_indian_pii_and_reports_only_categories():
    source = (
        "Email alice.example+tag@gmail.com; mobile +91 98765-43210; "
        "Aadhaar 2345 6789 0123; PAN abcde1234f."
    )

    redacted, categories = redact_pii(source)

    assert "alice.example+tag@gmail.com" not in redacted
    assert "+91 98765-43210" not in redacted
    assert "2345 6789 0123" not in redacted
    assert "abcde1234f" not in redacted
    assert set(categories) == {"email", "phone", "aadhaar", "pan"}
    assert all(value not in str(categories) for value in (
        "alice.example+tag@gmail.com", "98765-43210", "2345 6789 0123", "abcde1234f"
    ))


def test_does_not_redact_non_pii_or_invalid_lookalikes():
    source = "Contact support at help@example and code 1234567890; PAN ABCD1234E."

    redacted, categories = redact_pii(source)

    assert redacted == source
    assert categories == []


def test_redacts_recursively_in_openai_content_parts_and_tool_arguments():
    source = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Reach person@sample.in"},
                    {"type": "image_url", "image_url": {"url": "https://example.test"}},
                ],
            }
        ],
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "arguments": (
                        '{"mobile":"09876543210","identity":"ABCDE1234F",'
                        '"nested":{"aadhaar":"3456-7890-1234"}}'
                    ),
                },
            }
        ],
    }

    redacted, categories = redact_pii(source)
    arguments = redacted["tool_calls"][0]["function"]["arguments"]

    assert "person@sample.in" not in str(redacted)
    assert "09876543210" not in arguments
    assert "ABCDE1234F" not in arguments
    assert "3456-7890-1234" not in arguments
    assert set(categories) == {"email", "phone", "aadhaar", "pan"}


def test_redacts_identifiers_in_dict_keys_and_tuple_values():
    value = {"owner@example.org": ("call +91-9876543210",)}

    redacted, categories = redact_pii(value)

    assert "owner@example.org" not in str(redacted)
    assert "9876543210" not in str(redacted)
    assert set(categories) == {"email", "phone"}


def test_blocked_topics_use_normalized_text():
    assert blocked_topic("Please discuss ＣＡＳＩＮＯ bonuses.", ["casino"]) == "casino"
    assert blocked_topic("The policy is high-risk.", ["high risk"]) == "high risk"
    assert blocked_topic("completely unrelated content", ["casino"]) is None
    assert blocked_topic("anything", ["  ", ""]) is None


def test_json_object_response_format():
    fmt = {"type": "json_object"}

    assert validate_json_schema_output('{"ok": true}', fmt) == (True, None)
    valid, error = validate_json_schema_output('["not", "an object"]', fmt)
    assert not valid
    assert "JSON object" in error


def test_invalid_json_error_does_not_echo_output():
    secret = "private.person@example.com"

    valid, error = validate_json_schema_output(
        '{"email": "' + secret,
        {"type": "json_object"},
    )

    assert not valid
    assert secret not in error
    assert "valid JSON" in error


def test_json_schema_valid_and_invalid_output():
    pytest.importorskip("jsonschema")
    fmt = {
        "type": "json_schema",
        "json_schema": {
            "name": "profile",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer", "minimum": 0},
                },
                "required": ["name", "age"],
                "additionalProperties": False,
            },
        },
    }

    assert validate_json_schema_output('{"name":"Mira","age":31}', fmt) == (True, None)

    secret = "person@example.com"
    valid, error = validate_json_schema_output(
        '{"name":"' + secret + '","age":"thirty"}',
        fmt,
    )
    assert not valid
    assert secret not in error
    assert "required type" in error


def test_invalid_schema_configuration_is_actionable_and_safe():
    pytest.importorskip("jsonschema")
    fmt = {
        "type": "json_schema",
        "json_schema": {"schema": {"type": "not-a-real-type"}},
    }

    valid, error = validate_json_schema_output("{}", fmt)

    assert not valid
    assert "Invalid JSON Schema" in error
    assert validate_response_format(fmt) == (False, error)
