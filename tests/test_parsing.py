"""Output parsing: tolerant extraction, strict validation."""

from __future__ import annotations

import pytest
from app.models import LLMOutput
from app.parsing import extract_json_object, parse_llm_output
from app.providers.base import MalformedResponseError

VALID = '{"summary": "Revenue rose 18%.", "key_points": ["Q1 beat"], "entities": []}'


def test_plain_json_object_is_parsed() -> None:
    output = parse_llm_output(VALID)

    assert isinstance(output, LLMOutput)
    assert output.summary == "Revenue rose 18%."
    assert output.key_points == ["Q1 beat"]


def test_fenced_json_is_unwrapped() -> None:
    raw = f"Here is your answer:\n```json\n{VALID}\n```\nAnything else?"

    output = parse_llm_output(raw)

    assert output.summary == "Revenue rose 18%."


def test_json_embedded_in_prose_is_isolated() -> None:
    raw = f"The model rambled first. {VALID} And then rambled some more."

    assert extract_json_object(raw) == VALID


def test_extra_fields_are_ignored() -> None:
    raw = '{"summary": "ok", "key_points": ["a"], "confidence": 0.9, "extra": {}}'

    output = parse_llm_output(raw)

    assert output.summary == "ok"
    assert not hasattr(output, "confidence")


def test_blank_key_points_are_dropped() -> None:
    raw = '{"summary": "ok", "key_points": ["a", "   ", ""]}'

    assert parse_llm_output(raw).key_points == ["a"]


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "I'm sorry, but I can't help with that request.",
        "{}",
        "{not json}",
        '{"key_points": ["missing summary"]}',
        '{"summary": "   "}',
        '["an", "array"]',
    ],
)
def test_unusable_output_raises_malformed_response(raw: str) -> None:
    with pytest.raises(MalformedResponseError):
        parse_llm_output(raw)


def test_malformed_response_is_retryable() -> None:
    """One garbage sample is usually bad luck, so the retry layer must try again."""
    error = MalformedResponseError("bad sample")

    assert error.retryable is True
    assert error.kind == "malformed_response"
