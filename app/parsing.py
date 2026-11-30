"""Tolerant extraction + strict validation of model output.

Providers return text; the pipeline needs a document. Anything that cannot be
validated becomes a :class:`MalformedResponseError`, which the retry layer
treats as retryable and the DLQ records as ``malformed_response``.
"""

from __future__ import annotations

import json
import re

from .models import LLMOutput
from .providers.base import MalformedResponseError

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw: str) -> str:
    """Best-effort isolation of the JSON object inside a completion."""
    text = (raw or "").strip()
    if not text:
        raise MalformedResponseError("provider returned an empty completion")

    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()

    if text.startswith("{") and text.endswith("}"):
        return text

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise MalformedResponseError(
            f"provider returned non-JSON output: {text[:120]!r}"
        )
    return text[start : end + 1]


def parse_llm_output(raw: str) -> LLMOutput:
    """Parse and validate a completion into :class:`LLMOutput`."""
    candidate = extract_json_object(raw)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise MalformedResponseError(
            f"provider returned invalid JSON: {exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise MalformedResponseError("provider returned JSON that is not an object")

    try:
        return LLMOutput.model_validate(data)
    except ValueError as exc:  # pydantic.ValidationError is a ValueError
        raise MalformedResponseError(
            f"provider output failed schema validation: {exc}"
        ) from exc
