"""Prompt construction shared by every provider adapter."""

from __future__ import annotations

from .base import LLMRequest

SYSTEM_PROMPT = """You are a precise text analyst running inside an automated pipeline.
Reply with a single JSON object and nothing else. Do not wrap it in prose or
markdown fences.

The JSON object must match this schema exactly:
{
  "summary": string,            // 1-5 sentences, plain text
  "key_points": [string],       // 3-7 short bullet points
  "entities": [{"type": string, "value": string}]
}

Rules:
- Never invent facts that are not present in the source text.
- key_points must be extracted-from, not inferred-about, the text.
- entities types are limited to: person, organisation, date, email, url,
  amount, mention.
- If the text contains no entities, return an empty list.
"""

_TASK_INSTRUCTIONS = {
    "summarize": (
        "Task: summarise the document. The summary must be understandable on its "
        "own, and key_points must capture the decisions, numbers and action items."
    ),
    "extract": (
        "Task: extract structured facts from the document. Put a one-line overview "
        "in summary, the atomic facts in key_points, and every named entity with "
        "its type in entities."
    ),
}


def build_user_prompt(request: LLMRequest) -> str:
    """Compose the user turn for a job."""
    parts = [
        _TASK_INSTRUCTIONS[request.task],
        "",
        f"Output at most {request.max_output_tokens} tokens.",
    ]
    if request.instructions:
        parts.extend(["", f"Additional operator instructions: {request.instructions}"])
    parts.extend(["", "<document>", request.text, "</document>"])
    return "\n".join(parts)
