"""Anthropic Messages API adapter."""

from __future__ import annotations

from typing import Any

import httpx

from ._http import post_json
from .base import LLMRequest, LLMResponse, PermanentProviderError, TransientError
from .prompts import SYSTEM_PROMPT, build_user_prompt

ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_BASE_URL = "https://api.anthropic.com"


class AnthropicProvider:
    """Calls ``POST /v1/messages``."""

    name = "anthropic"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        base_url: str | None = None,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=(base_url or DEFAULT_BASE_URL).rstrip("/"),
            timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
        )

    def ready(self) -> tuple[bool, str]:
        if not self._api_key:
            return False, "LLM_API_KEY is not set"
        return True, f"anthropic model {self.model}"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def complete(self, request: LLMRequest, *, job_id: str) -> LLMResponse:
        if not self._api_key:
            raise PermanentProviderError(
                "anthropic provider is not configured: set LLM_API_KEY",
                status_code=401,
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": build_user_prompt(request)}],
        }
        data = await post_json(
            self._client,
            "/v1/messages",
            provider=self.name,
            payload=payload,
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                # Anthropic ignores unknown headers; sent anyway so retries of the
                # same job are traceable end to end.
                "Idempotency-Key": job_id,
            },
        )

        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise TransientError("anthropic response is missing the content blocks")

        text = "".join(
            block.get("text", "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
        if not text:
            raise TransientError("anthropic returned no text content")

        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=str(data.get("model") or self.model),
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
        )
