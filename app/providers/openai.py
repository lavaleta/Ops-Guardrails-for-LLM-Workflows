"""OpenAI Chat Completions adapter (JSON mode)."""

from __future__ import annotations

from typing import Any

import httpx

from ._http import post_json
from .base import LLMRequest, LLMResponse, PermanentProviderError, TransientError
from .prompts import SYSTEM_PROMPT, build_user_prompt

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAIProvider:
    """Calls ``POST /chat/completions`` with ``response_format=json_object``."""

    name = "openai"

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
        return True, f"openai model {self.model}"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def complete(self, request: LLMRequest, *, job_id: str) -> LLMResponse:
        if not self._api_key:
            raise PermanentProviderError(
                "openai provider is not configured: set LLM_API_KEY",
                status_code=401,
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(request)},
            ],
        }
        data = await post_json(
            self._client,
            "/chat/completions",
            provider=self.name,
            payload=payload,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                # OpenAI deduplicates retried POSTs on this header.
                "Idempotency-Key": job_id,
            },
        )

        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise TransientError(
                f"openai response is missing choices[0].message.content: {exc}"
            ) from exc
        if not isinstance(text, str) or not text.strip():
            raise TransientError("openai returned an empty completion")

        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=str(data.get("model") or self.model),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        )
