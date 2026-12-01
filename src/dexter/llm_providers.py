"""HTTP adapters loaded only when host generation is enabled."""

from __future__ import annotations

import logging
import os

import httpx

from .llm import (
    GatewayConfig,
    GenerationRequest,
    GenerationResult,
    LLMConfigurationError,
    LLMError,
    LLMInvalidRequest,
    LLMRateLimitError,
    LLMTimeoutError,
    ProviderName,
    TokenUsage,
)

logger = logging.getLogger(__name__)


class HTTPGenerationAdapter:
    def __init__(
        self,
        config: GatewayConfig,
        provider: ProviderName,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if provider in {"claude", "openrouter"} and (not api_key or not api_key.strip()):
            raise LLMConfigurationError(
                "ANTHROPIC_API_KEY" if provider == "claude" else "OPENROUTER_API_KEY"
            )
        self._provider = provider
        self._model = {
            "claude": config.claude_model,
            "lmstudio": config.lmstudio_model,
            "openrouter": config.openrouter_model,
        }[provider]
        if self._model is None:
            raise LLMConfigurationError("OPENROUTER_MODEL")
        self._url = {
            "claude": "https://api.anthropic.com/v1/messages",
            "lmstudio": f"{config.lmstudio_base_url}/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        }[provider]
        self._api_key = api_key
        self._transport = transport

    def generate(
        self, request: GenerationRequest, *, timeout_seconds: float
    ) -> GenerationResult:
        messages = [message.model_dump() for message in request.messages]
        payload: dict[str, object] = {
            "model": self._model, "max_tokens": request.max_tokens, "messages": messages
        }
        headers = {}
        if self._provider == "claude":
            headers = {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"}
            payload["messages"] = [message for message in messages if message["role"] != "system"]
            if not payload["messages"]:
                raise LLMInvalidRequest()
            system = "\n\n".join(
                message["content"] for message in messages if message["role"] == "system"
            )
            if system:
                payload["system"] = system
        elif self._provider == "openrouter":
            headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            with httpx.Client(
                timeout=timeout_seconds,
                follow_redirects=False,
                trust_env=False,
                transport=self._transport,
            ) as client:
                response = client.post(self._url, headers=headers, json=payload)
            self._raise_for_status(response.status_code)
            return self._parse_result(response.json())
        except httpx.TimeoutException:
            raise LLMTimeoutError() from None
        except (httpx.HTTPError, ValueError, TypeError, AttributeError, LookupError):
            raise LLMError() from None

    def _parse_result(self, payload: dict) -> GenerationResult:
        if self._provider == "openrouter" and "error" in payload:
            code = payload["error"].get("code")
            if type(code) is int:
                self._raise_for_status(code)
            raise LLMError()
        usage_payload = payload.get("usage")
        usage = None
        if usage_payload is not None:
            input_field = "input_tokens" if self._provider == "claude" else "prompt_tokens"
            output_field = "output_tokens" if self._provider == "claude" else "completion_tokens"
            usage = TokenUsage(
                input_tokens=usage_payload.get(input_field),
                output_tokens=usage_payload.get(output_field),
            )
        if self._provider == "claude":
            text = "\n".join(
                block["text"] for block in payload["content"] if block.get("type") == "text"
            )
        else:
            text = payload["choices"][0]["message"]["content"]
        return GenerationResult(
            text=text,
            provider=self._provider,
            model=payload.get("model", self._model),
            usage=usage,
        )

    def _raise_for_status(self, status_code: int) -> None:
        if status_code >= 300:
            logger.warning(
                "llm_provider_rejected provider=%s status_code=%d", self._provider, status_code
            )
        if status_code in {401, 402, 403}:
            raise LLMConfigurationError()
        if status_code in {400, 413, 422}:
            raise LLMInvalidRequest()
        if status_code in {408, 504}:
            raise LLMTimeoutError()
        if status_code == 429:
            raise LLMRateLimitError()
        if status_code >= 300:
            raise LLMError()


def build_adapters(config: GatewayConfig) -> dict[ProviderName, HTTPGenerationAdapter]:
    return {
        provider: HTTPGenerationAdapter(
            config,
            provider,
            api_key=(
                os.getenv("ANTHROPIC_API_KEY") if provider == "claude"
                else os.getenv("OPENROUTER_API_KEY") if provider == "openrouter"
                else None
            ),
        )
        for provider in config.providers
    }