"""Provider-neutral generation contract and host-owned configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from decimal import Decimal
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

ProviderName = Literal["claude", "lmstudio", "openrouter"]


class LLMError(RuntimeError):
    """Safe public generation error; provider exception details stay private."""

    code = "provider_failure"
    message = "The model provider could not complete the request."

    def __init__(self) -> None:
        super().__init__(self.message)


class LLMConfigurationError(LLMError):
    code = "configuration"
    message = "LLM generation is not configured correctly."

    def __init__(self, setting: str | None = None) -> None:
        messages = {
            "ANTHROPIC_API_KEY": "Set ANTHROPIC_API_KEY to enable Claude.",
            "OPENROUTER_API_KEY": "Set OPENROUTER_API_KEY to enable OpenRouter.",
            "OPENROUTER_MODEL": "Set OPENROUTER_MODEL to an explicit organization/model:free ID.",
            "OPENROUTER_MODEL_PLACEHOLDER": (
                "Replace the OPENROUTER_MODEL example with a real :free model ID."
            ),
        }
        self.message = messages.get(setting, self.message)
        super().__init__()


class LLMInvalidRequest(LLMError):
    code = "invalid_request"
    message = "The generation request is not supported or exceeds configured limits."


class LLMTimeoutError(LLMError):
    code = "timeout"
    message = "The generation request timed out."


class LLMRateLimitError(LLMError):
    code = "rate_limit"
    message = "The model provider is rate limiting requests."


class LLMCapacityError(LLMError):
    code = "capacity"
    message = "The model provider is at its configured concurrency limit."


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class GenerationMessage(ContractModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class GenerationRequest(ContractModel):
    messages: tuple[GenerationMessage, ...] = Field(min_length=1)
    max_tokens: int = Field(default=3000, gt=0)
    provider: ProviderName | None = None


class TokenUsage(ContractModel):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class GenerationResult(ContractModel):
    text: str = Field(min_length=1)
    provider: ProviderName
    model: str = Field(min_length=1)
    usage: TokenUsage | None = None
    estimated_cost: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    currency: Literal["USD"] | None = None

    @field_validator("text")
    @classmethod
    def nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Generated text must not be blank")
        return value

    @model_validator(mode="after")
    def cost_has_currency(self) -> GenerationResult:
        if (self.estimated_cost is None) != (self.currency is None):
            raise ValueError("Estimated cost and currency must be supplied together")
        return self


class GatewayConfig(ContractModel):
    providers: tuple[ProviderName, ...] = ()
    default_provider: ProviderName | None = None
    claude_model: str = Field(default="claude-sonnet-5", min_length=1)
    lmstudio_model: str = Field(
        default="qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive", min_length=1
    )
    lmstudio_base_url: str = "http://localhost:1234/v1"
    openrouter_model: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*:free$",
    )
    max_input_characters: int = Field(default=100_000, gt=0)
    max_output_tokens: int = Field(default=4096, gt=0)
    request_timeout_seconds: float = Field(default=90.0, gt=0, allow_inf_nan=False)
    max_concurrent_per_provider: int = Field(default=4, gt=0)

    @field_validator("claude_model", "lmstudio_model")
    @classmethod
    def nonblank_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Model names must not be blank")
        return value

    @field_validator("lmstudio_base_url")
    @classmethod
    def valid_endpoint(cls, value: str) -> str:
        endpoint = urlsplit(value)
        if (
            endpoint.scheme not in {"http", "https"}
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.query
            or endpoint.fragment
            or endpoint.port == 0
        ):
            raise ValueError("LM Studio requires an HTTP(S) endpoint without credentials or query")
        return value.rstrip("/")

    @model_validator(mode="after")
    def valid_routing(self) -> GatewayConfig:
        if len(set(self.providers)) != len(self.providers):
            raise ValueError("Enabled providers must be unique")
        if self.default_provider is not None and self.default_provider not in self.providers:
            raise ValueError("The default provider must be enabled")
        if "openrouter" in self.providers and self.openrouter_model is None:
            raise ValueError("OpenRouter requires an explicit free model ID")
        return self

    def provider_for(self, request: GenerationRequest) -> ProviderName:
        if not self.providers:
            raise LLMConfigurationError()
        provider = request.provider or self.default_provider or self.providers[0]
        if provider not in self.providers:
            raise LLMInvalidRequest()
        if (
            sum(len(message.content) for message in request.messages) > self.max_input_characters
            or request.max_tokens > self.max_output_tokens
        ):
            raise LLMInvalidRequest()
        return provider

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> GatewayConfig:
        environment = os.environ if environ is None else environ
        providers = tuple(
            value.strip()
            for value in environment.get("DEXTER_LLM_PROVIDERS", "").split(",")
            if value.strip()
        )
        values: dict[str, object] = {"providers": providers}
        settings = {
            "LLM_PROVIDER": ("default_provider", str),
            "CLAUDE_MODEL": ("claude_model", str),
            "LMSTUDIO_MODEL": ("lmstudio_model", str),
            "LMSTUDIO_BASE_URL": ("lmstudio_base_url", str),
            "OPENROUTER_MODEL": ("openrouter_model", str),
            "DEXTER_LLM_MAX_INPUT_CHARACTERS": ("max_input_characters", int),
            "DEXTER_LLM_MAX_OUTPUT_TOKENS": ("max_output_tokens", int),
            "DEXTER_LLM_TIMEOUT_SECONDS": ("request_timeout_seconds", float),
            "DEXTER_LLM_MAX_CONCURRENT": ("max_concurrent_per_provider", int),
        }
        try:
            if "openrouter" in providers and not environment.get("OPENROUTER_MODEL", "").strip():
                raise LLMConfigurationError("OPENROUTER_MODEL")
            if (
                "openrouter" in providers
                and environment.get("OPENROUTER_MODEL") == "organization/model:free"
            ):
                raise LLMConfigurationError("OPENROUTER_MODEL_PLACEHOLDER")
            for variable, (field, convert) in settings.items():
                if variable in environment:
                    values[field] = convert(environment[variable])
            return cls.model_validate(values)
        except (ValueError, ValidationError):
            raise LLMConfigurationError() from None