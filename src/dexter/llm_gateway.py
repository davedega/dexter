"""Bounded, request-scoped execution of provider-neutral generation."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from .llm import (
    GatewayConfig,
    GenerationRequest,
    GenerationResult,
    LLMCapacityError,
    LLMConfigurationError,
    LLMError,
    LLMInvalidRequest,
    LLMTimeoutError,
    ProviderName,
)

logger = logging.getLogger(__name__)


class GenerationAdapter(Protocol):
    def generate(
        self, request: GenerationRequest, *, timeout_seconds: float
    ) -> GenerationResult: ...


class LLMGateway:
    def __init__(
        self, config: GatewayConfig, adapters: Mapping[ProviderName, GenerationAdapter]
    ) -> None:
        if set(config.providers) != set(adapters):
            raise LLMConfigurationError()
        self._config = config
        self._adapters = dict(adapters)
        self._capacity = {
            provider: threading.BoundedSemaphore(config.max_concurrent_per_provider)
            for provider in config.providers
        }
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, len(adapters) * config.max_concurrent_per_provider),
            thread_name_prefix="dexter-llm",
        )

    def generate(
        self,
        plugin_name: str,
        request_id: str,
        /,
        *,
        request: GenerationRequest,
        timeout_seconds: float | None = None,
    ) -> GenerationResult:
        """Generate within the configured timeout; callers may only shorten it."""
        started = time.monotonic()
        limit = self._config.request_timeout_seconds
        provider = None
        result = None
        outcome = "provider_failure"
        try:
            if not isinstance(request, GenerationRequest):
                raise LLMInvalidRequest()
            if timeout_seconds is not None:
                if isinstance(timeout_seconds, bool) or not isinstance(
                    timeout_seconds, (int, float)
                ) or not timeout_seconds > 0:
                    raise LLMInvalidRequest()
                limit = min(limit, float(timeout_seconds))
            provider = self._config.provider_for(request)
            capacity = self._capacity[provider]
            if not capacity.acquire(blocking=False):
                raise LLMCapacityError()
            try:
                future = self._executor.submit(
                    self._invoke,
                    provider,
                    request,
                    capacity,
                    started + limit,
                )
            except RuntimeError:
                capacity.release()
                raise LLMConfigurationError() from None
            remaining = limit - (time.monotonic() - started)
            try:
                result = future.result(timeout=max(0, remaining))
            except TimeoutError:
                raise LLMTimeoutError() from None
            if time.monotonic() - started > limit:
                raise LLMTimeoutError()
            if not isinstance(result, GenerationResult) or result.provider != provider:
                result = None
                raise LLMError()
            outcome = "success"
            return result
        except LLMError as error:
            outcome = error.code
            raise
        except (TypeError, ValueError, RuntimeError, OSError, LookupError):
            raise LLMError() from None
        finally:
            usage = result.usage if isinstance(result, GenerationResult) else None
            logger.info(
                "llm_generation plugin=%s request_id=%s provider=%s model=%s "
                "outcome=%s latency_ms=%.1f input_tokens=%s output_tokens=%s "
                "estimated_cost=%s currency=%s",
                plugin_name,
                request_id,
                provider,
                result.model if isinstance(result, GenerationResult) else None,
                outcome,
                (time.monotonic() - started) * 1000,
                usage.input_tokens if usage else None,
                usage.output_tokens if usage else None,
                result.estimated_cost if isinstance(result, GenerationResult) else None,
                result.currency if isinstance(result, GenerationResult) else None,
            )

    def _invoke(
        self,
        provider: ProviderName,
        request: GenerationRequest,
        capacity: threading.BoundedSemaphore,
        deadline: float,
    ) -> GenerationResult:
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LLMTimeoutError()
            return self._adapters[provider].generate(request, timeout_seconds=remaining)
        finally:
            capacity.release()

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)