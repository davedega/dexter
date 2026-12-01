"""Host startup and installed-plugin composition."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI

from .chat import create_app
from .config import ConfigurationError, load_environment
from .conversation import ConversationService
from .host_assistant import HOST_NAME, HostAssistant
from .llm import GatewayConfig, LLMConfigurationError
from .llm_gateway import LLMGateway
from .plugins import CapabilityGateway, ToolSpec, discover_plugins, register_plugins

logger = logging.getLogger(__name__)


def build_app():
    load_environment()
    utterance_setting = os.getenv("DEXTER_LOG_UTTERANCES", "0").strip()
    if utterance_setting not in {"0", "1"}:
        raise ConfigurationError("DEXTER_LOG_UTTERANCES must be 0 or 1.")
    allowlist = [item.strip() for item in os.getenv("DEXTER_PLUGIN_ALLOWLIST", "").split(",") if item.strip()]
    config = (
        GatewayConfig.from_env()
        if os.getenv("DEXTER_LLM_PROVIDERS", "").strip()
        else GatewayConfig()
    )
    llm_gateway = None
    gateway = CapabilityGateway()
    if config.providers:
        try:
            from .llm_providers import build_adapters
        except ImportError:
            raise LLMConfigurationError() from None
        llm_gateway = LLMGateway(config, build_adapters(config))
        gateway = CapabilityGateway(
            [ToolSpec("llm.generate", "llm.generate", bind_context=True)],
            {"llm.generate": llm_gateway.generate},
        )
    plugins = discover_plugins(allowlist)
    registry = register_plugins(plugins, gateway)
    logger.info(
        "plugins_registered count=%d names=%s",
        len(plugins),
        ",".join(sorted(registry.plugins)),
    )
    host = None
    if llm_gateway is not None and os.getenv("DEXTER_HOST_LLM", "on").strip().casefold() not in {
        "off", "0", "false", "no",
    }:
        try:
            host = HostAssistant(
                partial(llm_gateway.generate, HOST_NAME),
                timeout_seconds=float(os.getenv("DEXTER_HOST_LLM_TIMEOUT_SECONDS", "60")),
            )
        except ValueError:
            raise LLMConfigurationError() from None
    logger.info("host_llm_routing enabled=%s", host is not None)
    service = ConversationService(registry, gateway, host=host)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            if llm_gateway is not None:
                llm_gateway.close()

    return create_app(service, lifespan=lifespan, log_utterances=utterance_setting == "1")
