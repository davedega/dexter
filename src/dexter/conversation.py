"""Manifest-based intent classification and conversation execution."""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .host_assistant import HostAssistant, HostDecision, RoutableAgent
from .plugins import AgentContext, CapabilityGateway, PluginRegistry

logger = logging.getLogger(__name__)


class SessionError(ValueError):
    """An unknown, expired, or unauthorized conversation session."""


@dataclass
class Conversation:
    token_digest: bytes
    expires_at: float
    state: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)
    active_plugin: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionStore:
    """Bounded process-local sessions with expiring bearer tokens."""

    def __init__(self, *, ttl_seconds: int = 3600, max_sessions: int = 10_000) -> None:
        if ttl_seconds < 1 or max_sessions < 1:
            raise ValueError("Session limits must be positive")
        self._ttl_seconds = ttl_seconds
        self._max_sessions = max_sessions
        self._sessions: dict[str, Conversation] = {}
        self._lock = threading.Lock()

    def create(self) -> tuple[str, str]:
        with self._lock:
            self._expire_locked()
            if len(self._sessions) >= self._max_sessions:
                raise RuntimeError("Chat session capacity reached")
            conversation_id = secrets.token_urlsafe(18)
            token = secrets.token_urlsafe(32)
            self._sessions[conversation_id] = Conversation(
                token_digest=hashlib.sha256(token.encode()).digest(),
                expires_at=time.monotonic() + self._ttl_seconds,
            )
            return conversation_id, token

    def acquire(self, conversation_id: str, token: str) -> Conversation:
        with self._lock:
            self._expire_locked()
            session = self._sessions.get(conversation_id)
            if session is None or not hmac.compare_digest(
                session.token_digest, hashlib.sha256(token.encode()).digest()
            ):
                raise SessionError("Unknown, expired, or unauthorized chat session")
            session.expires_at = time.monotonic() + self._ttl_seconds
            return session

    def _expire_locked(self) -> None:
        now = time.monotonic()
        expired = [key for key, value in self._sessions.items() if value.expires_at <= now]
        for key in expired:
            del self._sessions[key]


class ConversationService:
    def __init__(
        self,
        registry: PluginRegistry,
        gateway: CapabilityGateway,
        *,
        host: HostAssistant | None = None,
    ) -> None:
        self._registry = registry
        self._gateway = gateway
        self._host = host

    def handle(
        self,
        message: str,
        *,
        conversation_id: str,
        language: str,
        session: Conversation,
        llm_provider: str | None = None,
    ) -> dict[str, Any]:
        if session.active_plugin is None:
            plugin_name, ambiguous = self._route(message)
        else:
            plugin_name, ambiguous = session.active_plugin, False
        if plugin_name is None:
            host_intent = self._host_intent(message) if not ambiguous else None
            if host_intent is not None:
                response = (
                    self._welcome(language)
                    if host_intent == "welcome"
                    else self._agent_guidance(language)
                )
                session.history.append({"role": "user", "content": message})
                session.history.append({"role": "assistant", "content": response})
                return {
                    "response": response,
                    "intent": host_intent,
                    "data": {},
                    "continue_conversation": False,
                }
            decision = self._ask_host(message, language, session, llm_provider)
            if decision is not None and decision.action == "route":
                plugin_name = decision.plugin
            elif decision is not None:
                session.history.append({"role": "user", "content": message})
                session.history.append({"role": "assistant", "content": decision.reply})
                return {
                    "response": decision.reply,
                    "intent": "host_clarify" if decision.action == "clarify" else "host_reply",
                    "data": {},
                    "continue_conversation": False,
                }
            else:
                result = self._unrouted(language, ambiguous)
                session.history.append({"role": "user", "content": message})
                session.history.append({"role": "assistant", "content": result["response"]})
                return result

        plugin = self._registry.plugins[plugin_name]
        request_id = secrets.token_urlsafe(12)
        context = AgentContext(
            request_id=request_id,
            session_id=conversation_id,
            language=language,
            state=session.state,
            tools=self._gateway.tools_for(
                self._registry.capabilities_for(plugin_name),
                plugin_name=plugin_name,
                request_id=request_id,
            ),
        )
        try:
            payload: dict[str, Any] = {"message": message, "history": session.history}
            if llm_provider is not None:
                payload["llm_provider"] = llm_provider
            result = plugin.execute(payload, context)
        except Exception as error:
            logger.error(
                "plugin_execution_failed plugin=%s error_type=%s",
                plugin_name,
                type(error).__name__,
            )
            raise
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("response"), str)
            or not isinstance(result.get("data", {}), dict)
            or not isinstance(result.get("continue_conversation", False), bool)
            or not isinstance(result.get("intent", plugin_name), str)
        ):
            logger.error("plugin_response_invalid plugin=%s", plugin_name)
            raise TypeError(f"Plugin '{plugin_name}' returned an invalid response")

        session.history.append({"role": "user", "content": message})
        session.history.append({"role": "assistant", "content": result["response"]})
        session.active_plugin = plugin_name if result.get("continue_conversation") is True else None
        return {
            "response": result["response"],
            "intent": result.get("intent", plugin_name),
            "data": result.get("data", {}),
            "continue_conversation": session.active_plugin is not None,
        }

    def _ask_host(
        self,
        message: str,
        language: str,
        session: Conversation,
        llm_provider: str | None,
    ) -> HostDecision | None:
        if self._host is None:
            return None
        return self._host.decide(
            message,
            language=language,
            history=session.history,
            agents=self._routable_agents(),
            llm_provider=llm_provider,
        )

    def _unrouted(self, language: str, ambiguous: bool) -> dict[str, Any]:
        intent = "ambiguous" if ambiguous else "unsupported"
        if ambiguous:
            logger.info("request_routing_ambiguous")
            response = (
                "Ik weet niet zeker welke agent je bedoelt. Kun je je vraag verduidelijken?"
                if language == "nl"
                else "I'm not sure which agent should handle that. Could you clarify?"
            )
        else:
            logger.warning(
                "request_routing_unsupported installed_plugins=%s",
                ",".join(sorted(self._registry.plugins)),
            )
            has_agents = bool(self._routable_agents())
            if not has_agents and self._host is not None:
                intent = "host_unavailable"
                response = (
                    "Ik kan op dit moment niet antwoorden. Probeer het over een moment opnieuw."
                    if language == "nl"
                    else "I'm having trouble responding right now. Please try again in a moment."
                )
            else:
                guidance = self._agent_guidance(language)
                response = guidance
                if has_agents:
                    response += (
                        "\n\nBeschrijf wat je wilt doen, dan wijs ik je de juiste kant op."
                        if language == "nl"
                        else "\n\nTell me what you're trying to do, and I'll point you to the best fit."
                    )
        return {
            "response": response,
            "intent": intent,
            "data": {},
            "continue_conversation": False,
        }

    def _routable_agents(self) -> list[RoutableAgent]:
        agents = []
        for name in sorted(self._registry.plugins):
            manifest = self._registry.manifest_for(name)
            keywords = tuple(dict.fromkeys(
                keyword.strip()
                for intent in manifest.handled_intents
                for keyword in manifest.keywords.get(intent, ())
                if keyword.strip()
            ))
            if keywords:
                label = name.replace("-", " ").replace("_", " ").title()
                agents.append(RoutableAgent(name=name, label=label, keywords=keywords))
        return agents

    @staticmethod
    def _host_intent(message: str) -> str | None:
        normalized = " ".join(re.sub(r"[^\w\s]", " ", message.casefold()).split())
        if re.fullmatch(
            r"(?:yo|hi|hello|hey|good morning|good afternoon|good evening|"
            r"hallo|hoi|goedemorgen|goedemiddag|goedenavond)(?: there)?(?: dexter)?",
            normalized,
        ):
            return "welcome"
        if normalized in {
            "help", "help me", "what can you do", "what can you help with",
            "what can i ask", "who are you", "what agents are available",
            "wat kun je", "wat kun je doen", "wie ben je", "help mij", "wat kan ik vragen",
        }:
            return "help"
        return None

    def _welcome(self, language: str) -> str:
        return "Hoi! Waarmee kan ik je helpen?" if language == "nl" else "Hey! How can I help?"

    def _agent_guidance(self, language: str) -> str:
        dutch = language == "nl"
        agents = []
        for name in sorted(self._registry.plugins):
            manifest = self._registry.manifest_for(name)
            examples = []
            for intent in manifest.handled_intents:
                for keyword in manifest.keywords.get(intent, ()):
                    if keyword.strip():
                        examples.append(keyword.strip())
                        break
            if not examples:
                continue
            label = name.replace("-", " ").replace("_", " ").title()
            samples = ", ".join(f'"{example}"' for example in dict.fromkeys(examples))
            agents.append(f"- {label}: {'probeer' if dutch else 'try'} {samples}.")
        if not agents:
            return (
                "Er zijn op dit moment nog geen agents beschikbaar."
                if dutch else "There aren't any agents available just yet."
            )
        heading = "Beschikbaar:" if dutch else "Available to help:"
        return heading + "\n" + "\n".join(agents)

    def _route(self, message: str) -> tuple[str | None, bool]:
        normalized = message.casefold()
        matches: set[str] = set()
        for plugin_name in self._registry.plugins:
            manifest = self._registry.manifest_for(plugin_name)
            for intent in manifest.handled_intents:
                if any(
                    re.search(rf"(?<!\w){re.escape(keyword.casefold())}(?!\w)", normalized)
                    for keyword in manifest.keywords.get(intent, ())
                ):
                    matches.add(plugin_name)
                    break
        if len(matches) > 1:
            return None, True
        return next(iter(matches), None), False
