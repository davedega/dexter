import logging
import threading

import pytest
from fastapi.testclient import TestClient

from dexter.chat import create_app
from dexter.conversation import ConversationService
from dexter.host_assistant import HostAssistant, HostDecision, _parse
from dexter.llm import (
    GatewayConfig,
    GenerationMessage,
    GenerationRequest,
    GenerationResult,
    LLMInvalidRequest,
    LLMRateLimitError,
    LLMTimeoutError,
)
from dexter.llm_gateway import LLMGateway
from dexter.plugins import AgentContext, CapabilityGateway, PluginManifest, register_plugins
from dexter.runtime import build_app


class ReadingPlugin:
    manifest = PluginManifest(
        name="reading-agent",
        handled_intents=("reading",),
        keywords={"reading": ("reading", "oracle")},
    )

    def __init__(self) -> None:
        self.payloads: list[dict] = []

    def execute(self, payload: dict, context: AgentContext) -> dict:
        self.payloads.append({**payload, "history": list(payload["history"])})
        return {"response": "Let's begin your reading.", "intent": "reading"}


class FakeModel:
    """Stands in for the gateway's generate callable."""

    def __init__(self, output: str | Exception) -> None:
        self.output = output
        self.calls: list[dict] = []

    def __call__(self, request_id, *, request, timeout_seconds):
        self.calls.append({"request": request, "timeout_seconds": timeout_seconds})
        if isinstance(self.output, Exception):
            raise self.output
        return GenerationResult(text=self.output, provider="lmstudio", model="local")


def make_client(model: FakeModel, plugin: ReadingPlugin | None = None) -> TestClient:
    gateway = CapabilityGateway()
    registry = register_plugins([plugin or ReadingPlugin()], gateway)
    host = HostAssistant(model, timeout_seconds=7.0)
    return TestClient(create_app(ConversationService(registry, gateway, host=host)))


def chat(client: TestClient, session: dict, message: str, **extra) -> dict:
    response = client.post("/api/chat", json={**session, "message": message, **extra})
    assert response.status_code == 200
    return response.json()


def test_open_ended_message_gets_a_host_reply_instead_of_unsupported(caplog) -> None:
    model = FakeModel('{"action": "reply", "reply": "Big topic. Want a reading?"}')
    with make_client(model) as client, caplog.at_level(logging.INFO, logger="dexter"):
        session = client.post("/api/chat/session").json()
        result = chat(client, session, "life")

    assert result["intent"] == "host_reply"
    assert result["response"] == "Big topic. Want a reading?"
    assert result["continue_conversation"] is False
    assert "request_routing_unsupported" not in caplog.text
    assert "host_routing outcome=reply" in caplog.text
    assert len(model.calls) == 1
    assert model.calls[0]["timeout_seconds"] == 7.0
    system = model.calls[0]["request"].messages[0]
    assert system.role == "system"
    assert "reading-agent" in system.content and '"oracle"' in system.content
    assert model.calls[0]["request"].messages[-1] == GenerationMessage(role="user", content="life")


def test_model_can_route_to_a_plugin_and_sees_earlier_turns() -> None:
    plugin = ReadingPlugin()
    model = FakeModel('{"action": "clarify", "reply": "A reading, or something else?"}')
    with make_client(model, plugin) as client:
        session = client.post("/api/chat/session").json()
        first = chat(client, session, "what does my future hold")
        model.output = '{"action": "route", "agent": "reading-agent"}'
        second = chat(client, session, "yes the first one")

    assert first["intent"] == "host_clarify"
    assert second["intent"] == "reading"
    assert second["response"] == "Let's begin your reading."
    assert plugin.payloads[0]["message"] == "yes the first one"
    assert plugin.payloads[0]["history"] == [
        {"role": "user", "content": "what does my future hold"},
        {"role": "assistant", "content": "A reading, or something else?"},
    ]
    sent = model.calls[1]["request"].messages
    assert [message.role for message in sent] == ["system", "user", "assistant", "user"]


def test_host_continues_after_local_greeting_without_reintroducing_itself() -> None:
    model = FakeModel('{"action": "reply", "reply": "What would you like to discuss?"}')
    with make_client(model) as client:
        session = client.post("/api/chat/session").json()
        greeting = chat(client, session, "hello")
        chat(client, session, "I have a question")

    messages = model.calls[0]["request"].messages
    assert "do not greet or introduce yourself again" in messages[0].content
    assert messages[1:] == (
        GenerationMessage(role="user", content="hello"),
        GenerationMessage(role="assistant", content=greeting["response"]),
        GenerationMessage(role="user", content="I have a question"),
    )


def test_model_receives_previous_fallback_turn_when_it_recovers() -> None:
    model = FakeModel(LLMRateLimitError())
    with make_client(model) as client:
        session = client.post("/api/chat/session").json()
        fallback = chat(client, session, "I need some help")
        model.output = '{"action": "reply", "reply": "How can I help?"}'
        chat(client, session, "Can we try again?")

    messages = model.calls[1]["request"].messages
    assert messages[1:] == (
        GenerationMessage(role="user", content="I need some help"),
        GenerationMessage(role="assistant", content=fallback["response"]),
        GenerationMessage(role="user", content="Can we try again?"),
    )


@pytest.mark.parametrize("message", ["I want a reading", "hello", "help"])
def test_keyword_routes_and_greetings_never_call_the_model(message) -> None:
    model = FakeModel('{"action": "reply", "reply": "should not be used"}')
    with make_client(model) as client:
        session = client.post("/api/chat/session").json()
        result = chat(client, session, message)

    assert model.calls == []
    assert result["intent"] in {"reading", "welcome", "help"}


@pytest.mark.parametrize("output", [
    LLMTimeoutError(),
    LLMRateLimitError(),
    "I think the oracle would be nice for you.",
    '{"action": "route", "agent": "invented-agent"}',
    '{"action": "reply", "reply": "   "}',
    '{"action": "dance"}',
])
def test_model_failure_or_bad_output_falls_back_to_static_guidance(output, caplog) -> None:
    model = FakeModel(output)
    with make_client(model) as client, caplog.at_level(logging.INFO, logger="dexter"):
        session = client.post("/api/chat/session").json()
        result = chat(client, session, "private musings about life")

    assert result["intent"] == "unsupported"
    assert "Available to help:" in result["response"]
    assert "host_routing outcome=fallback" in caplog.text
    assert "request_routing_unsupported installed_plugins=reading-agent" in caplog.text
    assert "private musings" not in caplog.text


@pytest.mark.parametrize("language, expected", [
    ("en", "I'm having trouble responding right now. Please try again in a moment."),
    ("nl", "Ik kan op dit moment niet antwoorden. Probeer het over een moment opnieuw."),
])
def test_model_failure_without_agents_gives_honest_retry_message(language, expected) -> None:
    gateway = CapabilityGateway()
    registry = register_plugins([], gateway)
    host = HostAssistant(FakeModel(LLMRateLimitError()))
    with TestClient(create_app(ConversationService(registry, gateway, host=host))) as client:
        session = client.post("/api/chat/session").json()
        result = chat(client, session, "something else", language=language)

    assert result["intent"] == "host_unavailable"
    assert result["response"] == expected


def test_selected_provider_is_forwarded_and_language_sets_reply_language() -> None:
    model = FakeModel('{"action": "reply", "reply": "Mooi onderwerp."}')
    with make_client(model) as client:
        session = client.post("/api/chat/session").json()
        chat(client, session, "het leven", language="nl", llm_provider="lmstudio")

    request = model.calls[0]["request"]
    assert request.provider == "lmstudio"
    assert "in Dutch" in request.messages[0].content


@pytest.mark.parametrize("text, expected", [
    ('```json\n{"action": "route", "agent": "a"}\n```', HostDecision("route", plugin="a")),
    (
        '<think>maybe {"action": "route", "agent": "b"}</think>{"action":"reply","reply":"Hi"}',
        HostDecision("reply", reply="Hi"),
    ),
    ('Sure! {"action": "clarify", "reply": "Which one?"}', HostDecision("clarify", reply="Which one?")),
    ('{"action": "route", "agent": "b"}', None),
    ("{not json", None),
    ("[1, 2]", None),
])
def test_parse_accepts_wrapped_json_and_rejects_unknown_agents(text, expected) -> None:
    assert _parse(text, {"a"}) == expected


def test_long_replies_and_history_are_bounded() -> None:
    model = FakeModel('{"action": "reply", "reply": "' + "x" * 5000 + '"}')
    host = HostAssistant(model)
    decision = host.decide(
        "life",
        language="en",
        history=[{"role": "assistant", "content": "y" * 5000}] * 20,
        agents=[],
    )

    assert decision is not None and len(decision.reply) == 1500
    sent = model.calls[0]["request"].messages
    assert len(sent) == 8
    assert all(len(message.content) <= 500 for message in sent[1:-1])
    assert "no agents are installed" in sent[0].content


def test_gateway_timeout_can_be_shortened_but_not_extended_or_invalid() -> None:
    release = threading.Event()
    seen: list[float] = []

    class Adapter:
        def generate(self, generation, *, timeout_seconds):
            seen.append(timeout_seconds)
            release.wait(timeout=5)
            return GenerationResult(text="late", provider="lmstudio", model="local")

    request = GenerationRequest(messages=(GenerationMessage(role="user", content="hi"),))
    gateway = LLMGateway(
        GatewayConfig(providers=("lmstudio",), request_timeout_seconds=30.0),
        {"lmstudio": Adapter()},
    )
    try:
        with pytest.raises(LLMTimeoutError):
            gateway.generate("dexter-host", "short", request=request, timeout_seconds=0.05)
        assert seen and seen[0] <= 0.05
        for invalid in (0, -1, True, "5"):
            with pytest.raises(LLMInvalidRequest):
                gateway.generate("dexter-host", "bad", request=request, timeout_seconds=invalid)
        release.set()
        gateway.generate("dexter-host", "long", request=request, timeout_seconds=500)
        assert seen[-1] <= 30.0
    finally:
        release.set()
        gateway.close()


@pytest.mark.parametrize("setting, expected", [("on", "enabled=True"), ("off", "enabled=False")])
def test_runtime_enables_host_model_only_with_a_provider_and_switch(
    monkeypatch, caplog, tmp_path, setting, expected,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "")
    monkeypatch.setenv("DEXTER_LLM_PROVIDERS", "lmstudio")
    monkeypatch.setenv("LLM_PROVIDER", "lmstudio")
    monkeypatch.setenv("DEXTER_HOST_LLM", setting)
    with caplog.at_level(logging.INFO, logger="dexter.runtime"):
        build_app()
    assert f"host_llm_routing {expected}" in caplog.text


def test_runtime_keeps_host_model_off_without_providers(monkeypatch, caplog, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "")
    monkeypatch.setenv("DEXTER_LLM_PROVIDERS", "")
    with caplog.at_level(logging.INFO, logger="dexter.runtime"):
        build_app()
    assert "host_llm_routing enabled=False" in caplog.text
