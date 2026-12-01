import logging
from importlib.metadata import PackageNotFoundError, version

import pytest
from fastapi.testclient import TestClient

from dexter.chat import create_app
from dexter.conversation import ConversationService
from dexter.logging_config import configure_logging
from dexter.plugins import (
    AgentContext,
    CapabilityGateway,
    PluginConfigurationError,
    PluginManifest,
    ToolSpec,
    discover_plugins,
    register_plugins,
)
from dexter.runtime import build_app


class HelloPlugin:
    manifest = PluginManifest(
        name="hello-agent",
        handled_intents=("greeting",),
        keywords={"greeting": ("hello", "hi")},
    )

    def execute(self, payload: dict, context: AgentContext) -> dict:
        return {"response": f"Hello. You said: {payload['message']}", "intent": "greeting"}


def make_client() -> TestClient:
    gateway = CapabilityGateway()
    registry = register_plugins([HelloPlugin()], gateway)
    return TestClient(create_app(ConversationService(registry, gateway)))


def test_host_starts_without_installed_plugins(monkeypatch) -> None:
    monkeypatch.delenv("DEXTER_PLUGIN_ALLOWLIST", raising=False)
    with TestClient(build_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "question about a document"},
        )

    assert response.status_code == 200
    assert response.json()["intent"] == "unsupported"


@pytest.mark.parametrize("language, expected", [
    ("en", "There aren't any agents available just yet."),
    ("nl", "Er zijn op dit moment nog geen agents beschikbaar."),
])
def test_unsupported_without_routable_agents_does_not_offer_to_find_one(language, expected) -> None:
    class UnroutablePlugin:
        manifest = PluginManifest(name="unroutable")

        def execute(self, payload, context):
            return {"response": "unreachable"}

    gateway = CapabilityGateway()
    registry = register_plugins([UnroutablePlugin()], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        result = client.post("/api/chat", json={
            **session, "message": "something else", "language": language,
        }).json()

    assert result["intent"] == "unsupported"
    assert result["response"] == expected


@pytest.mark.parametrize(
    "message", ["YO!", "Hi!", "hello Dexter", "HEY THERE", "Good morning", "hoi"]
)
def test_host_welcomes_greetings_without_plugins_or_warning(monkeypatch, caplog, message) -> None:
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "")
    with TestClient(build_app()) as client, caplog.at_level(logging.WARNING, logger="dexter"):
        session = client.post("/api/chat/session").json()
        response = client.post("/api/chat", json={**session, "message": message})
    assert response.status_code == 200
    assert response.json()["intent"] == "welcome"
    assert response.json()["response"] == "Hey! How can I help?"
    assert response.json()["continue_conversation"] is False
    assert "request_routing_unsupported" not in caplog.text


def test_host_welcomes_in_dutch_when_requested() -> None:
    with make_client() as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat", json={**session, "message": "hoi", "language": "nl"}
        ).json()

    assert response["intent"] == "welcome"
    assert response["response"] == "Hoi! Waarmee kan ik je helpen?"


@pytest.mark.parametrize("language, message, expected", [
    ("en", "What can you do?", "try"),
    ("nl", "Wat kun je doen?", "probeer"),
])
def test_host_help_lists_only_enabled_routable_agents(language, message, expected) -> None:
    gateway = CapabilityGateway()
    registry = register_plugins([HelloPlugin()], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        response = client.post("/api/chat", json={
            **session, "message": message, "language": language,
        }).json()
    assert response["intent"] == "help"
    assert "Hello Agent" in response["response"]
    assert f'{expected} "hello"' in response["response"]
    assert "Oracle" not in response["response"]
    assert "Knowledge" not in response["response"]


@pytest.mark.parametrize(
    "language, heading, example, next_step",
    [
        ("en", "Available to help:", 'Hello Agent: try "hello"', "Tell me what you're trying to do"),
        ("nl", "Beschikbaar:", 'Hello Agent: probeer "hello"', "Beschrijf wat je wilt doen"),
    ],
)
def test_unsupported_request_suggests_agents_and_a_next_step(
    language, heading, example, next_step,
) -> None:
    gateway = CapabilityGateway()
    registry = register_plugins([HelloPlugin()], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "I need some help", "language": language},
        ).json()

    assert response["intent"] == "unsupported"
    assert heading in response["response"]
    assert example in response["response"]
    assert next_step in response["response"]
    assert "I'm not sure which agent" not in response["response"]


def test_welcome_preserves_history_for_the_next_plugin_turn() -> None:
    histories = []

    class ReadingPlugin:
        manifest = PluginManifest(
            name="reading-agent", handled_intents=("reading",),
            keywords={"reading": ("reading",)},
        )

        def execute(self, payload, context):
            histories.append(list(payload["history"]))
            return {"response": "Let's begin."}

    gateway = CapabilityGateway()
    registry = register_plugins([ReadingPlugin()], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        welcome = client.post("/api/chat", json={**session, "message": "Hi Dexter!"}).json()
        response = client.post("/api/chat", json={**session, "message": "reading"}).json()
    assert welcome["intent"] == "welcome"
    assert response["response"] == "Let's begin."
    assert histories == [[
        {"role": "user", "content": "Hi Dexter!"},
        {"role": "assistant", "content": welcome["response"]},
    ]]


def test_oracle_welcome_is_free_and_does_not_interrupt_active_profile_collection(caplog) -> None:
    oracle = pytest.importorskip("dexter_oracle.plugin")

    def fail_if_called(**arguments):
        pytest.fail("Welcome and profile collection must not call generation")

    gateway = CapabilityGateway(
        [ToolSpec("llm.generate", "llm.generate")], {"llm.generate": fail_if_called}
    )
    registry = register_plugins([oracle.create_plugin()], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        with caplog.at_level(logging.WARNING, logger="dexter.conversation"):
            welcome = client.post("/api/chat", json={**session, "message": "hello"}).json()
            help_response = client.post(
                "/api/chat", json={**session, "message": "help"}
            ).json()
        assert welcome["intent"] == "welcome"
        assert welcome["response"] == "Hey! How can I help?"
        assert "Cabalistic Oracle" not in welcome["response"]
        assert help_response["intent"] == "help"
        assert 'Cabalistic Oracle: try "oracle"' in help_response["response"]
        assert "request_routing_unsupported" not in caplog.text
        assert client.post(
            "/api/chat", json={**session, "message": "hello oracle"}
        ).json()["response"] == oracle.WELCOME
        following = client.post("/api/chat", json={**session, "message": "Hi!"}).json()
        assert following["intent"] == "kabbalistic_reading"
        assert following["response"] == oracle.MESSAGES["en"]["ask_birth_date"]
        assert following["continue_conversation"] is True


def test_host_help_does_not_advertise_unroutable_plugins() -> None:
    class UnroutablePlugin:
        manifest = PluginManifest(name="hidden-agent")

        def execute(self, payload, context):
            pytest.fail("An unroutable plugin must not execute")

    gateway = CapabilityGateway()
    registry = register_plugins([HelloPlugin(), UnroutablePlugin()], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        response = client.post("/api/chat", json={**session, "message": "help"}).json()
    assert "Hello Agent" in response["response"]
    assert "Hidden Agent" not in response["response"]


@pytest.mark.parametrize("provider", ["claude", "lmstudio", "openrouter"])
@pytest.mark.parametrize("use_override", [True, False])
def test_installed_oracle_plugin_routes_through_host(
    monkeypatch, caplog, provider, use_override,
) -> None:
    try:
        version("dexter-cabalistic-oracle")
    except PackageNotFoundError:
        pytest.skip("Install the host oracle extra to test the real plugin")

    import json

    import httpx

    from dexter.llm_providers import HTTPGenerationAdapter

    calls = []

    def respond(incoming):
        calls.append(incoming)
        body = json.loads(incoming.content)
        assert body["max_tokens"] == 3000
        assert "1990-03-15" in body["messages"][0]["content"]
        assert "David" in body["messages"][0]["content"]
        if incoming.url.host == "api.anthropic.com":
            return httpx.Response(200, json={
                "model": "claude-test", "content": [{"type": "text", "text": "A private reading."}],
            })
        if incoming.url.host == "openrouter.ai":
            assert body["model"] == "example/reading-model:free"
            assert "provider" not in body
            assert incoming.headers["authorization"] == "Bearer test-only"
            return httpx.Response(200, json={
                "model": body["model"], "choices": [{"message": {"content": "A private reading."}}],
            })
        return httpx.Response(200, json={
            "model": "local-test", "choices": [{"message": {"content": "A private reading."}}],
        })

    def adapters(config):
        return {
            name: HTTPGenerationAdapter(
                config, name, api_key="test-only", transport=httpx.MockTransport(respond)
            )
            for name in config.providers
        }

    monkeypatch.setenv("DEXTER_LLM_PROVIDERS", "lmstudio,claude,openrouter")
    monkeypatch.setenv("OPENROUTER_MODEL", "example/reading-model:free")
    default = ("lmstudio" if provider == "claude" else "claude") if use_override else provider
    monkeypatch.setenv("LLM_PROVIDER", default)
    monkeypatch.setattr("dexter.llm_providers.build_adapters", adapters)
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "cabalistic-oracle")
    with TestClient(build_app()) as client, caplog.at_level(logging.INFO, logger="dexter"):
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "I'd like a Kabbalistic reading"},
        )
        assert response.status_code == 200
        assert "the Tree of Life is stirring." in response.json()["response"]
        assert response.json()["continue_conversation"] is True
        assert not calls
        assert client.post(
            "/api/chat", json={**session, "message": "1990-03-15"}
        ).json()["continue_conversation"] is True
        response = client.post(
            "/api/chat",
            json={
                **session, "message": "My name is David",
                **({"llm_provider": provider} if use_override else {}),
            },
        )

    assert response.status_code == 200
    assert response.json()["intent"] == "kabbalistic_reading"
    assert response.json()["response"] == "A private reading."
    assert response.json()["continue_conversation"] is False
    assert response.json()["data"]["provider"] == provider
    assert response.json()["data"]["model"] == {
        "claude": "claude-test", "lmstudio": "local-test",
        "openrouter": "example/reading-model:free",
    }[provider]
    assert len(calls) == 1
    assert calls[0].url.host == {
        "claude": "api.anthropic.com", "lmstudio": "localhost", "openrouter": "openrouter.ai",
    }[provider]
    assert "1990-03-15" not in caplog.text
    assert "David" not in caplog.text
    assert "A private reading." not in caplog.text
    assert session["session_token"] not in caplog.text
    assert "test-only" not in caplog.text


@pytest.mark.parametrize("disabled_provider", ["claude", "openrouter"])
def test_oracle_host_rejects_disabled_provider_and_preserves_retry(
    monkeypatch, disabled_provider,
) -> None:
    pytest.importorskip("dexter_oracle.plugin")
    from dexter.llm import GenerationResult, LLMRateLimitError

    calls = []

    class Adapter:
        def generate(self, request, *, timeout_seconds):
            calls.append(request)
            if len(calls) == 1:
                raise LLMRateLimitError()
            return GenerationResult(text="Recovered reading.", provider="lmstudio", model="local")

    monkeypatch.setenv("DEXTER_LLM_PROVIDERS", "lmstudio")
    monkeypatch.setenv("LLM_PROVIDER", "lmstudio")
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "cabalistic-oracle")
    monkeypatch.setattr("dexter.llm_providers.build_adapters", lambda config: {"lmstudio": Adapter()})
    with TestClient(build_app()) as client:
        session = client.post("/api/chat/session").json()
        denied = client.post("/api/chat", json={
            **session, "message": "Oracle, my birthday is 1990-03-15 and my name is David",
            "llm_provider": disabled_provider,
        })
        assert denied.status_code == 200
        assert denied.json()["continue_conversation"] is True
        assert not calls
        limited = client.post("/api/chat", json={
            **session, "message": "retry", "llm_provider": "lmstudio",
        })
        assert limited.status_code == 200
        assert limited.json()["continue_conversation"] is True
        recovered = client.post("/api/chat", json={
            **session, "message": "retry", "llm_provider": "lmstudio",
        })
        assert recovered.status_code == 200
        assert recovered.json()["response"] == "Recovered reading."
        assert recovered.json()["continue_conversation"] is False
        assert len(calls) == 2
        assert calls[0].messages == calls[1].messages
        restarted = client.post("/api/chat", json={**session, "message": "Oracle"})
        assert "share your birth date" in restarted.json()["response"]


def test_oracle_and_knowledge_plugins_have_distinct_routes(monkeypatch) -> None:
    try:
        version("dexter-cabalistic-oracle")
        version("dega-dexter-knowledge-base")
    except PackageNotFoundError:
        pytest.skip("Install both optional plugins to test combined routing")

    plugins = discover_plugins(["cabalistic-oracle", "dega-knowledge-base"])
    gateway = CapabilityGateway(
        [ToolSpec("llm.generate", "llm.generate")],
        {"llm.generate": lambda request: pytest.fail("Routing must not generate a reading")},
    )
    registry = register_plugins(plugins, gateway)
    service = ConversationService(registry, gateway)

    assert service._route("Oracle") == ("cabalistic-oracle", False)
    assert service._route("Search the book") == ("dega-knowledge-base", False)


def test_root_serves_browser_chat_and_assets() -> None:
    with make_client() as client:
        response = client.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert "<title>Dega Dexter</title>" in response.text
        assert 'id="chat-form"' in response.text
        assert 'id="provider"' not in response.text
        assert 'class="provider-select"' not in response.text
        assert 'id="language"' in response.text
        assert 'id="feedback"' in response.text
        assert 'aria-label="Send message"' in response.text
        for asset, content_type in (
            ("/static/chat.css", "text/css"),
            ("/static/chat.js", "text/javascript"),
            ("/static/icons/copy.svg", "image/svg+xml"),
            ("/static/icons/share-2.svg", "image/svg+xml"),
            ("/static/icons/plus.svg", "image/svg+xml"),
            ("/static/icons/arrow-up.svg", "image/svg+xml"),
            ("/static/icons/message-circle.svg", "image/svg+xml"),
            ("/static/icons/book-open.svg", "image/svg+xml"),
            ("/static/fonts/manrope-latin.woff2", "font/woff2"),
        ):
            response = client.get(asset)
            assert response.status_code == 200
            assert response.headers["content-type"].startswith(content_type)
            if asset.endswith("chat.js"):
                assert 'getElementById("provider")' not in response.text
                assert "llm_provider" not in response.text
            elif asset.endswith(".css"):
                assert ".provider-select" not in response.text
            elif asset.endswith(".svg"):
                assert b"<svg" in response.content
            else:
                assert response.content.startswith(b"wOF2")


def test_text_chat_routes_to_plugin() -> None:
    with make_client() as client:
        created = client.post("/api/chat/session")
        assert created.status_code == 200
        session = created.json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "hello there", "language": "en"},
        )

    assert response.status_code == 200
    assert response.json()["intent"] == "greeting"
    assert response.json()["response"] == "Hello. You said: hello there"


@pytest.mark.parametrize("text, expected, forbidden", [
    ("## Reading\n\nA **bold** word and *emphasis*.",
     ["<h2>Reading</h2>", "<strong>bold</strong>", "<em>emphasis</em>"], []),
    ("- First\n- Second\n\n```python\nprint('hello')\n```",
     ["<ul>", "<li>First</li>", '<code class="language-python">'], []),
    ('<script>alert(1)</script>\n\n<img src=x onerror="alert(1)">',
     ["&lt;script&gt;", "&lt;img"], ["<script", "<img"]),
    ("[unsafe](javascript:alert(1)) ![tracker](https://example.test/pixel)",
     [], ['href="javascript:', "<img"]),
    ("[safe](https://example.test)", ['href="https://example.test"'], []),
])
def test_chat_renders_safe_markdown_without_changing_plain_text(text, expected, forbidden) -> None:
    class MarkdownPlugin:
        manifest = PluginManifest(
            name="markdown", handled_intents=("reading",), keywords={"reading": ("reading",)},
        )

        def execute(self, payload, context):
            return {"response": text}

    gateway = CapabilityGateway()
    registry = register_plugins([MarkdownPlugin()], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        result = client.post("/api/chat", json={**session, "message": "reading"}).json()
    assert result["response"] == text
    assert all(fragment in result["response_html"] for fragment in expected)
    assert all(fragment not in result["response_html"] for fragment in forbidden)


@pytest.mark.parametrize("selected_provider", ["claude", "lmstudio", "openrouter"])
def test_provider_selection_is_forwarded_only_when_selected(selected_provider) -> None:
    class ProviderPlugin:
        manifest = PluginManifest(
            name="provider-agent",
            handled_intents=("reading",),
            keywords={"reading": ("reading",)},
        )

        def execute(self, payload: dict, context: AgentContext) -> dict:
            return {"response": payload.get("llm_provider", "default")}

    gateway = CapabilityGateway()
    registry = register_plugins([ProviderPlugin()], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "reading", "llm_provider": selected_provider},
        )

    assert response.status_code == 200
    assert response.json()["response"] == selected_provider


def test_chat_rejects_unknown_llm_provider() -> None:
    with make_client() as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "hello", "llm_provider": "unknown"},
        )

    assert response.status_code == 422


def test_unknown_intent_is_explicitly_unsupported() -> None:
    with make_client() as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "tell me about something", "language": "en"},
        )

    assert response.status_code == 200
    assert response.json()["intent"] == "unsupported"


@pytest.mark.parametrize("language, heading, suggestion, greeting", [
    ("en", "Available to help:", 'try "hello"', "Hi, I'm Dexter"),
    ("nl", "Beschikbaar:", 'probeer "hello"', "Hoi, ik ben Dexter"),
])
def test_unsupported_reply_provides_guidance_without_reintroducing_dexter(
    language, heading, suggestion, greeting,
) -> None:
    with make_client() as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "something unrelated", "language": language},
        ).json()
    assert response["intent"] == "unsupported"
    assert heading in response["response"]
    assert suggestion in response["response"]
    assert greeting not in response["response"]
    assert "What would you like to explore?" not in response["response"]
    assert "Waarmee kan ik je helpen?" not in response["response"]


def test_unsupported_request_is_logged_without_message(caplog) -> None:
    private_message = "private unsupported request"
    with make_client() as client, caplog.at_level(logging.WARNING, logger="dexter.conversation"):
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": private_message, "language": "en"},
        )

    assert response.status_code == 200
    assert any(
        record.levelno == logging.WARNING
        and record.message == "request_routing_unsupported installed_plugins=hello-agent"
        for record in caplog.records
    )
    assert private_message not in caplog.text


@pytest.mark.parametrize("setting", [None, "0", "1"])
def test_utterance_logging_is_opt_in(monkeypatch, caplog, setting) -> None:
    if setting is None:
        monkeypatch.delenv("DEXTER_LOG_UTTERANCES", raising=False)
    else:
        monkeypatch.setenv("DEXTER_LOG_UTTERANCES", setting)
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "")
    monkeypatch.delenv("DEXTER_LLM_PROVIDERS", raising=False)
    message = "hello\nDexter"
    with TestClient(build_app()) as client, caplog.at_level(logging.INFO, logger="dexter"):
        session = client.post("/api/chat/session").json()
        denied = client.post("/api/chat", json={
            **session, "session_token": "x" * 32, "message": "unauthorized secret",
        })
        response = client.post("/api/chat", json={**session, "message": message})

    assert denied.status_code == 401
    assert response.status_code == 200
    records = [record.getMessage() for record in caplog.records if record.name == "dexter.chat"]
    if setting == "1":
        assert records == [
            (
                f'utterance conversation_id={session["conversation_id"]} role=user '
                'content="hello\\nDexter"'
            ),
            (
                f'utterance conversation_id={session["conversation_id"]} role=assistant '
                'content="Hey! How can I help?"'
            ),
        ]
    else:
        assert records == []
    assert "unauthorized secret" not in caplog.text
    assert session["session_token"] not in caplog.text


def test_invalid_utterance_logging_setting_is_rejected(monkeypatch) -> None:
    from dexter.config import ConfigurationError

    monkeypatch.setenv("DEXTER_LOG_UTTERANCES", "yes")
    with pytest.raises(ConfigurationError, match="DEXTER_LOG_UTTERANCES must be 0 or 1"):
        build_app()


def test_configure_logging_writes_to_configured_file(tmp_path, monkeypatch) -> None:
    log_path = tmp_path / "nested" / "dexter.log"
    monkeypatch.setenv("DEXTER_LOG_FILE", str(log_path))
    logger = logging.getLogger("dexter")
    added_handlers = []
    try:
        configure_logging()
        added_handlers = [
            handler for handler in logger.handlers
            if getattr(handler, "_dexter_file_handler", False)
        ]
        logger.info("test_diagnostic")
        for handler in added_handlers:
            handler.flush()

        assert log_path.is_file()
        assert "test_diagnostic" in log_path.read_text()
    finally:
        for handler in added_handlers:
            logger.removeHandler(handler)
            handler.close()


def test_request_matching_multiple_plugins_asks_for_clarification() -> None:
    class OtherPlugin:
        manifest = PluginManifest(
            name="other-agent",
            handled_intents=("greeting",),
            keywords={"greeting": ("hello",)},
        )

        def execute(self, payload: dict, context: AgentContext) -> dict:
            return {"response": "This should not be selected"}

    gateway = CapabilityGateway()
    registry = register_plugins([HelloPlugin(), OtherPlugin()], gateway)
    with TestClient(create_app(ConversationService(registry, gateway))) as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "hello", "language": "en"},
        )

    assert response.status_code == 200
    assert response.json()["intent"] == "ambiguous"
    assert "clarify" in response.json()["response"]


def test_invalid_session_token_is_rejected() -> None:
    with make_client() as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "session_token": "x" * 32, "message": "hello"},
        )

    assert response.status_code == 401


def test_blank_message_is_rejected() -> None:
    with make_client() as client:
        session = client.post("/api/chat/session").json()
        response = client.post(
            "/api/chat",
            json={**session, "message": "  "},
        )

    assert response.status_code == 422


def test_required_capability_must_be_available() -> None:
    class ProtectedPlugin:
        manifest = PluginManifest(name="protected", required_capabilities=("documents",))

        def execute(self, payload: dict, context: AgentContext) -> dict:
            return {"response": "ok"}

    try:
        register_plugins([ProtectedPlugin()], CapabilityGateway())
    except PluginConfigurationError as error:
        assert "documents" in str(error)
    else:
        raise AssertionError("Missing required capability should fail registration")


def test_capability_gateway_only_exposes_granted_tools() -> None:
    from dexter.plugins import CapabilityGateway, ToolSpec

    gateway = CapabilityGateway(
        [ToolSpec("search_docs", "documents"), ToolSpec("send_email", "email")],
        {"search_docs": lambda query: query},
    )

    tools = gateway.tools_for({"documents", "email"})

    assert set(tools) == {"search_docs"}
    assert tools["search_docs"](query="manual") == "manual"


def test_local_environment_loads_without_overriding_shell_values(tmp_path, monkeypatch) -> None:
    import os

    from dexter.config import load_environment

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "lmstudio")
    (tmp_path / ".env").write_text(
        "OPENROUTER_API_KEY=fake-test-key\nLLM_PROVIDER=openrouter\n"
    )
    load_environment()
    assert os.environ["OPENROUTER_API_KEY"] == "fake-test-key"
    assert os.environ["LLM_PROVIDER"] == "lmstudio"


def test_local_environment_does_not_expand_secrets_into_other_settings(tmp_path, monkeypatch):
    import os

    from dexter.config import load_environment

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "private-test-key")
    monkeypatch.delenv("LMSTUDIO_MODEL", raising=False)
    (tmp_path / ".env").write_text("LMSTUDIO_MODEL=${OPENROUTER_API_KEY}\n")
    load_environment()
    assert os.environ["LMSTUDIO_MODEL"] == "${OPENROUTER_API_KEY}"


def test_missing_local_environment_file_is_optional(tmp_path, monkeypatch) -> None:
    from dexter.config import load_environment

    monkeypatch.chdir(tmp_path)
    load_environment()


def test_local_environment_read_errors_do_not_expose_details(monkeypatch) -> None:
    from dexter.config import ConfigurationError, load_environment

    def fail(*args, **kwargs):
        raise OSError("private path and secret-test-key")

    monkeypatch.setattr("dexter.config.load_dotenv", fail)
    with pytest.raises(ConfigurationError) as error:
        load_environment()
    assert str(error.value) == "Could not load local .env configuration."
    assert error.value.__cause__ is None


def test_run_target_default_does_not_mask_file_provider_settings(tmp_path, monkeypatch) -> None:
    import os

    from dexter.config import load_environment

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEXTER_LLM_DEFAULT_PROVIDER", "lmstudio")
    monkeypatch.delenv("DEXTER_LLM_PROVIDERS", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    (tmp_path / ".env").write_text("LLM_PROVIDER=openrouter\n")
    load_environment()
    assert os.environ["DEXTER_LLM_PROVIDERS"] == "openrouter"


def test_explicitly_disabled_providers_override_run_target_default(tmp_path, monkeypatch) -> None:
    import os

    from dexter.config import load_environment

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEXTER_LLM_DEFAULT_PROVIDER", "lmstudio")
    monkeypatch.setenv("DEXTER_LLM_PROVIDERS", "")
    load_environment()
    assert os.environ["DEXTER_LLM_PROVIDERS"] == ""


def test_runtime_loads_file_settings_before_validating_required_values(tmp_path, monkeypatch):
    from dexter.config import load_environment
    from dexter.llm import LLMConfigurationError

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dexter.runtime.load_environment", load_environment)
    for setting in ("DEXTER_LLM_PROVIDERS", "LLM_PROVIDER", "OPENROUTER_MODEL", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(setting, raising=False)
    (tmp_path / ".env").write_text(
        "DEXTER_LLM_PROVIDERS=openrouter\nOPENROUTER_MODEL=example/model:free\n"
    )
    with pytest.raises(LLMConfigurationError, match="Set OPENROUTER_API_KEY"):
        build_app()


def test_cli_configuration_errors_exit_without_traceback_or_sensitive_values(
    tmp_path, monkeypatch, caplog,
) -> None:
    from dexter.__main__ import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEXTER_LLM_PROVIDERS", "openrouter")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "private-test-key")
    monkeypatch.setattr("dexter.__main__.configure_logging", lambda: None)
    monkeypatch.setattr("dexter.__main__.uvicorn.run", lambda *args, **kwargs: pytest.fail("Must exit"))
    with pytest.raises(SystemExit) as error:
        main()
    assert str(error.value).startswith("Configuration error: Set OPENROUTER_MODEL")
    assert "private-test-key" not in str(error.value)
    assert "private-test-key" not in caplog.text
    assert error.value.__cause__ is None


def test_file_credentials_enable_startup_without_exposure(tmp_path, monkeypatch, caplog) -> None:
    from dexter.config import load_environment

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dexter.runtime.load_environment", load_environment)
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "")
    for setting in ("DEXTER_LLM_PROVIDERS", "LLM_PROVIDER", "OPENROUTER_MODEL", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(setting, raising=False)
    (tmp_path / ".env").write_text(
        "DEXTER_LLM_PROVIDERS=openrouter\nOPENROUTER_MODEL=example/model:free\n"
        "OPENROUTER_API_KEY=private-file-test-key\n"
    )
    with TestClient(build_app()) as client, caplog.at_level(logging.INFO, logger="dexter"):
        assert client.get("/health").json() == {"status": "ok"}
    assert "private-file-test-key" not in caplog.text
