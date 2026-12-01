from decimal import Decimal

import pytest
from pydantic import ValidationError

from dexter.llm import (
    GatewayConfig,
    GenerationMessage,
    GenerationRequest,
    GenerationResult,
    LLMCapacityError,
    LLMConfigurationError,
    LLMError,
    LLMInvalidRequest,
    LLMRateLimitError,
    LLMTimeoutError,
    TokenUsage,
)


def request(**overrides) -> GenerationRequest:
    return GenerationRequest(
        messages=(GenerationMessage(role="user", content="A reading, please."),),
        **overrides,
    )


def test_generation_disabled_without_explicit_provider_configuration() -> None:
    config = GatewayConfig.from_env({})
    assert config.providers == ()
    with pytest.raises(LLMConfigurationError):
        config.provider_for(request())


def test_configured_default_and_explicit_provider_selection() -> None:
    config = GatewayConfig.from_env(
        {"DEXTER_LLM_PROVIDERS": "lmstudio, claude", "LLM_PROVIDER": "claude"}
    )
    assert config.provider_for(request()) == "claude"
    assert config.provider_for(request(provider="lmstudio")) == "lmstudio"
    assert GatewayConfig(providers=("lmstudio",)).provider_for(request()) == "lmstudio"


def test_explicit_disabled_provider_is_rejected_not_replaced() -> None:
    config = GatewayConfig(providers=("lmstudio",))
    with pytest.raises(LLMInvalidRequest):
        config.provider_for(request(provider="claude"))


def test_openrouter_requires_an_explicit_free_model_and_routes_when_enabled() -> None:
    config = GatewayConfig.from_env({
        "DEXTER_LLM_PROVIDERS": "lmstudio,openrouter",
        "LLM_PROVIDER": "openrouter",
        "OPENROUTER_MODEL": "example/reading-model:free",
    })
    assert config.openrouter_model == "example/reading-model:free"
    assert config.provider_for(request()) == "openrouter"
    assert config.provider_for(request(provider="lmstudio")) == "lmstudio"
    assert config.provider_for(request(provider="openrouter")) == "openrouter"
    with pytest.raises(LLMInvalidRequest):
        GatewayConfig(providers=("lmstudio",)).provider_for(request(provider="openrouter"))


@pytest.mark.parametrize("model", [
    None, "", "example/paid-model", "openrouter/auto", "openrouter/free",
    "example/model:free ", "example/model:free?fallback=paid", "../model:free",
])
def test_openrouter_rejects_missing_paid_or_automatic_model_configuration(model) -> None:
    settings = {"DEXTER_LLM_PROVIDERS": "openrouter"}
    if model is not None:
        settings["OPENROUTER_MODEL"] = model
    with pytest.raises(LLMConfigurationError):
        GatewayConfig.from_env(settings)


def test_openrouter_rejects_shipped_example_model_with_actionable_error() -> None:
    with pytest.raises(LLMConfigurationError, match="Replace the OPENROUTER_MODEL example"):
        GatewayConfig.from_env({
            "DEXTER_LLM_PROVIDERS": "openrouter",
            "OPENROUTER_MODEL": "organization/model:free",
        })


@pytest.mark.parametrize(
    "settings",
    [
        {"DEXTER_LLM_PROVIDERS": "unknown"},
        {"DEXTER_LLM_PROVIDERS": "claude,claude"},
        {"LLM_PROVIDER": "claude"},
        {"DEXTER_LLM_PROVIDERS": "lmstudio", "LLM_PROVIDER": "claude"},
        {"DEXTER_LLM_MAX_INPUT_CHARACTERS": "0"},
        {"DEXTER_LLM_MAX_OUTPUT_TOKENS": "-1"},
        {"DEXTER_LLM_TIMEOUT_SECONDS": "nan"},
        {"DEXTER_LLM_TIMEOUT_SECONDS": "inf"},
        {"DEXTER_LLM_MAX_CONCURRENT": "nope"},
        {"DEXTER_LLM_MAX_CONCURRENT": "0"},
        {"LMSTUDIO_MODEL": " "},
        {"LMSTUDIO_BASE_URL": "file:///private/example"},
        {"LMSTUDIO_BASE_URL": "http://secret:password@localhost:1234/v1"},
        {"LMSTUDIO_BASE_URL": "http://localhost:bad/v1"},
        {"LMSTUDIO_BASE_URL": "http://localhost:1234/v1?token=secret"},
    ],
)
def test_invalid_environment_has_safe_configuration_error(settings) -> None:
    with pytest.raises(LLMConfigurationError) as error:
        GatewayConfig.from_env(settings)
    assert str(error.value) == "LLM generation is not configured correctly."
    assert error.value.__cause__ is None


def test_environment_limits_and_models_are_host_owned() -> None:
    config = GatewayConfig.from_env(
        {
            "DEXTER_LLM_PROVIDERS": "lmstudio",
            "LMSTUDIO_MODEL": "local-model",
            "LMSTUDIO_BASE_URL": "http://localhost:1234/v1/",
            "DEXTER_LLM_MAX_INPUT_CHARACTERS": "200",
            "DEXTER_LLM_MAX_OUTPUT_TOKENS": "100",
            "DEXTER_LLM_TIMEOUT_SECONDS": "12.5",
            "DEXTER_LLM_MAX_CONCURRENT": "2",
        }
    )
    assert config.lmstudio_model == "local-model"
    assert config.lmstudio_base_url == "http://localhost:1234/v1"
    assert config.max_input_characters == 200
    assert config.max_output_tokens == 100
    assert config.request_timeout_seconds == 12.5
    assert config.max_concurrent_per_provider == 2


def test_input_limit_counts_all_messages_and_accepts_exact_boundary() -> None:
    generation = GenerationRequest(
        messages=(
            GenerationMessage(role="system", content="12345"),
            GenerationMessage(role="user", content="67890"),
        ),
        max_tokens=10,
    )
    assert GatewayConfig(
        providers=("lmstudio",), max_input_characters=10, max_output_tokens=10
    ).provider_for(generation) == "lmstudio"
    with pytest.raises(LLMInvalidRequest):
        GatewayConfig(providers=("lmstudio",), max_input_characters=9).provider_for(generation)
    with pytest.raises(LLMInvalidRequest):
        GatewayConfig(providers=("lmstudio",), max_output_tokens=9).provider_for(generation)


@pytest.mark.parametrize(
    "overrides",
    [
        {"messages": ()},
        {"max_tokens": 0},
        {"max_tokens": True},
        {"max_tokens": "100"},
        {"provider": "unknown"},
        {"model": "plugin-selected-model"},
        {"base_url": "http://plugin-selected-endpoint"},
    ],
)
def test_invalid_request_shape_is_rejected(overrides) -> None:
    values = {"messages": (GenerationMessage(role="user", content="hello"),), **overrides}
    with pytest.raises(ValidationError):
        GenerationRequest(**values)


def test_result_preserves_unknown_usage_and_cost() -> None:
    result = GenerationResult(text="A reading", provider="lmstudio", model="local")
    assert result.usage is None
    assert result.estimated_cost is None
    assert result.currency is None
    assert TokenUsage(input_tokens=0).output_tokens is None


def test_result_can_report_usage_and_estimated_cost() -> None:
    result = GenerationResult(
        text="A reading",
        provider="claude",
        model="configured-model",
        usage=TokenUsage(input_tokens=100, output_tokens=20),
        estimated_cost=Decimal("0.001"),
        currency="USD",
    )
    assert result.usage.input_tokens == 100
    assert result.estimated_cost == Decimal("0.001")


@pytest.mark.parametrize(
    "overrides",
    [
        {"text": " "},
        {"estimated_cost": Decimal(-1), "currency": "USD"},
        {"estimated_cost": Decimal("NaN"), "currency": "USD"},
        {"estimated_cost": Decimal("0.1")},
        {"currency": "USD"},
    ],
)
def test_invalid_generation_result_is_rejected(overrides) -> None:
    values = {"text": "A reading", "provider": "claude", "model": "model", **overrides}
    with pytest.raises(ValidationError):
        GenerationResult(**values)


def test_error_categories_are_distinct_and_public_messages_are_safe() -> None:
    errors = [
        LLMError(), LLMConfigurationError(), LLMInvalidRequest(),
        LLMTimeoutError(), LLMRateLimitError(), LLMCapacityError(),
    ]
    assert len({error.code for error in errors}) == len(errors)
    assert all(str(error) == error.message for error in errors)


def test_gateway_routes_and_logs_metadata_without_content(caplog) -> None:
    import logging

    from dexter.llm_gateway import LLMGateway

    calls = []

    class Adapter:
        def generate(self, generation, *, timeout_seconds):
            calls.append((generation, timeout_seconds))
            return GenerationResult(
                text="private response", provider="lmstudio", model="local",
                usage=TokenUsage(input_tokens=5, output_tokens=3),
            )

    gateway = LLMGateway(GatewayConfig(providers=("lmstudio",)), {"lmstudio": Adapter()})
    try:
        with caplog.at_level(logging.INFO, logger="dexter.llm_gateway"):
            result = gateway.generate("oracle", "host-request", request=request())
        assert result.text == "private response"
        assert 0 < calls[0][1] <= 90.0
        assert "plugin=oracle request_id=host-request provider=lmstudio" in caplog.text
        assert "outcome=success" in caplog.text
        assert "input_tokens=5 output_tokens=3" in caplog.text
        assert "private response" not in caplog.text
        assert "A reading, please." not in caplog.text
    finally:
        gateway.close()


@pytest.mark.parametrize("selected", ["lmstudio", "openrouter"])
def test_gateway_failure_does_not_fallback_and_releases_capacity(caplog, selected) -> None:
    import logging

    from dexter.llm_gateway import LLMGateway

    caplog.set_level(logging.INFO, logger="dexter.llm_gateway")
    calls = []

    class Adapter:
        def generate(self, generation, *, timeout_seconds):
            calls.append(generation)
            raise RuntimeError("secret prompt and credentials")

    gateway = LLMGateway(
        GatewayConfig(
            providers=("lmstudio", "claude", "openrouter"), max_concurrent_per_provider=1,
            openrouter_model="example/reading-model:free",
        ),
        {"lmstudio": Adapter(), "claude": Adapter(), "openrouter": Adapter()},
    )
    try:
        for _ in range(2):
            with pytest.raises(LLMError) as error:
                gateway.generate("oracle", "host-request", request=request(provider=selected))
            assert type(error.value) is LLMError
            assert error.value.__cause__ is None
        assert len(calls) == 2
        assert all(call.provider == selected for call in calls)
        assert "secret prompt" not in caplog.text
    finally:
        gateway.close()


def test_gateway_deadline_retains_capacity_until_worker_finishes() -> None:
    import threading

    from dexter.llm_gateway import LLMGateway

    started = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    class Adapter:
        def generate(self, generation, *, timeout_seconds):
            started.set()
            try:
                assert release.wait(timeout=5)
                return GenerationResult(text="reading", provider="lmstudio", model="local")
            finally:
                completed.set()

    gateway = LLMGateway(
        GatewayConfig(
            providers=("lmstudio",), request_timeout_seconds=0.05,
            max_concurrent_per_provider=1,
        ),
        {"lmstudio": Adapter()},
    )
    try:
        with pytest.raises(LLMTimeoutError):
            gateway.generate("oracle", "first", request=request())
        assert started.is_set()
        with pytest.raises(LLMCapacityError):
            gateway.generate("oracle", "second", request=request())
    finally:
        release.set()
        assert completed.wait(timeout=2)
        gateway._executor.submit(lambda: None).result(timeout=2)
        assert gateway.generate("oracle", "recovered", request=request()).text == "reading"
        gateway.close()


def test_gateway_rejects_invalid_request_before_adapter_call() -> None:
    from dexter.llm_gateway import LLMGateway

    class Adapter:
        def generate(self, generation, *, timeout_seconds):
            pytest.fail("Invalid requests must not reach the adapter")

    gateway = LLMGateway(
        GatewayConfig(providers=("lmstudio",), max_output_tokens=10),
        {"lmstudio": Adapter()},
    )
    try:
        with pytest.raises(LLMInvalidRequest):
            gateway.generate("oracle", "host-request", request=request())
        with pytest.raises(LLMInvalidRequest):
            gateway.generate("oracle", "host-request", request={})
    finally:
        gateway.close()


@pytest.mark.parametrize("provider", ["claude", "lmstudio", "openrouter"])
def test_http_adapter_translates_payload_and_reports_usage(provider) -> None:
    import json

    import httpx

    from dexter.llm_providers import HTTPGenerationAdapter

    calls = []

    def respond(incoming):
        calls.append(incoming)
        body = json.loads(incoming.content)
        assert body["max_tokens"] == 42
        if provider == "claude":
            assert str(incoming.url) == "https://api.anthropic.com/v1/messages"
            assert incoming.headers["x-api-key"] == "secret"
            assert body["system"] == "Be helpful"
            assert body["messages"] == [{"role": "user", "content": "hello"}]
            assert body["model"] == "claude-test"
            return httpx.Response(200, json={
                "model": "claude-test-snapshot",
                "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}],
                "usage": {"input_tokens": 8, "output_tokens": 4},
            })
        if provider == "openrouter":
            assert str(incoming.url) == "https://openrouter.ai/api/v1/chat/completions"
            assert incoming.headers["authorization"] == "Bearer secret"
            assert body["model"] == "example/reading-model:free"
            assert "provider" not in body
            assert "models" not in body
            assert "route" not in body
        else:
            assert str(incoming.url) == "http://localhost:1234/v1/chat/completions"
            assert "authorization" not in incoming.headers
            assert body["model"] == "local-test"
        assert "x-api-key" not in incoming.headers
        assert body["messages"][0] == {"role": "system", "content": "Be helpful"}
        return httpx.Response(200, json={
            "model": body["model"],
            "choices": [{"message": {"content": "one\ntwo"}}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 4},
        })

    adapter = HTTPGenerationAdapter(
        GatewayConfig(
            claude_model="claude-test", lmstudio_model="local-test",
            openrouter_model="example/reading-model:free",
        ),
        provider,
        api_key="secret",
        transport=httpx.MockTransport(respond),
    )
    result = adapter.generate(
        GenerationRequest(messages=(
            GenerationMessage(role="system", content="Be helpful"),
            GenerationMessage(role="user", content="hello"),
        ), max_tokens=42),
        timeout_seconds=2.0,
    )
    assert len(calls) == 1
    assert result.text == "one\ntwo"
    assert result.provider == provider
    assert result.usage == TokenUsage(input_tokens=8, output_tokens=4)
    assert result.estimated_cost is None


@pytest.mark.parametrize("provider", ["claude", "lmstudio", "openrouter"])
@pytest.mark.parametrize("http_code, expected", [
    (302, LLMError), (400, LLMInvalidRequest), (401, LLMConfigurationError),
    (402, LLMConfigurationError),
    (403, LLMConfigurationError), (408, LLMTimeoutError), (413, LLMInvalidRequest),
    (422, LLMInvalidRequest), (429, LLMRateLimitError), (500, LLMError), (504, LLMTimeoutError),
])
def test_http_adapter_normalizes_errors_without_retries_or_redirects(
    provider, http_code, expected, caplog,
):
    import httpx

    from dexter.llm_providers import HTTPGenerationAdapter

    calls = []

    def respond(incoming):
        calls.append(incoming)
        return httpx.Response(
            http_code, text="secret provider response", headers={"location": "https://elsewhere.test"}
        )

    adapter = HTTPGenerationAdapter(
        GatewayConfig(openrouter_model="example/reading-model:free"), provider,
        api_key="secret", transport=httpx.MockTransport(respond)
    )
    with pytest.raises(expected) as error:
        adapter.generate(request(), timeout_seconds=2.0)
    assert type(error.value) is expected
    assert "secret" not in str(error.value)
    assert len(calls) == 1
    assert f"llm_provider_rejected provider={provider} status_code={http_code}" in caplog.text
    assert "secret provider response" not in caplog.text


@pytest.mark.parametrize("provider", ["claude", "lmstudio", "openrouter"])
@pytest.mark.parametrize("payload", [None, [], {}, {"choices": []}, {"content": []}])
def test_http_adapter_rejects_malformed_response(provider, payload) -> None:
    import httpx

    from dexter.llm_providers import HTTPGenerationAdapter

    adapter = HTTPGenerationAdapter(
        GatewayConfig(openrouter_model="example/reading-model:free"), provider, api_key="secret",
        transport=httpx.MockTransport(lambda incoming: httpx.Response(200, json=payload)),
    )
    with pytest.raises(LLMError) as error:
        adapter.generate(request(), timeout_seconds=2.0)
    assert type(error.value) is LLMError
    assert error.value.__cause__ is None


@pytest.mark.parametrize("timeout", [False, True])
def test_http_adapter_normalizes_network_failure(timeout) -> None:
    import httpx

    from dexter.llm_providers import HTTPGenerationAdapter

    def fail(incoming):
        error = httpx.ReadTimeout if timeout else httpx.ConnectError
        raise error("secret connection details", request=incoming)

    adapter = HTTPGenerationAdapter(
        GatewayConfig(), "lmstudio", transport=httpx.MockTransport(fail)
    )
    with pytest.raises(LLMTimeoutError if timeout else LLMError) as error:
        adapter.generate(request(), timeout_seconds=2.0)
    assert "secret" not in str(error.value)
    assert error.value.__cause__ is None


@pytest.mark.parametrize("provider", ["claude", "openrouter"])
@pytest.mark.parametrize("key", [None, "", " "])
def test_cloud_adapter_requires_credentials(provider, key) -> None:
    from dexter.llm_providers import HTTPGenerationAdapter

    with pytest.raises(LLMConfigurationError):
        HTTPGenerationAdapter(
            GatewayConfig(openrouter_model="example/reading-model:free"), provider, api_key=key
        )


@pytest.mark.parametrize("code, expected", [
    (401, LLMConfigurationError), (402, LLMConfigurationError), (429, LLMRateLimitError),
    (500, LLMError), (None, LLMError),
])
def test_openrouter_normalizes_embedded_error_without_leaking_details(code, expected) -> None:
    import httpx

    from dexter.llm_providers import HTTPGenerationAdapter

    adapter = HTTPGenerationAdapter(
        GatewayConfig(openrouter_model="example/reading-model:free"), "openrouter", api_key="secret",
        transport=httpx.MockTransport(lambda incoming: httpx.Response(
            200, json={"error": {"code": code, "message": "secret provider details"}}
        )),
    )
    with pytest.raises(expected) as error:
        adapter.generate(request(), timeout_seconds=2.0)
    assert type(error.value) is expected
    assert "secret" not in str(error.value)


def test_build_adapters_uses_the_openrouter_key_not_the_claude_key(monkeypatch) -> None:
    from dexter.llm_providers import build_adapters

    monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-test-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    config = GatewayConfig(providers=("openrouter",), openrouter_model="example/reading-model:free")
    with pytest.raises(LLMConfigurationError):
        build_adapters(config)
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    assert set(build_adapters(config)) == {"openrouter"}


def test_http_adapter_preserves_missing_usage_as_unknown() -> None:
    import httpx

    from dexter.llm_providers import HTTPGenerationAdapter

    adapter = HTTPGenerationAdapter(
        GatewayConfig(), "lmstudio",
        transport=httpx.MockTransport(lambda incoming: httpx.Response(
            200, json={"choices": [{"message": {"content": "reading"}}]}
        )),
    )
    result = adapter.generate(request(), timeout_seconds=2.0)
    assert result.usage is None
    assert result.estimated_cost is None


def test_context_bound_tools_prevent_attribution_override() -> None:
    from dexter.plugins import CapabilityGateway, ToolSpec

    def generate(plugin_name, request_id, /, *, request):
        return plugin_name, request_id, request

    gateway = CapabilityGateway(
        [ToolSpec("llm.generate", "llm.generate", bind_context=True)],
        {"llm.generate": generate},
    )
    tools = gateway.tools_for({"llm.generate"}, plugin_name="oracle", request_id="host-id")
    generation = request()
    assert tools["llm.generate"](request=generation) == ("oracle", "host-id", generation)
    with pytest.raises(TypeError):
        tools["llm.generate"](request=generation, plugin_name="forged")
    with pytest.raises(TypeError):
        tools["llm.generate"](request=generation, request_id="forged")
    with pytest.raises(ValueError):
        gateway.tools_for({"llm.generate"})
    assert gateway.tools_for(set()) == {}


def test_runtime_generation_routes_api_override_and_closes_gateway(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from dexter.llm_gateway import LLMGateway
    from dexter.plugins import PluginManifest
    from dexter.runtime import build_app

    calls = []
    closed = []

    class GeneratingPlugin:
        manifest = PluginManifest(
            name="generator", handled_intents=("reading",), keywords={"reading": ("reading",)},
            required_capabilities=("llm.generate",),
        )

        def execute(self, payload, context):
            generation = request(provider=payload.get("llm_provider"))
            result = context.tools["llm.generate"](request=generation)
            return {"response": result.text, "data": {"provider": result.provider}}

    class Adapter:
        def generate(self, generation, *, timeout_seconds):
            calls.append(generation.provider)
            return GenerationResult(text="reading", provider="lmstudio", model="local")

    original_close = LLMGateway.close

    def close(gateway):
        closed.append(True)
        original_close(gateway)

    monkeypatch.setenv("DEXTER_LLM_PROVIDERS", "lmstudio")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr("dexter.runtime.discover_plugins", lambda allowlist: [GeneratingPlugin()])
    monkeypatch.setattr("dexter.llm_providers.build_adapters", lambda config: {"lmstudio": Adapter()})
    monkeypatch.setattr(LLMGateway, "close", close)
    with TestClient(build_app()) as client:
        session = client.post("/api/chat/session").json()
        response = client.post("/api/chat", json={
            **session, "message": "reading", "llm_provider": "lmstudio",
        })
        assert response.status_code == 200
        assert response.json()["data"]["provider"] == "lmstudio"
        assert calls == ["lmstudio"]
        assert not closed
    assert closed == [True]


def test_runtime_missing_generation_capability_fails_registration(monkeypatch) -> None:
    from dexter.plugins import PluginConfigurationError, PluginManifest
    from dexter.runtime import build_app

    class GeneratingPlugin:
        manifest = PluginManifest(name="generator", required_capabilities=("llm.generate",))

        def execute(self, payload, context):
            pytest.fail("Registration must fail before execution")

    monkeypatch.delenv("DEXTER_LLM_PROVIDERS", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr("dexter.runtime.discover_plugins", lambda allowlist: [GeneratingPlugin()])
    with pytest.raises(PluginConfigurationError, match="llm.generate"):
        build_app()


def test_plugin_free_startup_does_not_import_provider_dependency(monkeypatch) -> None:
    import builtins

    from fastapi.testclient import TestClient

    from dexter.runtime import build_app

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in {"httpx", "llm_providers", "dexter.llm_providers", "anthropic"}:
            pytest.fail("Plugin-free startup must not import provider dependencies")
        return original_import(name, *args, **kwargs)

    monkeypatch.delenv("DEXTER_LLM_PROVIDERS", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "")
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with TestClient(build_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_provider_concurrency_limits_are_independent_and_recover() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from dexter.llm_gateway import LLMGateway

    started = threading.Event()
    release = threading.Event()

    class Adapter:
        def generate(self, generation, *, timeout_seconds):
            if generation.provider == "lmstudio":
                started.set()
                assert release.wait(timeout=5)
            return GenerationResult(text="reading", provider=generation.provider, model="test")

    gateway = LLMGateway(
        GatewayConfig(providers=("lmstudio", "claude"), max_concurrent_per_provider=1),
        {"lmstudio": Adapter(), "claude": Adapter()},
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(
                gateway.generate, "oracle", "first", request=request(provider="lmstudio")
            )
            try:
                assert started.wait(timeout=2)
                with pytest.raises(LLMCapacityError):
                    gateway.generate("oracle", "second", request=request(provider="lmstudio"))
                assert gateway.generate(
                    "oracle", "third", request=request(provider="claude")
                ).provider == "claude"
            finally:
                release.set()
            assert pending.result(timeout=2).provider == "lmstudio"
            assert gateway.generate(
                "oracle", "fourth", request=request(provider="lmstudio")
            ).provider == "lmstudio"
    finally:
        release.set()
        gateway.close()


def test_configured_startup_does_not_contact_provider(monkeypatch) -> None:
    import httpx
    from fastapi.testclient import TestClient

    from dexter.runtime import build_app

    def fail(*args, **kwargs):
        pytest.fail("Startup must not create a provider HTTP client")

    monkeypatch.setenv("DEXTER_LLM_PROVIDERS", "lmstudio")
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(httpx.Client, "post", fail)
    with TestClient(build_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_disabled_gateway_preserves_legacy_oracle_provider_configuration(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from dexter.runtime import build_app

    monkeypatch.delenv("DEXTER_LLM_PROVIDERS", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "lmstudio")
    monkeypatch.setenv("DEXTER_PLUGIN_ALLOWLIST", "")
    with TestClient(build_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}