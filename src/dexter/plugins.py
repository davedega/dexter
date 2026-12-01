"""Plugin contract, registry, and capability-scoped tool access."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Protocol


class PluginConfigurationError(RuntimeError):
    """Raised when an installed plugin cannot be safely activated."""


@dataclass(frozen=True)
class PluginManifest:
    name: str
    handled_intents: tuple[str, ...] = ()
    keywords: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    required_capabilities: tuple[str, ...] = ()
    optional_capabilities: tuple[str, ...] = ()


@dataclass
class AgentContext:
    request_id: str
    session_id: str
    language: str
    state: dict[str, Any]
    tools: Mapping[str, ToolHandle]


class Plugin(Protocol):
    manifest: PluginManifest

    def execute(self, payload: dict[str, Any], context: AgentContext) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ToolSpec:
    name: str
    capability: str
    bind_context: bool = False


class ToolHandle:
    """A plugin-specific handle that cannot invoke tools outside its grant."""

    def __init__(self, name: str, handler: Callable[..., Any]) -> None:
        self.name = name
        self._handler = handler

    def __call__(self, **arguments: Any) -> Any:
        return self._handler(**arguments)


class CapabilityGateway:
    """Builds tool handles limited to explicitly granted capabilities."""

    def __init__(
        self,
        specs: Iterable[ToolSpec] = (),
        handlers: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        self._specs = {spec.name: spec for spec in specs}
        self._handlers = dict(handlers or {})
        unknown_handlers = set(self._handlers) - set(self._specs)
        if unknown_handlers:
            raise ValueError(f"Handlers have no tool specs: {', '.join(sorted(unknown_handlers))}")

    @property
    def capabilities(self) -> set[str]:
        return {spec.capability for spec in self._specs.values() if spec.name in self._handlers}

    def tools_for(
        self,
        capabilities: Iterable[str],
        *,
        plugin_name: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, ToolHandle]:
        granted = set(capabilities)
        tools = {}
        for name, spec in self._specs.items():
            if spec.capability not in granted or name not in self._handlers:
                continue
            handler = self._handlers[name]
            if spec.bind_context:
                if plugin_name is None or request_id is None:
                    raise ValueError("Context-bound tools require plugin and request identifiers")
                handler = partial(handler, plugin_name, request_id)
            tools[name] = ToolHandle(name, handler)
        return tools


class PluginRegistry:
    """Registers plugins after checking manifest and required capabilities."""

    def __init__(self, available_capabilities: Iterable[str] = ()) -> None:
        self._available_capabilities = set(available_capabilities)
        self._plugins: dict[str, Plugin] = {}
        self._manifests: dict[str, PluginManifest] = {}

    @property
    def plugins(self) -> Mapping[str, Plugin]:
        return dict(self._plugins)

    def register(self, plugin: Plugin) -> None:
        manifest = getattr(plugin, "manifest", None)
        if not isinstance(manifest, PluginManifest) or not manifest.name.strip():
            raise PluginConfigurationError("Plugin must declare a named PluginManifest")
        if manifest.name in self._plugins:
            raise PluginConfigurationError(f"Duplicate plugin name: {manifest.name}")
        missing = set(manifest.required_capabilities) - self._available_capabilities
        if missing:
            raise PluginConfigurationError(
                f"Plugin '{manifest.name}' requires unavailable capabilities: "
                f"{', '.join(sorted(missing))}"
            )
        if not callable(getattr(plugin, "execute", None)):
            raise PluginConfigurationError(f"Plugin '{manifest.name}' has no execute method")
        self._plugins[manifest.name] = plugin
        self._manifests[manifest.name] = manifest

    def manifest_for(self, name: str) -> PluginManifest:
        return self._manifests[name]

    def capabilities_for(self, name: str) -> set[str]:
        manifest = self.manifest_for(name)
        return set(manifest.required_capabilities) | (
            set(manifest.optional_capabilities) & self._available_capabilities
        )


def discover_plugins(
    allowlist: Iterable[str],
    *,
    discovered: Iterable[EntryPoint] | None = None,
) -> list[Plugin]:
    """Load only explicitly allowlisted plugin factories."""
    allowed = {name.strip() for name in allowlist if name.strip()}
    candidates = tuple(
        discovered if discovered is not None else entry_points(group="dexter.plugins")
    )
    by_name = {candidate.name: candidate for candidate in candidates}
    missing = allowed - by_name.keys()
    if missing:
        raise PluginConfigurationError(
            f"Allowlisted plugin entry point not installed: {', '.join(sorted(missing))}"
        )

    plugins: list[Plugin] = []
    for name in sorted(allowed):
        factory = by_name[name].load()
        if not callable(factory):
            raise PluginConfigurationError(f"Plugin entry point is not callable: {name}")
        plugin = factory()
        if not hasattr(plugin, "manifest") or not callable(getattr(plugin, "execute", None)):
            raise PluginConfigurationError(f"Plugin entry point is not host-compatible: {name}")
        plugins.append(plugin)
    return plugins


def register_plugins(
    plugins: Iterable[Plugin],
    gateway: CapabilityGateway,
) -> PluginRegistry:
    registry = PluginRegistry(gateway.capabilities)
    for plugin in plugins:
        registry.register(plugin)
    return registry
