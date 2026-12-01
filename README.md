# Dexter

Dexter is a provider-neutral conversational host. It owns plugin
discovery, intent routing, conversation sessions, and capability boundaries.
Business behavior belongs in separately developed plugins.

The initial host provides browser text chat, a text-chat API, and deterministic routing from plugin
manifests, with optional LLM routing for messages that match no keyword. It starts without a model provider, identity service, backend
connection, voice service, or installed business plugin. The local knowledge-base
plugin is an optional host dependency, implemented in a separate project.

## Capabilities

- Discover explicitly allowlisted plugins from the `dexter.plugins` Python
  entry-point group.
- Route requests to the installed plugins' declared intents and keywords.
- Keep conversations in expiring, process-local sessions protected by
  unguessable session tokens.
- Give each plugin only the tool handles for capabilities declared in its
  manifest and enabled by the host.
- Return validated response text and optional structured data to clients.
- Run the host locally without third-party credentials or network services.

## Run locally

Requires Python 3.13+ and `uv`.

```sh
cp .env.example .env
make install
make run
```

After changing local configuration, use `make restart` to stop this checkout's
default Dexter server on port 8000 and start it again in the foreground. It
requires `lsof` and refuses to stop a different process. Like `make run`, it
does not enable optional plugins by itself. Restarting clears active sessions.

### Configuration and Secrets

The default host needs no API key. To enable an LLM provider, add its settings
and credentials to the Git-ignored `.env` file. See [.env.example](.env.example)
for available settings; never commit real credentials.

For OpenRouter, set `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, and
`LLM_PROVIDER=openrouter` locally, then use `make run-oracle`. The run target
selects the file's provider unless an explicit provider allowlist or shell
override is present. Without configured settings it still defaults to LM Studio.

Open `http://127.0.0.1:8000` for browser chat. No separate frontend server or
build is needed. The page supports English/Dutch response selection, new
conversations, and visible request errors. Provider and model selection come
from the host's environment or local configuration, not browser controls.
Session tokens remain in page memory; refreshing the page starts a new conversation.

Application diagnostics are written to `logs/dexter.log` and also appear in the
terminal. The log rotates at 5 MB, keeping up to three backups. Set
`DEXTER_LOG_FILE` to choose another file path. Chat messages and session tokens
are not included in application log records by default.

To opt in to logging user messages and Dexter replies, start the host with
`DEXTER_LOG_UTTERANCES=1 make run` (use `0` or omit it to disable logging).
Each authenticated turn is logged with its conversation ID and role; message
content is JSON-escaped. Session tokens are never logged. These records may
contain sensitive information and appear in both the terminal and the rotating
log file, including its backups. Protect and delete those files as appropriate.
Restart the host to change this setting; restarting clears active sessions.

To use the API directly, create a session with `POST /api/chat/session`, then
send messages to `POST /api/chat`:

```json
{"conversation_id":"<id>","session_token":"<token>","message":"Hello"}
```

The interactive API docs are available at `http://127.0.0.1:8000/docs`.
Dexter replies render as CommonMark in the browser, including headings, bold,
lists, links, blockquotes, and code blocks. User messages remain plain text.
The API preserves `response` as plain Markdown and adds host-rendered
`response_html`. Rendering disables raw HTML, unsafe link protocols, and images;
model responses cannot inject executable markup or automatic image requests.
Each Dexter reply has accessible Copy and Share actions. Copy preserves the
original Markdown. Share uses the device share sheet when available and copies
the response otherwise; clipboard permission failures are reported without
discarding the reply. Actions export only that response, not session tokens or
conversation links. The responsive interface uses locally served Manrope and
Lucide assets, with no runtime font or icon CDN requests.
When no plugin matches, greetings such as `hello` or `hoi` and help requests such
as `what can you do?` or `wat kun je doen?` get a local English/Dutch welcome.
Dexter lists only enabled, routable agents, with example requests drawn from
their manifests. These replies require no LLM or external requests and do not
produce unsupported-request warnings. Explicit plugin matches and active plugin
conversations take precedence. Other unmatched requests retain an explicit
unsupported intent, with guidance toward available agents rather than a dead end.
If host-model routing fails and no agents are available, Dexter instead asks
the user to retry; without a host model it reports that no agents are available.

## Developing a plugin

### Installing the local knowledge-base agent

The **host** declares `dega-dexter-knowledge-base` in its `knowledge` extra and
locks its dependencies. The plugin owns its `dexter.plugins` discovery entry
point; the host owns installation and explicit enablement.

Keep [the knowledge-base checkout](../dega-dexter-knowledge-base) beside this
repository. The knowledge extra currently supports Python 3.13 on Apple ARM64
and Linux ARM64; it is excluded on other Python versions without restricting
the plugin-free host. The targets below explicitly select Python 3.13.

```sh
cd ~/Developer/dega-dexter
make install-knowledge
export KNOWLEDGE_MODEL_CACHE_DIR="$HOME/Developer/dega-dexter-infra-2/.cache/models"
export KNOWLEDGE_CHROMA_PATH="$HOME/Developer/dega-dexter-knowledge-base/.chroma"
make run-knowledge
```

Use your provisioned cache/index paths on another machine. To set up a new cache
or index, run these commands from this host checkout:

```sh
uv run --python 3.13 --extra knowledge knowledge provision
uv run --python 3.13 --extra knowledge knowledge ingest /absolute/path/to/pdfs
make test-knowledge
```

Provisioning explicitly downloads model assets; ingestion and queries are offline.
Ask a question containing `book`, `document`, `pdf`, or `kennisbank` to trigger
routing. `make run-knowledge` enables only this plugin; to combine plugins, set
`DEXTER_PLUGIN_ALLOWLIST` explicitly and include each plugin's extra, for
example `DEXTER_LLM_PROVIDERS=lmstudio uv run --python 3.13 --extra knowledge --extra oracle dexter`.
Keep `--extra knowledge` in deployment sync/run commands so uv retains the
plugin. `make run` remains a plugin-free default unless an allowlist is supplied.

### Installing the Cabalistic Oracle plugin

Keep [the Dexter Oracle checkout](../dexter-oracle) beside this repository.
Install the optional plugin and its provider dependencies with:

```sh
make install-oracle
```

The plugin requires the host's `llm.generate` capability. The `oracle` extra
installs both the plugin and the host's HTTP transport; Oracle owns no provider
SDKs, credentials, or network calls. The run target enables local LM Studio by
default, using the host's configured endpoint and model:

```sh
make run-oracle
```

Override `LMSTUDIO_BASE_URL` or `LMSTUDIO_MODEL` to match your local server.
To use Claude, set `LLM_PROVIDER=claude` and export `ANTHROPIC_API_KEY` before
running the target. To enable both providers for API testing, explicitly allow
both with `DEXTER_LLM_PROVIDERS=lmstudio,claude` and configure the Claude key.
Browser chat uses `LLM_PROVIDER`; API clients may override it per request with
`llm_provider`, but only among enabled providers. The host never silently
switches providers. The run target honors an explicit
provider allowlist, otherwise enabling `LLM_PROVIDER` or local LM Studio.

The plugin asks for a birth date and an optional name over chat. It sends those
details through the host to the selected provider, returns a text reading, and
does not generate images. Provider outages keep the conversation available for
an explicit retry. Plugin loading makes no network health check; the host
validates configuration at startup and connectivity on generation.
Run its offline tests with `make test-oracle`. To enable it
alongside another plugin, set `DEXTER_PLUGIN_ALLOWLIST` to both entry-point
names, set `DEXTER_LLM_PROVIDERS`, and include each plugin's extra in the `uv run`
command.

To run both currently supported optional plugins—the knowledge base and Oracle—
use `make run oracle`. Install them first with
`uv sync --python 3.13 --extra dev --extra knowledge --extra oracle`, then set
the knowledge-base model-cache and index paths and any required LLM provider
configuration. Plain `make run` remains plugin-free.

### Authoring other plugins

Plugins are independent Python distributions. A package exposes a factory
through the `dexter.plugins` entry-point group and returns an object with a
manifest and an `execute(payload, context)` method. Keep business rules,
document processing, embeddings, and backend-specific behavior in the plugin.

For example, a plugin package can declare its factory in `pyproject.toml`:

```toml
[project.entry-points."dexter.plugins"]
my-agent = "my_agent.plugin:create_plugin"
```

Allow it when starting the host with `DEXTER_PLUGIN_ALLOWLIST=my-agent`.

The host contract is in `src/dexter/plugins.py`. Plugins declare intents,
keywords, and required/optional capabilities in a manifest. Required
capabilities must be provided by the host; unavailable requirements fail
plugin registration rather than producing a success-shaped fallback.

## Host-managed LLM generation

The host now offers an optional, capability-scoped `llm.generate` tool for
plugins. Install its HTTPX transport and explicitly enable allowed providers:

```sh
uv sync --extra dev --extra llm
export DEXTER_LLM_PROVIDERS=lmstudio
export LLM_PROVIDER=lmstudio
uv run --extra llm dexter
```

Retain `--extra llm` in run/sync commands when using generation; `--extra oracle`
already includes the same HTTP transport. To allow Claude
as well, set `DEXTER_LLM_PROVIDERS=lmstudio,claude` and configure
`ANTHROPIC_API_KEY`. Provider configuration is checked at startup without network
requests. No provider is enabled by default.

### Host LLM routing

Keyword routing always runs first and never calls a model. When a provider is
enabled, a message that matches no plugin keyword (or matches several) and is
not a greeting or help request is sent to that provider, together with the last
few turns and the installed plugins' names and keywords. The model returns one
decision: route to a listed plugin, reply as Dexter, or ask one clarifying
question. The host accepts only plugins in its registry and bounds reply length.

If the call fails, times out, or returns anything else, the user gets static
guidance when agents are available, or a retry message when none are available.
Fallback turns remain in the session history so later model requests can follow
the conversation. The host asks the model not to reintroduce itself after an
earlier assistant reply unless asked.
Message text is never logged by host routing; `host_routing` entries record only
the outcome. Once a plugin continues a conversation, later turns go straight to it.

This sends unmatched user messages to the selected provider. Set
`DEXTER_HOST_LLM=off` to keep keyword-only routing, and
`DEXTER_HOST_LLM_TIMEOUT_SECONDS` (default 20) to bound the wait.

### OpenRouter Free Models

Choose an explicit model ID ending in `:free` from
[OpenRouter's free catalog](https://openrouter.ai/models?max_price=0). Configure
`OPENROUTER_API_KEY` locally, then select the model and provider:

```sh
export OPENROUTER_MODEL="organization/model:free"
export LLM_PROVIDER=openrouter
make run-oracle
```

Replace `organization/model:free` with a currently listed free model ID; there
is no default model. The Oracle run target enables the selected provider. To
enable both local and OpenRouter for API testing, explicitly set
`DEXTER_LLM_PROVIDERS=lmstudio,openrouter` before starting it. Browser chat uses
the configured default; change `LLM_PROVIDER` and restart to switch. No additional SDK
or dependency extra is needed beyond `oracle` (or `llm` for other plugins).

The host rejects paid model IDs and automatic model routers and sends one
explicit `:free` model. It does not impose provider price, data-collection, or
fallback filters: OpenRouter's routing and account settings apply. The host does
not automatically switch models or between local and cloud providers. Free
availability, pricing, and rate limits are controlled by OpenRouter and may
change; the model suffix is not a billing guarantee.

Oracle prompts contain birth dates and optional names. Review
[OpenRouter privacy settings](https://openrouter.ai/settings/privacy) and the
selected upstream provider's terms before sending real details.

Plugins declare the required `llm.generate` capability and invoke
`context.tools["llm.generate"](request=...)` with the typed host contract. The
gateway enforces request limits, caller deadlines, and per-provider concurrency;
it does not itself retry, redirect, or switch providers automatically. OpenRouter
may route or retry among its upstream providers. Token usage is
reported when available; costs remain unknown without configured pricing.

Oracle now uses this capability exclusively, keeping its prompts, numerology,
profile collection, and retry messages in the plugin.

## Current boundaries

- Text chat is the initial supported channel, with a basic browser UI. Voice
  and rendering of structured plugin output are not yet included.
- Sessions are process-local and are lost on restart; run one host instance
  until a durable session store is added.
- The host has no identity provider or configured backend adapter. Plugins
  requiring those capabilities will fail startup until a provider is
  deliberately configured.
- The optional knowledge plugin owns PDF ingestion, retrieval, citations, and
  CPU-local embeddings. It returns retrieved evidence, not generated answers.

## Checks

```sh
make test
make lint
```

## License

Dexter is licensed under the [MIT License](LICENSE). The bundled
[Manrope font](src/dexter/web/fonts/LICENSE) and
[Lucide icons](src/dexter/web/icons/LICENSE) retain their respective licenses.
# dega-dexter
