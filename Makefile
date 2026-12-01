.PHONY: help install install-knowledge install-oracle run restart run-knowledge run-oracle test test-knowledge test-oracle lint

help:
	@printf '%s\n' \
		'make install  Install the host and development tools' \
		'make install-knowledge  Install the host with the local knowledge plugin (Python 3.13)' \
		'make install-oracle  Install the host with the local Oracle plugin (Python 3.13)' \
		'make run      Run the text-chat API on http://127.0.0.1:8000' \
		'make restart  Restart the default host on port 8000' \
		'make run oracle  Run with all currently supported optional plugins' \
		'make run-knowledge  Run with the local knowledge plugin enabled' \
		'make run-oracle  Run with the Cabalistic Oracle plugin enabled' \
		'make test     Run the test suite' \
		'make test-knowledge  Test installed knowledge plugin discovery and routing' \
		'make test-oracle  Test the Cabalistic Oracle plugin' \
		'make lint     Check Python style'

install:
	uv sync --extra dev

install-knowledge:
	uv sync --python 3.13 --extra dev --extra knowledge

install-oracle:
	uv sync --python 3.13 --extra dev --extra oracle

run:
	@if [ "$(filter oracle,$(MAKECMDGOALS))" ]; then \
		DEXTER_LLM_DEFAULT_PROVIDER=lmstudio \
		DEXTER_PLUGIN_ALLOWLIST=cabalistic-oracle,dega-knowledge-base \
			uv run --python 3.13 --extra knowledge --extra oracle dexter; \
	else \
		uv run dexter; \
	fi

oracle:
	@:

restart:
	@command -v lsof >/dev/null || { echo "Restart requires lsof." >&2; exit 1; }; \
	set -- $$(lsof -nP -t -iTCP:8000 -sTCP:LISTEN); \
	if [ "$$#" -gt 1 ]; then \
		echo "Multiple processes listen on port 8000; refusing to stop them." >&2; exit 1; \
	fi; \
	if [ "$$#" -eq 1 ]; then \
		pid="$$1"; root="$$(pwd -P)"; \
		command="$$(ps -p "$$pid" -o command=)"; \
		uid="$$(ps -p "$$pid" -o uid= | tr -d ' ')"; \
		cwd="$$(lsof -a -p "$$pid" -d cwd -Fn | sed -n 's/^n//p')"; \
		case "$$command" in \
			"$$root/.venv/bin/python"*' '"$$root/.venv/bin/dexter") ;; \
			*) echo "Port 8000 is not occupied by this checkout's Dexter; refusing to stop it." >&2; exit 1 ;; \
		esac; \
		if [ "$$uid" != "$$(id -u)" ] || [ "$$cwd" != "$$root" ]; then \
			echo "Port 8000 is not occupied by this user's Dexter in this checkout; refusing to stop it." >&2; exit 1; \
		fi; \
		kill "$$pid" || exit 1; \
		attempt=0; \
		while lsof -nP -t -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; do \
			attempt=$$((attempt + 1)); \
			if [ "$$attempt" -ge 10 ]; then echo "Port 8000 did not become free." >&2; exit 1; fi; \
			sleep 1; \
		done; \
	fi
	@$(MAKE) run

run-knowledge:
	DEXTER_PLUGIN_ALLOWLIST=dega-knowledge-base uv run --python 3.13 --extra knowledge dexter

run-oracle:
	DEXTER_LLM_DEFAULT_PROVIDER=lmstudio \
		DEXTER_PLUGIN_ALLOWLIST=cabalistic-oracle uv run --python 3.13 --extra oracle dexter

test:
	uv run pytest

test-knowledge:
	uv run --python 3.13 --extra dev --extra knowledge pytest

test-oracle:
	cd ../dexter-oracle && uv run --python 3.13 --extra dev pytest

lint:
	uv run ruff check .
