# Copyright 2025 Vijaykumar Singh <vijay@anvaiops.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Doctor command for system diagnostics and troubleshooting.

Provides comprehensive checks to help users diagnose and fix issues:
- Python version and environment
- Dependencies and packages
- Provider connectivity and configuration
- Tool availability
- File permissions
- Performance optimizations
"""

from __future__ import annotations

import importlib.metadata
import os
import ssl
from importlib import import_module
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List

from victor.config.settings import get_project_paths
from victor.ui.console import get_console

# Floor of victor-coding in the victor-ai[graph] extra; kept equal to
# pyproject.toml by tests/unit/ci/test_graph_extra.py.
MIN_VICTOR_CODING = "0.14.0"


class Severity(Enum):
    """Severity level for diagnostic issues."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"
    SUCCESS = "success"


@dataclass
class DiagnosticCheck:
    """Result of a diagnostic check."""

    name: str
    severity: Severity
    message: str
    suggestion: str | None = None
    passed: bool = False


class DoctorChecks:
    """Diagnostic checks for Victor."""

    def __init__(self, verbose: bool = False, fix: bool = False):
        self.verbose = verbose
        self.fix = fix
        self.checks: List[DiagnosticCheck] = []

    @staticmethod
    def _get_effective_config_dir() -> Path:
        """Resolve the effective Victor config directory."""
        victor_config = os.getenv("VICTOR_CONFIG_DIR")
        if victor_config:
            return Path(victor_config)
        return get_project_paths().global_victor_dir

    def add_check(
        self,
        name: str,
        severity: Severity,
        message: str,
        suggestion: str | None = None,
    ) -> None:
        """Add a diagnostic check result."""
        self.checks.append(
            DiagnosticCheck(
                name=name,
                severity=severity,
                message=message,
                suggestion=suggestion,
                passed=(severity == Severity.SUCCESS),
            )
        )

    def check_python_version(self) -> None:
        """Check Python version compatibility."""
        major, minor = sys.version_info[:2]
        version_str = f"{major}.{minor}"

        if (major, minor) >= (3, 12):
            self.add_check(
                name="Python Version",
                severity=Severity.SUCCESS,
                message=f"Python {version_str} is supported",
            )
        else:
            self.add_check(
                name="Python Version",
                severity=Severity.ERROR,
                message=f"Python {version_str} is not supported (requires 3.12+)",
                suggestion="Install Python 3.12 or higher from python.org or use pyenv/conda",
            )

    def check_pip_package(self, package_name: str) -> bool:
        """Check if a pip package is installed.

        Returns:
            True if package is installed
        """
        try:
            importlib.metadata.distribution(package_name)
            return True
        except importlib.metadata.PackageNotFoundError:
            return False

    def check_dependencies(self) -> None:
        """Check core dependencies, including version drift after a source update."""
        from victor.config.dependencies import check_dependencies

        for issue in check_dependencies():
            self.add_check(
                name="Dependency compatibility",
                severity=Severity.WARNING,
                message=issue.message,
                suggestion=issue.suggestion,
            )

        required = [
            ("pydantic", "Core dependency for configuration"),
            ("typer", "CLI framework"),
            ("rich", "Terminal formatting"),
            ("aiohttp", "Async HTTP support"),
        ]

        optional = [
            ("openai", "OpenAI provider", Severity.WARNING),
            ("anthropic", "Anthropic provider", Severity.WARNING),
            ("aiosqlite", "conversation checkpoints", Severity.INFO),
            ("sentence-transformers", "local semantic embeddings", Severity.INFO),
        ]

        for package, description in required:
            if self.check_pip_package(package):
                self.add_check(
                    name=f"Dependency: {package}",
                    severity=Severity.SUCCESS,
                    message=f"{package} is installed",
                )
            else:
                self.add_check(
                    name=f"Dependency: {package}",
                    severity=Severity.ERROR,
                    message=f"{package} is not installed ({description})",
                    suggestion=f"Run: pip install {package} or pip install -e .",
                )

        for package, description, missing_severity in optional:
            if self.check_pip_package(package):
                self.add_check(
                    name=f"Optional: {package}",
                    severity=Severity.SUCCESS,
                    message=f"{package} is installed",
                )
            else:
                self.add_check(
                    name=f"Optional: {package}",
                    severity=missing_severity,
                    message=f"{package} is not installed ({description})",
                    suggestion=f"For {description}, run: pip install {package}",
                )

    def check_native_extensions(self) -> None:
        """Check native extension availability and version drift vs victor-ai.

        The native wheel releases in lockstep with victor-ai, but existing
        installs never upgrade it (the ``victor-ai[native]`` extra is only a
        floor for fresh installs). On 2026-11-06 a venv silently running
        victor_native 0.15.0 under victor-ai 0.26.x pinned a chat session at
        100% CPU inside a native dedup livelock that current Rust had already
        fixed — the exact drift this check exists to surface. Classification
        comes from ``victor.processing.native._base`` (see
        ``evaluate_native_version`` there for the state vocabulary).
        """
        try:
            from victor.processing.native import _base as native_base
        except Exception as e:  # defensive: doctor must never crash on imports
            self.add_check(
                name="Native Extensions",
                severity=Severity.WARNING,
                message=f"native extension module could not be imported: {e}",
                suggestion="Reinstall victor: pip install -e '.[dev]'",
            )
            return

        if not native_base.is_native_available():
            self.add_check(
                name="Native Extensions",
                severity=Severity.WARNING,
                message=(
                    "Rust native extensions not installed — pure Python fallbacks "
                    "run 2-50x slower on tokenization, similarity and dedup hot paths"
                ),
                suggestion=(
                    "pip install 'victor-ai[native]' (or build from source: "
                    "cd rust && maturin develop --release)"
                ),
            )
            return

        status = native_base.get_native_version_status()
        state = status.get("state")
        native_version = status.get("native_version")
        package_version = status.get("package_version")

        if state == "stale":
            self.add_check(
                name="Native Extensions",
                severity=Severity.ERROR,
                message=(
                    f"victor_native {native_version} is older than victor-ai "
                    f"{package_version} — a stale native wheel is in use (known "
                    "hang/performance bug class)"
                ),
                suggestion=(
                    "pip install -U 'victor-ai[native]' (or build from source: "
                    "cd rust && maturin develop --release)"
                ),
            )
        elif state == "patch-drift":
            self.add_check(
                name="Native Extensions",
                severity=Severity.WARNING,
                message=(
                    f"victor_native {native_version} vs victor-ai {package_version} "
                    "(patch-level drift)"
                ),
                suggestion="pip install -U 'victor-ai[native]' to realign versions",
            )
        elif state == "newer":
            self.add_check(
                name="Native Extensions",
                severity=Severity.INFO,
                message=(
                    f"victor_native {native_version} is newer than victor-ai "
                    f"{package_version} (editable/source build?) — keeping native"
                ),
            )
        elif state == "skipped":
            self.add_check(
                name="Native Extensions",
                severity=Severity.INFO,
                message=(
                    f"Native extensions loaded (version {native_version}); version "
                    "check skipped via VICTOR_NATIVE_SKIP_VERSION_CHECK"
                ),
            )
        else:  # "ok", "unknown" — loaded, and either matched or unverifiable
            self.add_check(
                name="Native Extensions",
                severity=Severity.SUCCESS,
                message=f"Native extensions loaded (version {native_version})",
            )

        if native_base.numpy_accelerator_available():
            self.add_check(
                name="NumPy Accelerator",
                severity=Severity.SUCCESS,
                message="numpy available — batch similarity operations dispatch to NumPy+BLAS",
            )
        else:
            self.add_check(
                name="NumPy Accelerator",
                severity=Severity.INFO,
                message="numpy not installed — batch similarity dispatches to the native engine",
                suggestion="Optional: pip install numpy for faster batch similarity",
            )

    def check_graph_indexing(self) -> None:
        """Check the optional graph-indexing install without touching the network.

        Clean installs exposed silent gaps: ``victor-ai[graph]`` lacked grammars
        the graph dependency check demands, the victor-coding plugin that
        supplies the enhanced analysis and CCG was missing (indexing degraded
        ~800x in CCG nodes and still exited 0), and tree-sitter-language-pack
        fetches grammar libraries from the network on first use.

        This check imports only locally installed wheels. It deliberately does
        NOT call ``require_graph_dependencies()``: its victor-codegraph probes
        make the language pack download every grammar (~61 MB) and can hang on
        a network that drops traffic. Uncached grammars are reported instead.
        Optional features never ERROR; nothing is installed or downloaded.
        """
        try:
            import_module("victor_codegraph")
        except ImportError:
            self.add_check(
                name="Graph Indexing",
                severity=Severity.INFO,
                message="graph indexing not installed (optional)",
                suggestion='pip install "victor-ai[graph]"',
            )
            return
        except Exception as e:  # doctor must never crash on imports
            self.add_check(
                name="Graph Indexing",
                severity=Severity.WARNING,
                message=f"victor_codegraph failed to import: {type(e).__name__}: {e}",
                suggestion='pip install --force-reinstall "victor-ai[graph]"',
            )
            return

        from victor.core.graph_rag.language_parsers import LANGUAGE_MODULES

        missing: list[str] = []
        for language, (module, factory) in LANGUAGE_MODULES.items():
            try:
                getattr(import_module(module), factory)
            except Exception:  # absent or broken wheel: both are unusable
                missing.append(language)
        if missing:
            self.add_check(
                name="Graph Indexing",
                severity=Severity.WARNING,
                message="grammar wheels missing or unusable: " + ", ".join(sorted(missing)),
                suggestion='pip install "victor-ai[graph]"',
            )
        else:
            self.add_check(
                name="Graph Indexing",
                severity=Severity.SUCCESS,
                message=f"grammar wheels installed for all {len(LANGUAGE_MODULES)} languages",
            )

        # Installed version from distribution metadata, never by importing the
        # vertical: core must not import external verticals (contract
        # boundary), and reading metadata executes none of its code.
        from importlib.metadata import PackageNotFoundError
        from importlib.metadata import version as dist_version

        from packaging.version import InvalidVersion, Version

        try:
            installed = dist_version("victor-coding")
        except PackageNotFoundError:
            self.add_check(
                name="Graph Analysis Plugin",
                severity=Severity.WARNING,
                message=(
                    "victor-coding not installed: indexing falls back to basic analysis "
                    "and builds almost no CCG, while still reporting success"
                ),
                suggestion='pip install "victor-ai[graph]"',
            )
        except Exception as e:  # doctor must never crash on metadata reads
            self.add_check(
                name="Graph Analysis Plugin",
                severity=Severity.WARNING,
                message=f"victor-coding metadata unreadable: {type(e).__name__}: {e}",
                suggestion='pip install --force-reinstall "victor-ai[graph]"',
            )
        else:
            try:
                # version() returns None when METADATA lacks a Version field
                # (e.g. an interrupted install); Version(None) is a TypeError.
                outdated = Version(installed) < Version(MIN_VICTOR_CODING)
            except (InvalidVersion, TypeError):
                self.add_check(
                    name="Graph Analysis Plugin",
                    severity=Severity.WARNING,
                    message=f"victor-coding reports an unparseable version: {installed!r}",
                    suggestion='pip install --force-reinstall "victor-ai[graph]"',
                )
            else:
                if outdated:
                    self.add_check(
                        name="Graph Analysis Plugin",
                        severity=Severity.WARNING,
                        message=(
                            f"victor-coding {installed} is older than the {MIN_VICTOR_CODING} "
                            "that victor-ai[graph] requires"
                        ),
                        suggestion='pip install --upgrade "victor-ai[graph]"',
                    )
                else:
                    self.add_check(
                        name="Graph Analysis Plugin",
                        severity=Severity.SUCCESS,
                        message=f"victor-coding {installed} enhanced analysis available",
                    )

        try:
            pack = import_module("tree_sitter_language_pack")
            # The grammars victor-codegraph actually fetches from the pack (it
            # parses Python with the stdlib ast, and does fetch sql).
            fetched = set(import_module("victor_codegraph.languages").TREE_SITTER_GRAMMAR.values())
            cached = set(pack.downloaded_languages())  # local cache listing only
            uncached = sorted(fetched - cached)
            self.add_check(
                name="Grammar Downloads",
                severity=Severity.INFO,
                message=(
                    f"tree-sitter-language-pack fetches grammar libraries on first use into "
                    f"{pack.cache_dir()}; "
                    + (
                        f"not yet cached: {', '.join(uncached)}"
                        if uncached
                        else "all indexed languages cached"
                    )
                ),
                suggestion=(
                    "For offline or reproducible indexing, pre-fetch: "
                    "python -c 'import tree_sitter_language_pack as p; p.download_all()'"
                ),
            )
        except Exception:  # pack absent or its API changed: nothing to report
            pass

    def check_airgapped_readiness(self) -> None:
        """Offline-readiness self-test: model, local providers, embeddings.

        The air-gap wedge (FEP-0049 exploration move 10): no competitor can
        claim 'works offline' — Victor can, and this check proves it per
        machine. Reports each leg independently (model availability, local
        server, local embeddings) so the operator knows exactly which piece
        is missing rather than a single pass/fail.
        """
        legs: list[tuple[str, bool, str]] = []

        # Local LLM: Ollama server + default model
        ollama_ok = False
        try:
            import httpx

            response = httpx.get("http://localhost:11434/api/tags", timeout=2)
            ollama_ok = response.status_code == 200
        except Exception:
            pass
        legs.append(("Ollama server", ollama_ok, "ollama serve"))

        # Local embeddings: sentence-transformers importable
        embeddings_ok = False
        try:
            import sentence_transformers  # noqa: F401

            embeddings_ok = True
        except ImportError:
            pass
        legs.append(
            (
                "Local embeddings (sentence-transformers)",
                embeddings_ok,
                "pip install victor-ai[embeddings]",
            )
        )

        all_ok = all(ok for _, ok, _ in legs)
        detail = "; ".join(
            f"{name}: {'OK' if ok else 'MISSING (fix: ' + fix + ')'}" for name, ok, fix in legs
        )
        if all_ok:
            self.add_check(
                name="Air-Gap Readiness",
                severity=Severity.SUCCESS,
                message=f"Offline-verified: {detail}",
                suggestion=None,
            )
        else:
            self.add_check(
                name="Air-Gap Readiness",
                severity=Severity.INFO,
                message=f"Partial offline readiness: {detail}",
                suggestion=(
                    "Install the missing pieces, or see examples/"
                    "airgapped_profile.yaml for the full air-gapped setup"
                ),
            )

    def check_mcp_clients(self) -> None:
        """Detect installed MCP clients and print the exact attach command.

        Victor's MCP server exposes its tools + code intelligence to any MCP
        client; the adoption friction is only knowing the one-liner. Probe
        the well-known client config paths and surface the matching command
        per detected client (mirrors the posture-check pattern: report, and
        hand the user the exact next command).
        """

        home = os.path.expanduser("~")
        clients = [
            (
                "Claude Code",
                os.path.join(home, ".claude.json"),
                "claude mcp add victor -- victor mcp",
            ),
            (
                "Cursor",
                os.path.join(home, ".cursor", "mcp.json"),
                'Add to ~/.cursor/mcp.json: {"mcpServers": {"victor": '
                '{"command": "victor", "args": ["mcp"]}}}',
            ),
            (
                "Claude Desktop",
                os.path.join(
                    home,
                    "Library",
                    "Application Support",
                    "Claude",
                    "claude_desktop_config.json",
                ),
                'Add to claude_desktop_config.json: {"mcpServers": {"victor": '
                '{"command": "victor", "args": ["mcp"]}}}',
            ),
        ]
        detected = [(name, cmd) for name, path, cmd in clients if os.path.exists(path)]
        if detected:
            self.add_check(
                name="MCP Clients",
                severity=Severity.INFO,
                message=(
                    "Detected: "
                    + ", ".join(name for name, _ in detected)
                    + " - attach Victor's toolbox + code intelligence with: "
                    + " | ".join(cmd for _, cmd in detected)
                ),
                suggestion="Run `victor mcp list-tools` to preview the inventory",
            )
        else:
            self.add_check(
                name="MCP Clients",
                severity=Severity.INFO,
                message=(
                    "No MCP clients detected - expose Victor's tools + code "
                    "intelligence to Claude Code/Cursor/Claude Desktop via "
                    "`claude mcp add victor -- victor mcp` (docs/reference/"
                    "api/mcp-server.md)"
                ),
            )

    def check_sandbox_posture(self) -> None:
        """Report the effective sandbox posture (ADR-035).

        FEP follow-up from the S1b adversarial review: an operator must be
        able to SEE which containment posture a session runs under — and
        when the posture is ``required`` but no enforcing backend exists,
        that is the single most actionable fact on the machine (every shell
        command will refuse until the escape hatch is set). Also verifies
        the seccomp-carrying backend binary when isolation is requested.
        """
        from victor.tools.sandbox import current_sandbox_posture

        posture = current_sandbox_posture()
        if posture == "disabled":
            self.add_check(
                name="Sandbox Posture",
                severity=Severity.WARNING,
                message=("Sandbox posture: disabled (explicit opt-out) - tools " "run UNSANDBOXED"),
                suggestion=(
                    "Restore isolation: remove the VICTOR_SANDBOX_POLICY "
                    "override or set sandbox_policy to 'required' in settings"
                ),
            )
            return
        if posture == "unknown":
            self.add_check(
                name="Sandbox Posture",
                severity=Severity.ERROR,
                message=(
                    "Sandbox posture: unknown - settings could not be read; "
                    "governed shell execution is refusing"
                ),
                suggestion="Fix the malformed settings file breaking the read",
            )
            return
        # required or preferred: report enforcement availability.
        try:
            import shutil
            import platform as _platform

            system = _platform.system()
            binary = (
                "bwrap" if system == "Linux" else ("sandbox-exec" if system == "Darwin" else None)
            )
            available = binary is not None and shutil.which(binary) is not None
        except Exception:
            available = False
        if available:
            self.add_check(
                name="Sandbox Posture",
                severity=Severity.SUCCESS,
                message=(
                    f"Sandbox posture: {posture} - enforcing backend " f"available on {system}"
                ),
            )
        else:
            self.add_check(
                name="Sandbox Posture",
                severity=Severity.ERROR,
                message=(
                    f"Sandbox posture: {posture} but NO enforcing backend on "
                    f"{system} - shell commands will be REFUSED"
                ),
                suggestion=(
                    "Install bubblewrap (Linux) / use macOS sandbox-exec, or "
                    "opt out: VICTOR_SANDBOX_POLICY=disabled (env) or "
                    "sandbox_policy: 'disabled' (settings)"
                ),
            )

    def check_tls_posture(self) -> None:
        """Report whether this interpreter's TLS can negotiate a post-quantum key exchange.

        Every HTTPS connection Victor negotiates itself (a Sandhi gateway over TLS, SSO,
        web tools) is handled by the OpenSSL build the interpreter links. OpenSSL 3.5 and
        newer offer the hybrid ``X25519MLKEM768`` group first, so a server that supports
        it gets a post-quantum handshake. Older builds have no post-quantum group and the
        connection stays classical. Python exposes neither the groups offered nor the one
        negotiated, so this reports the library's capability, not a measured handshake.
        The library is a property of the installation, not of Victor's configuration, so
        an older one is information rather than a warning.
        """
        library = ssl.OPENSSL_VERSION
        if library.startswith("OpenSSL ") and ssl.OPENSSL_VERSION_INFO >= (3, 5, 0):
            self.add_check(
                name="TLS Posture",
                severity=Severity.SUCCESS,
                message=f"TLS library {library}: hybrid post-quantum key exchange available",
            )
            return
        self.add_check(
            name="TLS Posture",
            severity=Severity.INFO,
            message=(
                f"TLS library {library}: no post-quantum key exchange; connections "
                "Victor negotiates itself stay classical"
            ),
            suggestion=(
                "For hybrid post-quantum key exchange, run Python linked against "
                "OpenSSL 3.5 or newer"
            ),
        )

    def check_api_keys(self) -> None:
        """Check for API keys in environment."""
        api_keys = {
            "ANTHROPIC_API_KEY": "Anthropic Claude",
            "OPENAI_API_KEY": "OpenAI GPT",
            "GOOGLE_API_KEY": "Google Gemini",
            "AZURE_API_KEY": "Azure OpenAI",
            "XAI_API_KEY": "xAI Grok",
            "COHERE_API_KEY": "Cohere",
        }

        found_keys = []
        for env_var, provider in api_keys.items():
            if os.getenv(env_var):
                found_keys.append(provider)
                self.add_check(
                    name=f"API Key: {provider}",
                    severity=Severity.SUCCESS,
                    message=f"{provider} API key is configured",
                )

        if not found_keys:
            self.add_check(
                name="Cloud Provider API Keys",
                severity=Severity.WARNING,
                message="No cloud provider API keys found",
                suggestion="Set ANTHROPIC_API_KEY or OPENAI_API_KEY environment variable, "
                "or use --provider ollama for local models",
            )

    def check_local_providers(self) -> None:
        """Check local provider availability."""
        # Check Ollama
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                timeout=2,
            )
            if result.returncode == 0:
                self.add_check(
                    name="Local Provider: Ollama",
                    severity=Severity.SUCCESS,
                    message="Ollama is running and accessible",
                )
            else:
                self.add_check(
                    name="Local Provider: Ollama",
                    severity=Severity.WARNING,
                    message="Ollama is installed but not running",
                    suggestion="Start Ollama: 'ollama serve' or 'brew services start ollama'",
                )
        except FileNotFoundError:
            self.add_check(
                name="Local Provider: Ollama",
                severity=Severity.INFO,
                message="Ollama is not installed",
                suggestion="Install Ollama: 'curl -fsSL https://ollama.com/install.sh | sh' "
                "or use: brew install ollama",
            )
        except Exception as e:
            self.add_check(
                name="Local Provider: Ollama",
                severity=Severity.INFO,
                message=f"Could not check Ollama status: {e}",
            )

    def check_inferflux(self) -> None:
        """Check the default InferFlux endpoint (healthz, 2s budget)."""
        import httpx

        from victor.providers.inferflux_provider import DEFAULT_BASE_URL

        base_url = DEFAULT_BASE_URL
        api_key = os.getenv("INFERFLUX_API_KEY")
        try:
            from victor.config.settings import load_settings

            settings = load_settings()
            pcfg = getattr(settings.provider, "providers", {}).get("inferflux")
            if pcfg is not None and getattr(pcfg, "base_url", None):
                base_url = pcfg.base_url
            if not api_key:
                api_key = (
                    settings.provider.providers.get("inferflux").api_key_value
                    if (settings.provider.providers.get("inferflux") is not None)
                    else None
                )
        except Exception:  # noqa: BLE001 - doctor is best-effort
            pass

        health_url = base_url.removesuffix("/v1").removesuffix("/") + "/healthz"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        is_default = False
        try:
            from victor.config.settings import load_settings

            is_default = load_settings().provider.default_provider.lower() == "inferflux"
        except Exception:  # noqa: BLE001
            pass

        try:
            response = httpx.get(health_url, headers=headers, timeout=2.0)
            if response.status_code == 200:
                self.add_check(
                    name="Local Provider: InferFlux",
                    severity=Severity.SUCCESS,
                    message=f"InferFlux reachable at {health_url}",
                )
            elif response.status_code in (401, 403):
                self.add_check(
                    name="Local Provider: InferFlux",
                    severity=Severity.WARNING,
                    message="InferFlux requires an API key (server rejected the request)",
                    suggestion="Set INFERFLUX_API_KEY or add inferflux to ~/.victor/api_keys.yaml",
                )
            else:
                self.add_check(
                    name="Local Provider: InferFlux",
                    severity=Severity.WARNING,
                    message=f"InferFlux health returned HTTP {response.status_code}",
                )
        except Exception:
            self.add_check(
                name="Local Provider: InferFlux",
                severity=Severity.WARNING if is_default else Severity.INFO,
                message="InferFlux is not reachable",
                suggestion=(
                    (
                        "Start the tunnel: ssh -N -L 8080:127.0.0.1:8080 user@your-server "
                        "(or start your local inferfluxd)"
                    )
                    if is_default
                    else "Only needed when using the inferflux provider"
                ),
            )

    def check_local_llama_server(self) -> None:
        """Check the quickstart-managed llama.cpp daemon (healthz, 2s budget).

        Mirrors :meth:`check_inferflux`: a healthy daemon is a success, a PID
        file whose daemon no longer answers ``/health`` is a warning (stale
        daemon), and no daemon at all is informational — the llama.cpp
        provisioning path is a quickstart last resort, not a requirement.
        """
        import httpx

        from victor.ui.commands.quickstart import LLAMACPP_BASE_URL

        pid_file = self._get_effective_config_dir() / "llama-server.pid"
        pid: str | None = None
        if pid_file.exists():
            try:
                pid = pid_file.read_text().strip()
            except OSError:
                pid = None

        try:
            response = httpx.get(LLAMACPP_BASE_URL + "/health", timeout=2.0)
        except Exception:
            if pid:
                self.add_check(
                    name="Local Server: llama.cpp daemon",
                    severity=Severity.WARNING,
                    message=f"Managed llama-server daemon (PID {pid}) is not responding",
                    suggestion=(
                        "Remove the stale PID file and re-run 'victor init' to restart it: "
                        f"rm {pid_file}"
                    ),
                )
            else:
                self.add_check(
                    name="Local Server: llama.cpp",
                    severity=Severity.INFO,
                    message=f"No llama.cpp server running on {LLAMACPP_BASE_URL}",
                    suggestion=(
                        "'victor init' can download and start one automatically "
                        "(or use Ollama instead)"
                    ),
                )
            return

        if response.status_code == 200:
            try:
                ok = response.json().get("status") == "ok"
            except Exception:  # noqa: BLE001 — non-JSON 200 still means alive
                ok = True
            if ok:
                self.add_check(
                    name="Local Server: llama.cpp",
                    severity=Severity.SUCCESS,
                    message=(
                        "llama.cpp server healthy at http://localhost:8080"
                        + (f" (PID {pid})" if pid else "")
                    ),
                )
                return

        if pid:
            self.add_check(
                name="Local Server: llama.cpp daemon",
                severity=Severity.WARNING,
                message=f"Managed llama-server daemon (PID {pid}) returned "
                f"HTTP {response.status_code}",
                suggestion=f"Check the daemon log in {self._get_effective_config_dir()}",
            )
        else:
            self.add_check(
                name="Local Server: llama.cpp",
                severity=Severity.INFO,
                message=f"No llama.cpp server running on {LLAMACPP_BASE_URL}",
                suggestion=(
                    "'victor init' can download and start one automatically "
                    "(or use Ollama instead)"
                ),
            )

    def check_default_model(self) -> None:
        """Check if default model is available in Ollama."""
        try:
            from victor.config.settings import load_settings

            settings = load_settings()

            # Only check if Ollama is the default provider
            if settings.provider.default_provider.lower() != "ollama":
                self.add_check(
                    name="Default Model",
                    severity=Severity.INFO,
                    message=f"Default provider is {settings.provider.default_provider} (skipping Ollama model check)",
                )
                return

            default_model = settings.provider.default_model

            # Check if Ollama is running
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=5,
            )

            if result.returncode != 0:
                self.add_check(
                    name="Default Model",
                    severity=Severity.WARNING,
                    message=f"Cannot check model '{default_model}' - Ollama not running",
                    suggestion="Start Ollama: 'ollama serve'",
                )
                return

            # Parse available models
            models = result.stdout.strip().split("\n")[1:]  # Skip header
            available_models = [line.split()[0] for line in models if line.strip()]

            # Check if default model is available
            if default_model in available_models:
                self.add_check(
                    name="Default Model",
                    severity=Severity.SUCCESS,
                    message=f"Default model '{default_model}' is available",
                )
            else:
                # Model not found
                if available_models:
                    model_list = ", ".join(available_models[:5])
                    if len(available_models) > 5:
                        model_list += f", ... ({len(available_models)} total)"
                    self.add_check(
                        name="Default Model",
                        severity=Severity.WARNING,
                        message=f"Default model '{default_model}' is not installed",
                        suggestion=f"Available: {model_list}\n"
                        f"Pull default: 'ollama pull {default_model}'\n"
                        f"Or change default in: ~/.victor/profiles.yaml",
                    )
                else:
                    self.add_check(
                        name="Default Model",
                        severity=Severity.WARNING,
                        message=f"Default model '{default_model}' is not installed (no models found)",
                        suggestion=f"Pull default: 'ollama pull {default_model}'",
                    )

        except ImportError:
            self.add_check(
                name="Default Model",
                severity=Severity.INFO,
                message="Could not import settings to check default model",
            )
        except subprocess.TimeoutExpired:
            self.add_check(
                name="Default Model",
                severity=Severity.WARNING,
                message="Ollama command timed out",
                suggestion="Check if Ollama is running: 'ollama serve'",
            )
        except Exception as e:
            self.add_check(
                name="Default Model",
                severity=Severity.INFO,
                message=f"Could not check default model: {e}",
            )

    def check_config_directory(self) -> None:
        """Check Victor configuration directory."""
        victor_config = os.getenv("VICTOR_CONFIG_DIR")
        config_path = self._get_effective_config_dir()
        if victor_config:
            if config_path.exists():
                self.add_check(
                    name="Configuration Directory",
                    severity=Severity.SUCCESS,
                    message=f"Config directory exists: {config_path}",
                )
            else:
                self.add_check(
                    name="Configuration Directory",
                    severity=Severity.ERROR,
                    message=f"Config directory does not exist: {config_path}",
                    suggestion="Run 'victor init' to create configuration",
                )
        else:
            # Check default location
            if config_path.exists():
                self.add_check(
                    name="Configuration Directory",
                    severity=Severity.SUCCESS,
                    message=f"Using default config directory: {config_path}",
                )
            else:
                self.add_check(
                    name="Configuration Directory",
                    severity=Severity.INFO,
                    message="No configuration directory (will use defaults)",
                    suggestion="Run 'victor init' to create configuration",
                )

    def check_performance_settings(self) -> None:
        """Check performance optimization settings."""
        try:
            from victor.config.settings import Settings

            settings = Settings()

            # Check framework preloading
            if (
                hasattr(settings, "framework_preload_enabled")
                and settings.framework_preload_enabled
            ):
                self.add_check(
                    name="Performance: Preloading",
                    severity=Severity.SUCCESS,
                    message="Framework preloading is enabled (50-70% faster first requests)",
                )
            else:
                self.add_check(
                    name="Performance: Preloading",
                    severity=Severity.WARNING,
                    message="Framework preloading is disabled",
                    suggestion="Enable framework_preload in your profile for faster first requests",
                )

            # Check HTTP connection pooling
            if (
                hasattr(settings, "http_connection_pool_enabled")
                and settings.http_connection_pool_enabled
            ):
                self.add_check(
                    name="Performance: HTTP Pooling",
                    severity=Severity.SUCCESS,
                    message="HTTP connection pooling is enabled (20-30% faster HTTP requests)",
                )
            else:
                self.add_check(
                    name="Performance: HTTP Pooling",
                    severity=Severity.WARNING,
                    message="HTTP connection pooling is disabled",
                    suggestion="Enable http_connection_pool_enabled in your profile",
                )

            # Check tool selection cache
            if (
                hasattr(settings, "tool_selection_cache_enabled")
                and settings.tools.tool_selection_cache_enabled
            ):
                self.add_check(
                    name="Performance: Tool Cache",
                    severity=Severity.SUCCESS,
                    message="Tool selection cache is enabled (20-40% faster conversations)",
                )
            else:
                self.add_check(
                    name="Performance: Tool Cache",
                    severity=Severity.WARNING,
                    message="Tool selection cache is disabled",
                    suggestion="Enable tool_selection_cache_enabled in your profile",
                )

        except Exception as e:
            self.add_check(
                name="Performance Settings",
                severity=Severity.INFO,
                message=f"Could not check performance settings: {e}",
            )

    def check_file_permissions(self) -> None:
        """Check file system permissions for common operations."""
        # Check home directory writability
        home_dir = Path.home()
        if os.access(home_dir, os.W_OK):
            self.add_check(
                name="File Permissions: Home Directory",
                severity=Severity.SUCCESS,
                message=f"Home directory is writable: {home_dir}",
            )
        else:
            self.add_check(
                name="File Permissions: Home Directory",
                severity=Severity.ERROR,
                message=f"Home directory is not writable: {home_dir}",
                suggestion="Check directory permissions: ls -la ~",
            )

    def run_all_checks(self) -> List[DiagnosticCheck]:
        """Run all diagnostic checks.

        Returns:
            List of all diagnostic checks performed
        """
        self.check_python_version()
        self.check_dependencies()
        self.check_native_extensions()
        self.check_graph_indexing()
        self.check_sandbox_posture()
        self.check_tls_posture()
        self.check_mcp_clients()
        self.check_airgapped_readiness()
        self.check_api_keys()
        self.check_local_providers()
        self.check_inferflux()
        self.check_local_llama_server()
        self.check_default_model()  # Phase 6: Check model existence
        self.check_config_directory()
        self.check_performance_settings()
        self.check_file_permissions()

        return self.checks

    def fix_issues(self) -> List[str]:
        """Attempt to automatically fix common issues.

        Returns:
            List of fix descriptions that were applied
        """
        fixes_applied = []

        for check in self.checks:
            if check.severity == Severity.SUCCESS:
                continue
            if check.severity == Severity.INFO and check.name != "Configuration Directory":
                continue

            # Attempt fixes for specific checks
            if check.name == "Configuration Directory" and (
                "does not exist" in check.message.lower()
                or "no configuration directory" in check.message.lower()
            ):
                # Create config directory if it doesn't exist
                try:
                    config_dir = self._get_effective_config_dir()
                    config_dir.mkdir(parents=True, exist_ok=True)
                    (config_dir / "config.yaml").write_text("# Victor configuration\n")
                    fixes_applied.append(f"Created config directory: {config_dir}")
                except Exception as e:
                    self.checks.append(
                        DiagnosticCheck(
                            name="Configuration Directory Fix",
                            severity=Severity.ERROR,
                            message=f"Failed to create config directory: {e}",
                            suggestion=f"Create directory manually: mkdir -p {config_dir}",
                            passed=False,
                        )
                    )

            elif check.name == "performance_settings" and "disabled" in check.message.lower():
                # Enable performance settings
                try:
                    import subprocess

                    result = subprocess.run(
                        ["victor", "config", "set", "cache_optimization", "true"],
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    if result.returncode == 0:
                        fixes_applied.append("Enabled cache optimization")
                except Exception:
                    # Silently skip if config set command doesn't work
                    pass

        return fixes_applied

    def print_results(self) -> int:
        """Print diagnostic results to console.

        Returns:
            Exit code (0 for success, 1 for errors found)
        """
        from rich.table import Table

        console = get_console()

        # Count by severity
        errors = sum(1 for c in self.checks if c.severity == Severity.ERROR)
        warnings = sum(1 for c in self.checks if c.severity == Severity.WARNING)
        infos = sum(1 for c in self.checks if c.severity == Severity.INFO)
        successes = sum(1 for c in self.checks if c.severity == Severity.SUCCESS)

        # Print summary table
        console.print("\n[bold]Victor Doctor - System Diagnostics[/]")
        console.print("═" * 50)

        table = Table(show_header=True, show_lines=True)
        table.add_column("Check", style="cyan")
        table.add_column("Status", style="magenta")
        table.add_column("Message", style="white")
        table.add_column("Suggestion", style="yellow")

        for check in self.checks:
            # Status icon
            if check.severity == Severity.SUCCESS:
                status = "[green]✓[/]"
            elif check.severity == Severity.ERROR:
                status = "[red]✗[/]"
            elif check.severity == Severity.WARNING:
                status = "[yellow]⚠[/]"
            else:  # INFO
                status = "[blue]ℹ[/]"

            table.add_row(
                check.name,
                status,
                check.message,
                check.suggestion or "",
            )

        console.print(table)

        # Print summary
        console.print("\n" + "─" * 50)
        console.print(
            f"[bold]Summary:[/] {successes} success, {warnings} warnings, {infos} info, {errors} errors"
        )

        if errors == 0 and warnings <= 2:
            console.print("\n[green]✓ Your system is ready to use Victor![/]")
            return 0
        elif errors > 0:
            console.print(f"\n[red]✗ Found {errors} error(s) that should be fixed[/]")
            console.print(
                "[yellow]Run 'victor config validate' for detailed configuration validation[/]"
            )
            return 1
        else:
            console.print(
                f"\n[yellow]⚠ Found {warnings} warning(s) - Victor will work but may be suboptimal[/]"
            )
            return 0


def run_doctor(verbose: bool = False, fix: bool = False) -> int:
    """Run doctor diagnostics.

    This is the entry point for 'victor doctor' command.

    Args:
        verbose: Show detailed diagnostic output
        fix: Automatically fix common issues

    Returns:
        Exit code (0 for success, 1 for errors)
    """

    console = get_console()

    doctor = DoctorChecks(verbose=verbose, fix=fix)

    try:
        # Run initial checks
        doctor.run_all_checks()

        # Attempt fixes if requested
        if fix:
            console.print("\n[yellow]🔧 Attempting to fix issues...[/]\n")
            fixes_applied = doctor.fix_issues()

            if fixes_applied:
                console.print(f"[green]✓ Applied {len(fixes_applied)} fix(es):[/]")
                for fix_desc in fixes_applied:
                    console.print(f"  • {fix_desc}")
                console.print("")

                # Re-run checks to verify fixes
                console.print("[cyan]Re-running diagnostics to verify fixes...[/]\n")
                doctor.checks.clear()  # Clear previous checks
                doctor.run_all_checks()
            else:
                console.print("[yellow]⚠ No auto-fixes available for detected issues[/]\n")

        return doctor.print_results()
    except Exception as e:
        print(f"[red]✗ Doctor command failed:[/] {e}")
        return 1
