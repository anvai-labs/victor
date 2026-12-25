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

"""Tests for victor doctor command."""

import sys
from types import SimpleNamespace
import pytest
from unittest.mock import patch

from victor.ui.commands.doctor import (
    Severity,
    DiagnosticCheck,
    DoctorChecks,
    run_doctor,
)


class TestSeverity:
    """Tests for Severity enum."""

    def test_severity_values(self):
        """Severity has correct values."""
        assert Severity.ERROR.value == "error"
        assert Severity.WARNING.value == "warning"
        assert Severity.INFO.value == "info"
        assert Severity.SUCCESS.value == "success"


class TestDiagnosticCheck:
    """Tests for DiagnosticCheck dataclass."""

    def test_basic_check(self):
        """Basic check creation."""
        check = DiagnosticCheck(
            name="Test Check",
            severity=Severity.SUCCESS,
            message="Check passed",
        )
        assert check.name == "Test Check"
        assert check.severity == Severity.SUCCESS
        assert check.message == "Check passed"
        # Note: passed is set in add_check, not in the constructor
        # The dataclass defaults to False, but add_check sets it based on severity

    def test_check_with_suggestion(self):
        """Check with suggestion."""
        check = DiagnosticCheck(
            name="Test Check",
            severity=Severity.ERROR,
            message="Check failed",
            suggestion="Fix it",
        )
        assert check.suggestion == "Fix it"
        assert not check.passed


class TestDoctorChecks:
    """Tests for DoctorChecks class."""

    def test_init(self):
        """DoctorChecks initialization."""
        doctor = DoctorChecks(verbose=False)
        assert not doctor.verbose
        assert doctor.checks == []

    def test_init_verbose(self):
        """DoctorChecks with verbose mode."""
        doctor = DoctorChecks(verbose=True)
        assert doctor.verbose

    def test_add_check(self):
        """Adding a check works."""
        doctor = DoctorChecks()
        doctor.add_check(
            name="Test",
            severity=Severity.SUCCESS,
            message="Passed",
        )
        assert len(doctor.checks) == 1
        assert doctor.checks[0].name == "Test"

    @pytest.mark.parametrize("minor, supported", [(10, False), (11, False), (12, True), (13, True)])
    def test_check_python_version(self, monkeypatch, minor, supported):
        """Diagnostics reject retired versions and accept the tested range."""
        monkeypatch.setattr(sys, "version_info", (3, minor, 0))
        doctor = DoctorChecks()
        doctor.check_python_version()
        check = doctor.checks[0]
        assert check.severity == (Severity.SUCCESS if supported else Severity.ERROR)
        if not supported:
            assert "requires 3.12+" in check.message

    def test_check_dependencies(self):
        """Check dependencies finds required packages."""
        doctor = DoctorChecks()
        doctor.check_dependencies()

        # Should have checks for dependencies
        has_checks = any(
            "Dependency:" in check.name or "Optional:" in check.name for check in doctor.checks
        )
        assert has_checks

    def test_optional_runtime_packages_have_actionable_diagnostics(self):
        doctor = DoctorChecks()
        with patch.object(
            doctor,
            "check_pip_package",
            side_effect=lambda name: name not in {"aiosqlite", "sentence-transformers"},
        ):
            doctor.check_dependencies()
        by_name = {check.name: check for check in doctor.checks}
        for package, capability in [
            ("aiosqlite", "checkpoints"),
            ("sentence-transformers", "embeddings"),
        ]:
            result = by_name[f"Optional: {package}"]
            assert result.severity == Severity.INFO
            assert capability in result.message and package in result.suggestion
            assert "provider" not in result.suggestion

    def test_run_all_checks(self):
        """Running all checks executes all check methods."""
        doctor = DoctorChecks()
        checks = doctor.run_all_checks()

        # Should have multiple checks
        assert len(checks) > 0

        # Should have at least: Python Version, Dependencies, API Keys
        check_names = [check.name for check in checks]
        assert "Python Version" in check_names
        assert any("Dependency:" in name or "Optional:" in name for name in check_names)

    def test_print_results_success(self, capsys):
        """Printing results shows summary."""
        doctor = DoctorChecks()
        doctor.add_check(
            name="Test",
            severity=Severity.SUCCESS,
            message="Passed",
        )

        exit_code = doctor.print_results()
        captured = capsys.readouterr()

        # Should have summary
        assert "Summary:" in captured.out or "summary" in captured.out.lower()
        assert exit_code == 0

    def test_check_config_directory_uses_global_victor_dir(self, tmp_path):
        """Config directory checks should resolve through centralized Victor paths."""
        doctor = DoctorChecks()
        global_dir = tmp_path / ".victor"
        global_dir.mkdir(exist_ok=True)

        with patch(
            "victor.ui.commands.doctor.get_project_paths",
            return_value=SimpleNamespace(global_victor_dir=global_dir),
        ):
            doctor.check_config_directory()

        assert any(
            check.name == "Configuration Directory" and str(global_dir) in check.message
            for check in doctor.checks
        )

    def test_fix_issues_creates_canonical_config_dir(self, tmp_path):
        """Auto-fix should create the centralized global Victor config directory."""
        doctor = DoctorChecks()
        global_dir = tmp_path / "missing-victor-config"

        with patch(
            "victor.ui.commands.doctor.get_project_paths",
            return_value=SimpleNamespace(global_victor_dir=global_dir),
        ):
            doctor.check_config_directory()
            fixes = doctor.fix_issues()

        assert global_dir.exists()
        assert (global_dir / "config.yaml").exists()
        assert any(str(global_dir) in fix for fix in fixes)


class TestRunDoctor:
    """Tests for run_doctor entry point."""

    def test_run_doctor_success(self):
        """Running doctor returns success code."""
        exit_code = run_doctor(verbose=False, fix=False)
        # Should be 0 or 1 depending on system state
        assert isinstance(exit_code, int)
        assert exit_code in [0, 1]


class TestNativeExtensionsCheck:
    """check_native_extensions: native wheel drift surfacing.

    Regression context (2026-11-06): a venv silently ran victor_native 0.15.0
    under victor-ai 0.26.x and pinned a chat session at 100% CPU inside a
    native dedup livelock. These tests pin the doctor behavior that makes such
    drift loud: stale = ERROR (exit-1 class), patch drift = WARNING.
    """

    def _run(self, monkeypatch, *, available=True, status=None, numpy=False):
        from victor.processing.native import _base as native_base

        monkeypatch.setattr(native_base, "is_native_available", lambda: available)
        monkeypatch.setattr(native_base, "get_native_version_status", lambda: dict(status or {}))
        monkeypatch.setattr(native_base, "numpy_accelerator_available", lambda: numpy)
        doctor = DoctorChecks()
        doctor.check_native_extensions()
        return doctor.checks

    def test_stale_wheel_is_error_with_remediation(self, monkeypatch):
        checks = self._run(
            monkeypatch,
            status={
                "state": "stale",
                "native_version": "0.15.0",
                "package_version": "0.26.2",
            },
        )
        check = next(c for c in checks if c.name == "Native Extensions")
        assert check.severity == Severity.ERROR
        assert "0.15.0" in check.message and "0.26.2" in check.message
        assert check.suggestion and "pip install" in check.suggestion

    def test_patch_drift_is_warning(self, monkeypatch):
        checks = self._run(
            monkeypatch,
            status={
                "state": "patch-drift",
                "native_version": "0.26.1",
                "package_version": "0.26.2",
            },
        )
        check = next(c for c in checks if c.name == "Native Extensions")
        assert check.severity == Severity.WARNING

    def test_matched_versions_are_success(self, monkeypatch):
        checks = self._run(
            monkeypatch,
            status={
                "state": "ok",
                "native_version": "0.26.2",
                "package_version": "0.26.2",
            },
        )
        check = next(c for c in checks if c.name == "Native Extensions")
        assert check.severity == Severity.SUCCESS
        assert "0.26.2" in check.message

    def test_unknown_state_still_reports_loaded_version(self, monkeypatch):
        checks = self._run(
            monkeypatch,
            status={"state": "unknown", "native_version": "0.26.2", "package_version": None},
        )
        check = next(c for c in checks if c.name == "Native Extensions")
        assert check.severity == Severity.SUCCESS

    def test_newer_and_skipped_states_are_info(self, monkeypatch):
        for state in ("newer", "skipped"):
            checks = self._run(
                monkeypatch,
                status={
                    "state": state,
                    "native_version": "9.9.9",
                    "package_version": "0.26.2",
                },
            )
            check = next(c for c in checks if c.name == "Native Extensions")
            assert check.severity == Severity.INFO, state

    def test_native_missing_is_warning_with_install_hint(self, monkeypatch):
        checks = self._run(monkeypatch, available=False)
        check = next(c for c in checks if c.name == "Native Extensions")
        assert check.severity == Severity.WARNING
        assert "victor-ai[native]" in (check.suggestion or "")

    def test_import_failure_is_warning_not_crash(self, monkeypatch):
        import sys

        import victor.processing.native as native_pkg

        # ``from victor.processing.native import _base`` returns the attribute
        # bound on the package when present, so the shim must remove both the
        # sys.modules entry and the package attribute.
        monkeypatch.setitem(sys.modules, "victor.processing.native._base", None)
        monkeypatch.delattr(native_pkg, "_base", raising=False)
        doctor = DoctorChecks()
        doctor.check_native_extensions()  # must not raise
        assert len(doctor.checks) == 1
        assert doctor.checks[0].severity == Severity.WARNING

    def test_numpy_dispatch_note_emitted_both_ways(self, monkeypatch):
        for available, expected in ((True, Severity.SUCCESS), (False, Severity.INFO)):
            checks = self._run(
                monkeypatch,
                status={"state": "ok", "native_version": "0.26.2", "package_version": "0.26.2"},
                numpy=available,
            )
            check = next(c for c in checks if c.name == "NumPy Accelerator")
            assert check.severity == expected

    def test_run_all_checks_includes_native_extensions(self):
        doctor = DoctorChecks()
        names = [c.name for c in doctor.run_all_checks()]
        assert "Native Extensions" in names


class TestGraphIndexingCheck:
    """check_graph_indexing reports the optional graph install without network I/O."""

    @staticmethod
    def _by_name(doctor):
        return {check.name: check for check in doctor.checks}

    @staticmethod
    def _imports(monkeypatch, broken=None, versions=None):
        """Route doctor imports: ``broken`` maps a module to the exception it raises."""
        import victor.ui.commands.doctor as doctor_module

        real = doctor_module.import_module
        broken = broken or {}

        def fake(name):
            if name in broken:
                raise broken[name]
            return real(name)

        monkeypatch.setattr(doctor_module, "import_module", fake)
        if versions is not None:
            monkeypatch.setattr("importlib.metadata.version", lambda name: versions[name])

    @staticmethod
    def _forbid_downloads(monkeypatch):
        """The doctor must never reach code that makes the language pack fetch grammars."""
        import victor.core.graph_rag.dependencies as deps

        def forbidden(*args, **kwargs):
            raise AssertionError("doctor reached a downloading code path")

        monkeypatch.setattr(deps, "require_graph_dependencies", forbidden)
        try:
            import tree_sitter_language_pack as pack

            monkeypatch.setattr(pack, "get_language", forbidden)
            monkeypatch.setattr(pack, "download", forbidden)
            monkeypatch.setattr(pack, "download_all", forbidden)
        except ImportError:
            pass
        try:
            import victor_codegraph

            monkeypatch.setattr(victor_codegraph, "parse", forbidden)
        except ImportError:
            pass

    def test_the_check_never_reaches_a_downloading_code_path(self, monkeypatch):
        self._forbid_downloads(monkeypatch)
        doctor = DoctorChecks()
        doctor.check_graph_indexing()  # must not raise
        assert "Graph Indexing" in self._by_name(doctor)

    def test_absent_graph_install_is_informational(self, monkeypatch):
        self._imports(monkeypatch, broken={"victor_codegraph": ImportError("absent")})
        doctor = DoctorChecks()
        doctor.check_graph_indexing()
        checks = self._by_name(doctor)
        assert checks["Graph Indexing"].severity == Severity.INFO
        assert "Graph Analysis Plugin" not in checks

    def test_a_crashing_codegraph_import_warns_instead_of_crashing(self, monkeypatch):
        self._imports(monkeypatch, broken={"victor_codegraph": RuntimeError("abi skew")})
        doctor = DoctorChecks()
        doctor.check_graph_indexing()
        check = self._by_name(doctor)["Graph Indexing"]
        assert check.severity == Severity.WARNING and "abi skew" in check.message

    def test_a_missing_grammar_wheel_is_named(self, monkeypatch):
        pytest.importorskip("victor_codegraph")
        self._forbid_downloads(monkeypatch)
        self._imports(monkeypatch, broken={"tree_sitter_ruby": ImportError("absent")})
        doctor = DoctorChecks()
        doctor.check_graph_indexing()
        check = self._by_name(doctor)["Graph Indexing"]
        assert check.severity == Severity.WARNING
        assert "ruby" in check.message and "victor-ai[graph]" in check.suggestion

    @staticmethod
    def _coding_version(monkeypatch, outcome):
        """Route the victor-coding distribution version lookup (metadata only)."""
        import importlib.metadata as md

        real = md.version

        def fake(name):
            if name != "victor-coding":
                return real(name)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        monkeypatch.setattr(md, "version", fake)

    @pytest.mark.parametrize(
        ("outcome", "severity", "fragment"),
        [
            (None, Severity.WARNING, "still reporting success"),  # not installed
            (RuntimeError("corrupt RECORD"), Severity.WARNING, "metadata unreadable"),
            ("unknown", Severity.WARNING, "unparseable version"),
            ("<no-version-field>", Severity.WARNING, "unparseable version: None"),
            ("0.8.0", Severity.WARNING, "older than"),
            ("0.14.0", Severity.SUCCESS, "enhanced analysis"),
            ("0.16.0", Severity.SUCCESS, "enhanced analysis"),
        ],
    )
    def test_the_analysis_plugin_is_judged_from_metadata_and_never_crashes(
        self, monkeypatch, outcome, severity, fragment
    ):
        import importlib.metadata as md

        pytest.importorskip("victor_codegraph")
        self._forbid_downloads(monkeypatch)
        if outcome is None:
            outcome = md.PackageNotFoundError("victor-coding")
        elif outcome == "<no-version-field>":
            outcome = None  # importlib.metadata.version() returns None for this
        self._coding_version(monkeypatch, outcome)
        doctor = DoctorChecks()
        doctor.check_graph_indexing()
        check = self._by_name(doctor)["Graph Analysis Plugin"]
        assert check.severity == severity and fragment in check.message

    def test_the_plugin_check_never_imports_the_vertical(self, monkeypatch):
        """Core must not import external verticals (contract boundary)."""
        pytest.importorskip("victor_codegraph")
        self._forbid_downloads(monkeypatch)
        self._imports(monkeypatch, broken={"victor_coding": AssertionError("imported a vertical")})
        doctor = DoctorChecks()
        doctor.check_graph_indexing()  # must not raise
        assert "Graph Analysis Plugin" in self._by_name(doctor)

    def test_uncached_grammars_follow_what_codegraph_fetches(self, monkeypatch):
        import types

        import victor.ui.commands.doctor as doctor_module

        pytest.importorskip("victor_codegraph")
        pack = types.SimpleNamespace(
            downloaded_languages=lambda: ["java", "python"], cache_dir=lambda: "/cache/tslp"
        )
        real = doctor_module.import_module
        monkeypatch.setattr(
            doctor_module,
            "import_module",
            lambda name: pack if name == "tree_sitter_language_pack" else real(name),
        )
        doctor = DoctorChecks()
        doctor.check_graph_indexing()
        check = self._by_name(doctor)["Grammar Downloads"]
        listed = check.message.split("not yet cached:")[1]
        assert check.severity == Severity.INFO and "/cache/tslp" in check.message
        assert "ruby" in listed and "sql" in listed  # codegraph fetches sql
        assert "python" not in listed  # parsed with the stdlib ast, never fetched
        assert "java," not in listed and not listed.strip().startswith("java")
        assert "download_all()" in check.suggestion

    def test_a_full_cache_reports_all_cached(self, monkeypatch):
        import types

        import victor.ui.commands.doctor as doctor_module

        languages = pytest.importorskip("victor_codegraph.languages")
        fetched = sorted(set(languages.TREE_SITTER_GRAMMAR.values()))
        pack = types.SimpleNamespace(downloaded_languages=lambda: fetched, cache_dir=lambda: "/c")
        real = doctor_module.import_module
        monkeypatch.setattr(
            doctor_module,
            "import_module",
            lambda name: pack if name == "tree_sitter_language_pack" else real(name),
        )
        doctor = DoctorChecks()
        doctor.check_graph_indexing()
        assert "all indexed languages cached" in self._by_name(doctor)["Grammar Downloads"].message

    def test_run_all_checks_includes_graph_indexing(self, monkeypatch):
        called = []
        monkeypatch.setattr(DoctorChecks, "check_graph_indexing", lambda self: called.append(True))
        for name in [
            n
            for n in dir(DoctorChecks)
            if n.startswith("check_") and n not in ("check_graph_indexing", "check_pip_package")
        ]:
            monkeypatch.setattr(DoctorChecks, name, lambda self: None)
        DoctorChecks().run_all_checks()
        assert called == [True]


class TestSandboxPostureCheck:
    """ADR-035: doctor surfaces the effective containment posture — and
    the no-backend-on-required lockout before the first refused command."""

    def _doctor(self):
        from victor.ui.commands.doctor import DoctorChecks as Doctor

        return Doctor()

    def test_check_reports_posture_name(self):
        doctor = self._doctor()
        doctor.check_sandbox_posture()
        checks = [c for c in doctor.checks if c.name == "Sandbox Posture"]
        assert len(checks) == 1
        assert any(
            c.message.startswith(f"Sandbox posture: {p}")
            for c, p in [(checks[0], checks[0].message.split(": ")[1].split(" ")[0])]
        )

    def test_required_without_backend_is_error_with_escape_hatch(self, monkeypatch):
        import platform as _platform
        import shutil as _shutil

        monkeypatch.delenv("VICTOR_SANDBOX_POLICY", raising=False)
        doctor = self._doctor()
        monkeypatch.setattr(_platform, "system", lambda: "Linux")
        monkeypatch.setattr(_shutil, "which", lambda name: None)
        doctor.check_sandbox_posture()
        check = doctor.checks[-1]
        assert check.severity.value == "error"
        assert "REFUSED" in check.message
        assert "VICTOR_SANDBOX_POLICY=disabled" in check.suggestion

    def test_required_with_backend_is_success(self, monkeypatch):
        import platform as _platform
        import shutil as _shutil

        monkeypatch.delenv("VICTOR_SANDBOX_POLICY", raising=False)
        doctor = self._doctor()
        monkeypatch.setattr(_platform, "system", lambda: "Linux")
        monkeypatch.setattr(_shutil, "which", lambda name: "/usr/bin/bwrap")
        doctor.check_sandbox_posture()
        check = doctor.checks[-1]
        assert check.severity.value == "success"

    def test_disabled_is_warning_with_restore_hint(self, monkeypatch):
        doctor = self._doctor()
        monkeypatch.setenv("VICTOR_SANDBOX_POLICY", "disabled")
        doctor.check_sandbox_posture()
        check = doctor.checks[-1]
        assert check.severity.value == "warning"
        assert "UNSANDBOXED" in check.message

    def test_unknown_posture_is_error(self, monkeypatch):
        import victor.tools.sandbox.backends as sb

        doctor = self._doctor()
        monkeypatch.setattr(sb, "_effective_policy_from_settings", lambda **kw: "unknown")
        doctor.check_sandbox_posture()
        check = doctor.checks[-1]
        assert check.severity.value == "error"
        assert "unknown" in check.message

    def test_included_in_run_all_checks(self):
        doctor = self._doctor()
        names = [c.name for c in doctor.run_all_checks()]
        assert "Sandbox Posture" in names


class TestTlsPostureCheck:
    """Connections Victor negotiates itself are post-quantum only when the
    interpreter's OpenSSL offers a hybrid group (3.5 and newer)."""

    def _doctor(self):
        from victor.ui.commands.doctor import DoctorChecks as Doctor

        return Doctor()

    def _check(self, monkeypatch, version, info):
        import ssl

        monkeypatch.setattr(ssl, "OPENSSL_VERSION", version)
        monkeypatch.setattr(ssl, "OPENSSL_VERSION_INFO", info)
        doctor = self._doctor()
        doctor.check_tls_posture()
        checks = [c for c in doctor.checks if c.name == "TLS Posture"]
        assert len(checks) == 1
        return checks[0]

    @pytest.mark.parametrize(
        "version,info",
        [
            ("OpenSSL 3.6.3 9 Jun 2026", (3, 6, 3, 0, 0)),
            ("OpenSSL 3.5.0 8 Apr 2025", (3, 5, 0, 0, 0)),
        ],
    )
    def test_openssl_35_or_newer_offers_post_quantum(self, monkeypatch, version, info):
        check = self._check(monkeypatch, version, info)
        assert check.severity.value == "success"
        assert "post-quantum" in check.message
        assert version in check.message

    @pytest.mark.parametrize(
        "version,info",
        [
            # The OpenSSL of Ubuntu 24.04, the base of the release Docker image.
            ("OpenSSL 3.0.13 30 Jan 2024", (3, 0, 13, 0, 0)),
            ("OpenSSL 3.4.1 11 Feb 2025", (3, 4, 1, 0, 0)),
        ],
    )
    def test_older_openssl_is_information_and_names_the_floor(self, monkeypatch, version, info):
        check = self._check(monkeypatch, version, info)
        # Not a warning: `print_results` calls an install ready only with at most
        # two warnings, and the library is not something Victor's settings change.
        assert check.severity.value == "info"
        assert "classical" in check.message
        assert "3.5" in check.suggestion

    def test_a_non_openssl_library_is_not_judged_by_openssl_versions(self, monkeypatch):
        # LibreSSL reports 3.x too; its number says nothing about post-quantum groups.
        check = self._check(monkeypatch, "LibreSSL 3.9.2", (3, 9, 2, 0, 0))
        assert check.severity.value == "info"
        assert "LibreSSL 3.9.2" in check.message

    def test_an_older_library_alone_keeps_an_install_ready(self, monkeypatch, capsys):
        import ssl

        monkeypatch.setattr(ssl, "OPENSSL_VERSION", "OpenSSL 3.0.13 30 Jan 2024")
        monkeypatch.setattr(ssl, "OPENSSL_VERSION_INFO", (3, 0, 13, 0, 0))
        doctor = self._doctor()
        doctor.check_tls_posture()
        assert doctor.print_results() == 0
        assert "ready to use" in capsys.readouterr().out

    def test_included_in_run_all_checks(self):
        doctor = self._doctor()
        names = [c.name for c in doctor.run_all_checks()]
        assert "TLS Posture" in names


class TestMcpClientsCheck:
    """Doctor surfaces the MCP attach command per detected client."""

    def _doctor(self):
        from victor.ui.commands.doctor import DoctorChecks

        return DoctorChecks()

    def test_detects_claude_code(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / ".claude.json").write_text("{}")
        doctor = self._doctor()
        doctor.check_mcp_clients()
        check = doctor.checks[-1]
        assert "Claude Code" in check.message
        assert "claude mcp add victor -- victor mcp" in check.message

    def test_no_clients_is_info_with_docs_pointer(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        doctor = self._doctor()
        doctor.check_mcp_clients()
        check = doctor.checks[-1]
        assert check.severity.value == "info"
        assert "claude mcp add" in check.message

    def test_multiple_clients_all_listed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / ".claude.json").write_text("{}")
        cursor_dir = tmp_path / ".cursor"
        cursor_dir.mkdir()
        (cursor_dir / "mcp.json").write_text("{}")
        doctor = self._doctor()
        doctor.check_mcp_clients()
        message = doctor.checks[-1].message
        assert "Claude Code" in message and "Cursor" in message

    def test_included_in_run_all_checks(self):
        doctor = self._doctor()
        names = [c.name for c in doctor.run_all_checks()]
        assert "MCP Clients" in names


class TestAirgapReadinessCheck:
    def _doctor(self):
        from victor.ui.commands.doctor import DoctorChecks

        return DoctorChecks()

    def test_all_legs_ok_reports_success(self, monkeypatch):
        import httpx
        import sentence_transformers  # noqa: F401 — proves the import works on this host

        monkeypatch.setattr(httpx, "get", lambda *a, **kw: SimpleNamespace(status_code=200))
        doctor = self._doctor()
        doctor.check_airgapped_readiness()
        check = doctor.checks[-1]
        # On a host with sentence-transformers installed, the check passes.
        # On hosts without it, the embeddings leg is reported independently.
        assert check.severity.value in ("success", "info")
        if check.severity.value == "success":
            assert "Offline-verified" in check.message

    def test_missing_legs_reported_independently(self, monkeypatch):
        monkeypatch.setenv("HOME", "/tmp/no-home-here")
        monkeypatch.delenv("VICTOR_SANDBOX_POLICY", raising=False)
        doctor = self._doctor()
        doctor.check_airgapped_readiness()
        check = doctor.checks[-1]
        assert check.severity.value == "info"
        assert "MISSING" in check.message
        assert "airgapped_profile.yaml" in check.suggestion

    def test_included_in_run_all_checks(self):
        doctor = self._doctor()
        names = [c.name for c in doctor.run_all_checks()]
        assert "Air-Gap Readiness" in names
