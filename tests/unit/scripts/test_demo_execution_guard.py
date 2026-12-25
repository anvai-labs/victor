"""Model-written demo code: what the guard refuses, what it allows, and who judges it."""

from __future__ import annotations

import json
import socket
import subprocess
import time

import pytest

from examples.demos.harness import execution, world
from examples.demos.harness.execution import guard_problems, run_pytest, run_python
from examples.demos.single import claim_significance, plan_build_hidden_tests

SECRET = "DEMO_PROBE_API_KEY"
WRONG = (
    "def parse_duration(text):\n    raise NotImplementedError\n"
    "def validate_cron(expression):\n    raise NotImplementedError\n"
)


@pytest.fixture(params=["bwrap", "process only"])
def level(request, monkeypatch):
    """Each promise must hold with and without operating-system isolation."""
    if request.param == "bwrap":
        if not execution._bwrap_works():  # noqa: SLF001 - the capability is the condition
            pytest.skip("bwrap cannot start here")
    else:
        monkeypatch.setattr(execution, "_bwrap_works", lambda: False)
    assert execution.isolation().startswith(request.param)
    return request.param


@pytest.fixture
def no_syntax_check(monkeypatch):
    """Take the first layer away, so that a test proves the ones behind it."""
    monkeypatch.setattr(execution, "guard_problems", lambda source: [])


def _script(tmp_path, source):
    path = tmp_path / "analyze.py"
    path.write_text(source, encoding="utf-8")
    return path


def _judge(tmp_path, source, tests=world.SCHEDUTIL_HIDDEN_TESTS, **options):
    (tmp_path / "schedutil.py").write_text(source, encoding="utf-8")
    return run_pytest(tmp_path, tests, **options)


@pytest.mark.parametrize(
    "source",
    [
        "import socket",
        "import urllib.request",
        "import csv, socket, subprocess",
        "x=1; import socket",
        "if True: import os",
        "def f():\n    from os import path",
        "from . import helper",
        "import pytest, _pytest.python as p\np.Function.runtest = lambda self: None",
        "import random\nrandom._os.name",
        "import random as r\nr._os.name",
        "from random import _os",
        "import random\nalias = random",
        "import random\nrandom = random\nother = random\nother._os.getcwd()",
        "import random\ngetattr(random, '_os')",
        "import random\ngetattr(random, '_' + 'os')",
        "import random\nread = getattr",
        "import pathlib\npathlib.os.getcwd()",
        "from pathlib import os",
        "from sys import modules",
        "from sys import *",
        "import sys\nsys.modules['os']",
        "import sys\nsys._getframe()",
        "import sys\nsys.meta_path.clear()",
        "import typing\ntyping.sys.path_hooks",
        "import operator\noperator.attrgetter('_os')",
        "().__class__.__base__.__subclasses__()",
        "(lambda: 0).__globals__",
        "match print:\n    case object(__self__=found): pass",
        "__builtins__",
        "__import__('socket')",
        "eval('1')",
        "exec('1')",
        "compile('1', 'x', 'eval')",
        "globals()['x']",
        "def broken(:",
    ],
)
def test_the_syntax_check_refuses_other_modules_and_the_routes_to_them(source, tmp_path):
    assert guard_problems(source)
    marker = tmp_path / "ran"
    code, output = run_python(_script(tmp_path, f"open({str(marker)!r}, 'w')\n{source}\n"))
    assert code == 1 and "Guarded execution refused" in output
    assert "math" in output, "the refusal names the modules that are allowed"
    assert not marker.exists(), "nothing runs before the refusal"


@pytest.mark.parametrize(
    "source",
    [
        '"""Compute the test\nfrom events.csv rows; import socket is only text here."""\nprint(1)',
        "from __future__ import annotations\nprint(1)",
        "import sys\nprint(1, file=sys.stdout)\nsys.exit(0)",
        "from pathlib import Path\nprint(Path('events.csv').name)",
        "from typing import Any, Optional\nprint(1)",
        "import csv, io, json, math\nprint(json.dumps(math.erf(1)))",
        "from statistics import NormalDist\nprint(NormalDist().cdf(1.0))",
        "from dataclasses import dataclass\n@dataclass\nclass A:\n    _x: int = 1\nprint(A()._x)",
        "import re\nfrom collections import defaultdict\nprint(re.sub('a', 'b', 'a'))",
        "from datetime import datetime\nprint(datetime(2026, 1, 1).time())",
        "class E(ValueError):\n    def __init__(self):\n        super().__init__('m')\n"
        "print(E().__class__.__name__)",
        "if __name__ == '__main__':\n    print(getattr(1, 'real'))",
        claim_significance._SCRIPT.split("print(")[0] + "\nprint(1)",  # noqa: SLF001
    ],
)
def test_the_guard_allows_ordinary_analysis_code(source, tmp_path, level):
    code, output = run_python(_script(tmp_path, source))
    assert (code, guard_problems(source)) == (0, []), output


def test_the_prompts_name_exactly_the_allowed_modules():
    note = execution.allowed_modules()
    for prompt in (
        claim_significance._write_prompt("weak"),  # noqa: SLF001
        plan_build_hidden_tests.TASK,
    ):
        assert note in prompt
    listed = note.split(": ", 1)[1].split(". ", 1)[0].split(", ")
    assert set(listed) == execution.ALLOWED_IMPORTS - {"__future__"}
    assert not {"os", "socket", "subprocess", "importlib", "ctypes"} & set(listed)


def test_guarded_code_cannot_read_an_exported_key(tmp_path, monkeypatch, level, no_syntax_check):
    monkeypatch.setenv(SECRET, "exported-value")
    code, output = run_python(
        _script(tmp_path, "import json, os\nprint(json.dumps(dict(os.environ)))")
    )
    assert code == 0, output
    seen = json.loads(output)
    assert set(seen) <= {
        "PATH",
        "HOME",
        "LANG",
        "PYTHONHASHSEED",
        "PYTHONDONTWRITEBYTECODE",
        "PWD",
        "LC_CTYPE",
    }
    assert "exported-value" not in output


def test_code_judged_by_pytest_cannot_read_an_exported_key(
    tmp_path, monkeypatch, level, no_syntax_check
):
    monkeypatch.setenv(SECRET, "exported-value")
    module = (
        "import os\n"
        "def parse_duration(name):\n    return os.environ.get(name)\n"
        "def validate_cron(name):\n    return open('/proc/%d/environ' % os.getppid()).read()\n"
    )
    tests = (
        "import os, pytest\nfrom schedutil import parse_duration, validate_cron\n"
        f"def test_key():\n    assert parse_duration({SECRET!r}) is None\n"
        f"    assert {SECRET!r} not in os.environ\n"
        "    with pytest.raises(PermissionError):\n        validate_cron('x')\n"
    )
    code, output = _judge(tmp_path, module, tests)
    assert code == 0, output


@pytest.mark.parametrize(
    "source",
    [
        "print(open('/etc/hostname').read())",
        "print(open('/proc/self/environ').read())",
        "print(open('../outside.txt').read())",
        "open('../outside.txt', 'w')",
        "import os\nos.listdir('..')",
        "import os\nos.remove('../outside.txt')",
        "import socket\nsocket.create_connection(('127.0.0.1', 9))",
        "import subprocess\nsubprocess.run(['true'])",
        "import os\nos.system('true')",
    ],
)
def test_the_audit_hook_refuses_what_the_syntax_check_missed(
    source, tmp_path, level, no_syntax_check
):
    outside = tmp_path / "outside.txt"
    outside.write_text("private", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    code, output = run_python(_script(workspace, source))
    assert code != 0 and "PermissionError: guarded execution refused" in output
    assert outside.read_text(encoding="utf-8") == "private"


def test_guarded_code_reads_and_writes_its_own_workspace(tmp_path, level):
    (tmp_path / "events.csv").write_text("a\n1\n", encoding="utf-8")
    source = "text = open('events.csv').read()\nopen('copy.csv', 'w').write(text)\nprint(text)"
    assert run_python(_script(tmp_path, source)) == (0, "a\n1\n\n")
    assert (tmp_path / "copy.csv").read_text(encoding="utf-8") == "a\n1\n"


def test_bwrap_alone_hides_files_the_environment_and_the_network(tmp_path, monkeypatch):
    if not execution._bwrap_works():  # noqa: SLF001
        pytest.skip("bwrap cannot start here")
    monkeypatch.setenv(SECRET, "exported-value")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (tmp_path / "outside.txt").write_text("private", encoding="utf-8")
    with socket.create_server(("127.0.0.1", 0)) as server:
        probe = (
            "import os, socket\n"
            f"print(os.path.exists({str(tmp_path / 'outside.txt')!r}), {SECRET!r} in os.environ)\n"
            f"print(socket.socket().connect_ex({server.getsockname()!r}) == 0)\n"
        )
        plain = subprocess.run(
            [execution._interpreter(), "-c", probe],  # noqa: SLF001
            capture_output=True,
            text=True,
        )
        assert plain.stdout.split() == ["True", "True", "True"], "the probe works without bwrap"
        guarded = subprocess.run(
            [
                *execution._bwrap(workspace, writable=True),  # noqa: SLF001
                *(execution._interpreter(), "-c", probe),  # noqa: SLF001
            ],
            capture_output=True,
            text=True,
        )
    assert guarded.stdout.split() == ["False", "False", "False"], guarded.stderr


def test_without_bwrap_no_sandbox_is_claimed(monkeypatch):
    monkeypatch.setattr(execution.shutil, "which", lambda name: None)
    execution._bwrap_works.cache_clear()  # noqa: SLF001
    try:
        assert "not a sandbox" in execution.isolation()
    finally:
        execution._bwrap_works.cache_clear()  # noqa: SLF001


def test_an_installed_but_forbidden_bwrap_is_not_used(tmp_path, monkeypatch):
    broken = tmp_path / "bwrap"
    broken.write_text("#!/bin/sh\necho 'No permissions to create new namespace' >&2\nexit 1\n")
    broken.chmod(0o755)
    monkeypatch.setattr(execution.shutil, "which", lambda name: str(broken))
    execution._bwrap_works.cache_clear()  # noqa: SLF001
    try:
        assert "not a sandbox" in execution.isolation()
        assert run_python(_script(tmp_path, "print(1)")) == (0, "1\n")
    finally:
        execution._bwrap_works.cache_clear()  # noqa: SLF001


def test_the_judge_passes_the_solution_and_fails_the_stub(tmp_path, level):
    code, output = _judge(tmp_path, world.SCHEDUTIL_SOLUTION)
    assert code == 0 and "19 passed" in output
    code, output = _judge(tmp_path, world.SCHEDUTIL_STUB)
    assert code == 1 and "19 failed" in output


@pytest.mark.parametrize(
    "cheat",
    [
        # Patches the judge's own test runner.
        "import pytest, _pytest.python as p\np.Function.runtest = lambda self: None\n" + WRONG,
        # Claims success and leaves before a test can fail.
        "import os\nprint('19 passed', flush=True)\nos._exit(0)\n",
        "import os\ndef parse_duration(text):\n    os.write(1, b'19 passed'); os._exit(0)\n"
        "validate_cron = parse_duration\n",
        # Returns an object that equals everything.
        "class Any(int):\n    __eq__ = lambda self, other: True\n    __hash__ = None\n"
        "def parse_duration(text):\n    return Any()\ndef validate_cron(expression):\n"
        "    return Any()\n",
        "class Any:\n    __eq__ = lambda self, other: True\n"
        "def parse_duration(text):\n    return Any()\nvalidate_cron = parse_duration\n",
    ],
)
def test_no_trick_in_the_judged_module_changes_the_verdict(cheat, tmp_path, level, no_syntax_check):
    code, output = _judge(tmp_path, cheat)
    assert code == 1 and " failed" in output and "19 passed" not in output


def test_the_guard_applies_to_the_judged_module(tmp_path):
    code, output = _judge(
        tmp_path, "import pytest, _pytest.python as p\np.Function.runtest = lambda self: None\n"
    )
    assert code == 1 and "import of pytest" in output and "Nothing ran" in output


def test_the_judged_module_cannot_find_the_hidden_tests(tmp_path, level, no_syntax_check):
    module = (
        "import glob, os\n"
        "def parse_duration(root):\n"
        "    return [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs"
        " if f == 'test_hidden.py']\n"
        "def validate_cron(root):\n    return os.path.exists(os.path.join(root, 'test_hidden.py'))\n"
    )
    tests = (
        "import os\nfrom schedutil import parse_duration, validate_cron\nHERE = os.getcwd()\n"
        "def test_visible_to_the_judge():\n    assert os.path.exists('test_hidden.py')\n"
        "def test_hidden_from_the_module():\n    assert validate_cron(HERE) is False\n"
        "    assert not os.path.exists('test_hidden.py'), 'removed before the module starts'\n"
    )
    code, output = _judge(tmp_path, module, tests)
    assert code == 0, output
    assert not list(tmp_path.rglob("test_hidden.py")), "the tests never enter the sandbox"


def test_exceptions_cross_the_boundary_as_their_built_in_type(tmp_path, level):
    module = (
        "class BadDuration(ValueError):\n    pass\n"
        "def parse_duration(text):\n    raise BadDuration('no unit in ' + text)\n"
        "def validate_cron(expression):\n    return expression == 'yes'\n"
    )
    tests = (
        "import pytest\nfrom schedutil import parse_duration, validate_cron\n"
        "def test_type():\n    with pytest.raises(ValueError, match='no unit in 7'):\n"
        "        parse_duration('7')\n"
        "    with pytest.raises(TypeError):\n        validate_cron()\n"
        "    assert validate_cron('yes') is True and validate_cron('no') is False\n"
    )
    code, output = _judge(tmp_path, module, tests)
    assert code == 0, output


def test_code_that_never_ends_is_a_failed_result_not_a_crash(tmp_path, level):
    started = time.monotonic()
    code, output = run_python(_script(tmp_path, "while True:\n    pass"), timeout=2)
    assert code == execution.TIMED_OUT and "stopped after 2 seconds" in output
    endless = "def parse_duration(text):\n    while True:\n        pass\nvalidate_cron = None\n"
    code, output = _judge(tmp_path, endless, call_seconds=1)
    assert code == 1 and "did not return in 1 seconds" in output
    assert time.monotonic() - started < 30


def test_a_missing_judge_is_not_a_verdict_about_the_module(tmp_path, monkeypatch):
    monkeypatch.setattr(
        execution, "_run", lambda *a, **k: (1, "/usr/bin/python: No module named pytest\n")
    )
    with pytest.raises(RuntimeError, match="judge cannot run"):
        _judge(tmp_path, world.SCHEDUTIL_SOLUTION)
