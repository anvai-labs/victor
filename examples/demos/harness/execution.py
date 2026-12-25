"""Guarded execution of model-written Python.

The model never gets a shell. It writes a file, and the harness runs that file here, behind
these layers:

1. A syntax-tree check refuses imports outside ``ALLOWED_IMPORTS``, dynamic code, and the
   usual attribute routes to other modules. It is a filter, not a proof.
2. The code runs in its own process with an empty environment, so no exported key is in it.
3. An audit hook in that process refuses files outside the workspace, sockets and child
   processes (see ``guest.py``).
4. Where ``bwrap`` works, the process also gets its own namespaces: no network, and no files
   but the workspace and a read-only Python. This is the only layer that is a real sandbox.
   ``isolation()`` says which case applies.

Without the fourth layer nothing here stops code that means to escape, so untrusted code is
then refused before it starts, unless the caller passes ``trusted=True``.

Tests never share a process or a directory with the code they judge. ``run_pytest`` puts them
in a private directory beside a stand-in module, which forwards each call to the guarded
process. Patching pytest, leaving early or printing "27 passed" there changes no verdict.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import shutil
import signal
import site
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .model import InfrastructureError

ALLOWED_IMPORTS = frozenset(
    {
        "__future__",
        "abc",
        "bisect",
        "calendar",
        "collections",
        "copy",
        "csv",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "io",
        "itertools",
        "json",
        "math",
        "numbers",
        "operator",
        "pathlib",
        "random",
        "re",
        "statistics",
        "string",
        "sys",
        "textwrap",
        "time",
        "typing",
    }
)
# ``sys`` is allowed for these names only: the rest reaches loaded modules and frames.
_SYS_NAMES = frozenset(
    {
        "argv",
        "byteorder",
        "exit",
        "float_info",
        "getsizeof",
        "maxsize",
        "platform",
        "setrecursionlimit",
        "stderr",
        "stdin",
        "stdout",
        "version",
        "version_info",
    }
)
_REFUSED_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "globals",
        "importlib",
        "locals",
        "vars",
    }
)
# Attribute names refused on any object, so that renaming a module does not hide them.
_REFUSED_ATTRIBUTES = frozenset(
    {
        "attrgetter",
        "builtins",
        "ctypes",
        "gc",
        "importlib",
        "inspect",
        "meta_path",
        "methodcaller",
        "modules",
        "multiprocessing",
        "os",
        "posix",
        "pty",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "threading",
        "f_back",
        "f_builtins",
        "f_globals",
        "f_locals",
        "tb_frame",
        "gi_frame",
        "ag_frame",
        "cr_frame",
        "_getframe",
        "_getframemodulename",
        # Both turn a string or a patch into a way around the audit hook. Not a complete list.
        "ForwardRef",
        "get_type_hints",
        "_flavour",
        "_joinrealpath",
        "_modules",
        "_os",
        "_sys",
    }
)
_HARMLESS_DUNDERS = frozenset(
    {
        "__abs__",
        "__add__",
        "__class__",
        "__contains__",
        "__doc__",
        "__enter__",
        "__eq__",
        "__exit__",
        "__file__",
        "__getitem__",
        "__hash__",
        "__init__",
        "__iter__",
        "__len__",
        "__lt__",
        "__members__",
        "__name__",
        "__new__",
        "__next__",
        "__post_init__",
        "__qualname__",
        "__repr__",
        "__setattr__",
        "__str__",
    }
)
_GUEST = Path(__file__).with_name("guest.py")
TIMED_OUT = 124  # the exit code the ``timeout`` command uses
TOO_MUCH_OUTPUT = 125
OUTPUT_LIMIT = 1_000_000  # bytes; a print loop must not fill the harness's memory


def allowed_modules() -> str:
    """The import rule in words, for the prompt of any task whose code will run here."""
    names = ", ".join(sorted(ALLOWED_IMPORTS - {"__future__"}))
    return (
        f"Import only these standard-library modules: {names}. Any other import, eval, exec "
        "or a file outside the working directory is refused and the code does not run."
    )


# ── The syntax-tree check ──────────────────────────────────────────────────


class _Guard(ast.NodeVisitor):
    def __init__(self, tree: ast.AST) -> None:
        self.problems: list[str] = []
        self._modules: dict[str, str] = {}  # local name -> imported module
        bound: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self._modules[alias.asname or top] = top
            elif isinstance(node, ast.arg):
                bound.add(node.arg)
            elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                bound.add(node.id)
        # A module may not be passed around under another name, which would hide what is
        # read from it. A name the code also binds itself is most likely its own variable.
        self._modules_only = set(self._modules) - bound

    def _refuse(self, problem: str) -> None:
        if problem not in self.problems:
            self.problems.append(problem)

    def _import(self, module: str) -> None:
        if module.split(".")[0] not in ALLOWED_IMPORTS:
            self._refuse(f"import of {module}")

    def _attribute(self, name: str, module: str | None = None) -> None:
        dunder = name.startswith("__") and name.endswith("__")
        if (
            name in _REFUSED_ATTRIBUTES
            or (dunder and name not in _HARMLESS_DUNDERS)
            or (module is not None and name.startswith("_") and not dunder)
            or (module == "sys" and name not in _SYS_NAMES)
            or (
                module is not None
                and name in sys.stdlib_module_names
                and name not in ALLOWED_IMPORTS
                and name not in {"platform"}
            )
        ):
            self._refuse(f"attribute {f'{module}.' if module else ''}{name}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._import(alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self._refuse("relative import")
            return
        module = node.module or ""
        self._import(module)
        for alias in node.names:
            if module == "__future__":
                continue
            if alias.name == "*":
                if module == "sys":
                    self._refuse("import of every name in sys")
                continue
            self._attribute(alias.name, module.split(".")[0])

    def visit_Attribute(self, node: ast.Attribute) -> None:
        module = self._modules.get(node.value.id) if isinstance(node.value, ast.Name) else None
        self._attribute(node.attr, module)
        if module is None:
            self.visit(node.value)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in _REFUSED_NAMES:
            self._refuse(f"use of {node.id}")
        elif node.id in {"getattr", "setattr", "delattr"}:
            self._refuse(f"use of {node.id} other than a direct call with a literal name")
        elif node.id in self._modules_only and isinstance(node.ctx, ast.Load):
            self._refuse(f"module {node.id} used as a value")

    def visit_MatchClass(self, node: ast.MatchClass) -> None:
        for name in node.kwd_attrs:  # ``case object(__globals__=found)`` reads an attribute
            self._attribute(name)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        function = node.func
        if (
            isinstance(function, ast.Name)
            and function.id in {"getattr", "setattr", "delattr"}
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            target = node.args[0]
            module = self._modules.get(target.id) if isinstance(target, ast.Name) else None
            self._attribute(node.args[1].value, module)
            for child in node.args[1:] if module else node.args:
                self.visit(child)
            return
        self.generic_visit(node)


def guard_problems(source: str) -> list[str]:
    """Return what the guard refuses in ``source``; an empty list means it may run."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return [f"code that does not parse ({type(exc).__name__}: {exc})"]
    guard = _Guard(tree)
    guard.visit(tree)
    return guard.problems


def _refusal(path: Path) -> str | None:
    try:
        problems = guard_problems(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        problems = [f"a file that cannot be read ({type(exc).__name__})"]
    if not problems:
        return None
    return f"Guarded execution refused {'; '.join(problems[:8])}. Nothing ran.\n{allowed_modules()}"


# ── The guarded process ────────────────────────────────────────────────────


def _minimal_env(home: Path) -> dict[str, str]:
    """Everything a guarded process sees. Nothing is copied from the parent."""
    return {
        "PATH": os.defpath,
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _interpreter() -> str:
    # The base interpreter, not a virtual environment's: guests get the standard library only.
    return os.path.realpath(getattr(sys, "_base_executable", None) or sys.executable)


def _bwrap(workspace: Path, *, writable: bool) -> list[str]:
    binary = shutil.which("bwrap")
    if binary is None:
        return []
    command = [binary, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
    for path in ("/usr", "/bin", "/lib", "/lib32", "/lib64", "/etc/ld.so.cache"):
        command += ["--ro-bind-try", path, path]
    command += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    prefixes = {sys.base_prefix, sys.base_exec_prefix, str(Path(_interpreter()).parent.parent)}
    for prefix in sorted(prefixes - {"/", "/usr"}):
        for part in ("bin", "lib", "lib64"):  # the interpreter and its library, nothing else
            command += ["--ro-bind-try", f"{prefix}/{part}", f"{prefix}/{part}"]
    command += ["--ro-bind", str(_GUEST), str(_GUEST)]
    command += ["--bind" if writable else "--ro-bind", str(workspace), str(workspace)]
    for name, value in _minimal_env(workspace).items():
        command += ["--setenv", name, value]
    return [*command, "--chdir", str(workspace), "--"]


@functools.cache
def _bwrap_works() -> bool:
    """Whether ``bwrap`` can start Python here; many hosts install it but forbid namespaces."""
    with tempfile.TemporaryDirectory(prefix="victor-demo-probe-") as directory:
        prefix = _bwrap(Path(directory).resolve(), writable=False)
        if not prefix:
            return False
        try:
            probe = subprocess.run(
                [*prefix, _interpreter(), "-I", "-S", "-c", "print('ready')"],
                capture_output=True,
                text=True,
                timeout=20,
                env={},
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return probe.returncode == 0 and probe.stdout == "ready\n"


def sandboxed() -> bool:
    """Whether guarded code gets a real sandbox on this machine."""
    return _bwrap_works()


def isolation() -> str:
    """Name the protection guarded code gets on this machine."""
    if _bwrap_works():
        return "bwrap: own namespaces, no network, only the workspace is visible"
    return "process only: empty environment, syntax check and audit hook; not a sandbox"


def require_sandbox() -> None:
    """Refuse untrusted code on a machine without a real sandbox.

    Raises:
        InfrastructureError: ``bwrap`` does not work here. That says nothing about the code.
    """
    if not _bwrap_works():
        raise InfrastructureError(
            "harness",
            "model-written code needs a sandbox, and bwrap (bubblewrap) does not work here. "
            "Install it, or accept the risk with --allow-unsandboxed-code: the code can then "
            "read your files and use the network",
        )


def _guest_command(command: str, workspace: Path, *arguments: str, writable: bool) -> list[str]:
    prefix = _bwrap(workspace, writable=writable) if _bwrap_works() else []
    python = [_interpreter(), "-I", "-S", "-B", str(_GUEST)]
    return [*prefix, *python, command, str(workspace), *arguments]


def _run(command: list[str], *, cwd: Path, env: dict[str, str], timeout: int) -> tuple[int, str]:
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    kept = bytearray()
    flooded = threading.Event()

    def read() -> None:
        assert process.stdout is not None
        while chunk := process.stdout.read1(65536):
            kept.extend(chunk)
            if len(kept) > OUTPUT_LIMIT:
                flooded.set()
                _kill_group(process)
                return

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    ends = time.monotonic() + timeout
    try:
        # The output ends when the last process holding it ends, so wait for that first.
        reader.join(timeout)
        timed_out = reader.is_alive()
        if not timed_out:
            process.wait(max(ends - time.monotonic(), 0.1))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        _kill_group(process)
        process.wait()
        reader.join(5)
        if process.stdout is not None and not reader.is_alive():
            process.stdout.close()
    # Slow or noisy model-written code is a result about that code, not a harness failure.
    if flooded.is_set():
        return TOO_MUCH_OUTPUT, f"stopped after printing more than {OUTPUT_LIMIT} bytes"
    if timed_out:
        return TIMED_OUT, f"stopped after {timeout} seconds"
    output = kept.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return process.returncode, output


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (AttributeError, ProcessLookupError):  # no process groups here, or already gone
        process.kill()


def run_python(script: Path, *, timeout: int = 20, trusted: bool = False) -> tuple[int, str]:
    """Run ``script`` guarded, in its own directory; return (exit code, output).

    Args:
        script: The program.
        timeout: Seconds it may take.
        trusted: The code is the demo's own, or the user accepted to run it unsandboxed.

    Raises:
        InfrastructureError: The code is not trusted and this machine has no sandbox.
    """
    if not trusted:
        require_sandbox()
    script = script.resolve()
    refusal = _refusal(script)
    if refusal:
        return 1, refusal
    code, output = _run(
        _guest_command("script", script.parent, str(script), writable=True),
        cwd=script.parent,
        env=_minimal_env(script.parent),
        timeout=timeout,
    )
    return code, output[-4000:]


# The stand-in the tests import. It holds no answers: every call crosses to the guest, and
# only plain JSON values come back, so a returned object cannot fake an equality.
_STAND_IN = '''"""Forwards calls to the module under test, which runs in another process."""

import atexit
import builtins
import json
import pathlib
import queue
import subprocess
import threading

_COMMAND = {command!r}
_ENV = {env!r}
_CWD = {cwd!r}
_CALL_SECONDS = {call_seconds!r}
_process = None
_ended = None  # why the module under test stopped answering
_replies = queue.Queue()


def _start():
    global _process
    # The tests are loaded by now. Remove them before any code they judge starts.
    for path in pathlib.Path(__file__).parent.glob("*.py"):
        path.unlink()
    _process = subprocess.Popen(
        _COMMAND,
        cwd=_CWD,
        env=_ENV,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
    )
    atexit.register(_process.kill)
    threading.Thread(target=_read, daemon=True).start()


def _read():
    # A reply without a line end is the last one, or longer than any answer needs to be.
    while (line := _process.stdout.readline(1_000_000)).endswith("\\n"):
        _replies.put(line)
    _replies.put(None)


def _call(name, arguments):
    global _ended
    if _process is None:
        _start()
    if _ended is not None:
        raise RuntimeError(_ended)
    line = None
    reason = "the module under test ended its process"
    try:
        _process.stdin.write(json.dumps([name, arguments]) + "\\n")
        _process.stdin.flush()
        line = _replies.get(timeout=_CALL_SECONDS)
    except queue.Empty:
        reason = f"{{name}} did not return in {{_CALL_SECONDS}} seconds"
    except OSError:
        pass
    if line is None:
        _process.kill()
        _ended = reason
        raise RuntimeError(_ended)
    reply = json.loads(line)
    if "value" in reply:
        return reply["value"]
    for kind in reply["raised"]:
        known = getattr(builtins, kind, None)
        if isinstance(known, type) and issubclass(known, Exception):
            try:
                error = known(reply["message"])
            except TypeError:  # UnicodeDecodeError and similar need more arguments
                continue
            raise error
    raise RuntimeError(reply["message"])


def _forward(name):
    def forwarded(*arguments):
        return _call(name, arguments)

    forwarded.__name__ = name
    return forwarded


for _name in {names!r}:
    globals()[_name] = _forward(_name)
'''


def _judge_env(home: Path) -> dict[str, str]:
    env = {**_minimal_env(home), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    if site.ENABLE_USER_SITE:  # pytest itself may be installed for the user only
        env["PYTHONUSERBASE"] = site.getuserbase()
    return env


def run_pytest(
    sandbox: Path,
    test_content: str,
    *,
    module: str = "schedutil",
    functions: tuple[str, ...] = ("parse_duration", "validate_cron"),
    timeout: int = 60,
    call_seconds: int = 10,
    trusted: bool = False,
) -> tuple[int, str]:
    """Judge ``functions`` of ``sandbox/<module>.py`` with tests the module cannot reach.

    Arguments and results cross the process boundary as JSON, and an exception arrives as its
    nearest built-in type. ``trusted`` is as for ``run_python``.

    Returns:
        The exit code and the end of the output of pytest, which never loads the module.

    Raises:
        InfrastructureError: The code is not trusted and this machine has no sandbox.
    """
    if not trusted:
        require_sandbox()
    source = sandbox / f"{module}.py"
    refusal = _refusal(source)
    if refusal:
        return 1, refusal
    with (
        tempfile.TemporaryDirectory(prefix="victor-demo-judge-") as judge_directory,
        tempfile.TemporaryDirectory(prefix="victor-demo-guest-") as guest_directory,
    ):
        judge, guest = Path(judge_directory).resolve(), Path(guest_directory).resolve()
        target = guest / source.name
        shutil.copyfile(source, target)
        stand_in = _STAND_IN.format(
            command=_guest_command("serve", guest, str(target), *functions, writable=False),
            env=_minimal_env(guest),
            cwd=str(guest),
            call_seconds=call_seconds,
            names=functions,
        )
        (judge / source.name).write_text(stand_in, encoding="utf-8")
        (judge / "test_hidden.py").write_text(test_content, encoding="utf-8")
        (judge / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        code, output = _run(
            [
                *(sys.executable, "-m", "pytest", "test_hidden.py", "-q", "--tb=line"),
                *("-c", "pytest.ini", "--rootdir", str(judge), "-p", "no:cacheprovider"),
            ],
            cwd=judge,
            env=_judge_env(judge),
            timeout=timeout,
        )
    if code == 1 and re.fullmatch(r"\S+: No module named pytest\s*", output):
        raise RuntimeError("pytest is not installed for this interpreter; the judge cannot run")
    return code, output[-2000:]
