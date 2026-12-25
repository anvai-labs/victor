"""The child process that holds model-written code. Started by ``execution.py``, never imported.

It runs with an empty environment, isolated mode and no site-packages. Two ways to start it:

    guest.py script WORKSPACE FILE             run FILE as a program
    guest.py serve  WORKSPACE FILE NAME...     answer calls to FILE's functions over stdio

An audit hook refuses files outside WORKSPACE, sockets and child processes. The hook is a
second line behind the syntax check in ``execution.py``, and Python code that reaches native
memory can defeat it. Only the operating-system isolation (``bwrap``) is a real boundary.
"""

import json
import os
import runpy
import sys

_REFUSED_EVENTS = (
    "socket.",
    "subprocess.",
    "ctypes.",
    "os.exec",
    "os.fork",
    "os.posix_spawn",
    "os.spawn",
    "os.system",
    "os.kill",
    "pty.",
)
# Event -> how many of its leading arguments are paths.
_PATH_EVENTS = {
    "os.chdir": 1,
    "os.chflags": 1,
    "os.chmod": 1,
    "os.chown": 1,
    "os.link": 2,
    "os.listdir": 1,
    "os.mkdir": 1,
    "os.remove": 1,
    "os.rename": 2,
    "os.rmdir": 1,
    "os.scandir": 1,
    "os.symlink": 2,
    "os.truncate": 1,
    "os.utime": 1,
}
_READ_EVENTS = {"os.listdir", "os.scandir"}


def confine(workspace):
    """Install the audit hook. A hook cannot be removed once it is installed."""
    realpath, join, sep = os.path.realpath, os.path.join, os.sep
    inside = realpath(workspace)
    library = [realpath(entry) for entry in sys.path if entry]
    library += ["/usr/share/zoneinfo", realpath(__file__)]
    writing = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def under(path, root):
        return path == root or path.startswith(root + sep)

    def permitted(path, reading):
        if path is None:
            path = "."
        if isinstance(path, int):  # a descriptor that is already open
            return True
        resolved = realpath(join(os.getcwd(), os.fsdecode(path)))
        return under(resolved, inside) or (
            reading and any(under(resolved, root) for root in library)
        )

    def hook(event, args):
        if event == "open":
            path, mode, flags = args
            reading = not (set(mode or "") & set("wax+")) and not (flags or 0) & writing
            if not permitted(path, reading):
                raise PermissionError(f"guarded execution refused to open {path!r}")
        elif event in _PATH_EVENTS:
            for path in args[: _PATH_EVENTS[event]]:
                if not permitted(path, event in _READ_EVENTS):
                    raise PermissionError(f"guarded execution refused {event} on {path!r}")
        elif event.startswith(_REFUSED_EVENTS):
            raise PermissionError(f"guarded execution refused {event}")

    sys.addaudithook(hook)


def serve(path, names):
    """Answer one JSON request a line: ``[name, args]`` in, a result or an error out."""
    requests = os.fdopen(os.dup(0), "r", encoding="utf-8")
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    # Anything the module prints must not be read as a reply.
    quiet = os.open(os.devnull, os.O_RDWR)
    os.dup2(quiet, 0)
    os.dup2(quiet, 1)
    confine(os.path.dirname(path))
    failure, functions = None, {}
    try:
        namespace = runpy.run_path(path, run_name="module_under_test")
        functions = {name: namespace[name] for name in names if name in namespace}
    except Exception as exc:
        failure = exc
    for line in requests:
        name, arguments = json.loads(line)
        try:
            if failure is not None:
                raise failure
            if name not in functions:
                raise AttributeError(f"the module does not define {name}")
            reply = json.dumps({"value": functions[name](*arguments)})
        except Exception as exc:
            kinds = [kind.__name__ for kind in type(exc).__mro__]
            reply = json.dumps({"raised": kinds, "message": str(exc)[:300]})
        replies.write(reply + "\n")
        replies.flush()


def main(argv):
    command, workspace, path, *names = argv
    if command == "serve":
        serve(path, names)
    else:
        confine(workspace)
        runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
