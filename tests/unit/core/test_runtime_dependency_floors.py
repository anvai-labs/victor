"""Installed versions of libraries whose cancellation semantics the runtime relies on."""

from importlib.metadata import version

from packaging.requirements import Requirement


def _declared(name: str) -> str:
    from pathlib import Path

    import tomllib

    pyproject = tomllib.loads((Path(__file__).resolve().parents[3] / "pyproject.toml").read_text())
    for spec in pyproject["project"]["dependencies"]:
        requirement = Requirement(spec)
        if requirement.name.lower() == name.lower():
            return spec
    raise AssertionError(f"{name} is not a declared dependency")


def test_anyio_is_new_enough_to_uncancel_an_undelivered_host_cancellation():
    """anyio 4.2.0 and 4.3.0 leave ``Task.cancelling()`` raised when a happy-eyeballs
    ``connect_tcp`` cancels its task group after the first address connects and the
    cancellation is never delivered into the host task. The next ``await`` in the
    caller then raises ``CancelledError`` or, worse, the team coordinator's
    ``_require_uncancelled_member_task`` guard refuses the rest of the run.
    Reproduced live against api.z.ai (1 leak per ~25 HTTPS calls on 4.2.0 and 4.3.0;
    0 in 240 calls on 4.4.0).
    """
    spec = _declared("anyio")
    assert Requirement(spec).specifier.contains(
        version("anyio"), prereleases=False
    ), f"installed anyio {version('anyio')} does not satisfy the declared {spec}"
