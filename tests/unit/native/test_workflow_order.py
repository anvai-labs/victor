"""Static ordering through native and typed reference planners."""

import itertools
from types import SimpleNamespace

import pytest

from victor.processing.native import workflow


def test_absent_and_older_wheels_use_typed_reference(monkeypatch):
    monkeypatch.setattr(workflow, "get_preferred_backend", lambda _: "rust")
    for backend in (None, SimpleNamespace()):
        monkeypatch.setattr(workflow, "_native", backend)
        monkeypatch.setattr(workflow, "_NATIVE_AVAILABLE", backend is not None)
        assert workflow.workflow_order([[1, 2], [], []]) == [1, 2, 0]


def test_one_ffi_call_and_no_replay_on_error(monkeypatch):
    calls = []

    def fail(rows):
        calls.append(rows)
        raise RuntimeError("native failure")

    monkeypatch.setattr(workflow, "_native", SimpleNamespace(workflow_order=fail))
    monkeypatch.setattr(workflow, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(workflow, "get_preferred_backend", lambda _: "rust")
    with pytest.raises(RuntimeError, match="native failure"):
        workflow.workflow_order([[], [0]])
    assert calls == [[[], [0]]]


@pytest.mark.native_parity
def test_differential_order_and_errors():
    native = pytest.importorskip("victor_native")
    if not hasattr(native, "workflow_order"):
        pytest.skip("wheel predates static workflow planning")
    edges = list(itertools.permutations(range(4), 2))
    for bits in range(1 << len(edges)):
        rows = [[] for _ in range(4)]
        for i, (parent, child) in enumerate(edges):
            if bits & (1 << i):
                rows[child].append(parent)
        try:
            expected = workflow.python_workflow_order(rows)
        except ValueError:
            with pytest.raises(ValueError, match="cycle"):
                native.workflow_order(rows)
        else:
            assert native.workflow_order(rows) == expected
    for rows in ([[1]], [[], [0, 0]], [[0]]):
        with pytest.raises(ValueError) as ref:
            workflow.python_workflow_order(rows)
        with pytest.raises(ValueError) as actual:
            native.workflow_order(rows)
        assert str(actual.value) == str(ref.value)


def test_small_workflow_default_and_explicit_native_dispatch(monkeypatch):
    from victor.processing.native import accelerator

    calls = []
    monkeypatch.setattr(accelerator, "_adaptive_preference", lambda _: None)
    monkeypatch.setattr(accelerator, "_accelerator_overrides", {})
    monkeypatch.setattr(accelerator, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(workflow, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(
        workflow, "_native", SimpleNamespace(workflow_order=lambda rows: calls.append(rows) or [0])
    )
    assert workflow.workflow_order([[]]) == [0]
    assert calls == []
    accelerator.set_accelerator_preference("workflow_order", "rust")
    assert workflow.workflow_order([[]]) == [0]
    assert calls == [[[]]]
