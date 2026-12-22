"""Expose the static workflow planning preference with other Victor accelerators."""

from victor.processing.native import accelerator


def test_workflow_preference_reset_restores_small_graph_default(monkeypatch):
    monkeypatch.setattr(accelerator, "_adaptive_preference", lambda _: None)
    monkeypatch.setattr(accelerator, "_accelerator_overrides", {})
    monkeypatch.setattr(accelerator, "_NATIVE_AVAILABLE", True)
    accelerator.set_accelerator_preference("workflow_order", "rust")
    assert accelerator.get_preferred_backend("workflow_order") == "rust"
    accelerator.set_accelerator_preference("workflow_order", "auto")
    assert accelerator.get_preferred_backend("workflow_order") == "python"
