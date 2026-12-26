"""A lazy capability proxy must hand an attribute back as cleanly as it accepts one.

``monkeypatch`` (pytest 9.2) records the old value from the target's ``__dict__``
and undoes with ``delattr`` when the name is absent there. On a lazy proxy every
delegated attribute is absent from its ``__dict__``, so a patched method can only
be undone when deletion reaches the resolved instance.
"""

import pytest

from victor.core.plugins.context import _LazyCapabilityProxy


class _Thing:
    def greet(self) -> str:
        return "original"


def test_a_lazy_proxy_defers_to_the_instance_it_resolves():
    proxy = _LazyCapabilityProxy(_Thing)
    assert isinstance(proxy._resolve(), _Thing)  # noqa: SLF001 - the seam under test
    assert proxy.greet() == "original"


def test_an_attribute_set_through_the_proxy_is_removed_through_it():
    proxy = _LazyCapabilityProxy(_Thing)
    proxy.greet = lambda: "patched"  # type: ignore[method-assign]
    assert proxy.greet() == "patched"
    del proxy.greet
    assert proxy.greet() == "original"


def test_monkeypatch_can_undo_an_attribute_set_on_a_lazy_proxy(monkeypatch):
    proxy = _LazyCapabilityProxy(_Thing)
    monkeypatch.setattr(proxy, "greet", lambda: "patched")
    assert proxy.greet() == "patched"
    # The fixture's teardown removes the attribute again; a proxy that cannot
    # delete what it let be set fails the test at teardown.


def test_a_deletion_the_instance_cannot_satisfy_is_not_hidden():
    proxy = _LazyCapabilityProxy(_Thing)
    with pytest.raises(AttributeError):
        del proxy.absent
    assert proxy.greet() == "original"  # the proxy is still usable afterwards
