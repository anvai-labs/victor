"""Removing completion markers leaves the rest of the text as it was."""

import pytest

from victor.core.completion_markers import (
    ACTIVE_COMPLETION_MARKERS,
    strip_active_completion_markers,
)


@pytest.mark.parametrize("marker", ACTIVE_COMPLETION_MARKERS)
def test_a_marker_goes_and_its_message_stays(marker):
    assert (
        strip_active_completion_markers(f"Fixed it.\n{marker} all done\n") == "Fixed it.\nall done"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("    def f():\n        return 1\n", "    def f():\n        return 1"),
        ("\n\nanswer\n\n", "answer"),
        ("", ""),
        ("  \n ", ""),
    ],
)
def test_only_surrounding_blank_lines_are_removed(text, expected):
    assert strip_active_completion_markers(text) == expected
