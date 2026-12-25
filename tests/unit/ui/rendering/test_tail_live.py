"""The live area follows the text that is arriving."""

import io

from rich.console import Console

from victor.ui.rendering.live_renderer import LiveDisplayRenderer


def test_a_reply_taller_than_the_screen_shows_its_end_and_is_then_printed_whole():
    out = io.StringIO()
    renderer = LiveDisplayRenderer(Console(file=out, force_terminal=True, width=80, height=20))
    renderer.start()
    for number in range(60):
        renderer.on_content(f"line {number} end\n\n")
    renderer._live.refresh()
    while_live = out.getvalue()
    renderer.finalize()

    assert "line 59 end" in while_live
    last = out.getvalue()[len(while_live) :]
    assert all(last.count(f"line {number} end") >= 1 for number in range(60))
