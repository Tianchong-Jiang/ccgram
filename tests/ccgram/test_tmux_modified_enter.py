from unittest.mock import MagicMock, patch

import pytest

from ccgram.multiplexer.tmux import TmuxManager


@pytest.mark.parametrize(
    ("text", "literal", "expected", "wire_literal"),
    [
        ("S-Enter", False, "\x1b[13;2u", True),
        ("Enter", False, "Enter", False),
        ("S-Enter", True, "S-Enter", True),
    ],
)
def test_modified_enter_preserves_editor_newlines(
    text, literal, expected, wire_literal
):
    pane = MagicMock()
    TmuxManager._send_pane_input(pane, text, enter=False, literal=literal)
    pane.send_keys.assert_called_once_with(expected, enter=False, literal=wire_literal)


def test_paste_delivers_text_as_one_bracketed_paste():
    pane = MagicMock(pane_id="%3")
    with patch("ccgram.multiplexer.tmux.subprocess.run") as run:
        TmuxManager._paste_pane_input(pane, "line one\nline two")
    run.assert_called_once_with(
        ["tmux", "load-buffer", "-b", "ccgram-%3", "-"],
        input=b"line one\nline two",
        check=True,
    )
    pane.cmd.assert_called_once_with(
        "paste-buffer", "-d", "-p", "-r", "-b", "ccgram-%3"
    )
