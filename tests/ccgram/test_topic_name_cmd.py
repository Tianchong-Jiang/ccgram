"""``ccgram topic name``: an agent names its own Telegram topic."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from ccgram.cli import cli
from ccgram.hook import _TOPIC_NAME_HINT, _hook_reply
from ccgram.hooks.adapters import get_hook_adapter

_SESSION_ID = "bf9455ff-c1e7-4091-9295-58f57205ba15"


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CCGRAM_DIR", str(tmp_path))
    monkeypatch.setenv("TMUX_SESSION_NAME", "ccgram")
    monkeypatch.setenv("TMUX_PANE", "%5")
    (tmp_path / "session_map.json").write_text(
        json.dumps({"ccgram:@5": {"session_id": _SESSION_ID}})
    )
    return tmp_path


def _name(*words: str, tmux_session: str = "ccgram"):
    window = (f"{tmux_session}:@5", "@5", "project", "")
    with patch("ccgram.hook._resolve_window_id", return_value=window):
        return CliRunner().invoke(cli, ["topic", "name", *words])


def test_writes_the_name_for_this_window(state: Path) -> None:
    result = _name("Fix", "login bug")

    assert result.exit_code == 0, result.output
    record = json.loads((state / "events.jsonl").read_text())
    assert record["event"] == "TopicName"
    assert record["window_key"] == "ccgram:@5"
    assert record["session_id"] == _SESSION_ID
    assert record["data"] == {"name": "Fix login bug"}


@pytest.mark.parametrize(
    ("words", "tmux_session", "session_map", "error"),
    [
        (("one two three four",), "ccgram", True, "1-3 words"),
        (("Fix",), "other", True, "not in CCGram's tmux session"),
        (("Fix",), "ccgram", False, "No agent session is linked"),
    ],
)
def test_refuses_and_writes_nothing(
    state: Path, words, tmux_session, session_map, error
) -> None:
    if not session_map:
        (state / "session_map.json").write_text("{}")

    result = _name(*words, tmux_session=tmux_session)

    assert result.exit_code == 1
    assert error in result.output
    assert not (state / "events.jsonl").exists()


def test_refuses_outside_tmux(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TMUX_PANE")

    result = CliRunner().invoke(cli, ["topic", "name", "Fix"])

    assert result.exit_code == 1
    assert "TMUX_PANE" in result.output


@pytest.mark.parametrize(
    ("provider", "payload"),
    [
        (
            "claude",
            {
                "session_id": _SESSION_ID,
                "hook_event_name": "SessionStart",
                "cwd": "/tmp",
                "transcript_path": "/tmp/t.jsonl",
            },
        ),
        (
            "codex",
            {
                "session_id": "01a22a79-034b-7100-a5bd-e77f7fbee528",
                "hook_event_name": "SessionStart",
                "cwd": "/tmp",
                "transcript_path": "/tmp/t.jsonl",
                "source": "startup",
                "model": "gpt",
            },
        ),
    ],
)
def test_session_start_tells_agents_in_ccgram_about_the_command(
    monkeypatch: pytest.MonkeyPatch, provider: str, payload: dict
) -> None:
    monkeypatch.setenv("TMUX_SESSION_NAME", "ccgram")
    adapter = get_hook_adapter(provider)
    assert adapter is not None
    normalized = adapter.normalize(payload)
    assert normalized is not None

    assert _hook_reply(provider, (normalized, "ccgram:@5")) == {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": _TOPIC_NAME_HINT,
        }
    }
    assert _hook_reply(provider, (normalized, "other:@5")) is None
