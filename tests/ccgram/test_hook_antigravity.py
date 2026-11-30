"""agy (Antigravity CLI) windows link to their conversations only through hooks."""

import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from ccgram.cli import cli
from ccgram.hook import (
    _TOPIC_NAME_HINT,
    _hook_status,
    _install_hook,
    _uninstall_hook,
    _update_session_map,
    hook_main,
)
from ccgram.hooks.adapters import get_hook_adapter

_MAIN_ID = "bf9455ff-c1e7-4091-9295-58f57205ba15"
_RESUMED_ID = "52b3274d-8b09-48aa-8fb5-3f75f43811a0"
_SUBAGENT_ID = "0fcf14c5-b78a-47a3-8825-99609573bb51"


def _transcript(brain: Path, conversation_id: str) -> Path:
    logs = brain / conversation_id / ".system_generated" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    return logs / "transcript_full.jsonl"


def _payload(event: str, conversation_id: str, brain: Path) -> dict[str, object]:
    """The camelCase payload agy 1.5 sends on stdin (seen on Oak, 2026-11-29)."""
    payload: dict[str, object] = {
        "conversationId": conversation_id,
        "cwd": "/tmp/project",
        "workspacePaths": ["/tmp/project"],
        "transcriptPath": str(_transcript(brain, conversation_id)),
        "artifactDirectoryPath": str(brain / conversation_id),
        "modelName": "auto",
        "lastUserInput": "secret prompt",
        "hookEventName": event,
    }
    if event == "PreInvocation":
        payload.update({"invocationNum": 0, "initialNumSteps": 1})
    if event == "Stop":
        payload.update(
            {
                "executionNum": 0,
                "terminationReason": "NO_TOOL_CALL",
                "error": "",
                "fullyIdle": True,
                "continuationActive": False,
            }
        )
    return payload


def _run_hook(monkeypatch, payload: dict[str, object]) -> None:
    monkeypatch.setenv("TMUX_PANE", "%0")
    for variable in ("HERDR_SOCKET_PATH", "HERDR_WORKSPACE_ID", "HERDR_PANE_ID"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    tmux = subprocess.CompletedProcess(
        args=[], returncode=0, stdout="ccgram\t@0\tproject\n", stderr=""
    )
    with patch("ccgram.hook.subprocess.run", return_value=tmux):
        hook_main(provider_name="antigravity")


def _session_map(state: Path) -> dict:
    return json.loads((state / "session_map.json").read_text())


@pytest.fixture
def env(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    state = tmp_path / "state"
    monkeypatch.setenv("CCGRAM_DIR", str(state))
    return state, tmp_path / ".gemini" / "antigravity-cli" / "brain"


def test_session_start_links_new_conversation_from_its_first_byte(env, monkeypatch):
    state, brain = env
    _run_hook(monkeypatch, _payload("SessionStart", _MAIN_ID, brain))

    entry = _session_map(state)["ccgram:@0"]
    assert entry["session_id"] == _MAIN_ID
    assert entry["provider_name"] == "antigravity"
    assert entry["transcript_path"] == str(_transcript(brain, _MAIN_ID))
    assert entry["replay_from_start"] is True


def test_pre_invocation_links_resumed_conversation_without_replay(env, monkeypatch):
    state, brain = env
    _run_hook(monkeypatch, _payload("PreInvocation", _RESUMED_ID, brain))

    entry = _session_map(state)["ccgram:@0"]
    assert entry["session_id"] == _RESUMED_ID
    assert entry["transcript_path"] == str(_transcript(brain, _RESUMED_ID))
    assert "replay_from_start" not in entry


def test_racing_hook_keeps_unconsumed_replay_marker(env, monkeypatch):
    """PreInvocation can write after SessionStart from a stale read of the map."""
    state, brain = env
    _run_hook(monkeypatch, _payload("SessionStart", _MAIN_ID, brain))
    _update_session_map(
        "ccgram:@0",
        _MAIN_ID,
        "/tmp/project",
        "project",
        str(_transcript(brain, _MAIN_ID)),
        "ccgram",
        "antigravity",
    )

    assert _session_map(state)["ccgram:@0"]["replay_from_start"] is True


@pytest.mark.parametrize("event", ["SessionStart", "PreInvocation", "Stop"])
def test_subagent_hooks_do_not_move_the_window(env, monkeypatch, event):
    state, brain = env
    _run_hook(monkeypatch, _payload("SessionStart", _MAIN_ID, brain))
    record = brain / _MAIN_ID / ".system_generated" / "subagents"
    record.mkdir(parents=True)
    (record / f"{_SUBAGENT_ID}.json").write_text("{}")

    _run_hook(monkeypatch, _payload(event, _SUBAGENT_ID, brain))

    assert _session_map(state)["ccgram:@0"]["session_id"] == _MAIN_ID


def _hook_stdout(monkeypatch, payload: dict[str, object]) -> object:
    """Run the foreground hook as agy does and parse what it prints."""
    monkeypatch.setenv("TMUX_PANE", "%0")
    monkeypatch.setenv("TMUX_SESSION_NAME", "ccgram")
    for variable in ("HERDR_SOCKET_PATH", "HERDR_WORKSPACE_ID", "HERDR_PANE_ID"):
        monkeypatch.delenv(variable, raising=False)
    tmux = subprocess.CompletedProcess(
        args=[], returncode=0, stdout="ccgram\t@0\tproject\n", stderr=""
    )
    with patch("ccgram.hook.subprocess.run", return_value=tmux):
        result = CliRunner().invoke(
            cli, ["hook", "--provider", "antigravity"], input=json.dumps(payload)
        )
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_session_start_injects_topic_name_hint(env, monkeypatch):
    _, brain = env
    assert _hook_stdout(monkeypatch, _payload("SessionStart", _MAIN_ID, brain)) == {
        "injectSteps": [{"systemMessage": {"systemMessage": _TOPIC_NAME_HINT}}]
    }


def test_subagent_session_start_gets_no_hint(env, monkeypatch):
    _, brain = env
    _run_hook(monkeypatch, _payload("SessionStart", _MAIN_ID, brain))
    record = brain / _MAIN_ID / ".system_generated" / "subagents"
    record.mkdir(parents=True)
    (record / f"{_SUBAGENT_ID}.json").write_text("{}")

    assert (
        _hook_stdout(monkeypatch, _payload("SessionStart", _SUBAGENT_ID, brain)) == {}
    )


def test_stop_event_keeps_only_safe_fields(env, monkeypatch):
    state, brain = env
    _run_hook(monkeypatch, _payload("Stop", _MAIN_ID, brain))

    event = json.loads((state / "events.jsonl").read_text())
    assert event["event"] == "Stop"
    assert event["data"]["provider_name"] == "antigravity"
    assert event["data"]["stop_reason"] == "NO_TOOL_CALL"
    assert "secret prompt" not in json.dumps(event)


def test_adapter_rejects_snake_case_and_unknown_events(tmp_path: Path):
    adapter = get_hook_adapter("antigravity")
    assert adapter is not None
    assert adapter.normalize(_payload("PreToolUse", _MAIN_ID, tmp_path)) is None
    assert (
        adapter.normalize(
            {"session_id": _MAIN_ID, "cwd": "/tmp", "hook_event_name": "Stop"}
        )
        is None
    )


def test_install_status_uninstall_keep_other_named_hooks(tmp_path: Path, monkeypatch):
    hooks_file = tmp_path / "hooks.json"
    other = {"tab-title": {"Stop": [{"type": "command", "command": "./title.sh"}]}}
    hooks_file.write_text(json.dumps(other))
    monkeypatch.setattr("ccgram.hook._antigravity_hooks_file", lambda: hooks_file)

    assert _hook_status("antigravity") == 1
    assert _install_hook("antigravity") == 0
    assert _install_hook("antigravity") == 0
    assert _hook_status("antigravity") == 0

    settings = json.loads(hooks_file.read_text())
    assert settings["tab-title"] == other["tab-title"]
    assert sorted(settings["ccgram"]) == ["PreInvocation", "SessionStart", "Stop"]
    for event, handlers in settings["ccgram"].items():
        (handler,) = handlers
        # SessionStart answers in the foreground: its reply carries the hint.
        assert handler["command"].endswith(
            "-m ccgram.main hook --provider antigravity"
            + ("" if event == "SessionStart" else " --background")
        )

    assert _uninstall_hook("antigravity") == 0
    assert json.loads(hooks_file.read_text()) == other
