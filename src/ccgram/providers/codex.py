"""Codex CLI provider — OpenAI's terminal agent behind AgentProvider protocol.

Like Claude Code, a Codex window is linked to its conversation only by the
SessionStart hook, which Codex runs on the first prompt of each new or resumed
conversation. Resume uses the ``resume`` subcommand, not a flag.

Transcript format: JSONL with entries ``{timestamp, type, payload}``.
Entry types: ``session_meta``, ``response_item``, ``input_item``, ``event_msg``,
``turn_context``.

Modern Codex ``response_item`` payloads use typed shapes:
  - ``type=message`` with ``role`` + content blocks
  - ``type=function_call`` with ``name``, ``arguments``, ``call_id``
  - ``type=function_call_output`` with ``call_id``, ``output``
"""

from ccgram.providers.codex_format import format_codex_interactive_prompt
from ccgram.providers._jsonl import JsonlProvider
from ccgram.providers.base import (
    RESUME_ID_RE,
    FirstRunPrompt,
    ProviderCapabilities,
    StatusUpdate,
)
from ccgram.providers.codex_tui import parse_codex_menu
from ccgram.terminal_parser import extract_interactive_content

# Codex CLI known slash commands. Refreshed from
# github.com/openai/codex/blob/main/codex-rs/tui/tooltips.txt.
_CODEX_BUILTINS: dict[str, str] = {
    "/clear": "Clear conversation history",
    "/compact": "Summarize history and free up context",
    "/copy": "Copy last response as Markdown",
    "/config": "Configure Codex preferences",
    "/feedback": "Send logs to maintainers",
    "/fork": "Branch chat into a new thread",
    "/init": "Create AGENTS.md project guidance",
    "/keymap": "View and configure keyboard shortcuts",
    "/mcp": "List configured MCP tools",
    "/mention": "Attach files to conversation",
    "/model": "Switch model and reasoning effort",
    "/permissions": "Manage confirmation rules",
    "/plan": "Enter plan mode",
    "/rename": "Rename current thread",
    "/review": "Review current changes",
    "/side": "Start a side conversation in a temporary fork",
    "/skills": "List available skills",
    "/statusline": "Configure status line items",
    "/status": "Show model, approvals, token usage",
    "/theme": "Choose a syntax highlighting theme",
    "/title": "Configure terminal title items",
}

_TOOL_NAME_ALIASES: dict[str, str] = {
    "request_user_input": "AskUserQuestion",
    "apply_patch": "Edit",
}

# Minimum line count to trigger stats + expandable quote for tool results.
_TOOL_RESULT_QUOTE_THRESHOLD = 3


class CodexProvider(JsonlProvider):
    """AgentProvider implementation for OpenAI Codex CLI."""

    _CAPS = ProviderCapabilities(
        name="codex",
        launch_command="codex",
        supports_hook=True,
        hook_install_managed_by_ccgram=True,
        session_start_on_first_prompt=True,
        supports_resume=True,
        supports_continue=True,
        supports_structured_transcript=True,
        builtin_commands=tuple(_CODEX_BUILTINS.keys()),
        supports_user_command_discovery=True,
        supports_status_snapshot=True,
        # Command menus observed in the installed Codex CLI 0.164.0.
        tui_picker_commands=frozenset(
            {
                "config",
                "keymap",
                "model",
                "permissions",
                "review",
                "skills",
                "statusline",
                "theme",
                "title",
            }
        ),
        # Hooks review screen shown when ccgram's hooks entry is new for this
        # project: "1. review hooks / 2. trust all and continue / 3. continue
        # without trust". Option 2 is one Down from the default selection.
        # The project trust entry in config.toml is seeded first, which is
        # what removes this screen in the first place.
        first_run=FirstRunPrompt(
            needles=("trust all and continue",),
            keys=("Down", "Enter"),
            settled=("for shortcuts",),
        ),
    )

    _BUILTINS = _CODEX_BUILTINS

    def make_launch_args(
        self,
        resume_id: str | None = None,
        use_continue: bool = False,
    ) -> str:
        """Build Codex CLI args for launching or resuming a session.

        ``--no-daemon`` keeps the conversation in this window's Codex process.
        Attached to the shared background server, Codex runs its turn hooks
        (Stop) in that server, which is not in any tmux pane, so ccgram could
        not tell which window they belong to.
        Resume uses ``resume <id>`` subcommand syntax.
        Continue uses ``resume --last`` to pick up the most recent session.
        """
        if resume_id:
            if not RESUME_ID_RE.match(resume_id):
                raise ValueError(f"Invalid resume_id: {resume_id!r}")
            return f"--no-daemon resume {resume_id}"
        if use_continue:
            return "--no-daemon resume --last"
        return "--no-daemon"

    # ── Codex-specific transcript parsing ─────────────────────────────

    def parse_terminal_status(
        self,
        pane_text: str,
        *,
        pane_title: str = "",  # noqa: ARG002
    ) -> StatusUpdate | None:
        """Parse Codex command menus before generic interactive prompts."""
        codex_menu = parse_codex_menu(pane_text)
        if codex_menu:
            return codex_menu

        interactive = extract_interactive_content(pane_text)
        if interactive:
            formatted = format_codex_interactive_prompt(
                interactive.content, interactive.name
            )
            return StatusUpdate(
                raw_text=formatted,
                display_label=interactive.name,
                is_interactive=True,
                ui_type=interactive.name,
                ui_advisory=interactive.advisory,
            )
        return None

    # ── Status snapshot (Codex-specific) ─────────────────────────────

    def build_status_snapshot(
        self,
        transcript_path: str,
        *,
        display_name: str = "",
        session_id: str = "",
        cwd: str = "",
    ) -> str | None:
        # Lazy: codex_status pulls transcript parsers; defer until polling tick
        from ccgram.providers.codex_status import build_codex_status_snapshot

        return build_codex_status_snapshot(
            transcript_path,
            display_name=display_name,
            session_id=session_id,
            cwd=cwd,
        )

    def has_output_since(self, transcript_path: str, offset: int) -> bool:
        # Lazy: codex_status pulls transcript parsers; defer until polling tick
        from ccgram.providers.codex_status import has_codex_assistant_output_since

        return has_codex_assistant_output_since(transcript_path, offset)
