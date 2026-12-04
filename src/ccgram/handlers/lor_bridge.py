"""Route explicitly linked Lor chats through the existing Telegram bot."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from struct import Struct
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx
import structlog
from telegram import InputFile, Message, Update
from telegram.error import BadRequest, NetworkError, TelegramError
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ..config import config
from ..telegram_client import PTBTelegramClient
from ..telegram_sender import split_message
from ..utils import atomic_write_json, is_general_topic, task_done_callback
from .status.topic_emoji import (
    clear_topic_emoji_state,
    mark_awaiting_first_paint,
    strip_emoji_prefix,
    sync_topic_name,
    update_topic_emoji,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from ..telegram_client import TelegramClient

logger = structlog.get_logger()
_SERVER = "https://lor.mirendil.dev"
_KEY = "lor_bridge"
_CONNECT_HEADER = Struct(">BI")
_CONNECT_END_STREAM = 2
_WATCH_IDLE_SECONDS = 90
_RICH_TEXT_LIMIT = 32768
_CODE_OR_MATH = re.compile(
    r"(?P<code>(?P<fence>~{3,}|`{3,})[\s\S]*?(?:(?P=fence)|\Z)|(?P<ticks>`+)[^\n]*?(?P=ticks))"
    r"|(?<!\\)\\\((?P<inline>[^\n]*?)\\\)"
    r"|(?<!\\)\\\[(?P<display>[\s\S]*?)\\\]"
)
_ACTIVITY_STATES = {
    "SESSION_ACTIVITY_STATE_RUNNING": "active",
    "SESSION_ACTIVITY_STATE_IDLE": "idle",
}
_HELP = (
    "Use /lor to list recent Lor chats.\n"
    "/lor link <chat-id> opens a Telegram topic for an existing chat.\n"
    "/lor new <oak|laptop> <template-chat-id> <prompt> opens a new chat "
    "with the model and settings of the template chat.\n"
    "Use /lor detach inside a Lor topic to unlink it."
)


class LorError(Exception):
    """An error safe to report in Telegram."""


class _LorReadTimeoutError(LorError):
    """Refresh a quiet connection without treating inactivity as an error."""


def _chat_id(value: str) -> str:
    try:
        return str(UUID(value))
    except ValueError:
        raise LorError("Use a full Lor chat ID from /lor.") from None


def _message(text: str) -> dict[str, Any]:
    return {"role": "MESSAGE_ROLE_USER", "content": [{"text": text}]}


def _rich_markdown(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        if match["code"] is not None:
            return match[0]
        if match["inline"] is not None:
            return "$" + match["inline"] + "$"
        return f"\n\n$$\n{match['display'].strip()}\n$$\n\n"

    return _CODE_OR_MATH.sub(replace, text)


class LorClient:
    def __init__(self, cli: Path, login: Path) -> None:
        self.cli = cli
        self.login = login
        self._requests = asyncio.Lock()

    def _login(self) -> dict[str, str]:
        try:
            login = json.loads(self.login.read_text())
        except FileNotFoundError:
            raise LorError("Oak needs a Lor login.") from None
        if login["server"].rstrip("/") != _SERVER:
            raise LorError("Oak's Lor login belongs to a different server.")
        return login

    def _renew(self, login: dict[str, str], response: httpx.Response) -> None:
        renewed = response.cookies.get("lor_session")
        if (
            renewed
            and renewed != login["session"]
            and self._login()["session"] == login["session"]
        ):
            atomic_write_json(self.login, {**login, "session": renewed})

    async def request(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._requests:
            login = self._login()
            try:
                async with httpx.AsyncClient(
                    timeout=15, cookies={"lor_session": login["session"]}
                ) as client:
                    response = await client.post(
                        f"{_SERVER}/lor.server.v1.SessionService/{method}",
                        headers={"Connect-Protocol-Version": "1"},
                        json=payload,
                    )
            except httpx.RequestError:
                raise LorError(
                    "Could not reach Lor. Check the Lor chat before resending."
                ) from None
            self._renew(login, response)
            if not response.is_success:
                raise LorError(f"Lor rejected {method} (HTTP {response.status_code}).")
            return response.json()

    async def _process(self, *args: str) -> asyncio.subprocess.Process:
        try:
            return await asyncio.create_subprocess_exec(
                str(self.cli),
                *args,
                env={**os.environ, "LOR_SERVER_URL": _SERVER},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=8 * 1024 * 1024,
            )
        except FileNotFoundError:
            raise LorError("The Lor CLI is missing on Oak.") from None

    async def read(self, *args: str) -> bytes:
        process = await self._process(*args)
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=15)
        except TimeoutError:
            raise LorError("The Lor CLI timed out.") from None
        finally:
            await _stop_process(process)
        if process.returncode:
            raise LorError(
                f"Lor could not run {' '.join(args[:2])}. Check the chat ID and login."
            )
        return stdout

    async def _stream(
        self, method: str, payload: dict[str, Any]
    ) -> AsyncGenerator[dict[str, Any], None]:
        # The CLI holds an exclusive sign-in lock for the full life of a watch.
        # Connect streams let each linked topic read independently.
        login = self._login()
        body = json.dumps(payload).encode()
        envelope = _CONNECT_HEADER.pack(0, len(body)) + body
        timeout = httpx.Timeout(
            15, read=15 if method == "InspectSession" else _WATCH_IDLE_SECONDS
        )
        try:
            async with (
                httpx.AsyncClient(
                    timeout=timeout, cookies={"lor_session": login["session"]}
                ) as client,
                client.stream(
                    "POST",
                    f"{_SERVER}/lor.server.v1.SessionService/{method}",
                    headers={
                        "Connect-Protocol-Version": "1",
                        "Content-Type": "application/connect+json",
                    },
                    content=envelope,
                ) as response,
            ):
                self._renew(login, response)
                if not response.is_success:
                    raise LorError(
                        f"Lor rejected {method} (HTTP {response.status_code})."
                    )
                buffer = bytearray()
                async for chunk in response.aiter_bytes():
                    buffer.extend(chunk)
                    while len(buffer) >= _CONNECT_HEADER.size:
                        flags, size = _CONNECT_HEADER.unpack_from(buffer)
                        end = _CONNECT_HEADER.size + size
                        if len(buffer) < end:
                            break
                        frame = json.loads(buffer[_CONNECT_HEADER.size : end])
                        del buffer[:end]
                        if flags == _CONNECT_END_STREAM:
                            if "error" in frame:
                                raise LorError(
                                    f"Lor rejected {method} ({frame['error']['code']})."
                                )
                            return
                        if flags != 0:
                            raise LorError(
                                f"Lor returned an unsupported {method} response."
                            )
                        yield frame
        except httpx.ReadTimeout:
            raise _LorReadTimeoutError(f"Lor {method} timed out.") from None
        except httpx.RequestError:
            raise LorError(f"Lor {method} disconnected.") from None
        raise LorError(f"Lor {method} ended without a close frame.")

    async def last_event(self, session_id: str) -> str | None:
        async with contextlib.aclosing(
            self._stream("InspectSession", {"sessionId": session_id, "limit": 1})
        ) as stream:
            event = await anext(stream, None)
            return event["eventId"] if event is not None else None

    async def events(
        self, session_id: str, after: str | None
    ) -> AsyncGenerator[dict[str, Any], None]:
        payload = {"sessionId": session_id, "committedOnly": True}
        if after is not None:
            payload["afterEventId"] = after
        async with contextlib.aclosing(self._stream("WatchSession", payload)) as stream:
            async for frame in stream:
                if "recorded" in frame:
                    event = frame["recorded"]
                    yield {"event_id": event["eventId"], "event": event["event"]}
                elif "historyBranched" in frame:
                    raise LorError("Lor rewound this chat. Detach and link it again.")
        raise LorError("Lor watch disconnected.")


async def _stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()


@dataclass
class Binding:
    session_id: str
    after: str | None
    name: str
    next_part: int = 0


class LorBridge:
    def __init__(
        self,
        telegram: TelegramClient,
        chat: int,
        owner: int,
        path: Path,
        client: LorClient,
    ) -> None:
        self.telegram = telegram
        self.chat = chat
        self.owner = owner
        self.path = path
        self.client = client
        try:
            state = json.loads(path.read_text())
        except FileNotFoundError:
            self.bindings: dict[int, Binding] = {}
        else:
            if (state["chat_id"], state["owner_id"]) != (chat, owner):
                raise ValueError(
                    "Lor topic state belongs to another Telegram group or owner."
                )
            self.bindings = {
                int(topic): Binding(**entry) for topic, entry in state["topics"].items()
            }
        self._watchers: dict[int, asyncio.Task[None]] = {}
        self._activity: dict[str, str] = {}
        self._status_tasks: tuple[asyncio.Task[None], ...] = ()
        self._status_edits = asyncio.Lock()

    def _save(self) -> None:
        atomic_write_json(
            self.path,
            {
                "chat_id": self.chat,
                "owner_id": self.owner,
                "topics": {
                    str(topic): asdict(entry) for topic, entry in self.bindings.items()
                },
            },
        )

    def _start(self, topic: int) -> None:
        mark_awaiting_first_paint(self.chat, topic)
        task = asyncio.create_task(self._watch(topic, self.bindings[topic]))
        task.add_done_callback(task_done_callback)
        self._watchers[topic] = task

    def start(self) -> None:
        self._status_tasks = (
            asyncio.create_task(self._watch_activity()),
            asyncio.create_task(self._paint_activity()),
        )
        for task in self._status_tasks:
            task.add_done_callback(task_done_callback)
        for topic in self.bindings:
            self._start(topic)

    async def stop(self) -> None:
        tasks = (*self._status_tasks, *self._watchers.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._status_tasks = ()
        self._watchers.clear()

    async def _watch_activity(self) -> None:
        while True:
            try:
                async with contextlib.aclosing(
                    self.client._stream("WatchSessionActivity", {})
                ) as updates:
                    async for update in updates:
                        session = update["sessionId"]
                        state = _ACTIVITY_STATES.get(
                            update.get("aggregateLoopState", "")
                        )
                        if state is None:
                            self._activity.pop(session, None)
                        else:
                            self._activity[session] = state
            except _LorReadTimeoutError:
                continue
            except LorError as error:
                logger.warning("Lor activity stream interrupted", error=str(error))
            self._activity.clear()
            await asyncio.sleep(5)

    async def _paint_activity(self) -> None:
        while True:
            for topic, binding in list(self.bindings.items()):
                async with self._status_edits:
                    if topic in self.bindings and binding.session_id in self._activity:
                        await update_topic_emoji(
                            self.telegram,
                            self.chat,
                            topic,
                            self._activity[binding.session_id],
                            binding.name,
                        )
            # The shared updater confirms transitions after its debounce interval.
            await asyncio.sleep(1)

    async def _send_telegram(self, topic: int, text: str) -> None:
        markdown = _rich_markdown(text)
        if len(markdown) <= _RICH_TEXT_LIMIT:
            try:
                await self.telegram.send_rich_message(
                    chat_id=self.chat, message_thread_id=topic, markdown=markdown
                )
            except BadRequest as error:
                if not str(error).lower().startswith("rich_message_"):
                    raise
            else:
                return
        await self.telegram.send_document(
            chat_id=self.chat,
            message_thread_id=topic,
            document=InputFile(text.encode(), filename="lor-reply.md"),
            caption="Telegram could not render this reply in chat. The Markdown source is attached.",
        )

    async def _deliver(
        self, topic: int, binding: Binding, event: dict[str, Any]
    ) -> None:
        message = event["event"].get("message")
        if message and message["role"] == "MESSAGE_ROLE_ASSISTANT":
            text = "\n".join(
                part["text"] for part in message["content"] if part.get("text")
            )
            if text.strip() and binding.next_part:
                # Finish replies partially sent by the older plain-text relay.
                parts = [
                    part
                    for part in split_message(text, max_length=2000)
                    if part.strip()
                ]
                for index, part in enumerate(
                    parts[binding.next_part :], binding.next_part
                ):
                    await self.telegram.send_message(
                        chat_id=self.chat, message_thread_id=topic, text=part
                    )
                    binding.next_part = index + 1
                    self._save()
            elif text.strip():
                await self._send_telegram(topic, text)
        binding.after = event["event_id"]
        binding.next_part = 0
        self._save()

    async def _watch(self, topic: int, binding: Binding) -> None:
        disconnected = False
        while True:
            events = self.client.events(binding.session_id, binding.after)
            try:
                async for event in events:
                    # Finish saving any Telegram acknowledgement during orderly shutdown.
                    delivery = asyncio.create_task(self._deliver(topic, binding, event))
                    try:
                        await asyncio.shield(delivery)
                    except asyncio.CancelledError:
                        await delivery
                        raise
                    disconnected = False
            except _LorReadTimeoutError:
                continue
            except BadRequest:
                logger.exception("Lor Telegram topic rejected delivery", topic=topic)
                return
            except (LorError, NetworkError) as error:
                if not disconnected:
                    logger.warning(
                        "Lor watch interrupted", topic=topic, error=str(error)
                    )
                    disconnected = True
                await asyncio.sleep(5)
            finally:
                await events.aclose()

    async def _link(self, session_id: str, name: str, after: str | None) -> int:
        for topic, binding in self.bindings.items():
            if binding.session_id == session_id:
                return topic
        result = await self.telegram.create_forum_topic(
            chat_id=self.chat, name=name[:120]
        )
        topic = result.message_thread_id
        self.bindings[topic] = Binding(session_id, after, name[:120])
        self._save()
        self._start(topic)
        return topic

    async def link(self, session_id: str, *, name: str | None = None) -> int:
        session = await self.client.request("GetSession", {"sessionId": session_id})
        after = await self.client.last_event(session_id)
        if name is None:
            name = f"Lor · {session['title'] or session_id}"
        return await self._link(session_id, name, after)

    async def new(self, machine: str, template: str, text: str, key: str) -> int:
        if machine not in {"oak", "laptop"}:
            raise LorError("Choose oak or laptop.")
        session_id = str(uuid5(NAMESPACE_URL, key + "/session"))
        for topic, binding in self.bindings.items():
            if binding.session_id == session_id:
                return topic
        sandboxes = json.loads(await self.client.read("sandbox", "list"))["sandboxes"]
        targets = [
            sandbox for sandbox in sandboxes if sandbox["display_name"] == machine
        ]
        if len(targets) != 1 or not targets[0]["online"]:
            raise LorError(f"Lor cannot reach {machine}.")
        agent = (await self.client.request("GetSession", {"sessionId": template}))[
            "agent"
        ]
        task_id = str(uuid5(NAMESPACE_URL, key + "/task"))
        request_id = str(uuid5(NAMESPACE_URL, key))
        title = " ".join(text.split())[:80]
        username = "ripl" if machine == "oak" else "tianchongj"
        await self.client.request(
            "CreateTaskSessionAndEnqueue",
            {
                "agent": agent,
                "title": title,
                "sandbox": {
                    "sandboxId": targets[0]["sandbox_id"],
                    "workingDirectory": f"/home/{username}/workspace/codex_workspace",
                },
                "message": _message(text),
                "urgency": "URGENCY_QUEUE",
                "queuedRequestId": request_id,
                "sessionId": session_id,
                "taskId": task_id,
            },
        )
        try:
            return await self._link(session_id, f"Lor · {title}", None)
        except TelegramError:
            raise LorError(
                f"Lor chat created. Use /lor link {session_id} to attach it."
            ) from None

    async def send(self, topic: int, message_id: int, text: str) -> None:
        result = await self.client.request(
            "Enqueue",
            {
                "sessionId": self.bindings[topic].session_id,
                "message": _message(text),
                "urgency": "URGENCY_INTERRUPT",
                "queuedRequestId": str(
                    uuid5(NAMESPACE_URL, f"telegram:{self.chat}:{message_id}")
                ),
            },
        )
        if result["outcome"] not in {
            "ADMISSION_OUTCOME_QUEUED",
            "ADMISSION_OUTCOME_DELIVERED",
            "ADMISSION_OUTCOME_CONSUMED",
        }:
            raise LorError("Lor returned an unknown message delivery result.")

    async def detach(self, topic: int) -> None:
        task = self._watchers.pop(topic)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        binding = self.bindings.pop(topic)
        self._save()
        async with self._status_edits:
            clear_topic_emoji_state(self.chat, topic)
            await sync_topic_name(self.telegram, self.chat, topic, binding.name)


class _LorTopicFilter(filters.MessageFilter):
    def __init__(self, bridge: LorBridge) -> None:
        super().__init__()
        self.bridge = bridge

    def filter(self, message: Message) -> bool:
        return (
            message.chat_id == self.bridge.chat
            and message.message_thread_id in self.bridge.bindings
        )


def register_lor(application: Application, group_filter: filters.BaseFilter) -> None:
    owner = os.getenv("CCGRAM_LOR_OWNER_ID")
    if owner is None:
        return
    owner_id = int(owner)
    if config.group_id is None or not config.is_user_allowed(owner_id):
        raise ValueError(
            "Lor requires a configured Telegram group and an allowed owner."
        )
    home = Path.home() / ".lor"
    client = LorClient(home / "bin/lor", home / "login/lor.mirendil.dev.json")
    bridge = LorBridge(
        PTBTelegramClient(application.bot),
        config.group_id,
        owner_id,
        config.config_dir / "lor_topics.json",
        client,
    )
    application.bot_data[_KEY] = bridge
    application.add_handler(CommandHandler("lor", _command, filters=group_filter))
    application.add_handler(
        MessageHandler(
            filters.StatusUpdate.FORUM_TOPIC_EDITED
            & group_filter
            & _LorTopicFilter(bridge),
            _topic_edited,
        )
    )
    application.add_handler(
        MessageHandler(
            filters.UpdateType.MESSAGE
            & ~filters.StatusUpdate.ALL
            & group_filter
            & _LorTopicFilter(bridge),
            _topic_message,
        )
    )


def start_lor(application: Application) -> None:
    if _KEY in application.bot_data:
        application.bot_data[_KEY].start()


async def stop_lor(application: Application) -> None:
    if _KEY in application.bot_data:
        await application.bot_data[_KEY].stop()


def _authorized(update: Update, bridge: LorBridge) -> Message | None:
    message = update.message
    user = update.effective_user
    if message and message.chat_id == bridge.chat and user and user.id == bridge.owner:
        return message
    return None


async def _topic_edited(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    bridge: LorBridge = context.bot_data[_KEY]
    if not (message := _authorized(update, bridge)):
        return
    assert message.forum_topic_edited is not None
    assert message.message_thread_id is not None
    if message.forum_topic_edited.name:
        bridge.bindings[message.message_thread_id].name = strip_emoji_prefix(
            message.forum_topic_edited.name
        )
        bridge._save()


async def _command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    bridge: LorBridge = context.bot_data[_KEY]
    if not (message := _authorized(update, bridge)):
        return
    assert message.text is not None
    _, _, arguments = message.text.partition(" ")
    try:
        topic = message.message_thread_id
        if (
            arguments.strip() == "detach"
            and topic is not None
            and topic in bridge.bindings
        ):
            await bridge.detach(topic)
            await message.reply_text("Lor chat detached.")
            return
        if not is_general_topic(message):
            await message.reply_text(
                "Use /lor in General to list, link, or start Lor chats."
            )
            return
        command = arguments.split(maxsplit=3)
        match command:
            case []:
                listing = await bridge.client.request(
                    "ListSessions", {"pageSize": 8, "roots": {}}
                )
                chats = "\n".join(
                    f"{session['title']} · {session['sessionId']}"
                    for session in listing["sessions"]
                )
                await message.reply_text(f"{_HELP}\n\nRecent chats:\n{chats}")
                return
            case ["link", session]:
                topic = await bridge.link(_chat_id(session))
            case ["new", machine, template, text]:
                key = f"telegram:{bridge.chat}:{message.message_id}"
                topic = await bridge.new(machine, _chat_id(template), text, key)
            case _:
                await message.reply_text(_HELP)
                return
        await message.reply_text(
            f"Lor topic ready: https://t.me/c/{str(bridge.chat)[4:]}/{topic}",
            do_quote=False,
        )
    except LorError as error:
        await message.reply_text(str(error))


async def _topic_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    bridge: LorBridge = context.bot_data[_KEY]
    if not (message := _authorized(update, bridge)):
        return
    if not message.text:
        await message.reply_text("This Lor topic accepts text messages.")
        return
    assert message.message_thread_id is not None
    try:
        await bridge.send(message.message_thread_id, message.message_id, message.text)
    except LorError as error:
        await message.reply_text(str(error))
    else:
        await message.reply_text("Got it. Sent to Lor.", do_quote=True)
