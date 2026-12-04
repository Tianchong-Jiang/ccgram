import asyncio
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from telegram.error import BadRequest

from ccgram.handlers.lor_bridge import (
    _CONNECT_HEADER,
    Binding,
    LorBridge,
    LorClient,
    LorError,
    _LorTopicFilter,
    _topic_message,
)


def _assistant_reply(event_id, text):
    return {
        "event_id": event_id,
        "event": {
            "message": {"role": "MESSAGE_ROLE_ASSISTANT", "content": [{"text": text}]}
        },
    }


async def test_telegram_message_interrupts_the_linked_lor_turn(tmp_path):
    client = AsyncMock()
    client.request.return_value = {"outcome": "ADMISSION_OUTCOME_DELIVERED"}
    bridge = LorBridge(AsyncMock(), -100123, 12, tmp_path / "lor_topics.json", client)
    bridge.bindings[10] = Binding("session", "previous", "custom")

    await bridge.send(10, 42, "please reply first")
    await bridge.send(10, 42, "please reply first")

    first, retry = client.request.await_args_list
    assert first == retry
    assert first.args[0] == "Enqueue"
    assert first.args[1]["sessionId"] == "session"
    assert first.args[1]["urgency"] == "URGENCY_INTERRUPT"


async def test_resume_skips_confirmed_chunks_and_persists_cursor(tmp_path):
    bot = AsyncMock()
    state = tmp_path / "lor_topics.json"
    bridge = LorBridge(bot, -100123, 12, state, AsyncMock())
    bridge.bindings[10] = Binding("session", "previous", "custom", next_part=1)
    bridge._save()

    restarted = LorBridge(bot, -100123, 12, state, AsyncMock())
    await restarted._deliver(
        10, restarted.bindings[10], _assistant_reply("reply", "x" * 2000 + "last")
    )

    bot.send_message.assert_awaited_once_with(
        chat_id=-100123, message_thread_id=10, text="last"
    )
    assert LorBridge(bot, -100123, 12, state, AsyncMock()).bindings[10] == Binding(
        "session", "reply", "custom"
    )


async def test_renders_lor_markdown_and_math_in_one_message(tmp_path):
    bot = AsyncMock()
    bridge = LorBridge(bot, -100123, 12, tmp_path / "lor_topics.json", AsyncMock())
    binding = Binding("session", "previous", "custom")
    bridge.bindings[10] = binding
    literal = "```tex\n" + r"\(example\)" + "\n```"
    text = r"# A table and \(x^2\)" + "\n\n" + literal + "\n\n" + r"\[y^2\]"

    await bridge._deliver(10, binding, _assistant_reply("reply", text))

    bot.send_rich_message.assert_awaited_once_with(
        chat_id=-100123,
        message_thread_id=10,
        markdown="# A table and $x^2$\n\n" + literal + "\n\n\n\n$$\ny^2\n$$\n\n",
    )
    bot.send_message.assert_not_awaited()
    assert binding.after == "reply"


async def test_rich_limit_preserves_markdown_source_and_acknowledges_reply(tmp_path):
    bot = AsyncMock()
    bot.send_rich_message.side_effect = BadRequest("Rich_message_blocks_too_many")
    bridge = LorBridge(bot, -100123, 12, tmp_path / "lor_topics.json", AsyncMock())
    binding = Binding("session", "previous", "custom")
    bridge.bindings[10] = binding

    await bridge._deliver(10, binding, _assistant_reply("reply", "**Keep this**"))

    receipt = bot.send_document.await_args.kwargs
    assert receipt["document"].filename == "lor-reply.md"
    assert receipt["document"].input_file_content == b"**Keep this**"
    assert receipt["message_thread_id"] == 10
    assert binding.after == "reply"


async def test_only_owner_input_reaches_bound_lor_session(tmp_path):
    client = AsyncMock()
    client.request.return_value = {"outcome": "ADMISSION_OUTCOME_QUEUED"}
    bridge = LorBridge(AsyncMock(), -100123, 12, tmp_path / "lor_topics.json", client)
    bridge.bindings[10] = Binding("session", None, "custom")
    message = SimpleNamespace(
        chat_id=-100123,
        message_thread_id=10,
        message_id=23,
        text="Hello",
        reply_text=AsyncMock(),
    )
    context = SimpleNamespace(bot_data={"lor_bridge": bridge})
    update = SimpleNamespace(message=message, effective_user=SimpleNamespace(id=99))

    assert _LorTopicFilter(bridge).filter(message)
    await _topic_message(update, context)
    client.request.assert_not_awaited()
    message.reply_text.assert_not_awaited()

    update.effective_user.id = 12
    await _topic_message(update, context)
    await _topic_message(update, context)

    first, duplicate = client.request.await_args_list
    assert first == duplicate
    method, payload = first.args
    assert method == "Enqueue"
    assert payload["sessionId"] == "session"
    assert payload["message"] == {
        "role": "MESSAGE_ROLE_USER",
        "content": [{"text": "Hello"}],
    }
    assert message.reply_text.await_count == 2
    message.reply_text.assert_awaited_with("Got it. Sent to Lor.", do_quote=True)

    message.reply_text.reset_mock()
    client.request.side_effect = LorError("Could not reach Lor.")
    await _topic_message(update, context)
    message.reply_text.assert_awaited_once_with("Could not reach Lor.")


async def test_watch_reads_split_connect_frames(tmp_path, monkeypatch):
    login = tmp_path / "login.json"
    login.write_text(
        json.dumps({"server": "https://lor.mirendil.dev", "session": "test"})
    )
    event = {"message": {"role": "MESSAGE_ROLE_ASSISTANT"}}
    encoded = json.dumps({"recorded": {"eventId": "next", "event": event}}).encode()
    wire = _CONNECT_HEADER.pack(0, len(encoded)) + encoded

    class Chunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            for chunk in (wire[:2], wire[2:8], wire[8:]):
                yield chunk

    def response(request):
        assert request.url.path.endswith("/WatchSession")
        payload = json.loads(request.content[_CONNECT_HEADER.size :])
        assert payload == {
            "sessionId": "chat",
            "committedOnly": True,
            "afterEventId": "last",
        }
        return httpx.Response(200, stream=Chunks())

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(response), **kwargs),
    )
    lor = LorClient(tmp_path / "unused-lor", login)
    async with contextlib.aclosing(lor.events("chat", "last")) as events:
        assert await anext(events) == {"event_id": "next", "event": event}


async def test_idle_watch_reconnects_from_last_delivered_reply(tmp_path, monkeypatch):
    login = tmp_path / "login.json"
    login.write_text(
        json.dumps({"server": "https://lor.mirendil.dev", "session": "test"})
    )
    reconnected = asyncio.Event()
    requests = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            event = _assistant_reply("delivered", "A reply")
            payload = json.dumps(
                {"recorded": {"eventId": event["event_id"], "event": event["event"]}}
            ).encode()
            yield _CONNECT_HEADER.pack(0, len(payload)) + payload
            raise httpx.ReadTimeout("simulated idle connection")

    class QuietStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            reconnected.set()
            await asyncio.Future()
            yield b""

    def response(request):
        requests.append(json.loads(request.content[_CONNECT_HEADER.size :]))
        assert 0 < request.extensions["timeout"]["read"] < float("inf")
        return httpx.Response(
            200, stream=Stream() if len(requests) == 1 else QuietStream()
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(response), **kwargs),
    )
    bot = AsyncMock()
    lor = LorClient(tmp_path / "unused-lor", login)
    bridge = LorBridge(bot, -100123, 12, tmp_path / "lor_topics.json", lor)
    bridge.bindings[10] = Binding("chat", "last", "topic")
    bridge._start(10)
    try:
        await asyncio.wait_for(reconnected.wait(), timeout=1)
        assert [r["afterEventId"] for r in requests] == ["last", "delivered"]
        bot.send_rich_message.assert_awaited_once()
        assert bridge.bindings[10].after == "delivered"
    finally:
        await bridge.stop()
