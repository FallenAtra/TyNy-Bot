"""Offline tests of the Telegram handlers using a fake request."""
import asyncio
import json
import sys
from pathlib import Path

from telegram import Bot, Update
from telegram.request import BaseRequest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot import build_application
from store import Store
from test_agent import make_settings

TOKEN = "123456789:AAH1234567890abcdefghijklmnopqrstuv"


class RecordingRequest(BaseRequest):
    def __init__(self):
        self.sent = []

    @property
    def read_timeout(self):
        return 5

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        parameters = request_data.parameters if request_data else {}
        if endpoint == "getMe":
            result = {"id": 123456789, "is_bot": True, "first_name": "Bot", "username": "test_bot"}
        elif endpoint == "sendMessage":
            self.sent.append(parameters)
            chat_id = int(parameters["chat_id"])
            result = {
                "message_id": len(self.sent),
                "date": 0,
                "chat": {"id": chat_id, "type": "private" if chat_id > 0 else "group"},
                "from": {"id": 123456789, "is_bot": True, "first_name": "Bot"},
                "text": parameters["text"],
            }
        else:
            result = True
        response = json.dumps({"ok": True, "result": result}).encode()
        return 200, response


class FakeAgent:
    def __init__(self):
        self.calls = []

    async def reply(self, chat_id, user_name, text):
        self.calls.append((chat_id, user_name, text))
        return "پاسخ تست"


def update(bot, update_id, user_id, text, *, chat_type="private", chat_id=None, reply_to=None, reply_from_id=123456789):
    chat_id = user_id if chat_id is None else chat_id
    message = {
        "message_id": update_id,
        "date": 0,
        "chat": {"id": chat_id, "type": chat_type},
        "from": {"id": user_id, "is_bot": False, "first_name": "Tester"},
        "text": text,
        **({"entities": [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]} if text.startswith("/") else {}),
    }
    if reply_to is not None:
        message["reply_to_message"] = {
            "message_id": reply_to,
            "date": 0,
            "chat": {"id": chat_id, "type": chat_type},
            "from": {"id": reply_from_id, "is_bot": True, "first_name": "Bot"},
            "text": "Bot message",
        }
    return Update.de_json({"update_id": update_id, "message": message}, bot)


def make_application(tmp_path):
    settings = make_settings(tmp_path)  # allowed user id is 1
    store = Store(settings.db_path)
    agent = FakeAgent()
    request = RecordingRequest()
    bot = Bot(token=TOKEN, request=request, get_updates_request=request)
    app = build_application(settings, agent, store, bot=bot)
    return app, agent, request


def test_allow_list_and_handlers(tmp_path):
    app, agent, request = make_application(tmp_path)

    async def scenario():
        await app.initialize()
        await app.process_update(update(app.bot, 1, 1, "سلام"))      # allowed user chats
        await app.process_update(update(app.bot, 2, 999, "سلام"))    # stranger is ignored
        await app.process_update(update(app.bot, 3, 999, "/start"))  # stranger /start is ignored
        await app.process_update(update(app.bot, 4, 999, "/id"))     # stranger may ask for their id
        await app.process_update(update(app.bot, 5, 1, "/reset"))    # allowed user resets memory
        await app.shutdown()

    asyncio.run(scenario())

    assert agent.calls == [(1, "Tester", "سلام")]
    texts = [message["text"] for message in request.sent]
    assert texts[0] == "پاسخ تست"
    assert any("999" in text for text in texts)
    assert any("پاک شد" in text for text in texts)
    assert len(texts) == 3  # nothing was sent to the stranger except the /id answer


def test_group_answers_only_to_replies_to_this_bot(tmp_path):
    app, agent, request = make_application(tmp_path)

    async def scenario():
        await app.initialize()
        await app.process_update(
            update(app.bot, 1, 1, "normal group message", chat_type="group", chat_id=-10042),
        )
        await app.process_update(
            update(
                app.bot,
                2,
                1,
                "reply to another bot",
                chat_type="group",
                chat_id=-10042,
                reply_to=90,
                reply_from_id=987654321,
            ),
        )
        await app.process_update(
            update(app.bot, 3, 1, "reply to this bot", chat_type="group", chat_id=-10042, reply_to=91),
        )
        await app.shutdown()

    asyncio.run(scenario())

    assert agent.calls == [(-10042, "Tester", "reply to this bot")]
    assert request.sent[0]["reply_parameters"]["message_id"] == 3


def test_reminder_task_stops_with_application(tmp_path):
    app, _, _ = make_application(tmp_path)

    async def scenario():
        await app.initialize()
        await app.post_init(app)
        task = app.bot_data["reminders_task"]
        await app.post_stop(app)
        assert task.cancelled()
        await app.shutdown()

    asyncio.run(scenario())
