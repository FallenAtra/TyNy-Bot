"""Private Telegram AI agent (python-telegram-bot)."""
import asyncio
import logging
import time

from telegram import Bot, Update
from telegram.constants import ChatAction
from telegram.error import Forbidden
from telegram.ext import Application, ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters
from telegram.request import HTTPXRequest

from agent import Agent
from config import load_settings
from store import Store

log = logging.getLogger("bot")

TELEGRAM_LIMIT = 4000


def split_message(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Split a long answer on line breaks so it fits in Telegram messages."""
    chunks, current = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) + 1 > limit:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks or [""]


async def reminder_loop(bot: Bot, store: Store) -> None:
    while True:
        try:
            for reminder_id, chat_id, text in store.due_reminders(time.time()):
                try:
                    await bot.send_message(chat_id, f"⏰ یادآوری: {text}")
                    store.mark_done(reminder_id)
                except Forbidden:
                    store.mark_done(reminder_id)  # user blocked the bot, do not retry forever
                except Exception:
                    log.exception("could not send reminder %s, will retry", reminder_id)
        except Exception:
            log.exception("reminder loop error")
        await asyncio.sleep(15)


async def refresh_typing_action(bot: Bot, chat_id: int) -> None:
    while True:
        await asyncio.sleep(4)
        await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)


def build_application(settings, agent: Agent, store: Store, bot: Bot | None = None) -> Application:
    if bot is None:
        bot = Bot(
            token=settings.telegram_token,
            request=HTTPXRequest(proxy=settings.proxy_url),
            get_updates_request=HTTPXRequest(proxy=settings.proxy_url),
        )

    async def start_reminders(application: Application) -> None:
        application.bot_data["reminders_task"] = asyncio.create_task(
            reminder_loop(application.bot, store), name="reminder_loop"
        )

    async def stop_reminders(application: Application) -> None:
        task = application.bot_data.get("reminders_task")
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    app = (
        ApplicationBuilder()
        .bot(bot)
        .post_init(start_reminders)
        .post_stop(stop_reminders)
        .build()
    )
    authorized = filters.User(user_id=settings.allowed_user_ids)
    locks: dict[int, asyncio.Lock] = {}

    async def log_unauthorized(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        user = update.effective_user
        if user and user.id in settings.allowed_user_ids:
            return
        if message and message.text and message.text.strip():
            command = message.text.split(maxsplit=1)[0].split("@", 1)[0]
            if command == "/id":
                return
        log.warning("ignored message from user %s", user.id if user else None)

    async def cmd_id(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        user = update.effective_user
        if message and user:
            await message.reply_text(f"آی‌دی عددی تلگرام شما: {user.id}", do_quote=True)

    async def cmd_start(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message:
            await message.reply_text(
                "سلام! من دستیار خصوصی شما هستم. هر چی خواستی بپرس.\n\n"
                "/reset حافظه‌ی این گفتگو رو پاک می‌کنه\n"
                "/id آی‌دی عددی شما رو نشون می‌ده",
                do_quote=True,
            )

    async def cmd_reset(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message:
            store.reset(message.chat_id)
            await message.reply_text("حافظه‌ی این گفتگو پاک شد.", do_quote=True)

    async def cmd_chatid(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message:
            await message.reply_text(f"Group chat ID: {message.chat_id}", do_quote=True)

    async def cmd_status(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message:
            await message.reply_text(agent.status_text(), do_quote=True)

    async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        user = update.effective_user
        if message is None or user is None or message.text is None:
            return
        if message.chat.type != "private":
            reply = message.reply_to_message
            if reply is None or reply.from_user is None or reply.from_user.id != context.bot.id:
                return

        lock = locks.setdefault(message.chat_id, asyncio.Lock())
        async with lock:
            await context.bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.TYPING)
            typing_task = asyncio.create_task(
                refresh_typing_action(context.bot, message.chat_id),
                name=f"typing:{message.chat_id}",
            )
            try:
                try:
                    answer = await agent.reply(message.chat_id, user.first_name or "دوست من", message.text)
                except Exception:
                    log.exception("agent error")
                    answer = "یه مشکلی پیش اومد (احتمالاً اتصال یا کلید API). دوباره امتحان کن."
            finally:
                typing_task.cancel()
                try:
                    await typing_task
                except asyncio.CancelledError:
                    pass
            for chunk in split_message(answer):
                await message.reply_text(chunk, do_quote=True)

    app.add_handler(MessageHandler(filters.ALL, log_unauthorized), group=-1)
    app.add_handler(CommandHandler("id", cmd_id))
    app.add_handler(CommandHandler("start", cmd_start, filters=authorized))
    app.add_handler(CommandHandler("reset", cmd_reset, filters=authorized))
    app.add_handler(CommandHandler("chatid", cmd_chatid, filters=authorized))
    app.add_handler(CommandHandler("status", cmd_status, filters=authorized))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND & authorized, on_text))
    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    store = Store(settings.db_path)
    agent = Agent(settings, store)

    app = build_application(settings, agent, store)
    log.info("starting bot")
    app.run_polling(drop_pending_updates=True, bootstrap_retries=2)


if __name__ == "__main__":
    main()
