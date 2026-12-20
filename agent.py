"""The agent loop: send the chat to the LLM, run the tools it asks for, repeat.

If the first provider fails (rate limit, outage, bad key...), the next one in
the list is tried automatically and the failing one is skipped for a while.
"""
import copy
import logging
import time
from dataclasses import dataclass

import openai

from config import Provider, Settings
from store import Store
from tools import TOOLS, ToolContext, current_time, run_tool

log = logging.getLogger(__name__)

# How long to skip a provider after an error, by error type (seconds).
COOLDOWN_AUTH = 3600       # 401, 403, 404: wrong key, no access or model/tool support missing
COOLDOWN_BAD_REQUEST = 60  # 400, 422: may only be this conversation
COOLDOWN_SERVER = 30       # 5xx, timeouts, connection problems


def build_system_prompt(user_name: str, ctx: ToolContext) -> str:
    now = current_time(ctx)
    return (
        f"You are a private personal assistant chatting with {user_name} on Telegram. "
        "Reply in Persian (Farsi) in a friendly, casual and short style unless the user writes in or asks for another language. "
        "Write plain text only: no Markdown, no asterisks, no hashtags, no backticks. "
        "Use the calculator tool for any arithmetic, current_time for the date and time, "
        "web_search for news or anything that may have changed recently, and set_reminder for reminders. "
        "When you use search results, mention the source name or link. "
        "If you are not sure about something, say so instead of guessing.\n"
        f"Right now it is {now['gregorian']} ({now['weekday_en']}), Jalali {now['jalali']}, timezone {now['timezone']}."
    )


@dataclass
class ProviderClient:
    name: str
    model: str
    client: object
    max_tokens: int | None = None


def make_client(provider: Provider, proxy_url: str | None):
    import httpx
    from openai import AsyncOpenAI

    http_client = httpx.AsyncClient(proxy=proxy_url, timeout=60) if proxy_url else None
    return AsyncOpenAI(api_key=provider.api_key, base_url=provider.base_url, http_client=http_client)


def portable_messages(messages: list[dict]) -> list[dict]:
    """Copy of the conversation with only standard OpenAI fields.

    Provider-specific extras (for example Gemini's thought signatures in
    `extra_content`) are dropped so another provider accepts the history.
    """
    clean = []
    for msg in messages:
        role = msg["role"]
        if role == "assistant":
            item = {"role": "assistant"}
            if msg.get("content") is not None:
                item["content"] = msg["content"]
            if msg.get("tool_calls"):
                item["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["function"]["name"],
                            "arguments": call["function"]["arguments"],
                        },
                    }
                    for call in msg["tool_calls"]
                ]
            clean.append(item)
        elif role == "tool":
            clean.append({"role": "tool", "tool_call_id": msg["tool_call_id"], "content": msg["content"]})
        else:
            clean.append(copy.deepcopy(msg))
    return clean


def retry_after_seconds(exc: Exception) -> int | None:
    """Seconds the server asked us to wait (Retry-After header), if it sent one."""
    response = getattr(exc, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return int(float(value)) if value is not None else None
    except ValueError:
        return None


def cooldown_for(exc: Exception, rate_limit_seconds: int) -> int:
    if isinstance(exc, openai.RateLimitError):
        # Per-minute limits recover quickly: trust the server's hint when it gives one.
        hint = retry_after_seconds(exc)
        if hint is not None:
            return min(max(hint + 1, 5), rate_limit_seconds)
        return rate_limit_seconds
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError)):
        return COOLDOWN_AUTH
    if isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return COOLDOWN_BAD_REQUEST
    return COOLDOWN_SERVER


class Agent:
    def __init__(self, settings: Settings, store: Store, client=None, providers: list[ProviderClient] | None = None):
        self.settings = settings
        self.store = store
        if providers is not None:
            self.providers = providers
        elif client is not None:
            self.providers = [ProviderClient(settings.llm_name, settings.llm_model, client, settings.llm_max_tokens)]
        else:
            self.providers = [
                ProviderClient(p.name, p.model, make_client(p, settings.proxy_url), p.max_tokens)
                for p in settings.providers
            ]
        self.skip_until: dict[str, float] = {}
        self.last_provider: str | None = None

    # ---------------------------------------------------------- providers
    async def _complete(self, messages: list[dict], produced_by: str | None):
        """Call the first available provider; fall back to the next on errors."""
        now = time.monotonic()
        candidates = [p for p in self.providers if self.skip_until.get(p.name, 0) <= now]
        if not candidates:  # everything is cooling down: try the one that frees up first
            candidates = sorted(self.providers, key=lambda p: self.skip_until.get(p.name, 0))

        last_error: Exception | None = None
        for provider in candidates:
            # Only the provider that wrote the tool calls may see its own extra fields.
            payload = messages if provider.name == produced_by else portable_messages(messages)
            options = {"max_tokens": provider.max_tokens} if provider.max_tokens else {}
            try:
                response = await provider.client.chat.completions.create(
                    model=provider.model, messages=payload, tools=TOOLS, **options
                )
            except openai.APIError as exc:
                last_error = exc
                wait = cooldown_for(exc, self.settings.provider_cooldown)
                self.skip_until[provider.name] = time.monotonic() + wait
                log.warning(
                    "provider %s failed (%s: %s), skipping it for %ss",
                    provider.name, type(exc).__name__, str(exc)[:200], wait,
                )
                continue
            self.skip_until.pop(provider.name, None)
            self.last_provider = provider.name
            return response, provider.name
        raise last_error  # every provider failed

    def status_text(self) -> str:
        now = time.monotonic()
        lines = []
        for p in self.providers:
            wait = self.skip_until.get(p.name, 0) - now
            state = f"در انتظار (حدود {int(wait // 60) + 1} دقیقه)" if wait > 0 else "آماده"
            lines.append(f"{p.name}: {p.model} ({state})")
        if self.last_provider:
            lines.append(f"آخرین جواب از: {self.last_provider}")
        return "\n".join(lines)

    # -------------------------------------------------------------- reply
    async def reply(self, chat_id: int, user_name: str, text: str) -> str:
        ctx = ToolContext(chat_id=chat_id, store=self.store, settings=self.settings)
        messages = [{"role": "system", "content": build_system_prompt(user_name, ctx)}]
        messages += self.store.history(chat_id, self.settings.history_limit)
        messages.append({"role": "user", "content": text})

        produced_by = None
        used_fallback = False
        for _ in range(self.settings.max_tool_steps):
            response, provider_name = await self._complete(messages, produced_by)
            used_fallback = used_fallback or provider_name != self.providers[0].name
            message = response.choices[0].message

            if not message.tool_calls:
                answer = (message.content or "").strip() or "جوابی برای این نداشتم، یه جور دیگه بپرس."
                # Only the plain conversation is remembered, not the tool traffic or the notice.
                self.store.add_message(chat_id, "user", text)
                self.store.add_message(chat_id, "assistant", answer)
                if used_fallback and self.settings.show_fallback_notice:
                    answer += f"\n\n(این جواب از مدل پشتیبان {provider_name} اومد)"
                return answer

            produced_by = provider_name
            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                log.info("tool call: %s %s", call.function.name, call.function.arguments)
                result = await run_tool(call.function.name, call.function.arguments, ctx)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.function.name,
                        "content": result,
                    }
                )

        return "برای این سؤال بیش از حد از ابزارها استفاده شد. سؤال رو ساده‌تر یا کوتاه‌تر بپرس."
