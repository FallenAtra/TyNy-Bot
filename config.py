"""Settings loaded from environment variables (.env file)."""
import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

MAX_FALLBACKS = 9


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible LLM endpoint."""

    name: str
    api_key: str
    base_url: str
    model: str
    max_tokens: int | None = None  # cap on the length of one answer (some free tiers need it)


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    allowed_user_ids: frozenset
    timezone: str
    proxy_url: str | None
    history_limit: int
    max_tool_steps: int
    db_path: str
    llm_name: str = "primary"
    fallbacks: tuple = ()  # tuple[Provider, ...], tried in order when the primary fails
    provider_cooldown: int = 900  # seconds to skip a provider after a rate limit
    show_fallback_notice: bool = True
    llm_max_tokens: int | None = None

    @property
    def providers(self) -> list[Provider]:
        primary = Provider(self.llm_name, self.llm_api_key, self.llm_base_url, self.llm_model, self.llm_max_tokens)
        return [primary, *self.fallbacks]


def _parse_ids(value: str) -> frozenset:
    ids = set()
    for part in value.replace(" ", "").split(","):
        if part:
            ids.add(int(part))
    return frozenset(ids)


def _optional_int(name: str) -> int | None:
    value = os.getenv(name, "").strip()
    return int(value) if value else None


def _load_fallbacks() -> tuple:
    """Read LLM_FALLBACK_1_*, LLM_FALLBACK_2_* ... from the environment."""
    providers = []
    for n in range(1, MAX_FALLBACKS + 1):
        prefix = f"LLM_FALLBACK_{n}_"
        api_key = os.getenv(prefix + "API_KEY", "").strip()
        if not api_key:
            continue
        base_url = os.getenv(prefix + "BASE_URL", "").strip()
        model = os.getenv(prefix + "MODEL", "").strip()
        if not base_url or not model:
            raise SystemExit(f"{prefix}API_KEY is set, so {prefix}BASE_URL and {prefix}MODEL are required.")
        name = os.getenv(prefix + "NAME", "").strip() or f"fallback{n}"
        providers.append(Provider(name, api_key, base_url, model, _optional_int(prefix + "MAX_TOKENS")))
    return tuple(providers)


def load_settings() -> Settings:
    token = os.getenv("TELEGRAM_TOKEN", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()

    missing = [name for name, value in (("TELEGRAM_TOKEN", token), ("LLM_API_KEY", api_key)) if not value]
    if missing:
        raise SystemExit("Missing values in .env: " + ", ".join(missing))

    allowed = _parse_ids(os.getenv("ALLOWED_USER_IDS", ""))
    if not allowed:
        logging.warning(
            "ALLOWED_USER_IDS is empty: the bot will only answer /id until you add your Telegram user id."
        )

    return Settings(
        telegram_token=token,
        llm_api_key=api_key,
        llm_base_url=os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/").strip(),
        llm_model=os.getenv("LLM_MODEL", "gemini-3.8-flash").strip(),
        allowed_user_ids=allowed,
        timezone=os.getenv("TIMEZONE", "Asia/Tehran").strip(),
        proxy_url=os.getenv("PROXY_URL", "").strip() or None,
        history_limit=int(os.getenv("HISTORY_LIMIT", "24")),
        max_tool_steps=int(os.getenv("MAX_TOOL_STEPS", "5")),
        db_path=os.getenv("DB_PATH", "agent.db").strip(),
        llm_name=os.getenv("LLM_NAME", "primary").strip() or "primary",
        fallbacks=_load_fallbacks(),
        provider_cooldown=int(os.getenv("PROVIDER_COOLDOWN_SECONDS", "900")),
        show_fallback_notice=os.getenv("SHOW_FALLBACK_NOTICE", "1").strip() not in ("0", "false", "no"),
        llm_max_tokens=_optional_int("LLM_MAX_TOKENS"),
    )
