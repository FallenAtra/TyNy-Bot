"""Offline tests for switching between LLM providers."""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import openai
import pytest

import config
from agent import Agent, ProviderClient, build_system_prompt, portable_messages
from store import Store
from tools import ToolContext
from test_agent import Msg, make_settings, tool_call


def api_error(cls, status):
    request = httpx.Request("POST", "http://test")
    response = httpx.Response(status, request=request)
    return cls("error", response=response, body=None)


class ScriptedLLM:
    """Each call pops the next item: an Exception is raised, anything else is returned."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=item)])


def make_agent(tmp_path, primary, backup):
    settings = make_settings(tmp_path)
    store = Store(settings.db_path)
    agent = Agent(
        settings,
        store,
        providers=[ProviderClient("primary", "p-model", primary), ProviderClient("groq", "q-model", backup)],
    )
    return agent, store


def test_fallback_receives_same_system_prompt(tmp_path):
    primary = ScriptedLLM([api_error(openai.RateLimitError, 429)])
    backup = ScriptedLLM([Msg(content="from Groq")])
    agent, store = make_agent(tmp_path, primary, backup)
    prompt = build_system_prompt("Ali", ToolContext(chat_id=1, store=store, settings=agent.settings))
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": "hi"}]

    asyncio.run(agent._complete(messages, produced_by=None))

    assert next(m["content"] for m in backup.calls[0]["messages"] if m["role"] == "system") == prompt


def test_falls_back_on_rate_limit_and_skips_primary_afterwards(tmp_path):
    primary = ScriptedLLM([api_error(openai.RateLimitError, 429)])
    backup = ScriptedLLM([Msg(content="from backup"), Msg(content="again backup")])
    agent, store = make_agent(tmp_path, primary, backup)

    first = asyncio.run(agent.reply(1, "Ali", "hi"))
    assert first.startswith("from backup") and "groq" in first  # notice mentions the backup model
    assert backup.calls[0]["model"] == "q-model"

    second = asyncio.run(agent.reply(1, "Ali", "hi again"))
    assert second.startswith("again backup")
    assert len(primary.calls) == 1  # primary is skipped while it cools down

    # the notice is not stored in the memory
    assert store.history(1, 10)[1]["content"] == "from backup"


def test_primary_is_tried_again_after_cooldown(tmp_path):
    primary = ScriptedLLM([api_error(openai.RateLimitError, 429), Msg(content="primary is back")])
    backup = ScriptedLLM([Msg(content="from backup")])
    agent, _ = make_agent(tmp_path, primary, backup)

    asyncio.run(agent.reply(1, "Ali", "one"))
    agent.skip_until["primary"] = 0  # cooldown is over
    answer = asyncio.run(agent.reply(1, "Ali", "two"))

    assert answer == "primary is back"  # no notice for the primary model


def test_switching_mid_turn_drops_provider_specific_fields(tmp_path):
    call = tool_call("c1", "calculator", {"expression": "2+2"})
    primary_msg = Msg(tool_calls=[call])
    original_dump = primary_msg.model_dump
    primary_msg.model_dump = lambda exclude_none=True: {**original_dump(), "extra_content": {"google": {"thought_signature": "x"}}}

    primary = ScriptedLLM([primary_msg, api_error(openai.RateLimitError, 429)])
    backup = ScriptedLLM([Msg(content="four")])
    agent, _ = make_agent(tmp_path, primary, backup)

    answer = asyncio.run(agent.reply(1, "Ali", "2+2?"))
    assert answer.startswith("four")

    sent = backup.calls[0]["messages"]
    assistant = [m for m in sent if m["role"] == "assistant"][0]
    tool = [m for m in sent if m["role"] == "tool"][0]
    assert "extra_content" not in assistant
    assert set(tool) == {"role", "tool_call_id", "content"}


def test_provider_keeps_its_own_fields_when_it_continues_the_turn(tmp_path):
    call = tool_call("c1", "calculator", {"expression": "2+2"})
    primary_msg = Msg(tool_calls=[call])
    original_dump = primary_msg.model_dump
    primary_msg.model_dump = lambda exclude_none=True: {**original_dump(), "extra_content": {"google": {"thought_signature": "x"}}}

    primary = ScriptedLLM([primary_msg, Msg(content="four")])
    backup = ScriptedLLM([])
    agent, _ = make_agent(tmp_path, primary, backup)

    assert asyncio.run(agent.reply(1, "Ali", "2+2?")) == "four"
    assistant = [m for m in primary.calls[1]["messages"] if m["role"] == "assistant"][0]
    assert "extra_content" in assistant  # Provider-specific fields are preserved.
    assert backup.calls == []


def test_all_providers_failing_raises(tmp_path):
    primary = ScriptedLLM([api_error(openai.RateLimitError, 429)])
    backup = ScriptedLLM([api_error(openai.InternalServerError, 500)])
    agent, store = make_agent(tmp_path, primary, backup)

    with pytest.raises(openai.APIError):
        asyncio.run(agent.reply(1, "Ali", "hi"))
    assert store.history(1, 10) == []


def test_bad_key_gets_long_cooldown(tmp_path):
    primary = ScriptedLLM([api_error(openai.AuthenticationError, 401)])
    backup = ScriptedLLM([Msg(content="ok")])
    agent, _ = make_agent(tmp_path, primary, backup)
    asyncio.run(agent.reply(1, "Ali", "hi"))
    assert agent.skip_until["primary"] > __import__("time").monotonic() + 3000


def test_token_limit_is_not_sent_to_any_provider(tmp_path):
    primary = ScriptedLLM([Msg(content="a")])
    backup = ScriptedLLM([Msg(content="b")])
    settings = make_settings(tmp_path)
    agent = Agent(
        settings,
        Store(settings.db_path),
        providers=[ProviderClient("primary", "p", primary), ProviderClient("groq", "q", backup)],
    )
    asyncio.run(agent.reply(1, "Ali", "hi"))

    agent.providers = [ProviderClient("groq", "q", backup)]
    asyncio.run(agent.reply(1, "Ali", "hi"))
    assert all("max_tokens" not in call for call in primary.calls + backup.calls)


def test_retry_after_header_shortens_the_cooldown(tmp_path):
    error = api_error(openai.RateLimitError, 429)
    error.response.headers["retry-after"] = "20"
    primary = ScriptedLLM([error])
    backup = ScriptedLLM([Msg(content="ok")])
    agent, _ = make_agent(tmp_path, primary, backup)

    asyncio.run(agent.reply(1, "Ali", "hi"))
    remaining = agent.skip_until["primary"] - __import__("time").monotonic()
    assert 15 < remaining <= 21  # about 20 seconds, not the 15 minute default

    plain = api_error(openai.RateLimitError, 429)  # no hint: default cooldown
    from agent import cooldown_for
    assert cooldown_for(plain, 900) == 900


def test_status_text(tmp_path):
    primary = ScriptedLLM([api_error(openai.RateLimitError, 429)])
    backup = ScriptedLLM([Msg(content="ok")])
    agent, _ = make_agent(tmp_path, primary, backup)
    asyncio.run(agent.reply(1, "Ali", "hi"))
    text = agent.status_text()
    assert "primary" in text and "groq" in text and "آخرین جواب از: groq" in text


def test_settings_default_to_groq(monkeypatch):
    monkeypatch.setenv("TELEGRAM_TOKEN", "test-token")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("ALLOWED_USER_IDS", "1")
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_NAME"):
        monkeypatch.delenv(name, raising=False)
    for number in range(1, config.MAX_FALLBACKS + 1):
        monkeypatch.delenv(f"LLM_FALLBACK_{number}_API_KEY", raising=False)

    settings = config.load_settings()

    assert settings.llm_base_url == "https://api.groq.com/openai/v1"
    assert settings.llm_model == "qwen/qwen3.8-27b"
    assert settings.providers[0].name == "groq"


def test_fallbacks_are_read_from_env(monkeypatch):
    for key in list(__import__("os").environ):
        if key.startswith("LLM_FALLBACK_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("LLM_FALLBACK_1_NAME", "groq")
    monkeypatch.setenv("LLM_FALLBACK_1_API_KEY", "k1")
    monkeypatch.setenv("LLM_FALLBACK_1_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_FALLBACK_1_MODEL", "qwen/qwen3.8-27b")
    monkeypatch.setenv("LLM_FALLBACK_3_API_KEY", "k3")
    monkeypatch.setenv("LLM_FALLBACK_3_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_FALLBACK_3_MODEL", "qwen/qwen3.8-27b:free")

    providers = config._load_fallbacks()
    assert [p.name for p in providers] == ["groq", "fallback3"]
    assert providers[0].model == "qwen/qwen3.8-27b"

    monkeypatch.setenv("LLM_FALLBACK_2_API_KEY", "k2")  # base url and model are missing
    with pytest.raises(SystemExit):
        config._load_fallbacks()
