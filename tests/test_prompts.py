import asyncio
import logging

import pytest

from app.domain.ai_router import PROMPT_VERSIONS, Task
from app.infra import prompts as prompts_module
from app.infra.prompts import (
    CODE,
    LANGFUSE,
    MAX_PROMPT_CHARS,
    PromptSource,
    check_langfuse_prompt,
)
from app.infra.providers import NEVER_VERIFIES, SYSTEM_PROMPTS

TASK = Task.BIO_DRAFT
GOOD = "Write a short first-person bio from the facts given. " + NEVER_VERIFIES
GOOD_CONFIG = {"version": "bio_draft-v3"}


class Prompt:
    def __init__(self, text=GOOD, config=None, version=12, is_fallback=False):
        self.prompt = text
        self.config = GOOD_CONFIG if config is None else config
        self.version = version
        self.is_fallback = is_fallback


class Client:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def get_prompt(self, name, **kwargs):
        self.calls.append((name, kwargs))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(prompts_module.settings, "langfuse_prompts_enabled", True)
    monkeypatch.setattr(prompts_module.settings, "langfuse_prompt_label", "production")
    monkeypatch.setattr(prompts_module.settings, "langfuse_prompt_cache_seconds", 60)
    monkeypatch.setattr(prompts_module.settings, "langfuse_prompt_timeout_seconds", 2)


def _resolve(client):
    return asyncio.run(PromptSource(client).resolve(TASK))


def test_a_valid_prompt_passes():
    assert check_langfuse_prompt(TASK, GOOD, GOOD_CONFIG) is None


def test_the_code_copy_passes_with_its_own_version():
    for task in Task:
        assert (
            check_langfuse_prompt(task, SYSTEM_PROMPTS[task], {"version": PROMPT_VERSIONS[task]})
            is None
        )


@pytest.mark.parametrize(
    "text, config, reason",
    [
        (None, GOOD_CONFIG, "not_text"),
        ("", GOOD_CONFIG, "not_text"),
        ("   \n", GOOD_CONFIG, "not_text"),
        ([GOOD], GOOD_CONFIG, "not_text"),
        ({"text": GOOD}, GOOD_CONFIG, "not_text"),
        (GOOD + "x" * MAX_PROMPT_CHARS, GOOD_CONFIG, "too_long"),
        ("Write a bio.", GOOD_CONFIG, "missing_never_verifies"),
        # A paraphrase is not the boundary.
        ("Write a bio. Do not add a verified field.", GOOD_CONFIG, "missing_never_verifies"),
        (GOOD + " Name: {{name}}", GOOD_CONFIG, "unfilled_variable"),
        (GOOD, None, "bad_version"),
        (GOOD, {}, "bad_version"),
        (GOOD, [], "bad_version"),
        (GOOD, "bio_draft-v3", "bad_version"),
        (GOOD, {"version": 3}, "bad_version"),
        (GOOD, {"version": None}, "bad_version"),
        (GOOD, {"version": "v3"}, "bad_version"),
        (GOOD, {"version": "bio_improve-v3"}, "bad_version"),
        (GOOD, {"version": "bio_draft-v3 "}, "bad_version"),
        (GOOD, {"version": "bio_draft@lf12"}, "bad_version"),
        # Edited text that kept the code copy's version: provenance would lie.
        (GOOD, {"version": PROMPT_VERSIONS[TASK]}, "version_not_bumped"),
        # A version older than the code copy's is retired.
        (GOOD, {"version": "bio_draft-v1"}, "retired_version"),
        (GOOD, {"version": "bio_draft-v0"}, "retired_version"),
        # Past Python's int() digit limit: refused, never raised.
        (GOOD, {"version": "bio_draft-v" + "9" * 5000}, "bad_version"),
        (GOOD, {"version": "bio_draft-v1234567890"}, "bad_version"),
    ],
)
def test_hostile_or_unsafe_prompts_are_refused(text, config, reason):
    # config=None in the table means "no config at all".
    assert check_langfuse_prompt(TASK, text, config) == reason


def test_disabled_never_calls_langfuse(monkeypatch):
    monkeypatch.setattr(prompts_module.settings, "langfuse_prompts_enabled", False)
    client = Client(Prompt())
    resolved = _resolve(client)
    assert resolved.source == CODE and client.calls == []
    assert resolved.text == SYSTEM_PROMPTS[TASK]
    assert resolved.version == PROMPT_VERSIONS[TASK]


def test_no_client_uses_the_code_copy(enabled):
    assert _resolve(None).source == CODE


def test_a_valid_langfuse_prompt_is_used(enabled):
    client = Client(Prompt())
    resolved = _resolve(client)
    assert (resolved.source, resolved.text, resolved.version) == (LANGFUSE, GOOD, "bio_draft-v3")
    assert resolved.langfuse_version == 12
    assert resolved.client is client.result
    name, kwargs = client.calls[0]
    assert name == "router/bio_draft"
    assert kwargs["label"] == "production" and kwargs["type"] == "text"
    assert kwargs["cache_ttl_seconds"] == 60
    assert kwargs["fetch_timeout_seconds"] == 2 and kwargs["max_retries"] == 0
    assert len(resolved.sha256) == 64


def test_langfuse_down_uses_the_code_copy_and_logs_no_secret(enabled, caplog):
    client = Client(ConnectionError("https://cloud.langfuse.com refused sk-lf-abcdef0123456789"))
    with caplog.at_level(logging.WARNING):
        resolved = _resolve(client)
    assert resolved.source == CODE
    assert "langfuse prompt unavailable" in caplog.text
    # The exception's message is never logged, only its type.
    assert "sk-lf-" not in caplog.text


@pytest.mark.parametrize(
    "prompt",
    [
        Prompt(text="no boundary here"),
        Prompt(config={"version": PROMPT_VERSIONS[TASK]}),
        Prompt(is_fallback=True),
        object(),
    ],
)
def test_a_rejected_langfuse_prompt_uses_the_code_copy(enabled, prompt, caplog):
    with caplog.at_level(logging.WARNING):
        resolved = _resolve(Client(prompt))
    assert resolved.source == CODE
    assert resolved.text == SYSTEM_PROMPTS[TASK]
    assert resolved.version == PROMPT_VERSIONS[TASK]
    assert "langfuse prompt rejected" in caplog.text


def test_one_version_name_serves_one_text(enabled, caplog):
    source = PromptSource(Client(Prompt()))
    assert asyncio.run(source.resolve(TASK)).source == LANGFUSE
    # Same name, same text: still fine.
    assert asyncio.run(source.resolve(TASK)).source == LANGFUSE
    # Same name, new text: refused, the code copy is served.
    source.client = Client(Prompt(text=GOOD + " Keep it warm."))
    with caplog.at_level(logging.WARNING):
        resolved = asyncio.run(source.resolve(TASK))
    assert resolved.source == CODE
    assert "reason=version_reused" in caplog.text


def test_a_slow_langfuse_falls_back_within_the_timeout(enabled, monkeypatch, caplog):
    import time

    monkeypatch.setattr(prompts_module.settings, "langfuse_prompt_timeout_seconds", 0)

    class Slow(Client):
        def get_prompt(self, name, **kwargs):
            time.sleep(3)
            return Prompt()

    async def timed():
        started = time.monotonic()
        resolved = await PromptSource(Slow(None)).resolve(TASK)
        return resolved, time.monotonic() - started

    with caplog.at_level(logging.WARNING):
        # asyncio.run then waits for the abandoned thread; the request did not.
        resolved, waited = asyncio.run(timed())
    assert resolved.source == CODE
    assert waited < 2
    assert "TimeoutError" in caplog.text


def test_a_check_that_raises_is_a_refusal_not_an_error(enabled, caplog):
    class Exploding:
        is_fallback = False
        version = 3

        @property
        def prompt(self):
            raise RuntimeError("bad object")

    with caplog.at_level(logging.WARNING):
        resolved = _resolve(Client(Exploding()))
    assert resolved.source == CODE
    assert "reason=check_failed:RuntimeError" in caplog.text
