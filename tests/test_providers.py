import asyncio
import sys
from types import SimpleNamespace

import pytest

from app.domain.ai_router import ProviderError, Task
from app.infra.providers import LiteLLMProvider


class RateLimitError(Exception):
    pass


class ServiceUnavailableError(Exception):
    pass


@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        (TimeoutError("timed out"), True),
        (RateLimitError("rate limited"), True),
        (ServiceUnavailableError("unavailable"), True),
        (ValueError("invalid response"), False),
    ],
)
def test_litellm_provider_classifies_transport_failures(monkeypatch, error, retryable):
    async def acompletion(**kwargs):
        raise error

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=acompletion))
    with pytest.raises(ProviderError) as caught:
        asyncio.run(
            LiteLLMProvider().complete(
                task=Task.SCHOLARSHIP_EXTRACTION,
                source_data={"excerpt": "bounded"},
                model="openai/test",
                max_tokens=100,
            )
        )
    assert caught.value.retryable is retryable


def test_match_explanation_prompt_does_not_attribute_internal_evidence_to_profile(monkeypatch):
    captured = {}

    async def acompletion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"explanation":"ok","evidence":[]}')
                )
            ],
            usage=None,
            _hidden_params={},
        )

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=acompletion))
    asyncio.run(
        LiteLLMProvider().complete(
            task=Task.MATCH_EXPLANATION,
            source_data={
                "profile": {"program_level": "masters", "country": "Ghana"},
                "scholarship": {"last_verified_at": "2026-08-01T00:00:00Z"},
            },
            model="openai/test",
            max_tokens=100,
        )
    )

    prompt = captured["messages"][0]["content"]
    assert "Only describe facts about the person's profile" in prompt
    assert "Do not mention scholarship evidence freshness, verification recency" in prompt


@pytest.mark.parametrize(
    ("content", "finish_reason", "category"),
    [
        ("not json at all", "stop", "provider_output_invalid"),
        ("", "stop", "provider_output_empty"),
        ('{"cut": "off', "length", "provider_output_truncated"),
    ],
)
def test_an_unusable_reply_carries_what_it_was_billed(
    monkeypatch, content, finish_reason, category
):
    async def acompletion(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content), finish_reason=finish_reason
                )
            ],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=100),
            _hidden_params={"response_cost": 0.002},
        )

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=acompletion))
    with pytest.raises(ProviderError) as caught:
        asyncio.run(
            LiteLLMProvider().complete(
                task=Task.SCHOLARSHIP_EXTRACTION,
                source_data={"excerpt": "bounded"},
                model="openai/test",
                max_tokens=100,
            )
        )
    assert caught.value.category == category
    billed = caught.value.billed
    assert billed is not None
    assert (billed.input_tokens, billed.output_tokens, billed.estimated_cost_usd) == (
        120,
        100,
        0.002,
    )


def test_a_transport_failure_carries_no_bill(monkeypatch):
    async def acompletion(**kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=acompletion))
    with pytest.raises(ProviderError) as caught:
        asyncio.run(
            LiteLLMProvider().complete(
                task=Task.SCHOLARSHIP_EXTRACTION,
                source_data={"excerpt": "bounded"},
                model="openai/test",
                max_tokens=100,
            )
        )
    assert caught.value.billed is None
