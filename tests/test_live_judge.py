"""The router's live judge: a sampled share of completed bios, rated after the
response is sent, charged to router_evals, with only scores kept."""

import logging

import pytest
from fastapi.testclient import TestClient

import app.infra.judge as infra_judge
import app.main as main
from app.core.config import Settings
from app.domain.ai_router import CompletionResult, ProviderError
from app.domain.budget import missing_guardrails
from app.domain.judge import EVAL_PRODUCT, RUBRICS
from app.infra.judge import sampled
from app.infra.observability import LangfuseTracer
from app.main import app, provider, settings, store

BIO = "I am an engineering student in Lagos, headed for a master's in Canada."
FACTS = {"role": "mentee", "origin": "Nigeria", "field_of_study": "Engineering"}
JUDGEMENT = {"faithful": 5, "voice": 4, "useful": 4, "overall": 4, "reason": "fine"}


class Client:
    """A Langfuse client that records what the tracer sends."""

    def __init__(self, broken_scores=False):
        self.scores, self.broken_scores = [], broken_scores

    def create_trace_id(self, *, seed):
        return f"trace-{seed}"

    def start_span(self, **kwargs):
        return Span()

    def get_trace_url(self, *, trace_id):
        return f"https://langfuse.example/trace/{trace_id}"

    def create_score(self, **kwargs):
        if self.broken_scores:
            raise RuntimeError("langfuse down")
        self.scores.append(kwargs)

    def flush(self):
        pass


class Span:
    def update(self, **kwargs):
        pass

    def end(self):
        pass

    def start_observation(self, **kwargs):
        return Span()


@pytest.fixture
def live(monkeypatch):
    """Rate 1, so every completed bio is judged, with a recording tracer and a
    provider that answers the bio and the judge apart by system prompt."""
    monkeypatch.setattr(settings, "allow_unauthenticated_development", True)
    monkeypatch.setattr(settings, "primary_model", "anthropic/writer")
    monkeypatch.setattr(settings, "fallback_model", "anthropic/judge")
    monkeypatch.setattr(infra_judge, "_LIVE_BUDGETS", {})
    monkeypatch.setattr(settings, "live_judge_sample_rate", 1.0)
    monkeypatch.setattr(settings, "live_judge_model", "anthropic/judge")
    monkeypatch.setattr(settings, "product_monthly_budgets", {EVAL_PRODUCT: 5.0})
    client = Client()
    monkeypatch.setattr(main, "tracer", LangfuseTracer(client))
    calls = []

    async def complete(*, task, source_data, model, max_tokens, system_prompt=None, **_):
        judging = system_prompt == RUBRICS[task].prompt
        calls.append(("judge" if judging else "write", model, source_data))
        output = JUDGEMENT if judging else {"text": BIO}
        return CompletionResult(
            output=output, input_tokens=100, output_tokens=50, estimated_cost_usd=0.001
        )

    monkeypatch.setattr(provider, "complete", complete)
    return client, calls


def post(key, task="bio_draft", source=None):
    return TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json={
            "product_id": "edufurther_platform",
            "feature_id": "profile",
            "task": task,
            "taskrelation_id": "profile-1",
            "idempotency_key": key,
            "source_data": source or FACTS,
        },
        headers={"Idempotency-Key": key},
    )


def test_a_sampled_bio_is_judged_and_only_its_scores_are_kept(live):
    client, calls = live
    response = post("live-judged")
    assert response.status_code == 200 and response.json()["output"] == {"text": BIO}
    judged = [c for c in calls if c[0] == "judge"]
    assert len(judged) == 1
    assert judged[0][1] == "anthropic/judge"
    assert judged[0][2] == {"facts": FACTS, "bio": BIO}
    names = {s["name"] for s in client.scores}
    assert names == {"judge_faithful", "judge_voice", "judge_useful", "judge_overall"}
    for score in client.scores:
        assert score["data_type"] == "NUMERIC" and 0 <= score["value"] <= 1
        assert score["trace_id"].startswith("trace-")
        assert score["metadata"] == {
            "judge": "bio_draft_judge-v1",
            "judge_model": "anthropic/judge",
        }
        # Nothing of the person's text or facts reaches Langfuse.
        assert BIO not in repr(score) and "Nigeria" not in repr(score)


def test_the_judge_never_changes_the_response(live, monkeypatch):
    judged = post("live-same-a").json()
    monkeypatch.setattr(settings, "live_judge_sample_rate", 0.0)
    unjudged = post("live-same-b").json()
    for field in ("request_id", "trace_reference"):
        judged.pop(field), unjudged.pop(field)
    assert judged == unjudged


def test_rate_zero_judges_nothing(live, monkeypatch):
    client, calls = live
    monkeypatch.setattr(settings, "live_judge_sample_rate", 0.0)
    assert post("live-off").json()["status"] == "completed"
    assert [c[0] for c in calls] == ["write"] and client.scores == []


def test_judge_spend_is_charged_to_router_evals_never_the_platform(live):
    import asyncio
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    before = asyncio.run(store.spend("edufurther_platform", "bio_draft", now))
    evals_before = asyncio.run(store.spend(EVAL_PRODUCT, "bio_draft", now))
    post("live-charged")
    after = asyncio.run(store.spend("edufurther_platform", "bio_draft", now))
    evals_after = asyncio.run(store.spend(EVAL_PRODUCT, "bio_draft", now))
    assert after.task_day - before.task_day == pytest.approx(0.001)  # the bio only
    assert evals_after.task_day - evals_before.task_day == pytest.approx(0.001)  # the judge


def test_no_judge_call_once_the_eval_cap_is_reached(live, monkeypatch, caplog):
    client, calls = live
    monkeypatch.setattr(settings, "product_monthly_budgets", {EVAL_PRODUCT: 0.0})
    with caplog.at_level(logging.INFO):
        assert post("live-capped").json()["status"] == "completed"
    assert [c[0] for c in calls] == ["write"] and client.scores == []
    assert "live judge skipped" in caplog.text


def test_only_completed_bios_with_a_trace_are_judged(live, monkeypatch):
    client, calls = live
    monkeypatch.setattr(main, "tracer", LangfuseTracer(None))  # no Langfuse, no trace
    post("live-untraced")
    assert [c[0] for c in calls] == ["write"]

    calls.clear()
    monkeypatch.setattr(main, "tracer", LangfuseTracer(client))

    async def unusable(*, task, source_data, model, max_tokens, system_prompt=None, **_):
        calls.append(("write", model, source_data))
        return CompletionResult(output={"text": ""}, input_tokens=1, output_tokens=1)

    monkeypatch.setattr(provider, "complete", unusable)
    assert post("live-review").json()["status"] != "completed"
    # Both routed models tried to write; neither answer was judged.
    assert {c[0] for c in calls} == {"write"} and client.scores == []


def test_a_task_without_a_rubric_is_never_judged(live, monkeypatch):
    client, calls = live
    monkeypatch.setattr(settings, "allow_unauthenticated_development", True)

    async def extraction(*, task, source_data, model, max_tokens, **_):
        calls.append(("write", model, source_data))
        return {"candidate": {}, "evidence": []}

    monkeypatch.setattr(provider, "complete", extraction)
    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json={
            "product_id": "scholarship_finder",
            "feature_id": "extract",
            "task": "scholarship_extraction",
            "taskrelation_id": "job-1",
            "idempotency_key": "live-no-rubric",
            "source_data": {"excerpt": "deadline"},
        },
        headers={"Idempotency-Key": "live-no-rubric"},
    )
    assert response.status_code == 200
    assert [c[0] for c in calls] == ["write"] and client.scores == []


@pytest.mark.parametrize(
    "failure", [RuntimeError("boom " + BIO), ProviderError("provider_transient", retryable=False)]
)
def test_a_judge_failure_is_logged_by_type_only_and_the_bio_still_returns(
    live, monkeypatch, caplog, failure
):
    client, _ = live

    async def complete(*, task, source_data, model, max_tokens, system_prompt=None, **_):
        if system_prompt == RUBRICS[task].prompt:
            raise failure
        return CompletionResult(output={"text": BIO}, input_tokens=1, output_tokens=1)

    monkeypatch.setattr(provider, "complete", complete)
    with caplog.at_level(logging.INFO):
        response = post(f"live-fails-{type(failure).__name__}")
    assert response.status_code == 200 and response.json()["output"] == {"text": BIO}
    assert client.scores == []
    assert BIO not in caplog.text and "Nigeria" not in caplog.text


def test_a_langfuse_score_failure_never_raises(live, monkeypatch):
    monkeypatch.setattr(main, "tracer", LangfuseTracer(Client(broken_scores=True)))
    assert post("live-score-down").json()["status"] == "completed"


def test_sampling_is_off_at_zero_total_at_one_and_close_to_the_rate():
    ids = [f"req_{n}" for n in range(20_000)]
    assert not any(sampled(i, 0.0) for i in ids)
    assert all(sampled(i, 1.0) for i in ids)
    share = sum(sampled(i, 0.05) for i in ids) / len(ids)
    assert 0.045 < share < 0.055


def test_a_sample_rate_needs_a_judge_model():
    with pytest.raises(ValueError, match="LIVE_JUDGE_MODEL"):
        Settings(live_judge_sample_rate=0.05, live_judge_model="")
    with pytest.raises(ValueError):
        Settings(live_judge_sample_rate=1.5, live_judge_model="anthropic/judge")
    assert Settings(live_judge_sample_rate=0.05, live_judge_model="anthropic/judge")


def test_production_needs_the_eval_caps_when_the_live_judge_is_on():
    # model_copy replaces fields outright; Settings(...) would merge dicts with
    # the environment's.
    base = settings.model_copy(
        update={
            "router_monthly_budget_usd": 50.0,
            "service_callers": {},
            "product_monthly_budgets": {},
            "product_task_budgets": {},
            "live_judge_model": "anthropic/judge",
        }
    )
    assert missing_guardrails(base.model_copy(update={"live_judge_sample_rate": 0.0})) == []
    on = base.model_copy(update={"live_judge_sample_rate": 0.05})
    assert missing_guardrails(on) == [
        f"PRODUCT_MONTHLY_BUDGETS[{EVAL_PRODUCT}]",
        f"PRODUCT_TASK_BUDGETS[{EVAL_PRODUCT}:bio_draft]",
        f"PRODUCT_TASK_BUDGETS[{EVAL_PRODUCT}:bio_improve]",
    ]
    capped = on.model_copy(
        update={
            "product_monthly_budgets": {EVAL_PRODUCT: 5.0},
            "product_task_budgets": {
                f"{EVAL_PRODUCT}:bio_draft": 1.0,
                f"{EVAL_PRODUCT}:bio_improve": 1.0,
            },
        }
    )
    assert missing_guardrails(capped) == []


def test_a_judge_model_off_the_route_is_refused(live, monkeypatch):
    client, calls = live
    monkeypatch.setattr(settings, "fallback_model", "")  # judge no longer routed
    assert main.unrouted_live_judge() == ["bio_draft", "bio_improve"]
    assert post("live-unrouted").json()["status"] == "completed"
    assert [c[0] for c in calls] == ["write"] and client.scores == []
    monkeypatch.setattr(settings, "fallback_model", "anthropic/judge")
    assert main.unrouted_live_judge() == []
    monkeypatch.setattr(settings, "live_judge_sample_rate", 0.0)
    monkeypatch.setattr(settings, "fallback_model", "")
    assert main.unrouted_live_judge() == []  # off, nothing to check


def test_the_sample_never_uses_the_callers_request_id(live, monkeypatch):
    seen = []
    monkeypatch.setattr(main, "sampled", lambda request_id, rate: seen.append(request_id))
    TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json={
            "product_id": "edufurther_platform",
            "feature_id": "profile",
            "task": "bio_draft",
            "taskrelation_id": "profile-1",
            "idempotency_key": "live-chosen-id",
            "source_data": FACTS,
        },
        headers={"Idempotency-Key": "live-chosen-id", "X-Request-ID": "caller-chosen"},
    )
    assert len(seen) == 1 and seen[0] != "caller-chosen" and len(seen[0]) == 32


def test_spend_that_could_not_be_saved_stops_later_live_judging(live, monkeypatch, caplog):
    client, calls = live
    record_usage = store.record_usage

    async def broken(*args, **kwargs):
        raise RuntimeError("store down")

    async def judge_usage(usage, *args, **kwargs):
        # Only the judge's usage row fails; the member's bio is recorded.
        if usage["product_id"] == EVAL_PRODUCT:
            return await broken()
        return await record_usage(usage, *args, **kwargs)

    monkeypatch.setattr(store, "record_usage", judge_usage)
    with caplog.at_level(logging.INFO):
        post("live-unsaved-1")
    assert "spend_not_saved" in caplog.text
    monkeypatch.setattr(store, "record_usage", record_usage)  # the store is back
    calls.clear()
    post("live-unsaved-2")
    assert [c[0] for c in calls] == ["write"]  # no further judge call this process
    assert client.scores == []
