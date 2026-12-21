import json
import logging
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient
from langfuse_fakes import FakeLangfuse, FakeSpan

from app.core.config import ServiceCaller, TaskRoutingPolicy
from app.domain.ai_router import CompletionResult, ProviderError, Task
from app.infra.observability import LangfuseTracer
from app.main import app, provider, settings, store


@pytest.fixture(autouse=True)
def allow_unauthenticated_development(monkeypatch):
    monkeypatch.setattr(settings, "allow_unauthenticated_development", True)


def request(key="k1"):
    return {
        "product_id": "scholarship_finder",
        "feature_id": "extract",
        "task": "scholarship_extraction",
        "taskrelation_id": "job-1",
        "idempotency_key": key,
        "source_data": {"excerpt": "deadline"},
    }


def test_health_and_contract():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    response = client.post(
        "/api/v1/internal/ai/execute", json=request(), headers={"Idempotency-Key": "k1"}
    )
    assert response.status_code == 200
    assert set(response.json()) == {
        "request_id",
        "status",
        "output",
        "model_policy_version",
        "trace_reference",
        "prompt_version",
        "model",
    }


def test_correlation_id_is_accepted_as_taskrelation_id_alias():
    client = TestClient(app)
    body = request("correlation-alias")
    body["correlation_id"] = body.pop("taskrelation_id")

    response = client.post(
        "/api/v1/internal/ai/execute",
        json=body,
        headers={"Idempotency-Key": "correlation-alias"},
    )

    assert response.status_code == 200


def test_execute_documents_bearer_authentication_in_openapi():
    schema = TestClient(app).get("/openapi.json").json()

    assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    assert schema["paths"]["/api/v1/internal/ai/execute"]["post"]["security"] == [
        {"HTTPBearer": []}
    ]


def test_production_requires_authentication(monkeypatch):
    monkeypatch.setattr(settings, "environment", "production")

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=request("production-auth-required"),
        headers={"Idempotency-Key": "production-auth-required"},
    )

    assert response.status_code == 401


def test_unknown_task_denied():
    client = TestClient(app)
    body = request("k2") | {"task": "arbitrary_prompt"}
    response = client.post(
        "/api/v1/internal/ai/execute", json=body, headers={"Idempotency-Key": "k2"}
    )
    assert response.status_code == 422


def test_idempotency_mismatch():
    client = TestClient(app)
    response = client.post(
        "/api/v1/internal/ai/execute", json=request("k3"), headers={"Idempotency-Key": "other"}
    )
    assert response.status_code == 400


def test_retryable_provider_error_uses_all_ordered_models(monkeypatch):
    calls = []

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        calls.append(model)
        if model == "openai/primary":
            raise ProviderError("provider_transient", retryable=True)
        return {"candidate": {}, "evidence": []}

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(
        settings,
        "routing_policy",
        {"scholarship_extraction": {"models": ["openai/primary", "anthropic/secondary"]}},
    )
    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=request("fallback-ordered"),
        headers={"Idempotency-Key": "fallback-ordered"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert calls == ["openai/primary", "anthropic/secondary"]


def test_permanent_provider_error_still_tries_next_model(monkeypatch):
    calls = []

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        calls.append(model)
        raise ProviderError("provider_error", retryable=False)

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "routing_policy", {})
    monkeypatch.setattr(settings, "primary_model", "openai/primary")
    monkeypatch.setattr(settings, "fallback_model", "anthropic/fallback")
    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=request("fallback-permanent"),
        headers={"Idempotency-Key": "fallback-permanent"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "provider_unavailable"
    assert calls == ["openai/primary", "anthropic/fallback"]


def test_retryable_errors_exhaust_ordered_models(monkeypatch):
    calls = []

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        calls.append(model)
        raise ProviderError("provider_transient", retryable=True)

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(
        settings,
        "routing_policy",
        {"scholarship_extraction": {"models": ["one/model", "two/model"]}},
    )
    monkeypatch.setattr(settings, "fallback_model", "three/model")
    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=request("fallback-exhausted"),
        headers={"Idempotency-Key": "fallback-exhausted"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "provider_unavailable"
    assert calls == ["one/model", "two/model", "three/model"]


def test_routing_policy_rejects_invalid_model_ids():
    with pytest.raises(ValueError):
        TaskRoutingPolicy(models=["openai/model", "not-provider-qualified"])


def test_routing_policy_rejects_duplicate_models():
    with pytest.raises(ValueError):
        TaskRoutingPolicy(models=["openai/model", "openai/model"])


def test_langfuse_tracer_sends_metadata_without_payloads():
    client = FakeLangfuse()
    tracer = LangfuseTracer(client)
    trace = tracer.start(
        request_id="req-1",
        product_id="scholarship_finder",
        feature_id="extract",
        task="scholarship_extraction",
        policy_version="v1",
    )
    trace.finish("completed")
    generation = trace.start_generation("openai/gpt-4o-mini", 1)
    generation.finish(
        status="completed",
        input_tokens=12,
        output_tokens=7,
        estimated_cost_usd=0.004,
    )
    tracer.flush()
    assert trace.reference == "https://langfuse.example/trace/trace-id"
    assert "trace_context" not in client.span_kwargs
    # The trace is named after the task, apart from its ai.execute span.
    assert client.span.trace == {"name": "scholarship_extraction"}
    assert client.span_kwargs["metadata"] == {
        "request_id": "req-1",
        "product_id": "scholarship_finder",
        "feature_id": "extract",
        "task": "scholarship_extraction",
        "model_policy_version": "v1",
    }
    assert "source_data" not in client.span_kwargs
    assert "output" not in client.span_kwargs
    assert client.span.metadata == {"status": "completed"}
    assert client.span.ended
    assert client.span.generation.kwargs == {
        "name": "model-call",
        "as_type": "generation",
        "model": "openai/gpt-4o-mini",
        "metadata": {"attempt": 1},
    }
    assert client.span.generation.updated == {
        "metadata": {"status": "completed"},
        "usage_details": {"input_tokens": 12, "output_tokens": 7},
        "cost_details": {"total": 0.004},
    }
    assert client.span.generation.ended
    assert client.flushed


def test_the_execute_span_is_the_root_of_its_trace(monkeypatch, caplog):
    """With the real SDK: ai.execute has no parent, so Langfuse shows one
    trace row for it instead of a stand-in root plus the span. Nothing is
    sent: the host refuses connections and no span is flushed."""
    from langfuse import Langfuse

    client = Langfuse(
        public_key="pk-lf-root-span-test",
        secret_key="sk-lf-root-span-test",
        host="http://127.0.0.1:9",
    )
    # The trace URL needs the project id, which the SDK fetches once.
    monkeypatch.setattr(client, "_get_project_id", lambda: "project-1")
    tracer = LangfuseTracer(client)

    def start():
        return tracer.start(
            request_id="req-root",
            product_id="edufurther_platform",
            feature_id="profile",
            task="bio_draft",
            policy_version="v1",
        )

    with caplog.at_level(logging.INFO, logger="app.infra.observability"):
        trace = start()
    otel_span = trace.span._otel_span
    assert otel_span.parent is None
    assert otel_span.attributes["langfuse.trace.name"] == "bio_draft"
    assert trace.trace_id == format(otel_span.get_span_context().trace_id, "032x")
    assert trace.reference is not None and trace.reference.endswith(trace.trace_id)
    # The model call hangs under it, so the trace is one tree.
    generation = trace.start_generation("anthropic/x", 1).generation
    assert generation._otel_span.parent.span_id == otel_span.get_span_context().span_id
    # The request id leads to the trace in the logs, and nothing else is logged.
    assert f"request_id=req-root trace_id={trace.trace_id}" in caplog.text

    # A span some other instrumentation has open does not adopt ai.execute.
    with client.start_as_current_span(name="http-request"):
        nested = start()
    assert nested.span._otel_span.parent is None
    assert nested.trace_id != trace.trace_id


def test_langfuse_failure_does_not_raise():
    trace = LangfuseTracer(FakeLangfuse(broken_spans=True)).start(
        request_id="req-1",
        product_id="scholarship_finder",
        feature_id="extract",
        task="scholarship_extraction",
        policy_version="v1",
    )
    assert trace.reference is None and trace.trace_id is None
    trace.finish("completed")


def test_provider_usage_is_recorded(monkeypatch):
    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        return CompletionResult(
            output={"candidate": {}, "evidence": []},
            input_tokens=12,
            output_tokens=7,
            estimated_cost_usd=0.004,
        )

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "routing_policy", {})
    monkeypatch.setattr(settings, "primary_model", "openai/usage-test")
    monkeypatch.setattr(settings, "fallback_model", "")
    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=request("usage-recorded"),
        headers={"Idempotency-Key": "usage-recorded"},
    )
    assert response.status_code == 200
    usage = store.usage[-1]
    assert usage["input_tokens"] == 12
    assert usage["output_tokens"] == 7
    assert usage["estimated_cost_usd"] == 0.004


def test_product_task_budget_blocks_new_request(monkeypatch):
    calls = []

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        calls.append(model)
        return CompletionResult(output={"candidate": {}, "evidence": []}, estimated_cost_usd=0.004)

    store.usage.clear()
    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "routing_policy", {})
    monkeypatch.setattr(settings, "primary_model", "openai/budget-test")
    monkeypatch.setattr(settings, "fallback_model", "")
    monkeypatch.setattr(
        settings,
        "product_task_budgets",
        {"scholarship_finder:scholarship_extraction": 0.003},
    )
    client = TestClient(app)
    first = client.post(
        "/api/v1/internal/ai/execute",
        json=request("budget-first"),
        headers={"Idempotency-Key": "budget-first"},
    )
    second = client.post(
        "/api/v1/internal/ai/execute",
        json=request("budget-second"),
        headers={"Idempotency-Key": "budget-second"},
    )
    assert first.json()["status"] == "completed"
    assert second.json()["status"] == "budget_exhausted"
    assert calls == ["openai/budget-test"]


def test_product_task_rate_limit_returns_problem(monkeypatch):
    calls = []

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        calls.append(model)
        return {"candidate": {}, "evidence": []}

    store.request_times.clear()
    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "routing_policy", {})
    monkeypatch.setattr(settings, "primary_model", "openai/rate-test")
    monkeypatch.setattr(settings, "fallback_model", "")
    monkeypatch.setattr(
        settings,
        "product_task_rate_limits",
        {"scholarship_finder:scholarship_extraction": 1},
    )
    client = TestClient(app)
    first = client.post(
        "/api/v1/internal/ai/execute",
        json=request("rate-first"),
        headers={"Idempotency-Key": "rate-first"},
    )
    second = client.post(
        "/api/v1/internal/ai/execute",
        json=request("rate-second"),
        headers={"Idempotency-Key": "rate-second"},
    )
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["code"] == "RATE_LIMITED"
    assert calls == ["openai/rate-test"]


def test_jwt_key_registry_scope_and_replay(monkeypatch):
    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        return {"candidate": {}, "evidence": []}

    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "iss": "scholarship-finder",
            "sub": "scholarship-finder-worker",
            "aud": "edufurther-ai-router",
            "iat": now,
            "nbf": now,
            "exp": now + timedelta(minutes=1),
            "jti": "jwt-registry-test",
            "scope": "ai:execute",
        },
        "rotated-secret-with-at-least-32-bytes",
        algorithm="HS256",
        headers={"kid": "rotated"},
    )
    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(settings, "service_jwt_algorithm", "HS256")
    monkeypatch.setattr(settings, "service_jwt_required_scope", "ai:execute")
    monkeypatch.setattr(
        settings,
        "service_callers",
        {
            "scholarship_finder": ServiceCaller(
                subject="scholarship-finder-worker",
                issuer="scholarship-finder",
                audience="edufurther-ai-router",
                keys={"rotated": "rotated-secret-with-at-least-32-bytes"},
                scopes={"ai:execute"},
            )
        },
    )
    monkeypatch.setattr(settings, "routing_policy", {})
    monkeypatch.setattr(settings, "primary_model", "openai/auth-test")
    monkeypatch.setattr(settings, "fallback_model", "")
    monkeypatch.setattr(provider, "complete", complete)
    store.replayed_jtis.clear()
    client = TestClient(app)
    first = client.post(
        "/api/v1/internal/ai/execute",
        json=request("jwt-registry-key"),
        headers={"Idempotency-Key": "jwt-registry-key", "Authorization": f"Bearer {token}"},
    )
    replay = client.post(
        "/api/v1/internal/ai/execute",
        json=request("jwt-registry-replay"),
        headers={"Idempotency-Key": "jwt-registry-replay", "Authorization": f"Bearer {token}"},
    )
    assert first.status_code == 200
    assert replay.status_code == 401


def agent_request(task, key, source_data=None):
    return {
        "product_id": "edufurther_agent",
        "feature_id": "scholarship_verification",
        "task": task,
        "taskrelation_id": "run-1",
        "idempotency_key": key,
        "source_data": source_data if source_data is not None else {"page_text": "a deadline"},
    }


def test_agent_task_is_not_available_to_the_finder_product():
    """The agent's tasks and the product's tasks are separately authorized.
    Sharing a router must not mean sharing a task surface."""
    body = request("agent-task-wrong-product") | {"task": "split_list_candidates"}

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=body,
        headers={"Idempotency-Key": "agent-task-wrong-product"},
    )

    assert response.status_code == 403
    assert response.json()["code"] == "TASK_NOT_ALLOWED"


def test_finder_task_is_not_available_to_the_agent_product():
    body = agent_request("scholarship_extraction", "finder-task-wrong-product")

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=body,
        headers={"Idempotency-Key": "finder-task-wrong-product"},
    )

    assert response.status_code == 403
    assert response.json()["code"] == "TASK_NOT_ALLOWED"


def test_agent_task_completes_and_reports_its_prompt_version(monkeypatch):
    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        return {"page_type": "list", "reasons": [], "evidence": ["ten awards"]}

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "primary_model", "openai/model-a")

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=agent_request("classify_source_page", "agent-classify"),
        headers={"Idempotency-Key": "agent-classify"},
    )

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "completed"
    assert body["output"]["page_type"] == "list"
    assert body["prompt_version"] == "classify_source_page-v1"


def platform_request(task, key, source_data):
    return {
        "product_id": "edufurther_platform",
        "feature_id": "profile_writing_assist",
        "task": task,
        "taskrelation_id": "profile-1",
        "idempotency_key": key,
        "source_data": source_data,
    }


def test_bio_task_completes_for_the_platform_and_reports_its_prompt_version(monkeypatch):
    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        return {"text": "I am an engineering student in Lagos, headed for a master's."}

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "primary_model", "openai/model-a")

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=platform_request(
            "bio_improve", "platform-improve", {"role": "mentee", "text": "i study engineering"}
        ),
        headers={"Idempotency-Key": "platform-improve"},
    )

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "completed"
    assert set(body["output"]) == {"text"}
    assert body["prompt_version"] == "bio_improve-v2"


def test_bio_tasks_are_not_available_to_other_products():
    body = agent_request("bio_draft", "bio-wrong-product", {"role": "mentee"})

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=body,
        headers={"Idempotency-Key": "bio-wrong-product"},
    )

    assert response.status_code == 403
    assert response.json()["code"] == "TASK_NOT_ALLOWED"


def test_a_bio_with_em_dashes_and_emoji_comes_back_repaired(monkeypatch):
    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        return {"text": "I moved to Leeds \u2014 and stayed \U0001f600."}

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "primary_model", "openai/model-a")

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=platform_request("bio_draft", "platform-repaired", {"role": "mentor"}),
        headers={"Idempotency-Key": "platform-repaired"},
    )

    body = response.json()
    assert body["status"] == "completed"
    assert body["output"] == {"text": "I moved to Leeds, and stayed."}


def test_an_overlong_bio_is_never_returned_as_completed(monkeypatch):
    """The platform writes `text` straight into a 1,500-character column."""

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        return {"text": "a" * 1_501}

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "primary_model", "openai/model-a")

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=platform_request("bio_draft", "platform-overlong", {"role": "mentor"}),
        headers={"Idempotency-Key": "platform-overlong"},
    )

    body = response.json()
    assert body["status"] == "review"
    assert body["output"] is None


def test_source_limit_is_per_task_not_global(monkeypatch):
    """A 100 KB page is too large to classify but is exactly what splitting a
    list page needs - one global ceiling could not express both."""

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        return {"candidates": [], "evidence": []}

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "primary_model", "openai/model-a")
    page = {"page_text": "x" * 100_000}
    client = TestClient(app)

    too_large = client.post(
        "/api/v1/internal/ai/execute",
        json=agent_request("classify_source_page", "size-classify", page),
        headers={"Idempotency-Key": "size-classify"},
    )
    assert too_large.status_code == 422
    assert too_large.json()["code"] == "SOURCE_DATA_TOO_LARGE"

    accepted = client.post(
        "/api/v1/internal/ai/execute",
        json=agent_request("split_list_candidates", "size-split", page),
        headers={"Idempotency-Key": "size-split"},
    )
    assert accepted.status_code == 200


def test_source_limit_measures_the_serialized_payload(monkeypatch):
    """The old check measured `str(source_data)`, a Python repr that is
    neither what the provider receives nor a stable proxy for its size. A
    payload whose content sits just under the limit must be accepted."""

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        return {"candidate": {}, "evidence": []}

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "primary_model", "openai/model-a")
    # 16 KiB of content, as the Scholarship Finder client caps it, then
    # wrapped in the dict it actually sends.
    body = request("finder-16kib") | {
        "source_data": {"raw_title": "Award", "raw_excerpt": "y" * 16_384}
    }

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute", json=body, headers={"Idempotency-Key": "finder-16kib"}
    )

    assert response.status_code == 200


def test_the_response_names_the_model_that_actually_answered(monkeypatch):
    """`model_policy_version` names the routing policy, not the model it
    selected. Without this, "which model produced this fact" is
    unanswerable and a per-model accuracy regression is invisible."""

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        if model == "openai/primary":
            raise ProviderError("provider_transient", retryable=True)
        return {"candidate": {}, "evidence": []}

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(
        settings,
        "routing_policy",
        {"scholarship_extraction": {"models": ["openai/primary", "anthropic/secondary"]}},
    )

    response = TestClient(app).post(
        "/api/v1/internal/ai/execute",
        json=request("model-reported"),
        headers={"Idempotency-Key": "model-reported"},
    )

    body = response.json()
    assert body["status"] == "completed"
    # The fallback answered, so that is what must be reported.
    assert body["model"] == "anthropic/secondary"


def _priced(calls, cost=0.004, output=None):
    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        calls.append((task.value, model))
        return CompletionResult(
            output=output if output is not None else {"candidate": {}, "evidence": []},
            input_tokens=10,
            output_tokens=5,
            estimated_cost_usd=cost,
        )

    return complete


def _agent_request(key):
    return request(key) | {
        "product_id": "edufurther_agent",
        "task": "classify_source_page",
        "feature_id": "classify",
    }


def _post(client, body):
    return client.post(
        "/api/v1/internal/ai/execute",
        json=body,
        headers={"Idempotency-Key": body["idempotency_key"]},
    )


@pytest.fixture
def one_model(monkeypatch):
    store.usage.clear()
    monkeypatch.setattr(settings, "routing_policy", {})
    monkeypatch.setattr(settings, "task_models", {})
    monkeypatch.setattr(settings, "primary_model", "openai/budget-test")
    monkeypatch.setattr(settings, "fallback_model", "")
    monkeypatch.setattr(settings, "product_task_budgets", {})
    monkeypatch.setattr(settings, "daily_budget_usd", 100.0)
    yield
    store.usage.clear()


def test_product_monthly_cap_blocks_that_product_only(monkeypatch, one_model):
    calls = []
    monkeypatch.setattr(provider, "complete", _priced(calls, cost=1.0))
    monkeypatch.setattr(settings, "product_monthly_budgets", {"scholarship_finder": 1.0})
    monkeypatch.setattr(settings, "router_monthly_budget_usd", None)
    client = TestClient(app)

    first = _post(client, request("month-1")).json()
    blocked = _post(client, request("month-2")).json()
    # Caller isolation: one product's spent cap does not block another.
    other = _post(client, _agent_request("month-3")).json()

    assert first["status"] != "budget_exhausted"
    assert blocked["status"] == "budget_exhausted"
    assert blocked["model"] is None and blocked["output"] is None
    assert other["status"] != "budget_exhausted"
    assert calls == [
        ("scholarship_extraction", "openai/budget-test"),
        ("classify_source_page", "openai/budget-test"),
    ]


def test_router_monthly_cap_blocks_every_product(monkeypatch, one_model):
    calls = []
    monkeypatch.setattr(provider, "complete", _priced(calls, cost=2.0))
    monkeypatch.setattr(settings, "product_monthly_budgets", {})
    monkeypatch.setattr(settings, "router_monthly_budget_usd", 2.0)
    client = TestClient(app)

    first = _post(client, request("router-1")).json()
    other = _post(client, _agent_request("router-2")).json()

    assert first["status"] != "budget_exhausted"
    assert other["status"] == "budget_exhausted"
    assert calls == [("scholarship_extraction", "openai/budget-test")]


def test_fallback_is_checked_against_the_spend_of_the_attempt_before(monkeypatch, one_model):
    calls = []
    # The first model's reply fails validation, so the loop would try the
    # fallback; its cost has already used the day's cap.
    monkeypatch.setattr(provider, "complete", _priced(calls, cost=1.0, output={"bad": True}))
    monkeypatch.setattr(settings, "fallback_model", "anthropic/fallback")
    monkeypatch.setattr(
        settings, "product_task_budgets", {"scholarship_finder:scholarship_extraction": 1.0}
    )
    monkeypatch.setattr(settings, "router_monthly_budget_usd", None)

    response = _post(TestClient(app), request("fallback-budget")).json()

    assert response["status"] == "budget_exhausted"
    assert calls == [("scholarship_extraction", "openai/budget-test")]


def test_unpriced_call_is_charged_at_the_highest_rate(monkeypatch, one_model, caplog):
    calls = []
    monkeypatch.setattr(provider, "complete", _priced(calls, cost=None))

    with caplog.at_level("WARNING", logger="app.main"):
        _post(TestClient(app), request("unpriced"))

    # 10 input and 5 output tokens at $2 and $10 per million.
    assert store.usage[-1]["estimated_cost_usd"] == pytest.approx(70 / 1_000_000)
    assert "call had no price" in caplog.text


def test_threshold_crossing_is_logged_once(monkeypatch, one_model, caplog):
    calls = []
    monkeypatch.setattr(provider, "complete", _priced(calls, cost=0.3))
    monkeypatch.setattr(settings, "product_monthly_budgets", {"scholarship_finder": 1.0})
    monkeypatch.setattr(settings, "router_monthly_budget_usd", None)
    client = TestClient(app)

    with caplog.at_level("WARNING", logger="app.main"):
        for index in range(3):  # 0.3, 0.6, 0.9 of a 1.0 cap
            _post(client, request(f"threshold-{index}"))

    lines = [r.getMessage() for r in caplog.records if "threshold crossed" in r.getMessage()]
    assert [line.split("threshold=")[1].split()[0] for line in lines] == ["50%", "80%"]
    assert all("scope=product_month product=scholarship_finder" in line for line in lines)
    # The payload is never in an alert.
    assert "deadline" not in caplog.text


def test_a_billed_reply_that_fails_to_parse_still_counts(monkeypatch, one_model):
    calls = []

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        calls.append(model)
        error = ProviderError("provider_output_invalid")
        error.billed = CompletionResult(
            output=None, input_tokens=10, output_tokens=5, estimated_cost_usd=1.0
        )
        raise error

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "fallback_model", "anthropic/fallback")
    monkeypatch.setattr(
        settings, "product_task_budgets", {"scholarship_finder:scholarship_extraction": 1.0}
    )
    monkeypatch.setattr(settings, "router_monthly_budget_usd", None)

    response = _post(TestClient(app), request("billed-invalid")).json()

    assert store.usage[-1]["estimated_cost_usd"] == 1.0
    # The spend blocked the fallback.
    assert response["status"] == "budget_exhausted"
    assert calls == ["openai/budget-test"]


def test_unpriced_estimate_with_no_counts_includes_the_system_prompt(monkeypatch, one_model):
    from app.infra.providers import SYSTEM_PROMPTS

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        return CompletionResult(output={"candidate": {}, "evidence": []})

    monkeypatch.setattr(provider, "complete", complete)
    _post(TestClient(app), request("unpriced-ceiling"))

    prompt = len(SYSTEM_PROMPTS[Task.SCHOLARSHIP_EXTRACTION].encode())  # the code copy
    payload = len(json.dumps({"excerpt": "deadline"}).encode())
    expected = ((prompt + payload) * 2.0 + 2_000 * 10.0) / 1_000_000
    assert store.usage[-1]["estimated_cost_usd"] == pytest.approx(expected)


def _store_down(*_args, **_kwargs):
    raise ConnectionError("database went away")


def test_unreadable_spend_fails_closed_and_settles_the_key(monkeypatch, one_model):
    calls = []
    monkeypatch.setattr(provider, "complete", _priced(calls))
    monkeypatch.setattr(store, "spend", _store_down_async)
    client = TestClient(app)

    first = _post(client, request("spend-down"))
    replay = _post(client, request("spend-down"))

    assert first.status_code == 200
    assert first.json()["status"] == "provider_unavailable"
    assert first.json()["model"] is None
    # Settled, not stuck in progress: the same key replays the outcome.
    assert replay.status_code == 200 and replay.json() == first.json()
    assert calls == []


def test_unrecordable_spend_keeps_the_paid_answer_but_stops_fallbacks(monkeypatch, one_model):
    calls = []
    # The first reply fails validation, so the loop would try the fallback.
    monkeypatch.setattr(provider, "complete", _priced(calls, output={"bad": True}))
    monkeypatch.setattr(settings, "fallback_model", "anthropic/fallback")
    monkeypatch.setattr(store, "record_usage", _store_down_async)

    response = _post(TestClient(app), request("record-down"))

    assert response.status_code == 200
    assert response.json()["status"] == "provider_unavailable"
    assert calls == [("scholarship_extraction", "openai/budget-test")]


def test_a_billed_unusable_reply_with_the_store_down_still_settles(monkeypatch, one_model):
    calls = []

    async def complete(*, task, source_data, model, max_tokens, **_kwargs):
        calls.append(model)
        error = ProviderError("provider_output_invalid")
        error.billed = CompletionResult(output=None, estimated_cost_usd=0.01)
        raise error

    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(settings, "fallback_model", "anthropic/fallback")
    monkeypatch.setattr(store, "record_usage", _store_down_async)

    response = _post(TestClient(app), request("billed-store-down"))

    assert response.status_code == 200
    assert response.json()["status"] == "provider_unavailable"
    assert calls == ["openai/budget-test"]


async def _store_down_async(*args, **kwargs):
    _store_down(*args, **kwargs)


class _LangfusePrompt:
    def __init__(self, text, version, langfuse_version=7):
        self.prompt, self.config, self.version, self.is_fallback = (
            text,
            {"version": version},
            langfuse_version,
            False,
        )


class _LangfuseClient:
    def __init__(self, prompt):
        self.prompt, self.calls = prompt, []

    def get_prompt(self, name, **kwargs):
        self.calls.append((name, kwargs))
        return self.prompt


def test_a_langfuse_prompt_is_sent_and_its_version_reported(monkeypatch, one_model):
    from app.infra.providers import NEVER_VERIFIES
    from app.main import prompts

    sent = []

    async def complete(*, task, source_data, model, max_tokens, system_prompt=None):
        sent.append(system_prompt)
        return CompletionResult(output={"candidate": {}, "evidence": []}, estimated_cost_usd=0.001)

    text = "Extract the scholarship facts as JSON. " + NEVER_VERIFIES
    client = _LangfuseClient(_LangfusePrompt(text, "scholarship_extraction-v2"))
    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(prompts, "client", client)
    monkeypatch.setattr(settings, "langfuse_prompts_enabled", True)

    response = _post(TestClient(app), request("langfuse-prompt")).json()

    assert sent == [text]
    assert response["prompt_version"] == "scholarship_extraction-v2"
    assert client.calls[0][0] == "router/scholarship_extraction"
    assert client.calls[0][1]["label"] == "production"


def test_a_rejected_langfuse_prompt_sends_and_reports_the_code_copy(monkeypatch, one_model):
    from app.domain.ai_router import PROMPT_VERSIONS
    from app.infra.providers import SYSTEM_PROMPTS
    from app.main import prompts

    sent = []

    async def complete(*, task, source_data, model, max_tokens, system_prompt=None):
        sent.append(system_prompt)
        return CompletionResult(output={"candidate": {}, "evidence": []}, estimated_cost_usd=0.001)

    # No NEVER_VERIFIES: never sent.
    client = _LangfuseClient(_LangfusePrompt("Extract facts.", "scholarship_extraction-v2"))
    monkeypatch.setattr(provider, "complete", complete)
    monkeypatch.setattr(prompts, "client", client)
    monkeypatch.setattr(settings, "langfuse_prompts_enabled", True)

    response = _post(TestClient(app), request("langfuse-rejected")).json()

    assert sent == [SYSTEM_PROMPTS[Task.SCHOLARSHIP_EXTRACTION]]
    assert response["prompt_version"] == PROMPT_VERSIONS[Task.SCHOLARSHIP_EXTRACTION]


def test_a_generation_is_linked_to_its_langfuse_prompt():
    from app.infra.observability import TraceHandle

    span = FakeSpan()
    marker = object()
    TraceHandle(span=span).start_generation(
        "anthropic/x", 2, prompt=marker, prompt_version="bio_draft-v3", prompt_source="langfuse"
    )
    assert span.generation.kwargs["prompt"] is marker
    assert span.generation.kwargs["metadata"] == {
        "attempt": 2,
        "prompt_version": "bio_draft-v3",
        "prompt_source": "langfuse",
    }


def test_the_prompt_is_resolved_before_the_request_is_claimed(monkeypatch, one_model):
    from app.main import prompts

    order = []
    real_get, real_resolve = store.get, prompts.resolve

    async def get(*args):
        order.append("claim")
        return await real_get(*args)

    async def resolve(task):
        order.append("prompt")
        return await real_resolve(task)

    monkeypatch.setattr(provider, "complete", _priced([]))
    monkeypatch.setattr(store, "get", get)
    monkeypatch.setattr(prompts, "resolve", resolve)

    _post(TestClient(app), request("resolve-order"))

    assert order[:2] == ["prompt", "claim"]
