import logging
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import uuid4

import jwt
from fastapi import BackgroundTasks, Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncEngine

from app.api.errors import problem
from app.api.schemas import ExecuteRequest, ExecuteResponse
from app.core.config import settings
from app.core.errors import exception_summary
from app.domain.ai_router import (
    POLICIES,
    CompletionResult,
    ProviderError,
    TerminalStatus,
    normalize_output,
    source_data_bytes,
    validate_candidate,
)
from app.domain.budget import blocked_by, caps_for, charge, log_crossings, missing_guardrails
from app.domain.judge import RUBRICS
from app.infra.database import create_database
from app.infra.judge import live_judge, sampled
from app.infra.log import configure_logging
from app.infra.observability import LangfuseTracer
from app.infra.prompts import PromptSource
from app.infra.providers import LiteLLMProvider, request_bytes
from app.infra.store import MemoryStore, PostgresStore, RequestIdConflict

app = FastAPI(title="Edufurther AI Router", version="0.1.0")
bearer_scheme = HTTPBearer(auto_error=False)
engine: AsyncEngine | None
store: MemoryStore | PostgresStore
configure_logging(settings)
logger = logging.getLogger(__name__)
if settings.environment == "production" and (missing := missing_guardrails(settings)):
    # Every spend guardrail is explicit in production: a default is never
    # relied on. Names only; the values are not secret, but they are not
    # needed to fix this either.
    raise RuntimeError("production needs explicit spend guardrails: " + ", ".join(missing))
if settings.database_url.get_secret_value():
    engine, sessions = create_database(settings.database_url.get_secret_value())
    store = PostgresStore(sessions)
else:
    engine = None
    store = MemoryStore()
provider = LiteLLMProvider()
tracer = LangfuseTracer()
# Shares the tracer's Langfuse client: one client, one set of keys.
prompts = PromptSource(tracer.client)


def ordered_models(task: str) -> list[str]:
    configured_policy: Any = settings.routing_policy.get(task, {})
    configured_models = (
        configured_policy.models
        if hasattr(configured_policy, "models")
        else configured_policy.get("models", [])
    )
    if isinstance(configured_models, list) and configured_models:
        candidates = [model for model in configured_models if isinstance(model, str)]
    else:
        task_model = settings.task_models.get(task)
        candidates = [task_model] if isinstance(task_model, str) else []
        if not candidates:
            candidates = [settings.primary_model]
    candidates.append(settings.fallback_model)
    return list(dict.fromkeys(model for model in candidates if model))


def unrouted_live_judge() -> list[str]:
    """Bio tasks the live judge model is not routed for. Member text goes only
    to a model the router already sends that task to."""
    if settings.live_judge_sample_rate <= 0:
        return []
    return sorted(
        task.value
        for task in RUBRICS
        if settings.live_judge_model not in ordered_models(task.value)
    )


if unrouted := unrouted_live_judge():
    # Checked in every environment: a judge off the route would send member
    # text to a provider the router never chose for it.
    raise RuntimeError("LIVE_JUDGE_MODEL is not routed for: " + ", ".join(unrouted))


@app.middleware("http")
async def request_context(request: Request, call_next: Any) -> JSONResponse:
    inbound = request.headers.get("X-Request-ID", "")
    request.state.request_id = (
        inbound if 1 <= len(inbound) <= 128 and inbound.isprintable() else f"req_{uuid4().hex}"
    )
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    return response


async def authenticate(
    request: Request, product_id: str, token: str | None = None
) -> tuple[str, set[str]] | None:
    caller = settings.service_callers.get(product_id)
    if caller is None or not caller.keys:
        return None
    authorization = f"Bearer {token}" if token else request.headers.get("Authorization", "")
    if not authorization.startswith("Bearer "):
        return None
    token = authorization.removeprefix("Bearer ")
    try:
        header = jwt.get_unverified_header(token)
        kid = str(header.get("kid", ""))
        key = caller.keys.get(kid) if kid else None
        if not key:
            return None
        claims = jwt.decode(
            token,
            key,
            algorithms=[settings.service_jwt_algorithm],
            options={
                "require": ["iss", "sub", "aud", "iat", "nbf", "exp", "jti"],
                "verify_aud": False,
            },
        )
        audiences = claims["aud"] if isinstance(claims["aud"], list) else [claims["aud"]]
        if (
            str(claims["sub"]) != caller.subject
            or str(claims["iss"]) != caller.issuer
            or caller.audience not in {str(value) for value in audiences}
        ):
            return None
        scopes = set(str(claims.get("scope", "")).split())
        if caller.scopes and not caller.scopes.issubset(scopes):
            return None
        if not await store.claim_jti(
            str(claims["iss"]), str(claims["jti"]), datetime.fromtimestamp(claims["exp"], UTC)
        ):
            return None
        return str(claims["sub"]), scopes
    except jwt.PyJWTError:
        return None


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.service_name, "version": app.version}


@app.get("/ready", response_model=None)
async def ready(request: Request) -> dict[str, str] | JSONResponse:
    if isinstance(store, PostgresStore):
        try:
            await store.check_connection()
        except Exception:
            return problem(
                request,
                503,
                "Service Unavailable",
                "DEPENDENCY_NOT_READY",
                "Required dependency is unavailable",
                True,
            )
    return {"status": "ready", "service": settings.service_name}


@app.post("/api/v1/internal/ai/execute", response_model=ExecuteResponse)
async def execute(
    request: Request,
    body: ExecuteRequest,
    background_tasks: BackgroundTasks,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> ExecuteResponse | JSONResponse:
    identity = await authenticate(
        request,
        body.product_id,
        credentials.credentials if credentials else None,
    )
    development_bypass = (
        settings.environment == "development" and settings.allow_unauthenticated_development
    )
    if identity is None and not development_bypass:
        return problem(request, 401, "Unauthorized", "UNAUTHORIZED", "Authentication failed")
    if settings.service_jwt_required_scope and (
        identity is not None and settings.service_jwt_required_scope not in identity[1]
    ):
        return problem(request, 403, "Forbidden", "INSUFFICIENT_SCOPE", "Required scope is missing")
    policy = POLICIES.get(body.task)
    if policy is None or body.product_id not in policy.allowed_products:
        return problem(request, 403, "Forbidden", "TASK_NOT_ALLOWED", "Task is not authorized")
    if idempotency_key != body.idempotency_key:
        return problem(
            request,
            400,
            "Bad Request",
            "IDEMPOTENCY_KEY_MISMATCH",
            "Idempotency-Key must match the request body",
        )
    if source_data_bytes(body.source_data) > policy.max_source_bytes:
        return problem(
            request,
            422,
            "Unprocessable Content",
            "SOURCE_DATA_TOO_LARGE",
            "Source data exceeds the bounded excerpt limit",
        )
    # Resolved once, so every attempt (fallbacks too) uses the same prompt and
    # the response reports the version really sent. Before the request is
    # claimed, so a slow or cancelled fetch never strands its Idempotency-Key.
    resolved = await prompts.resolve(body.task)
    payload = body.model_dump(mode="json")
    existing = await store.get(body.product_id, body.idempotency_key)
    if existing:
        if existing.digest != store.digest(payload):
            return problem(
                request,
                409,
                "Conflict",
                "IDEMPOTENCY_CONFLICT",
                "Key was used with a different request",
            )
        if existing.response is not None:
            return ExecuteResponse(**existing.response)
        return problem(
            request, 409, "Conflict", "REQUEST_IN_PROGRESS", "Request is already in progress"
        )
    request_id = request.state.request_id
    if isinstance(store, PostgresStore):
        try:
            existing = await store.claim(
                body.product_id,
                body.idempotency_key,
                payload,
                request_id,
                settings.model_policy_version,
            )
        except RequestIdConflict:
            return problem(
                request,
                409,
                "Conflict",
                "REQUEST_ID_COLLISION",
                "X-Request-ID collided with a different request; retry with a different value or "
                "omit the header",
            )
        if existing:
            if existing.digest != store.digest(payload):
                return problem(
                    request,
                    409,
                    "Conflict",
                    "IDEMPOTENCY_CONFLICT",
                    "Key was used with a different request",
                )
            if existing.response is not None:
                return ExecuteResponse(**existing.response)
            return problem(
                request, 409, "Conflict", "REQUEST_IN_PROGRESS", "Request is already in progress"
            )
    if not await store.allow_rate_limit(
        body.product_id, body.task.value, settings.rate_limit_for(body.product_id, body.task.value)
    ):
        return problem(
            request,
            429,
            "Too Many Requests",
            "RATE_LIMITED",
            "Request rate limit exceeded",
            True,
        )
    prompt_version = resolved.version
    completed_model: str | None = None
    trace = tracer.start(
        request_id=request_id,
        product_id=body.product_id,
        feature_id=body.feature_id,
        task=body.task.value,
        policy_version=settings.model_policy_version,
    )
    response: dict[str, Any]
    caps = caps_for(settings, body.product_id, body.task.value)

    # Set when spend could not be read or recorded. The router then fails
    # closed: no further model call, and the request still settles with a
    # terminal status, so its Idempotency-Key is never left in progress.
    spend_unknown = False

    async def over_budget() -> TerminalStatus | None:
        """Why the next call must not run, or None if it may."""
        if spend_unknown:
            return TerminalStatus.PROVIDER_UNAVAILABLE
        try:
            spend = await store.spend(body.product_id, body.task.value, datetime.now(UTC))
        except Exception as exc:
            logger.error(
                "spend could not be read, failing closed product=%s task=%s error=%s",
                body.product_id,
                body.task.value,
                exception_summary(exc),
            )
            return TerminalStatus.PROVIDER_UNAVAILABLE
        scope = blocked_by(spend, caps)
        if scope:
            logger.info(
                "budget blocked call scope=%s product=%s task=%s",
                scope,
                body.product_id,
                body.task.value,
            )
            return TerminalStatus.BUDGET_EXHAUSTED
        return None

    async def account(billed: CompletionResult, model: str, attempt: int) -> None:
        """Count one billed call against the caps and log any threshold it
        crossed. Called for usable and unusable replies alike. A store
        failure stops further calls instead of escaping the request."""
        nonlocal spend_unknown
        try:
            await _account(billed, model, attempt)
        except Exception as exc:
            spend_unknown = True
            logger.error(
                "spend could not be recorded, failing closed product=%s task=%s error=%s",
                body.product_id,
                body.task.value,
                exception_summary(exc),
            )

    async def _account(billed: CompletionResult, model: str, attempt: int) -> None:
        cost, estimated = charge(
            billed.estimated_cost_usd,
            billed.input_tokens,
            billed.output_tokens,
            # Bytes sent are at least the input token count.
            input_ceiling=request_bytes(resolved.text, body.source_data),
            output_ceiling=policy.max_output_tokens,
        )
        if estimated:
            logger.warning(
                "call had no price, charged at the highest rate model=%s task=%s charged_usd=%.6f",
                model,
                body.task.value,
                cost,
            )
        recorded_at = datetime.now(UTC)
        await store.record_usage(
            {
                "request_id": request_id,
                "product_id": body.product_id,
                "task": body.task.value,
                "provider": model.split("/", 1)[0],
                "model": model,
                "input_tokens": billed.input_tokens,
                "output_tokens": billed.output_tokens,
                "estimated_cost_usd": cost,
                "attempts": attempt,
                "budget_usd": caps.task_day,
            },
            recorded_at,
        )
        spent = await store.spend(body.product_id, body.task.value, recorded_at)
        log_crossings(spent, cost, caps, product=body.product_id, task=body.task.value)

    if stop := await over_budget():
        response = {
            "request_id": request_id,
            "status": stop,
            "output": None,
            "model_policy_version": settings.model_policy_version,
            "trace_reference": trace.reference,
            "prompt_version": prompt_version,
            # No model ran, so naming one would be a lie.
            "model": None,
        }
    else:
        output = None
        status = TerminalStatus.PROVIDER_UNAVAILABLE
        for attempt, model in enumerate(ordered_models(body.task.value), start=1):
            if not model:
                continue
            # Checked again before a fallback: the attempt before it spent.
            if attempt > 1 and (stop := await over_budget()):
                status = stop
                break
            generation = trace.start_generation(
                model,
                attempt,
                prompt=resolved.client,
                prompt_version=resolved.version,
                prompt_source=resolved.source,
                prompt_sha256=resolved.sha256,
            )
            try:
                result = await provider.complete(
                    task=body.task,
                    source_data=body.source_data,
                    model=model,
                    max_tokens=policy.max_output_tokens,
                    system_prompt=resolved.text,
                )
                if isinstance(result, CompletionResult):
                    output = result.output
                    await account(result, model, attempt)
                else:
                    output = result
                usage: dict[str, Any] = (
                    {
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "estimated_cost_usd": result.estimated_cost_usd,
                    }
                    if isinstance(result, CompletionResult)
                    else {}
                )
                output = normalize_output(body.task, output)
                if validate_candidate(body.task, output):
                    status = TerminalStatus.COMPLETED
                    completed_model = model
                    generation.finish(status="completed", **usage)
                    break
                status = TerminalStatus.REVIEW
                generation.finish(status="review", **usage)
            except ProviderError as exc:
                if exc.billed is not None:
                    await account(exc.billed, model, attempt)
                status = TerminalStatus.PROVIDER_UNAVAILABLE
                generation.finish(status="error", error_category=exc.category)
        response = {
            "request_id": request_id,
            "status": status,
            "output": output if status == TerminalStatus.COMPLETED else None,
            "model_policy_version": settings.model_policy_version,
            "trace_reference": trace.reference,
            "prompt_version": prompt_version,
            "model": completed_model,
        }
    trace.finish(str(response["status"]))
    tracer.flush()
    await store.put(body.product_id, body.idempotency_key, payload, response)
    if (
        response["status"] == TerminalStatus.COMPLETED
        and body.task in RUBRICS
        and trace.trace_id is not None
        # Also checked at startup; here too, since routing can differ by task.
        and settings.live_judge_model in ordered_models(body.task.value)
        # A fresh id the router makes: the caller sets X-Request-ID, so sampling
        # on it would let a caller choose which of its requests are judged.
        and sampled(uuid4().hex, settings.live_judge_sample_rate)
    ):
        # After the response is sent, so judging can never change or delay it.
        # Only a trace can hold the scores: without one, nothing is judged.
        background_tasks.add_task(
            live_judge,
            store=store,
            provider=provider,
            tracer=tracer,
            task=body.task,
            facts=body.source_data,
            text=response["output"]["text"],
            trace_id=trace.trace_id,
        )
    return ExecuteResponse(**response)
