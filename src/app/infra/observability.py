from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from opentelemetry import context as otel_context

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class TraceHandle:
    reference: str | None = None
    span: Any = None
    trace_id: str | None = None

    def finish(self, status: str) -> None:
        if self.span is None:
            return
        try:
            self.span.update(metadata={"status": status})
            self.span.end()
        except Exception:
            logger.warning("langfuse_trace_finish_failed", exc_info=True)

    def start_generation(
        self,
        model: str,
        attempt: int,
        *,
        prompt: Any = None,
        prompt_version: str | None = None,
        prompt_source: str | None = None,
        prompt_sha256: str | None = None,
    ) -> GenerationHandle:
        if self.span is None:
            return GenerationHandle()
        try:
            generation = self.span.start_observation(
                name="model-call",
                as_type="generation",
                model=model,
                metadata={
                    "attempt": attempt,
                    **({"prompt_version": prompt_version} if prompt_version else {}),
                    **({"prompt_source": prompt_source} if prompt_source else {}),
                    **({"prompt_sha256": prompt_sha256} if prompt_sha256 else {}),
                },
                # Links the generation to its Langfuse prompt version, so
                # scores and costs roll up per prompt version.
                **({"prompt": prompt} if prompt is not None else {}),
            )
            return GenerationHandle(generation)
        except Exception:
            logger.warning("langfuse_generation_start_failed", exc_info=True)
            return GenerationHandle()


@dataclass
class GenerationHandle:
    generation: Any = None

    def finish(
        self,
        *,
        status: str,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        estimated_cost_usd: float | None = None,
        error_category: str | None = None,
    ) -> None:
        if self.generation is None:
            return
        try:
            metadata = {"status": status}
            if error_category:
                metadata["error_category"] = error_category
            self.generation.update(
                metadata=metadata,
                **(
                    {
                        "usage_details": {
                            "input_tokens": input_tokens,
                            "output_tokens": output_tokens,
                        }
                    }
                    if input_tokens is not None or output_tokens is not None
                    else {}
                ),
                **(
                    {"cost_details": {"total": estimated_cost_usd}}
                    if estimated_cost_usd is not None
                    else {}
                ),
            )
            self.generation.end()
        except Exception:
            logger.warning("langfuse_generation_finish_failed", exc_info=True)


class LangfuseTracer:
    def __init__(self, client: Any = None) -> None:
        self.client = client
        if self.client is not None or not settings.langfuse_enabled:
            return
        secret_key = settings.langfuse_secret_key.get_secret_value()
        if not settings.langfuse_public_key or not secret_key:
            return
        try:
            from langfuse import Langfuse

            self.client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=secret_key,
                host=settings.langfuse_host,
                environment=settings.environment,
            )
        except Exception:
            logger.warning("langfuse_client_init_failed", exc_info=True)
            self.client = None

    def start(
        self,
        *,
        request_id: str,
        product_id: str,
        feature_id: str,
        task: str,
        policy_version: str,
    ) -> TraceHandle:
        if self.client is None:
            return TraceHandle()
        try:
            # A true root: no trace_context (given a trace id alone, the SDK
            # invents a parent span that is never sent, and Langfuse shows a
            # stand-in root beside ai.execute), and an empty OTel context, so a
            # span some other instrumentation has open cannot adopt it.
            token = otel_context.attach(otel_context.Context())
            try:
                span = self.client.start_span(
                    name="ai.execute",
                    metadata={
                        "request_id": request_id,
                        "product_id": product_id,
                        "feature_id": feature_id,
                        "task": task,
                        "model_policy_version": policy_version,
                    },
                    version=policy_version,
                )
            finally:
                otel_context.detach(token)
            # Langfuse names the trace after its root span unless told, so the
            # trace and ai.execute showed as two "ai.execute" rows. The task
            # names the trace instead: bio_draft > ai.execute > model-call.
            span.update_trace(name=task)
            trace_id = span.trace_id
            # The trace id is random, so the log line is what ties a request
            # id to its trace before the trace reference is stored.
            logger.info("langfuse_trace_started request_id=%s trace_id=%s", request_id, trace_id)
            reference = self.client.get_trace_url(trace_id=trace_id)
            return TraceHandle(reference=reference, span=span, trace_id=trace_id)
        except Exception:
            logger.warning("langfuse_trace_start_failed", exc_info=True)
            return TraceHandle()

    def score(self, trace_id: str, scores: dict[str, float], metadata: dict[str, str]) -> None:
        """Attach numeric scores to a trace. Numbers and labels only: never the
        text that was scored. Never raises."""
        if self.client is None:
            return
        try:
            for name, value in scores.items():
                self.client.create_score(
                    name=name,
                    value=value,
                    trace_id=trace_id,
                    data_type="NUMERIC",
                    metadata=metadata,
                )
        except Exception:
            logger.warning("langfuse_score_failed", exc_info=True)

    def flush(self) -> None:
        if self.client is None:
            return
        try:
            self.client.flush()
        except Exception:
            logger.warning("langfuse_flush_failed", exc_info=True)
