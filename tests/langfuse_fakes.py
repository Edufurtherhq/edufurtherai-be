"""The one Langfuse tracing double for every test that needs one.

It records what the tracer sends, so a test can assert that no caller text
reaches Langfuse. Tests that need the real span tree use the real SDK instead
(test_router.test_the_execute_span_is_the_root_of_its_trace).
"""

from typing import Any


class FakeGeneration:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.updated: dict[str, Any] | None = None
        self.ended = False

    def update(self, **kwargs: Any) -> None:
        self.updated = kwargs

    def end(self) -> None:
        self.ended = True


class FakeSpan:
    def __init__(self, trace_id: str = "trace-id") -> None:
        self.trace_id = trace_id
        self.metadata: dict[str, Any] | None = None
        self.ended = False
        self.generation: FakeGeneration | None = None
        self.trace: dict[str, Any] = {}

    def update_trace(self, **kwargs: Any) -> None:
        self.trace.update(kwargs)

    def update(self, *, metadata: dict[str, Any]) -> None:
        self.metadata = metadata

    def end(self) -> None:
        self.ended = True

    def start_observation(self, **kwargs: Any) -> FakeGeneration:
        self.generation = FakeGeneration(**kwargs)
        return self.generation


class FakeLangfuse:
    """broken_spans or broken_scores make those calls raise, as an outage would."""

    def __init__(self, *, broken_spans: bool = False, broken_scores: bool = False) -> None:
        self.broken_spans, self.broken_scores = broken_spans, broken_scores
        self.span: FakeSpan | None = None
        self.span_kwargs: dict[str, Any] | None = None
        self.scores: list[dict[str, Any]] = []
        self.flushed = False

    def start_span(self, **kwargs: Any) -> FakeSpan:
        if self.broken_spans:
            raise RuntimeError("telemetry unavailable")
        self.span_kwargs = kwargs
        self.span = FakeSpan()
        return self.span

    def get_trace_url(self, *, trace_id: str) -> str:
        return f"https://langfuse.example/trace/{trace_id}"

    def create_score(self, **kwargs: Any) -> None:
        if self.broken_scores:
            raise RuntimeError("langfuse down")
        self.scores.append(kwargs)

    def flush(self) -> None:
        self.flushed = True
