"""The judge's spend and calls, shared by the prompt experiments and the live judge.

Every judge call, and every eval generation, is charged to its own caller,
`router_evals`, through the router's budget rule and store, so it counts inside
ROUTER_MONTHLY_BUDGET_USD and stops at PRODUCT_MONTHLY_BUDGETS["router_evals"]:
a member's bio is never paid for out of the judge's cap, nor the judge out of
the platform's.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from app.core.config import settings
from app.core.errors import exception_summary
from app.domain.ai_router import POLICIES, CompletionResult, ProviderError, Task
from app.domain.budget import blocked_by, caps_for, charge, log_crossings
from app.domain.judge import EVAL_PRODUCT, JUDGE_ATTEMPTS, RUBRICS, judge_source
from app.infra.providers import request_bytes
from app.infra.store import PostgresStore

logger = logging.getLogger(__name__)


class BudgetStop(Exception):
    """The eval cap, or a cap above it, is reached, or spend could not be saved."""


@dataclass
class JudgeBudget:
    """The router's own budget rule and store, for the eval caller."""

    store: Any
    task: Task
    #: Recorded on each spend row: prompt_experiment or live_judge.
    feature_id: str = "prompt_experiment"
    spent_usd: float = 0.0
    #: Set when spend could not be saved: every later call is refused, because
    #: a cap that cannot count is no cap.
    broken: str | None = None

    async def check(self) -> None:
        if self.broken:
            raise BudgetStop(self.broken)
        now = datetime.now(UTC)
        spend = await self.store.spend(EVAL_PRODUCT, self.task.value, now)
        if scope := blocked_by(spend, caps_for(settings, EVAL_PRODUCT, self.task.value)):
            raise BudgetStop(scope)

    async def record(self, billed: CompletionResult, model: str, *, input_ceiling: int) -> float:
        """Charge one call against the caps and save it; the cost charged."""
        cost, _ = charge(
            billed.estimated_cost_usd,
            billed.input_tokens,
            billed.output_tokens,
            input_ceiling=input_ceiling,
            output_ceiling=POLICIES[self.task].max_output_tokens,
        )
        self.spent_usd += cost
        try:
            await self._save(billed, model, cost)
        except Exception as exc:
            self.broken = "spend_not_saved"
            raise BudgetStop(self.broken) from exc
        return cost

    async def _save(self, billed: CompletionResult, model: str, cost: float) -> None:
        """Through the router's own request path: a request row under the eval
        caller (Postgres needs it as the usage row's parent), the usage, then
        the request settled, as the execute loop does."""
        request_id = f"eval_{uuid4().hex}"
        payload = {
            "feature_id": self.feature_id,
            "task": self.task.value,
            "taskrelation_id": request_id,
        }
        if isinstance(self.store, PostgresStore):
            await self.store.claim(
                EVAL_PRODUCT, request_id, payload, request_id, settings.model_policy_version
            )
        await self.store.record_usage(
            {
                "request_id": request_id,
                "product_id": EVAL_PRODUCT,
                "task": self.task.value,
                "provider": model.split("/", 1)[0],
                "model": model,
                "input_tokens": billed.input_tokens,
                "output_tokens": billed.output_tokens,
                "estimated_cost_usd": cost,
                "attempts": 1,
                "budget_usd": caps_for(settings, EVAL_PRODUCT, self.task.value).task_day,
            },
            datetime.now(UTC),
        )
        await self.store.put(EVAL_PRODUCT, request_id, payload, {"status": "completed"})
        now = datetime.now(UTC)
        spent = await self.store.spend(EVAL_PRODUCT, self.task.value, now)
        log_crossings(
            spent,
            cost,
            caps_for(settings, EVAL_PRODUCT, self.task.value),
            product=EVAL_PRODUCT,
            task=self.task.value,
        )


async def judge(
    provider: Any, budget: JudgeBudget, task: Task, facts: Any, text: str, model: str
) -> dict[str, float] | None:
    """The judge's scores, or None. A cap reached raises BudgetStop, so the
    item reports the budget stop and nothing more is tried."""
    for _ in range(JUDGE_ATTEMPTS):
        scores, worth_retrying = await judge_once(provider, budget, task, facts, text, model)
        if scores is not None or not worth_retrying:
            return scores
    return None


async def judge_once(
    provider: Any, budget: JudgeBudget, task: Task, facts: Any, text: str, model: str
) -> tuple[dict[str, float] | None, bool]:
    """One judge call: its scores, and whether another try could help."""
    rubric = RUBRICS[task]
    source = judge_source(facts if isinstance(facts, dict) else {}, text)
    ceiling = request_bytes(rubric.prompt, source)
    await budget.check()
    try:
        result = await provider.complete(
            task=task,
            source_data=source,
            model=model,
            max_tokens=rubric.max_tokens,
            system_prompt=rubric.prompt,
        )
    except ProviderError as exc:
        if exc.billed is not None:
            await budget.record(exc.billed, model, input_ceiling=ceiling)
        return None, exc.retryable
    await budget.record(result, model, input_ceiling=ceiling)
    scores = rubric.parse(result.output)
    # Well-formed JSON without valid ratings is worth one more try.
    return scores, scores is None


#: One live judge budget per store and task for the process, so a spend that
#: could not be saved stops every later live judge call, not just this one.
_LIVE_BUDGETS: dict[tuple[int, Task], JudgeBudget] = {}


def _live_budget(store: Any, task: Task) -> JudgeBudget:
    key = (id(store), task)
    if key not in _LIVE_BUDGETS:
        _LIVE_BUDGETS[key] = JudgeBudget(store, task, feature_id="live_judge")
    return _LIVE_BUDGETS[key]


def sampled(request_id: str, rate: float) -> bool:
    """Whether this request is in the live judge's sample, by a hash of an id.
    Pass an id the router made, never one the caller sent."""
    if rate <= 0:
        return False
    digest = hashlib.sha256(request_id.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


async def live_judge(
    *,
    store: Any,
    provider: Any,
    tracer: Any,
    task: Task,
    facts: dict[str, Any],
    text: str,
    trace_id: str,
) -> None:
    """Rate one completed bio and attach the scores to its trace.

    Runs after the response is sent, so it can never change or delay it, and
    it never raises. It spends as router_evals, checked before every call.
    Logs and scores carry no text: only the task, a reason or an error type.
    """
    model = settings.live_judge_model
    budget = _live_budget(store, task)
    try:
        scores = await judge(provider, budget, task, facts, text, model)
    except BudgetStop as exc:
        logger.info("live judge skipped task=%s reason=%s", task.value, exc)
        return
    except Exception as exc:
        logger.warning("live judge failed task=%s error=%s", task.value, exception_summary(exc))
        return
    if scores is None:
        logger.info("live judge gave no score task=%s", task.value)
        return
    tracer.score(trace_id, scores, {"judge": RUBRICS[task].version, "judge_model": model})
    tracer.flush()
