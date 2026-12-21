"""Spend caps: one rule for every store.

Three caps apply to every call, and the first one reached blocks it:

- the product and task's daily cap (`PRODUCT_TASK_BUDGETS`, else
  `DAILY_BUDGET_USD`), which stops one runaway job in a day;
- the product's monthly cap (`PRODUCT_MONTHLY_BUDGETS`), so one product cannot
  spend another's share;
- the router-wide monthly cap (`ROUTER_MONTHLY_BUDGET_USD`), the hard ceiling
  over everything.

Days and months are UTC. The stores only report what was spent
(`Spend`); whether that blocks a call, and which thresholds a call crossed,
is decided here, so the in-memory and Postgres stores cannot disagree on the
rule (pinned by `tests/test_budget_stores.py`).

The check runs before each attempt, so concurrent calls can overshoot a cap
by at most the calls already in flight, each bounded by its task's
`max_output_tokens`. That is the usual soft-limit trade-off: a hard
reservation would serialise every call on one row.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime

from app.core.config import Settings
from app.domain.ai_router import POLICIES
from app.domain.judge import EVAL_PRODUCT, RUBRICS

#: Alert when spend first reaches these fractions of a cap.
ALERT_THRESHOLDS = (0.5, 0.8)

#: What a call with no price is charged per million tokens: the most
#: expensive rate in use (Claude Sonnet 5.5, $2 in and $10 out, December
#: 2026). Raise it if a dearer model is added. Over-counting is the safe
#: error: a budget that misses spend is no budget.
UNPRICED_INPUT_USD_PER_MTOK = 2.0
UNPRICED_OUTPUT_USD_PER_MTOK = 10.0

logger = logging.getLogger(__name__)

TASK_DAY = "task_day"
PRODUCT_MONTH = "product_month"
ROUTER_MONTH = "router_month"


@dataclass(frozen=True)
class Spend:
    """What has been spent, in USD, in the periods a call is checked against."""

    task_day: float = 0.0
    product_month: float = 0.0
    router_month: float = 0.0

    def plus(self, cost: float) -> Spend:
        return Spend(self.task_day + cost, self.product_month + cost, self.router_month + cost)

    def minus(self, cost: float) -> Spend:
        return self.plus(-cost)


@dataclass(frozen=True)
class Caps:
    task_day: float
    product_month: float | None
    router_month: float | None

    def items(self) -> tuple[tuple[str, float | None], ...]:
        return (
            (TASK_DAY, self.task_day),
            (PRODUCT_MONTH, self.product_month),
            (ROUTER_MONTH, self.router_month),
        )


@dataclass(frozen=True)
class Crossing:
    scope: str
    threshold: float
    spent: float
    cap: float


def caps_for(settings: Settings, product: str, task: str) -> Caps:
    return Caps(
        task_day=settings.budget_for(product, task),
        product_month=settings.product_monthly_budgets.get(product),
        router_month=settings.router_monthly_budget_usd,
    )


def periods(now: datetime) -> tuple[date, date]:
    """The UTC day and the first day of the UTC month that `now` falls in."""
    day = now.astimezone(UTC).date()
    return day, day.replace(day=1)


def blocked_by(spend: Spend, caps: Caps) -> str | None:
    """The first cap that `spend` has reached, or None. A cap that is not
    set does not block; production refuses to start without them
    (`missing_guardrails`)."""
    for scope, cap in caps.items():
        if cap is not None and getattr(spend, scope) >= cap:
            return scope
    return None


def crossings(after: Spend, cost: float, caps: Caps) -> list[Crossing]:
    """The alert thresholds this call's `cost` carried spend across. Each
    threshold is crossed by exactly one call, so it is reported once."""
    before = after.minus(cost)
    found = []
    for scope, cap in caps.items():
        if cap is None or cap <= 0:
            continue
        for threshold in ALERT_THRESHOLDS:
            line = cap * threshold
            if getattr(before, scope) < line <= getattr(after, scope):
                found.append(Crossing(scope, threshold, getattr(after, scope), cap))
    return found


def log_crossings(spent: Spend, cost: float, caps: Caps, *, product: str, task: str) -> None:
    """Log each alert threshold this call's `cost` crossed, once. Every caller
    that records spend (the execute loop, the eval tool) logs through here."""
    for crossing in crossings(spent, cost, caps):
        logger.warning(
            "budget threshold crossed scope=%s product=%s task=%s "
            "threshold=%d%% spent_usd=%.4f cap_usd=%.2f",
            crossing.scope,
            product,
            task,
            round(crossing.threshold * 100),
            crossing.spent,
            crossing.cap,
        )


def charge(
    cost: object,
    input_tokens: object,
    output_tokens: object,
    *,
    input_ceiling: int,
    output_ceiling: int,
) -> tuple[float, bool]:
    """What to count for one call, and whether it was estimated.

    A real price is used as it is. With no usable price (missing, negative,
    NaN, not a number, or $0 for a call that used tokens, which is how
    LiteLLM reports a model missing from its price map) the call is charged
    at the most expensive rate in use, from its token counts, or from the
    ceilings when a count is missing too.
    """
    tokens_in = _count(input_tokens, input_ceiling)
    tokens_out = _count(output_tokens, output_ceiling)
    if isinstance(cost, int | float) and not isinstance(cost, bool):
        value = float(cost)
        if math.isfinite(value) and (value > 0 or (value == 0 and tokens_in == tokens_out == 0)):
            return value, False
    estimate = (
        tokens_in * UNPRICED_INPUT_USD_PER_MTOK + tokens_out * UNPRICED_OUTPUT_USD_PER_MTOK
    ) / 1_000_000
    return estimate, True


def _count(value: object, ceiling: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return ceiling


def missing_guardrails(settings: Settings) -> list[str]:
    """Every spend guardrail production needs and does not have, by name.

    A caller in `SERVICE_CALLERS` needs a monthly cap, and each task it may
    call needs its own daily cap and rate limit. Names only, never values.
    """
    missing = []
    if settings.router_monthly_budget_usd is None:
        missing.append("ROUTER_MONTHLY_BUDGET_USD")
    for product in sorted(settings.service_callers):
        if product not in settings.product_monthly_budgets:
            missing.append(f"PRODUCT_MONTHLY_BUDGETS[{product}]")
        for task in sorted(t.value for t, p in POLICIES.items() if product in p.allowed_products):
            key = f"{product}:{task}"
            if key not in settings.product_task_budgets:
                missing.append(f"PRODUCT_TASK_BUDGETS[{key}]")
            if settings.product_task_rate_limits.get(key, 0) <= 0:
                missing.append(f"PRODUCT_TASK_RATE_LIMITS[{key}]")
    if settings.live_judge_sample_rate > 0:
        # The live judge spends as router_evals, so its caps are explicit too.
        # No rate limit: the sample rate bounds its calls.
        if EVAL_PRODUCT not in settings.product_monthly_budgets:
            missing.append(f"PRODUCT_MONTHLY_BUDGETS[{EVAL_PRODUCT}]")
        for task in sorted(t.value for t in RUBRICS):
            if f"{EVAL_PRODUCT}:{task}" not in settings.product_task_budgets:
                missing.append(f"PRODUCT_TASK_BUDGETS[{EVAL_PRODUCT}:{task}]")
    return missing
