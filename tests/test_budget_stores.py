"""Pins MemoryStore and PostgresStore to the same spend figures.

The decision rule lives once, in domain/budget.py; the stores only report
spend. These cases run against both stores, so a store that sums a period
differently fails here. PostgresStore runs when DATABASE_URL is set (CI sets
it in the "Postgres store tests" step).
"""

import asyncio
import os
from datetime import UTC, datetime

import pytest

from app.domain.budget import Spend
from app.infra.store import MemoryStore, PostgresStore

DATABASE_URL = os.environ.get("DATABASE_URL")

NOW = datetime(2027, 3, 15, 12, 0, tzinfo=UTC)

#: (product, task, cost, when)
RECORDS = [
    ("pin_platform", "bio_draft", 0.25, NOW),
    ("pin_platform", "bio_draft", 0.5, datetime(2027, 3, 15, 0, 0, tzinfo=UTC)),
    # Same month, earlier day: monthly totals only.
    ("pin_platform", "bio_draft", 1.0, datetime(2027, 3, 14, 23, 59, tzinfo=UTC)),
    ("pin_platform", "bio_improve", 2.0, NOW),
    # Another product: the router's month only.
    ("pin_agent", "classify_source_page", 4.0, NOW),
    # Last month and next month: nothing.
    ("pin_platform", "bio_draft", 8.0, datetime(2027, 2, 28, 23, 59, tzinfo=UTC)),
    ("pin_platform", "bio_draft", 16.0, datetime(2027, 4, 1, 0, 0, tzinfo=UTC)),
]

CASES = [
    ("pin_platform", "bio_draft", Spend(0.75, 3.75, 7.75)),
    ("pin_platform", "bio_improve", Spend(2.0, 3.75, 7.75)),
    ("pin_agent", "classify_source_page", Spend(4.0, 4.0, 7.75)),
    ("pin_finder", "scholarship_extraction", Spend(0.0, 0.0, 7.75)),
]


def _usage(index: int, product: str, task: str, cost: float) -> dict[str, object]:
    return {
        "request_id": f"req_budget_pin_{index}",
        "product_id": product,
        "task": task,
        "provider": "anthropic",
        "model": "anthropic/test",
        "input_tokens": 1,
        "output_tokens": 1,
        "estimated_cost_usd": cost,
        "attempts": 1,
        "budget_usd": 1.0,
    }


async def _figures(store: MemoryStore | PostgresStore) -> list[Spend]:
    for index, (product, task, cost, when) in enumerate(RECORDS):
        await store.record_usage(_usage(index, product, task, cost), when)
    return [await store.spend(product, task, NOW) for product, task, _ in CASES]


def test_memory_store_spend():
    figures = asyncio.run(_figures(MemoryStore()))
    assert figures == [expected for _, _, expected in CASES]


@pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL is required")
def test_postgres_store_spend_matches_memory_store():
    asyncio.run(_postgres())


async def _postgres() -> None:
    from sqlalchemy import delete
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.infra.models import AIBudgetPeriod, AIRequest, AIUsage

    engine = create_async_engine(str(DATABASE_URL))
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    pin_products = ("pin_platform", "pin_agent", "pin_finder")

    async def clean() -> None:
        # Only this test's rows: products no caller has, and its request ids.
        async with sessions() as session:
            await session.execute(
                delete(AIUsage).where(AIUsage.request_id.like("req_budget_pin_%"))
            )
            await session.execute(
                delete(AIBudgetPeriod).where(AIBudgetPeriod.product_id.in_(pin_products))
            )
            await session.execute(
                delete(AIRequest).where(AIRequest.request_id.like("req_budget_pin_%"))
            )
            await session.commit()

    await clean()
    async with sessions() as session:
        for index, (product, task, _, _) in enumerate(RECORDS):
            session.add(
                AIRequest(
                    request_id=f"req_budget_pin_{index}",
                    product_id=product,
                    feature_id="pin",
                    task=task,
                    taskrelation_id="pin",
                    request_digest="pin",
                    status="completed",
                    model_policy_version="v1",
                )
            )
        await session.commit()
    try:
        postgres = await _figures(PostgresStore(sessions))
        memory = await _figures(MemoryStore())
        assert postgres == memory == [expected for _, _, expected in CASES]
    finally:
        await clean()
        await engine.dispose()
