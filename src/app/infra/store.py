import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from sqlalchemy import delete, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.domain.budget import Spend, periods
from app.infra.models import AIBudgetPeriod, AIIdempotencyKey, AIRequest, AIUsage


class RequestIdConflict(Exception):
    """Raised when a client-supplied X-Request-ID collides with a different request.

    request_id is a caller-suppliable correlation header, not an idempotency key, so a
    collision here is a distinct client error from an idempotency-key conflict.
    """


@dataclass
class IdempotencyRecord:
    digest: str
    response: dict[str, Any] | None


class MemoryStore:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str], IdempotencyRecord] = {}
        self.spent_usd = 0.0
        self.replayed_jtis: dict[tuple[str, str], datetime] = {}
        self.usage: list[dict[str, Any]] = []
        self.request_times: dict[tuple[str, str], list[datetime]] = {}

    @staticmethod
    def digest(payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    async def get(self, product: str, key: str) -> IdempotencyRecord | None:
        return self.records.get((product, key))

    async def put(
        self, product: str, key: str, payload: dict[str, Any], response: dict[str, Any]
    ) -> None:
        self.records[(product, key)] = IdempotencyRecord(self.digest(payload), response)

    async def claim_jti(self, issuer: str, jti: str, expires_at: datetime) -> bool:
        now = datetime.now(UTC)
        self.replayed_jtis = {
            identity: expiry for identity, expiry in self.replayed_jtis.items() if expiry > now
        }
        identity = (issuer, jti)
        if identity in self.replayed_jtis:
            return False
        self.replayed_jtis[identity] = expires_at
        return True

    async def record_usage(self, usage: dict[str, Any], now: datetime) -> None:
        self.usage.append({**usage, "recorded_at": now})
        self.spent_usd += float(usage.get("estimated_cost_usd") or 0)

    async def spend(self, product: str, task: str, now: datetime) -> Spend:
        """Spend in the periods `now` falls in. The rule that turns it into
        a decision is `domain.budget`, shared with PostgresStore."""
        day, month = periods(now)
        task_day = product_month = router_month = 0.0
        for item in self.usage:
            item_day, item_month = periods(item["recorded_at"])
            if item_month != month:
                continue
            cost = float(item.get("estimated_cost_usd") or 0)
            router_month += cost
            if item.get("product_id") == product:
                product_month += cost
                if item.get("task") == task and item_day == day:
                    task_day += cost
        return Spend(task_day, product_month, router_month)

    async def allow_rate_limit(self, product: str, task: str, limit: int) -> bool:
        if limit <= 0:
            return True
        now = datetime.now(UTC)
        key = (product, task)
        recent = [
            timestamp
            for timestamp in self.request_times.get(key, [])
            if timestamp > now - timedelta(minutes=1)
        ]
        if len(recent) >= limit:
            self.request_times[key] = recent
            return False
        recent.append(now)
        self.request_times[key] = recent
        return True


class PostgresStore:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    @staticmethod
    def digest(payload: dict[str, Any]) -> str:
        return MemoryStore.digest(payload)

    async def get(self, product: str, key: str) -> IdempotencyRecord | None:
        async with self.sessions() as session:
            row = await session.scalar(
                select(AIIdempotencyKey).where(
                    AIIdempotencyKey.product_id == product,
                    AIIdempotencyKey.idempotency_key == key,
                )
            )
            return IdempotencyRecord(row.request_digest, row.response) if row else None

    async def claim(
        self, product: str, key: str, payload: dict[str, Any], request_id: str, policy: str
    ) -> IdempotencyRecord | None:
        digest = self.digest(payload)
        try:
            async with self.sessions() as session:
                async with session.begin():
                    existing = await session.scalar(
                        select(AIIdempotencyKey)
                        .where(
                            AIIdempotencyKey.product_id == product,
                            AIIdempotencyKey.idempotency_key == key,
                        )
                        .with_for_update()
                    )
                    if existing:
                        return IdempotencyRecord(existing.request_digest, existing.response)
                    session.add(
                        AIRequest(
                            request_id=request_id,
                            product_id=product,
                            feature_id=payload["feature_id"],
                            task=payload["task"],
                            taskrelation_id=payload["taskrelation_id"],
                            request_digest=digest,
                            status="pending",
                            model_policy_version=policy,
                        )
                    )
                    await session.flush()
                    session.add(
                        AIIdempotencyKey(
                            product_id=product,
                            idempotency_key=key,
                            request_digest=digest,
                            request_id=request_id,
                        )
                    )
        except IntegrityError as exc:
            # A concurrent claimant won the unique-key race; read its outcome.
            winner = await self.get(product, key)
            if winner:
                return winner
            if "uq_ai_requests_request_id" in str(exc.orig):
                raise RequestIdConflict from exc
            raise
        return None

    async def put(
        self, product: str, key: str, payload: dict[str, Any], response: dict[str, Any]
    ) -> None:
        async with self.sessions() as session:
            async with session.begin():
                idem = await session.scalar(
                    select(AIIdempotencyKey)
                    .where(
                        AIIdempotencyKey.product_id == product,
                        AIIdempotencyKey.idempotency_key == key,
                    )
                    .with_for_update()
                )
                if idem:
                    idem.response = response
                    request = await session.scalar(
                        select(AIRequest)
                        .where(AIRequest.request_id == idem.request_id)
                        .with_for_update()
                    )
                    if request:
                        request.status = str(response["status"])
                        request.output = response.get("output")
                        request.trace_reference = response.get("trace_reference")

    async def check_connection(self) -> None:
        async with self.sessions() as session:
            await session.execute(text("SELECT 1"))

    async def claim_jti(self, issuer: str, jti: str, expires_at: datetime) -> bool:
        from app.infra.models import ServiceJTIReplay

        async with self.sessions() as session:
            async with session.begin():
                await session.execute(
                    delete(ServiceJTIReplay).where(ServiceJTIReplay.expires_at < func.now())
                )
                result = await session.execute(
                    insert(ServiceJTIReplay)
                    .values(issuer=issuer, jti=jti, expires_at=expires_at)
                    .on_conflict_do_nothing(constraint="uq_service_jti_replay_issuer_jti")
                )
                return cast(CursorResult[Any], result).rowcount == 1

    async def record_usage(self, usage: dict[str, Any], now: datetime) -> None:
        async with self.sessions() as session:
            async with session.begin():
                budget = float(usage.get("budget_usd", 0))
                cost = float(usage.get("estimated_cost_usd") or 0)
                session.add(
                    AIUsage(**{key: value for key, value in usage.items() if key != "budget_usd"})
                )
                await session.flush()
                period, _ = periods(now)
                await session.execute(
                    insert(AIBudgetPeriod)
                    .values(
                        product_id=usage["product_id"],
                        task=usage["task"],
                        period_start=period,
                        budget_usd=budget,
                        spent_usd=cost,
                    )
                    .on_conflict_do_update(
                        index_elements=["product_id", "task", "period_start"],
                        set_={
                            "spent_usd": AIBudgetPeriod.spent_usd + cost,
                            "updated_at": func.now(),
                        },
                    )
                )

    async def spend(self, product: str, task: str, now: datetime) -> Spend:
        """Spend in the periods `now` falls in, from the daily rows, in one
        query. The rule that turns it into a decision is `domain.budget`,
        shared with MemoryStore."""
        day, month = periods(now)
        next_month = (month + timedelta(days=32)).replace(day=1)
        spent = AIBudgetPeriod.spent_usd
        in_product = AIBudgetPeriod.product_id == product
        async with self.sessions() as session:
            row = (
                await session.execute(
                    select(
                        func.coalesce(
                            func.sum(spent).filter(
                                in_product,
                                AIBudgetPeriod.task == task,
                                AIBudgetPeriod.period_start == day,
                            ),
                            0,
                        ),
                        func.coalesce(func.sum(spent).filter(in_product), 0),
                        func.coalesce(func.sum(spent), 0),
                    ).where(
                        AIBudgetPeriod.period_start >= month,
                        AIBudgetPeriod.period_start < next_month,
                    )
                )
            ).one()
        return Spend(float(row[0]), float(row[1]), float(row[2]))

    async def allow_rate_limit(self, product: str, task: str, limit: int) -> bool:
        if limit <= 0:
            return True
        start = datetime.now(UTC) - timedelta(minutes=1)
        async with self.sessions() as session:
            count = await session.scalar(
                select(func.count(AIRequest.id)).where(
                    AIRequest.product_id == product,
                    AIRequest.task == task,
                    AIRequest.created_at > start,
                )
            )
            return int(count or 0) < limit
