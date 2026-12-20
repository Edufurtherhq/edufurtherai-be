import math
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.core.config import ServiceCaller, Settings
from app.domain.budget import (
    PRODUCT_MONTH,
    ROUTER_MONTH,
    TASK_DAY,
    Caps,
    Spend,
    blocked_by,
    caps_for,
    charge,
    crossings,
    missing_guardrails,
    periods,
)

CAPS = Caps(task_day=1.0, product_month=25.0, router_month=50.0)


@pytest.mark.parametrize(
    "spend, scope",
    [
        (Spend(0.0, 0.0, 0.0), None),
        (Spend(0.99, 24.99, 49.99), None),
        (Spend(1.0, 1.0, 1.0), TASK_DAY),
        (Spend(0.5, 25.0, 25.0), PRODUCT_MONTH),
        (Spend(0.5, 10.0, 50.0), ROUTER_MONTH),
        (Spend(2.0, 30.0, 60.0), TASK_DAY),
    ],
)
def test_blocked_by_names_the_first_cap_reached(spend, scope):
    assert blocked_by(spend, CAPS) == scope


def test_unset_monthly_caps_do_not_block():
    assert blocked_by(Spend(0.5, 1e9, 1e9), Caps(1.0, None, None)) is None


def test_a_zero_cap_blocks_everything():
    assert blocked_by(Spend(), Caps(0.0, None, None)) == TASK_DAY


def test_crossings_report_each_threshold_once():
    caps = Caps(task_day=10.0, product_month=None, router_month=None)
    # 4.9 -> 5.1 crosses 50% of the daily cap.
    found = crossings(Spend(5.1, 5.1, 5.1), 0.2, caps)
    assert [(c.scope, c.threshold) for c in found] == [(TASK_DAY, 0.5)]
    # The next call, already past 50%, crosses nothing.
    assert crossings(Spend(5.3, 5.3, 5.3), 0.2, caps) == []
    # Landing exactly on the line counts; starting on it does not.
    assert [c.threshold for c in crossings(Spend(8.0, 8.0, 8.0), 1.0, caps)] == [0.8]
    assert crossings(Spend(8.5, 8.5, 8.5), 0.5, caps) == []


def test_one_call_can_cross_both_thresholds_and_every_scope():
    found = crossings(Spend(0.9, 20.5, 40.5), 0.9, CAPS)
    assert {(c.scope, c.threshold) for c in found} == {
        (TASK_DAY, 0.5),
        (TASK_DAY, 0.8),
        (PRODUCT_MONTH, 0.8),
        (ROUTER_MONTH, 0.8),
    }
    crossing = next(c for c in found if c.scope == ROUTER_MONTH)
    assert crossing.spent == 40.5 and crossing.cap == 50.0


def test_a_free_call_crosses_nothing():
    assert crossings(Spend(5.0, 12.5, 25.0), 0.0, CAPS) == []


def test_charge_uses_a_real_price():
    assert charge(0.004, 10, 5, input_ceiling=100, output_ceiling=100) == (0.004, False)


@pytest.mark.parametrize("cost", [None, -1.0, math.nan, math.inf, "0.004", [], {}, True])
def test_charge_estimates_high_when_the_price_is_unusable(cost):
    value, estimated = charge(cost, 1_000_000, 1_000_000, input_ceiling=1, output_ceiling=1)
    assert estimated
    assert value == pytest.approx(12.0)


@pytest.mark.parametrize("tokens", [None, -5, "12", 1.5, True, {}])
def test_charge_falls_back_to_the_ceilings_when_counts_are_unusable(tokens):
    value, estimated = charge(
        None, tokens, tokens, input_ceiling=1_000_000, output_ceiling=1_000_000
    )
    assert estimated
    assert value == pytest.approx(12.0)


def test_periods_are_utc():
    # 23:30 on 31 Jan in UTC-5 is 1 Feb in UTC.
    local = datetime(2027, 1, 31, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
    assert periods(local) == (date(2027, 2, 1), date(2027, 2, 1))
    assert periods(datetime(2027, 3, 15, 12, tzinfo=UTC)) == (date(2027, 3, 15), date(2027, 3, 1))


def test_caps_for_reads_each_setting():
    settings = Settings(
        _env_file=None,
        daily_budget_usd=2.0,
        product_task_budgets={"edufurther_platform:bio_draft": 0.5},
        product_monthly_budgets={"edufurther_platform": 25.0},
        router_monthly_budget_usd=50.0,
    )
    assert caps_for(settings, "edufurther_platform", "bio_draft") == Caps(0.5, 25.0, 50.0)
    assert caps_for(settings, "edufurther_agent", "classify_source_page") == Caps(2.0, None, 50.0)


def _caller(name: str) -> ServiceCaller:
    return ServiceCaller(subject=name, issuer=name, audience="router")


def test_missing_guardrails_names_every_gap_for_each_caller():
    settings = Settings(
        _env_file=None, service_callers={"edufurther_platform": _caller("platform")}
    )
    assert missing_guardrails(settings) == [
        "ROUTER_MONTHLY_BUDGET_USD",
        "PRODUCT_MONTHLY_BUDGETS[edufurther_platform]",
        "PRODUCT_TASK_BUDGETS[edufurther_platform:bio_draft]",
        "PRODUCT_TASK_RATE_LIMITS[edufurther_platform:bio_draft]",
        "PRODUCT_TASK_BUDGETS[edufurther_platform:bio_improve]",
        "PRODUCT_TASK_RATE_LIMITS[edufurther_platform:bio_improve]",
    ]


def test_missing_guardrails_is_empty_when_everything_is_explicit():
    settings = Settings(
        _env_file=None,
        service_callers={"edufurther_platform": _caller("platform")},
        router_monthly_budget_usd=50.0,
        product_monthly_budgets={"edufurther_platform": 25.0},
        product_task_budgets={
            "edufurther_platform:bio_draft": 1.0,
            "edufurther_platform:bio_improve": 1.0,
        },
        product_task_rate_limits={
            "edufurther_platform:bio_draft": 30,
            "edufurther_platform:bio_improve": 30,
        },
    )
    assert missing_guardrails(settings) == []


def test_a_zero_rate_limit_is_missing_because_zero_means_unlimited():
    settings = Settings(
        _env_file=None,
        service_callers={"edufurther_platform": _caller("platform")},
        product_task_rate_limits={"edufurther_platform:bio_draft": 0},
    )
    assert "PRODUCT_TASK_RATE_LIMITS[edufurther_platform:bio_draft]" in missing_guardrails(settings)


@pytest.mark.parametrize(
    "field, value",
    [
        ("product_monthly_budgets", {"edufurther_platform": -1.0}),
        ("product_task_budgets", {"edufurther_platform:bio_draft": math.nan}),
        ("product_monthly_budgets", {"edufurther_platform": math.inf}),
        ("router_monthly_budget_usd", -5.0),
        ("daily_budget_usd", -1.0),
    ],
)
def test_settings_refuse_negative_or_non_finite_budgets(field, value):
    with pytest.raises(ValueError):
        Settings(_env_file=None, **{field: value})


def _import_main(**env: str) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if k not in {"DATABASE_URL", "ENVIRONMENT"}}
    return subprocess.run(
        [sys.executable, "-c", "import app.main"],
        # From tests/, so the repository's .env is not read.
        cwd=Path(__file__).parent,
        env=clean
        | {"PYTHONPATH": str(Path(__file__).parents[1] / "src"), "SERVICE_CALLERS": "{}", **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_production_refuses_to_start_without_explicit_guardrails():
    result = _import_main(ENVIRONMENT="production")
    assert result.returncode != 0
    assert "production needs explicit spend guardrails: ROUTER_MONTHLY_BUDGET_USD" in result.stderr


def test_production_starts_when_every_guardrail_is_explicit():
    result = _import_main(ENVIRONMENT="production", ROUTER_MONTHLY_BUDGET_USD="50")
    assert result.returncode == 0, result.stderr


def test_a_zero_price_for_a_call_that_used_tokens_is_no_price():
    value, estimated = charge(0.0, 1_000_000, 0, input_ceiling=1, output_ceiling=1)
    assert estimated and value == pytest.approx(2.0)
    # A call that used nothing really is free.
    assert charge(0.0, 0, 0, input_ceiling=1, output_ceiling=1) == (0.0, False)


@pytest.mark.parametrize("field", ["router_monthly_budget_usd", "daily_budget_usd"])
@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_scalar_caps_follow_the_same_finite_rule(field, value):
    with pytest.raises(ValueError):
        Settings(_env_file=None, **{field: value})
