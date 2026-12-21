import math
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, SecretStr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TaskRoutingPolicy(BaseModel):
    models: list[str] = Field(min_length=1, max_length=8)

    @field_validator("models")
    @classmethod
    def validate_models(cls, models: list[str]) -> list[str]:
        for model in models:
            if (
                not model.strip()
                or "/" not in model
                or model.startswith("/")
                or model.endswith("/")
            ):
                raise ValueError("routing models must use a non-empty provider/model ID")
        if len(set(models)) != len(models):
            raise ValueError("routing models must not contain duplicates")
        return models


class ServiceCaller(BaseModel):
    subject: str = Field(min_length=1, max_length=128)
    issuer: str = Field(min_length=1, max_length=256)
    audience: str = Field(min_length=1, max_length=256)
    keys: dict[str, str] = Field(default_factory=dict)
    scopes: set[str] = Field(default_factory=set)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "development"
    allow_unauthenticated_development: bool = False
    service_name: str = "edufurther-ai-router"
    service_jwt_algorithm: str = "RS256"
    service_jwt_required_scope: str = ""
    service_callers: dict[str, ServiceCaller] = Field(default_factory=dict)
    primary_model: str = ""
    fallback_model: str = ""
    task_models: dict[str, str] = Field(default_factory=dict)
    provider_keys: dict[str, SecretStr] = Field(default_factory=dict)
    routing_policy: dict[str, TaskRoutingPolicy] = Field(default_factory=dict)
    model_policy_version: str = "ai-policy-v1"
    #: Daily cap for a product and task with no PRODUCT_TASK_BUDGETS entry.
    #: Production refuses to start unless every task has its own entry.
    daily_budget_usd: float = 25.0
    product_task_budgets: dict[str, float] = Field(default_factory=dict)
    #: Monthly caps, UTC months. Unset means no cap outside production;
    #: production refuses to start without them (domain/budget.py).
    router_monthly_budget_usd: float | None = None
    product_monthly_budgets: dict[str, float] = Field(default_factory=dict)
    product_task_rate_limits: dict[str, int] = Field(default_factory=dict)
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_host: str = "https://cloud.langfuse.com"
    #: Serve system prompts from Langfuse (infra/prompts.py). Needs
    #: LANGFUSE_ENABLED and its keys; anything wrong falls back to the code copy.
    langfuse_prompts_enabled: bool = False
    langfuse_prompt_label: str = Field(default="production", min_length=1, max_length=64)
    langfuse_prompt_cache_seconds: int = Field(default=60, ge=0, le=3600)
    langfuse_prompt_timeout_seconds: int = Field(default=2, ge=1, le=10)
    #: The model that judges eval runs (domain/judge.py). Unset, no judge runs.
    eval_judge_model: str = ""
    #: Share of completed bio requests the router's live judge rates, from 0
    #: (off) to 1. Charged to router_evals; production then needs its caps.
    live_judge_sample_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    #: The model that rates them. Required when the sample rate is above 0.
    live_judge_model: str = ""
    database_url: SecretStr = SecretStr("")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @field_validator(
        "daily_budget_usd",
        "router_monthly_budget_usd",
        "product_task_budgets",
        "product_monthly_budgets",
    )
    @classmethod
    def validate_budgets(cls, budgets: Any, info: ValidationInfo) -> Any:
        # One rule for every cap: finite and not negative. An "inf" or "nan"
        # cap would pass the production check and never block.
        values = budgets.items() if isinstance(budgets, dict) else [(info.field_name, budgets)]
        for name, value in values:
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"budget {name} must be a finite, non-negative amount")
        return budgets

    @model_validator(mode="after")
    def require_a_live_judge_model(self) -> Self:
        # A sample rate with no model would silently judge nothing.
        if self.live_judge_sample_rate > 0 and not self.live_judge_model.strip():
            raise ValueError("LIVE_JUDGE_MODEL is required when LIVE_JUDGE_SAMPLE_RATE is above 0")
        return self

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> object:
        # "info" and "Info" mean INFO; anything else fails at settings load
        # with a clear message instead of a ValueError deep in logging.
        return value.strip().upper() if isinstance(value, str) else value

    def budget_for(self, product_id: str, task: str) -> float:
        return self.product_task_budgets.get(f"{product_id}:{task}", self.daily_budget_usd)

    def rate_limit_for(self, product_id: str, task: str) -> int:
        return self.product_task_rate_limits.get(f"{product_id}:{task}", 0)


settings = Settings()
