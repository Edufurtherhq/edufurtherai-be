# Edufurther AI Router

Independent FastAPI service owning approved AI task authorization, model/provider policy,
budgets, bounded fallback, schema validation and Langfuse telemetry. It is not a crawler,
publisher, eligibility engine, or general agent runtime.

## Contract

`POST /api/v1/internal/ai/execute` accepts only registered products and registered tasks.
Calls require a short-lived signed service JWT and `Idempotency-Key`. Responses contain
candidate output only; no `verified` state is ever produced.

Tasks are authorized per product - sharing this router does not mean sharing a task surface.

| Product | Tasks |
|---|---|
| `scholarship_finder` | `scholarship_extraction`, `match_explanation` |
| `edufurther_agent` | `classify_source_page`, `split_list_candidates`, `extract_scholarship_facts`, `compare_official_evidence`, `extract_eligibility_requirements` |
| `edufurther_platform` | `bio_draft`, `bio_improve` |

Each task declares its own source-payload ceiling in `POLICIES`
([`src/app/domain/ai_router.py`](src/app/domain/ai_router.py)), measured against the JSON the
provider actually receives. They differ by orders of magnitude - classifying a page needs a
sample, splitting a list page needs the whole thing - so there is no single global limit.

Every response carries `prompt_version` alongside `model_policy_version`. Products persist it
with the facts they extract, so an accuracy regression can be traced back to the exact prompt
that produced it. Change a prompt's text, bump its version.

Adding a task means four edits, all in this service: the `Task` enum, its `POLICIES` entry,
its validator, and its `SYSTEM_PROMPTS` entry. `tests/test_task_registry.py` fails loudly if
any of the four is missed - without it a missing prompt surfaces at runtime as a misleading
`provider_unavailable`.

## Authentication

The execute endpoint uses short-lived, signed service JWTs. It does not use user sessions or
password authentication. See [`docs/authentication.md`](docs/authentication.md) for the complete
caller configuration, token claims, Swagger workflow, and failure responses. Onboarding a new
caller service? Start with [`docs/integration-scholarship-finder.md`](docs/integration-scholarship-finder.md).

## Run locally

```powershell
uv sync
uv run fastapi dev
```

Railway start command:

```text
uv run fastapi run main.py --host 0.0.0.0 --port $PORT
```

The root `main.py` entrypoint adds `src/` to the import path. Do not use
`uvicorn src.app.main:app` or `uvicorn app.main:app` from the repository root. If Uvicorn is
needed instead of the FastAPI CLI, use `uv run uvicorn main:app --host 0.0.0.0 --port $PORT`.

Copy `.env.example` to `.env` and provide the approved model(s), provider credentials consumed
by LiteLLM, and the service public key before making real calls. Provider and Langfuse choices
remain deployment decisions; this repository does not invent credentials or enable telemetry by
default.

Set `DATABASE_URL` to use the durable async PostgreSQL store. Run migrations explicitly before
starting the service; application startup never mutates the database:

```powershell
uv run alembic upgrade head
uv run fastapi dev
```

Logs are JSON on stdout (structlog), and every line, traceback and library log
is scrubbed first (`src/app/infra/log.py`): provider keys, the Langfuse secret,
the database password and service JWTs are masked by shape and by their
configured values. A caller's payload is never written: `source_data` and
`messages` keys are dropped, a model reply is logged by length, and an exception
is logged by type and raising line only (`core/errors.py`), never its message,
which can echo the request. The same rules
as the core backend's logs. `LOG_LEVEL` sets the level (default `INFO`).
Secrets in settings are `SecretStr`, so a settings dump never shows them.

## Prompts

System prompts are served from Langfuse when `LANGFUSE_PROMPTS_ENABLED=true`,
so a prompt can be edited, tested against datasets and promoted without a
deploy (`src/app/infra/prompts.py`). The code copy (`SYSTEM_PROMPTS`,
`PROMPT_VERSIONS`) is the fallback.

- **Name and label:** `router/<task>`, label `LANGFUSE_PROMPT_LABEL` (default
  `production`), cached in the process for `LANGFUSE_PROMPT_CACHE_SECONDS`
  (default 60).
- **Version:** each Langfuse prompt's config names its version,
  `{"version": "<task>-v<N>"}`, and that is what the response reports as
  `prompt_version`, in the pattern the platform stores. The Langfuse version
  number goes on the trace, which is linked to the prompt.
- **Refused, so the code copy is used instead:** a prompt that is not text,
  is over 32,768 characters, lacks `NEVER_VERIFIES` word for word, holds a
  `{{variable}}`, has no valid version, names a version older than the code
  copy's, reuses the code copy's version with different text, or reuses a
  version name already served with other text. So is Langfuse being off, slow
  (`LANGFUSE_PROMPT_TIMEOUT_SECONDS`, default 2) or down. A refusal logs one
  warning with the reason; every generation records the prompt text's sha256.
- **Fetched before the request is claimed,** so a slow fetch never leaves an
  Idempotency-Key in progress.
- **Starting out:** with `PYTHONPATH=src`, `uv run python evaluations/push_prompts.py`
  (dry run, then `--apply`) copies the code prompts into Langfuse as each task's first version.
- **Testing a new version:** `evaluations/experiment.py` compares a candidate label with
  `production` on the task's synthetic test set and says whether to promote it
  (evaluations README, "Prompt experiments"). Its spend is capped as its own caller,
  `router_evals`.
- **Refreshing the code copy:** when a Langfuse version wins its tests, copy its
  text and version into `SYSTEM_PROMPTS` and `PROMPT_VERSIONS` in a PR and
  update `tests/test_prompt_pins.py`, which fails whenever a prompt's text and
  version drift apart.

## Spend caps

Every call is checked against three caps before each attempt, fallbacks
included; the first one reached returns `budget_exhausted` with no model call:

| Cap | Setting | Period |
|---|---|---|
| Product and task, daily | `PRODUCT_TASK_BUDGETS` (`"product:task": usd`), else `DAILY_BUDGET_USD` | UTC day |
| Product, monthly | `PRODUCT_MONTHLY_BUDGETS` (`"product": usd`) | UTC month |
| Router-wide, monthly | `ROUTER_MONTHLY_BUDGET_USD` | UTC month |

The rule lives once, in `src/app/domain/budget.py`; both stores only report
spend, and `tests/test_budget_stores.py` pins them to the same figures.

- **Alerts:** the call that carries spend past 50% or 80% of any cap logs one
  warning, `budget threshold crossed scope=... threshold=...`, with the product,
  task, spend and cap (never the payload).
- **No price:** a call LiteLLM cannot price is charged at the most expensive
  rate in use (`UNPRICED_*_USD_PER_MTOK`, Sonnet 5.5) and logs a warning, so
  budgets over-count rather than miss spend.
- **Production:** the service refuses to start unless the router cap, a monthly
  cap for every product in `SERVICE_CALLERS`, and a daily cap and a rate limit
  for every task those products may call are all set explicitly.
- **Changing a cap** is a Railway variable change, not a code change: edit the
  variable, then deploy the staged change.
- Concurrent calls can overshoot a cap by the calls already in flight, each
  bounded by its task's `max_output_tokens`.

When `DATABASE_URL` is unset, development tests use the in-process store. That mode is not
appropriate for multiple workers or production because its idempotency, replay and budget state
is not shared.

Generate local service JWT keys without OpenSSL:

```powershell
uv run python scripts/generate_service_keys.py
```

The generated `.local-secrets/` directory is ignored by Git. Only the public key belongs in the
Router configuration.

Create a local caller assertion with the private key:

```powershell
uv run python scripts/create_service_token.py `
  --private-key .local-secrets/caller-private.pem `
  --kid scholarship-finder-2026 `
  --issuer scholarship-finder `
  --subject scholarship-finder-worker `
  --audience edufurther-ai-router
```

The command prints a short-lived JWT for the `Authorization: Bearer ...` header. The private key
never belongs in the Router or GitHub Actions migration secrets.

Database migrations are versioned in Git but run explicitly through the manual `Database migration`
GitHub Actions workflow. Configure `DATABASE_URL` as a secret on the selected GitHub environment;
the application does not migrate on startup.

## Live judge

With `LIVE_JUDGE_SAMPLE_RATE` above 0, the router rates that share of completed
`bio_draft` and `bio_improve` requests with `LIVE_JUDGE_MODEL`, using the same rubric
as the prompt experiments (`src/app/domain/judge.py`). The rating runs after the
response is sent, so it never changes or delays it, and any failure is dropped and
logged by type only. Which requests are sampled is decided by an id the router makes per
request, never the caller's `X-Request-ID`, so a caller can't choose what is judged.
`LIVE_JUDGE_MODEL` must be a model both bio tasks are routed to (`ROUTING_POLICY`), or the
router refuses to start: member text only goes to a model already chosen for it. If a
judge call's spend can't be saved, live judging stops until the router restarts.

- **Spend:** every judge call is checked and charged as `router_evals`, never as the
  caller, so judging can't use a product's cap. In production, a rate above 0 needs
  `PRODUCT_MONTHLY_BUDGETS["router_evals"]` and `PRODUCT_TASK_BUDGETS["router_evals:<task>"]`
  for both bio tasks, or startup refuses.
- **Data:** the judge model receives the request's facts and the bio, as the writing
  model did. Langfuse keeps only the numeric scores, the rubric version and the judge
  model, on the request's trace. A request with no trace is not judged.

## Production

[docs/production.md](docs/production.md) has the production settings, the launch steps
and who does each one. At launch production serves only `edufurther_platform`'s bio tasks.
