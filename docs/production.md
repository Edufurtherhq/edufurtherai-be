# Production launch

How the router's production environment is set up and brought up. Every step
here that touches production waits for the owner. CLAUDE.md lists the steps that
never run on an earlier go-ahead: secrets, money, migrations and anything
customer-facing.

## Scope at launch

Production serves one caller, `edufurther_platform`, and its two tasks,
`bio_draft` and `bio_improve`. Those are the tasks with test sets and measured
cost (`evaluations/README.md`).

The scholarship finder and the agent join later, each in its own change. That
change adds the caller to `SERVICE_CALLERS` and gives it a monthly cap, plus a
daily cap and a rate limit for every task it may call. Startup refuses to run
without them (`missing_guardrails` in `src/app/domain/budget.py`), so a caller
added without its caps cannot slip through.

## Railway service

Production runs as its own service, `edufurtherai-be-prod`, in the Edufurther
project's `production` environment, beside the core backend's
`edufurtherbe-prod`. Dev is `edufurtherai-be` in `development`.

| Setting | Production | Dev |
|---|---|---|
| Deploys from | `master`, through release PRs (CLAUDE.md, "Review and merge") | `development` |
| Start command | `uv run uvicorn main:app --host 0.0.0.0 --port 8080` | Same |
| Health check | `/health`, Railway's default timeout | Same |
| Restart policy | On failure, up to 10 retries (Railway's default) | Same |
| Pre-deploy command | None: production migrates only through the "Database migration" workflow | `uv run alembic upgrade head` |
| Sleep when idle | Off, so the first bio after a quiet spell has no cold start | On |
| Domain | `edufurtherai-be-prod-production.up.railway.app` | `edufurtherai-be-dev.up.railway.app` |

These live in the Railway dashboard, as the core backend's do. The repository
has no `railway.toml`: Railway no longer reads Config as Code for new services
and ends it for existing ones on 2027-01-01, and dev's deploys already ran the
dashboard values, not the file's.

## Settings

Set these on the router's production service in Railway. Values in angle
brackets are secrets or keys, and the owner supplies them. Never paste them into
a PR, an issue or a chat.

```env
ENVIRONMENT=production
ALLOW_UNAUTHENTICATED_DEVELOPMENT=false
SERVICE_JWT_REQUIRED_SCOPE=ai:execute
SERVICE_CALLERS={"edufurther_platform":{"subject":"edufurther-platform-worker","issuer":"edufurther-platform","audience":"edufurther-ai-router","keys":{"<kid>":"<the platform's production public key, PEM>"},"scopes":["ai:execute"]}}
PROVIDER_KEYS={"anthropic":"<production Anthropic key>"}
ROUTING_POLICY={"bio_draft":{"models":["anthropic/claude-sonnet-5-5","anthropic/claude-haiku-5-5"]},"bio_improve":{"models":["anthropic/claude-sonnet-5-5","anthropic/claude-haiku-5-5"]}}
ROUTER_MONTHLY_BUDGET_USD=50
PRODUCT_MONTHLY_BUDGETS={"edufurther_platform":25}
PRODUCT_TASK_BUDGETS={"edufurther_platform:bio_draft":5,"edufurther_platform:bio_improve":5}
PRODUCT_TASK_RATE_LIMITS={"edufurther_platform:bio_draft":20,"edufurther_platform:bio_improve":20}
DATABASE_URL=<production database URL>
LANGFUSE_ENABLED=true
LANGFUSE_PROMPTS_ENABLED=true
LANGFUSE_PROMPT_LABEL=production
LANGFUSE_HOST=<production Langfuse project host>
LANGFUSE_PUBLIC_KEY=<production Langfuse public key>
LANGFUSE_SECRET_KEY=<production Langfuse secret key>
LOG_LEVEL=INFO
```

Why these values:

- **Caps.**
  - The router's ceiling is $50 a month, and the platform's share is $25.
  - Each bio task gets $5 a day, so one bad day can use at most a fifth of the platform's month.
  - Each bio task is limited to 20 calls a minute.

  The owner chose these values (2026-12-21). Changing any of them is a money decision for the owner.
- **Models.**
  - Sonnet 5.5 comes first and Haiku 5.5 is the fallback.
  - In the 2026-12-21 comparison, both judges rated Sonnet's bios higher on both tasks.
  - At about $0.003 per bio, Sonnet costs roughly $1 a month at launch volume (`docs/decisions.md`).
- **Eval settings stay out of production.** `router_evals` and `EVAL_JUDGE_MODEL` are left out: experiments run in dev only.
- **The live judge starts off** (`LIVE_JUDGE_SAMPLE_RATE` unset, so 0). Turning it on is the owner's call. It needs `LIVE_JUDGE_SAMPLE_RATE=0.05`, `LIVE_JUDGE_MODEL=anthropic/claude-haiku-5-5`, `PRODUCT_MONTHLY_BUDGETS` with `"router_evals":5` added, and a `router_evals:bio_draft` and `router_evals:bio_improve` entry in `PRODUCT_TASK_BUDGETS` (README "Live judge").
- **A separate Langfuse project.** Production traces and prompts stay apart from dev experiments and their `candidate` labels, and the production project has its own keys.

## Launch steps

| # | Step | Who |
|---|---|---|
| 1 | Create the production Langfuse project and its keys | Owner |
| 2 | Seed the prompts: `uv run python evaluations/push_prompts.py --apply --label production` against the production project, after a dry run. Then check that each prompt resolves under `production` | Claude, after the owner's OK |
| 3 | Set the settings above on Railway. Done 2026-12-21 except `PROVIDER_KEYS`, `DATABASE_URL` and `SERVICE_CALLERS`. The start command and health check are set in the dashboard (Settings, Deploy): the CLI does not apply them | Owner; Claude set the rest with the owner's OK |
| 4 | Put the production `DATABASE_URL` in the GitHub `Edufurther / production` environment. Run the "Database migration" workflow from `master` | Owner |
| 5 | Deploy. Check `/health`, `/ready`, and that startup didn't refuse with "production needs explicit spend guardrails" | Owner deploys; the checks are read-only |
| 6 | Register the platform's production key in the core backend, and point the platform at the production router URL | Core backend session, with the owner's approval there |
| 7 | One synthetic `bio_draft` call end to end, with no person's text | Claude, after the owner's OK |

## After launch

- Code ships to production only through a release PR from `development` to `master` (CLAUDE.md, "Review and merge"). A release with a migration runs the "Database migration" workflow from `master` right after it merges, with the owner's OK.
- Prompts change only when the owner moves the `production` label in the production Langfuse project.
- Test candidates in dev first (`evaluations/README.md`).
- Each prompt change bumps its `PROMPT_VERSIONS` entry and the code copy, in the same PR.
- Rollback: redeploy the previous Railway deployment. A schema change follows expand/contract, so the previous release still runs on the new schema.
- Open before launch: rotate the OpenRouter key and the dev Neon database password. Production uses neither.
