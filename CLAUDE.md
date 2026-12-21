# CLAUDE.md - EduFurther AI Router

Working rules for coding sessions in this repository. Review rules (severity, what
to flag, how to write a finding) live in `AGENTS.md`; this file covers how to
build. Adapted 2026-12-19 from the EduFurther core backend's CLAUDE.md and its
build-workflow and project-conventions skills.

The repository is public. Write every commit, PR, issue and comment as if a
stranger will read it.

## What this service is

A thin, policy-owning router between EduFurther products and AI providers. It
owns task authorization per product, model and provider policy, budgets, rate
limits, schema validation and telemetry. It is not a crawler, publisher, agent
runtime or batch worker: one heavy job inside it would slow AI for every
product. Agent and pipeline code sits beside the router and calls it.

## Non-negotiables

1. **The router only verifies.** It never generates, holds or transmits a
   caller's private key. Callers sign short-lived RS256 service JWTs; the router
   holds only their public keys in `SERVICE_CALLERS`.
2. **Provider keys live only in the router's Railway variables.** No product
   holds one. They never reach a log line, exception message, trace or response.
3. **Secrets are `SecretStr`** in `core/config.py`, and every setting is read
   from there. No inline `os.environ`.
4. **Never log a caller's payload whole.** It may hold a person's own text.
5. **No model output is ever `verified`.** Every prompt carries
   `NEVER_VERIFIES`, and `validate_candidate` rejects the key.
6. **Change a prompt's text, bump its `PROMPT_VERSIONS` entry.**
7. **`ExecuteResponse` is a published contract.** New fields are optional;
   nothing is removed, renamed or retyped.
8. **One rule, one representation.** A predicate, mapping, constant, helper,
   schema or test double that exists in a second place is a defect. Search the
   whole pattern before building, and consolidate every copy in the same PR,
   never as a follow-up. Where a copy truly cannot go (the in-memory and
   Postgres stores, for example), pin the copies together with a test that runs
   both against the same cases and fails when they diverge.
9. **Every spend guardrail is explicit in production.** Budgets and rate limits
   are set for every product and task in use; never rely on a default.
10. **Migrations run explicitly**, through the manual `Database migration`
    workflow, never on startup. Schema changes are expand/contract across
    releases.
11. **Never lower a threshold** (coverage, lint, severity, budget ceilings in
    tests) to make a gate pass. A red gate is fixed in the build that found it.
12. **Nothing is pushed with a known bug or a corner cut.**

## How to build

Six steps, none skipped:

1. **Discuss** the change and what it touches.
2. **Confidence check**, written: approach, the bugs you expect, edge cases, the
   industry standard you are following by name, and caller isolation (can one
   product reach another's task, budget or data?).
3. **Numbered checklist** of the edits.
4. **Definition of Done**: testable statements, with the bugs to watch for.
5. **Implement.**
6. **Docs and code in one change**: README, `docs/`, `.env.example` and
   docstrings updated in the same PR as the code they describe.

Post the checklist and Definition of Done, then keep building when confidence is
high and the work is Tier 2 or 3. If confidence is not high, read more or ask.

**Tier 1 work waits for the owner's go-ahead on its checklist.** A go-ahead the
owner gives in a session covers that work for the rest of the session: build,
test and open the PR without asking again. It does not cover these, which wait
for the owner each time, whatever was approved earlier:

- running a migration against production, or any other irreversible or
  customer-facing step in production;
- creating, rotating or changing a secret, key or access grant
  (`SERVICE_CALLERS`, provider keys, GitHub environments, Railway variables);
- setting or changing a budget, rate limit, plan or anything else that moves
  money;
- widening a task to another product, or loosening authentication;
- anything the approved checklist did not name.

### Verification tiers

| Tier | What | Verification |
|---|---|---|
| 1 | Authentication, task authorization, budgets and rate limits, idempotency, provider key handling, migrations, the execute loop | Watch-fail tests, a mutation batch on the guards, review agents, owner go-ahead before building |
| 2 | Normal features: a new task, a validator, a prompt change, a new setting | Tests, the full gate, mutations on the new guard only |
| 3 | Renames, docs, comments | The gate only |

## Decision principles

- **Escalate only what blocks:** unsafe either way, expensive rework to undo, or
  a public contract that is breaking to change. Two reasonable options is not a
  blocker: take the one the existing pattern implies and state the assumption in
  the PR.
- **Decide by four tests:** build for now, build to scale, build securely, follow
  the industry standard. Record the choice, the options weighed and why in the
  PR body and as a row in `docs/decisions.md`.
- **Only these wait for the owner:** money or billing (provider choice, budget
  values, plan changes), legal or consent, a product direction with no recorded
  answer, anything irreversible or customer-facing in production, access or
  secrets. A go-ahead given earlier in the session does not stand in for these.
- **Verify before asserting.** Run one command (the branch, the file, the
  provider's or platform's docs) before claiming state or coding against a
  tool's behaviour. Read the platform's own docs first.
- **Write an ADR** (`docs/adr/NNNN-title.md`) only when reversing a decision is
  expensive and a competent engineer would be surprised by it. Otherwise the
  decision row is enough. An ADR also gets a row, pointing to it.

## Tests

- Watch every new test fail before it passes, and assert the positive case too.
- A security property is asserted on the failure path, not only on success: an
  authorization test must reach the policy check it names.
- A validator test feeds hostile shapes (lists, nested dicts, `None`, huge
  strings) because validators receive raw model output.

## Review and merge

1. Before pushing: `uv run ruff format --check`, `uv run ruff check src tests
   evaluations`, `uv run mypy src`, the test files the change touches, a
   mutation batch where the tier needs one, `/security-review`, and a local
   `/code-review` (medium effort; low for Tier 3).
2. After CI is green on that exact head: comment `/code-reviewer` on the PR.
3. Every finding is fixed or answered. P0 and P1 must be fixed; P2 if cheap.
   No merge without a completed review, however long a reviewer outage lasts.
4. Review, debug and audit passes report findings only. No edits until the fix
   and its impact are approved.
5. Before merging a new or changed `ExecuteResponse` field, warn every caller
   session (core, scholarship finder, agent).
6. **Merge without waiting** once CI is green on the exact head, both reviews
   have completed, and every finding is fixed or answered. Squash merge, delete
   the branch, and rebase any PR stacked on it. The steps that wait for the
   owner (production migrations, secrets, money, widening a task) are run
   separately from the merge and still wait.
7. **Branches, as the core backend.** Every PR targets `development`, which
   deploys to dev. `master` deploys to production, and only a release PR moves
   `development` to `master`: titled `release: <what ships>`, merged with a
   merge commit (`gh pr merge N --merge`, never squash, so the two branches
   never diverge), after CI is green on its exact head. It needs no review: its
   commits were reviewed into `development`. Open it right after a feature
   merges that should ship. Delete feature branches, never `development`.
8. **A production hotfix** branches from `master`, merges by PR with the full
   review, and is merged back into `development` the same day, so dev never
   lacks what production has.
9. **Production migrations run after the release merges**, from `master`,
   through the "Database migration" workflow, and still wait for the owner each
   time. Never as a Railway pre-deploy command: a rollback would then run an
   older `alembic upgrade head` against a newer database and fail.
   `master-guard.yml` flags a commit that reaches `master` without a PR; it
   detects, it does not prevent.

## Working conventions

- Layout: `src/app/{api,domain,infra,core}`. `domain` imports only `core`.
- Errors are RFC 9457 Problem Details (`api/errors.py`), with `code`,
  `retryable` and `request_id`.
- Health: `/health` (liveness, no I/O) and `/ready` (database check).
- Conventional Commits. Stacked PRs are fine; a stacked migration fixes its
  `down_revision` at merge time.
- Deferred work becomes a GitHub issue only when it is critical or impossible
  now, labelled `deferred` plus `roadmap` or `tech-debt`. Never a chat note.
- Delete merged branches and worktrees, and stop your own idle processes.
- Report in plain words, short: verdict first, evidence in a table.
- Ask the owner every question through the interactive question prompt
  (AskUserQuestion), with the options and a recommended one, never as a
  question buried in a reply. Group the questions a step needs into one prompt.
- Every PR fills in `.github/pull_request_template.md`.
