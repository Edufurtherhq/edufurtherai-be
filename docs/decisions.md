# Decisions

One row per decision a pull request makes: the choice, the options weighed and
why. Newest first. Record a decision here when it is the answer to a blocking
question (see "Decision principles" in `CLAUDE.md`), or when a later reader
would otherwise have to dig through PRs to learn why the code is the way it is.

When reversing a decision is expensive and a competent engineer would be
surprised by it, also write an ADR in `docs/adr/` (`NNNN-short-title.md`:
context, decision, options, consequences) and link it from the row.

A reversed decision keeps its row; add a new row that names the one it
replaces.

| Date | Decision | Options weighed | Why | PR / ADR |
|---|---|---|---|---|
| 2026-12-19 | GitHub code reviewer matches the core: Kimi (`kimi-k3`) by default, Claude (`claude-sonnet-5-5`, effort medium, $1.50 per review from `CLAUDE_MAX_BUDGET_USD`) as fallback, and every review falls back to the other model whichever was chosen or named. Sessions that see a fallback name the working model for later rounds | Claude first with Kimi fallback; one-way fallback as before; no fallback | Build for now: a failed review is rerun, not lost, so reviews never stall. Build securely: both reviewers read the base branch's rules and hold only their own key. Industry standard: provider failover. Owner to-do: add the `MOONSHOT_API_KEY` secret, then set `CODE_REVIEWER_PROVIDER=kimi` | Owner, via the question prompt |
| 2026-12-19 | AI spend is capped as a hierarchy: a router-wide hard cap of $50 a month, a monthly cap per product (edufurther_platform $25; edufurther_agent and scholarship_finder share what is left under the router cap until their models are chosen and measured), the existing daily caps kept for bursts, and alerts at 50% and 80%. Supersedes the October plan of $10-15 a day per bio task in production. Owner to-do: set a monthly workspace spend limit in the Anthropic Console slightly above $50 as a backstop | One router-wide cap only; per-product caps only; $25 for everything; $10-15 a day per bio task | Build for now: bios cost about $0.013 a call, so $25 covers about 1,900 a month against about 300 expected at launch. Build to scale: the total holds however many tasks or products are added, and a pipeline run cannot spend the platform's share. Build securely: a hard stop, not only an alert, plus a provider-side backstop the router cannot misconfigure. Industry standard: hierarchical budgets with alert thresholds, as in LiteLLM team and key budgets and provider workspace limits | Owner, via the question prompt |
| 2026-12-19 | Tier 1 work (auth, authorization, budgets and rate limits, idempotency, provider keys, migrations, the execute loop) waits for the owner's go-ahead on its checklist; a go-ahead covers that work for the rest of the session, except production migrations, secrets and access, money, widening a task or loosening auth, and anything unnamed | Core backend's standing approval for everything; owner approval per action | The router holds every provider key and sets the spend for all products; one session-level go-ahead keeps the work moving while the steps that cannot be undone still reach the owner | CLAUDE.md |
| 2026-12-19 | Adopt the core backend's build workflow, verification tiers, decision principles and DRY rule, adapted to the router | Keep AGENTS.md alone; copy the core's CLAUDE.md as is | One way of building across EduFurther services; the router-specific rules (verify only, provider keys, no `verified`, prompt versions) stay explicit | CLAUDE.md |
