<!--
Every PR follows CLAUDE.md "How to build". Delete a section only where it says
so. Plain text: no emoji, no em dashes.
-->

## What and why

<!-- One or two sentences: the change and the problem it solves. Link the issue if any. -->

**Tier:** 1 / 2 / 3 <!-- CLAUDE.md "Verification tiers". Tier 1 names the owner go-ahead below. -->
**Owner go-ahead (Tier 1 only):** <!-- date and where it was given, and what it covered -->

## Confidence check

- **Approach:**
- **Industry standard followed (by name):**
- **Bugs expected:**
- **Edge cases:**
- **Caller isolation:** <!-- can one product reach another's task, budget, data or key after this change? -->
- **Contract impact:** <!-- ExecuteResponse fields, error codes, settings, migrations; "none" if none -->

## Checklist

1.
2.

## Definition of Done

- [ ] <!-- testable statement, with the bug it guards against -->

## Decisions

<!--
One block per decision this PR makes. Each must pass the four tests; copy the
row into docs/decisions.md in this PR. Delete this section only if the PR makes
no decision (a rename, a doc fix).
-->

**Decision:**
- Options weighed:
- Build for now:
- Build to scale:
- Build securely:
- Industry standard:
- Chosen, and why:
- Needs the owner? <!-- money, legal or consent, product direction, irreversible prod step, access or secrets: yes/no and why -->

## Reuse

- **Reused:**
- **Consolidated (second copies removed in this PR):**
- **Copies that cannot be removed, and the test pinning them:**

## Verification

| Check | Result |
|---|---|
| ruff format --check, ruff check | |
| mypy src | |
| Tests touched (watched fail first) | |
| Mutation batch (Tier 1 and 2 guards) | |
| /security-review | |
| Local /code-review | |
| CI green on this head, then /code-reviewer | |

## Deploy and rollback

- **Settings or variables to set (by the owner):**
- **Migration:** none / expand / contract <!-- never both in one PR -->
- **Callers to warn before merge:** <!-- core, scholarship finder, agent; "none" if no response change -->
- **Rollback:**
