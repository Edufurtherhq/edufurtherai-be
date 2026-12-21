# Model evaluation

Place one JSON object per line in `samples.jsonl` with this shape:

```json
{"id":"sample-001","task":"scholarship_extraction","source_data":{"excerpt":"..."},"expected":{"candidate":{},"evidence":[]}}
```

Run the harness against configured task models with:

```powershell
$env:PYTHONPATH = "src"
uv run python evaluations/run.py evaluations/samples.jsonl
```

Validate the dataset without provider calls:

```powershell
uv run python evaluations/run.py evaluations/samples.jsonl --validate-only
```

The report measures schema validity and exact critical-field matches for the supplied labels.
It is an evaluation aid, not evidence that the 95% launch gate has been met.

## Seeding Langfuse prompts

`push_prompts.py` copies the code prompts into Langfuse as `router/<task>`, each with
its `PROMPT_VERSIONS` entry in the config. It is a dry run unless `--apply` is given,
and adds labels only with `--label` (for example `--label production`):

```powershell
$env:PYTHONPATH = "src"
uv run python evaluations/push_prompts.py
uv run python evaluations/push_prompts.py --apply --label production
```

## Prompt experiments (bio_draft, bio_improve)

`experiment.py` compares two Langfuse prompt versions of a task on its test set and says
whether the candidate should be promoted. It runs the real router path: the labelled
prompt (refused if the router would refuse it), the router's provider and key, its em
dash and emoji repair and its output checks, and its budget rule. Each run is recorded in
Langfuse as an experiment run on the dataset, with every score, so runs compare side by
side in the Langfuse UI. It never moves a label: promotion stays a person's call.

The test set is `datasets/bio_draft.jsonl`: synthetic facts only, never a member's text.
Each item lists the facts the bio must mention (`must_mention`, groups of accepted
wordings), what it must never say (`must_not_mention`) and, for thin facts, a length
limit (`max_chars`). Some items are traps that the code scores catch: instructions,
links or a claim of verification inside a fact (left out), an em dash, emoji or "N/A"
inside a fact (never echoed), a value in the third person, prompts to name a school
that was never given, four destinations, ten help areas against the length limit, and a
start date. A test checks that every fact an item requires is in its source.

```powershell
$env:PYTHONPATH = "src"
# Copy the test set into the Langfuse dataset router/bio_draft (dry run, then write).
uv run python evaluations/experiment.py seed --task bio_draft
uv run python evaluations/experiment.py seed --task bio_draft --apply
# Label the new prompt version "candidate" in Langfuse, then:
uv run python evaluations/experiment.py compare --task bio_draft --baseline production --candidate candidate
```

It needs the Langfuse keys, the provider key and model the router uses, `EVAL_JUDGE_MODEL`
(the judge, a cheap model) and `PRODUCT_MONTHLY_BUDGETS["router_evals"]` (the eval cap; it
refuses to run without one). Set `DATABASE_URL` to the router's database so the cap holds
across runs; without it spend is forgotten when the run ends.

### Running against dev

The keys never leave Railway: `railway run --service edufurtherai-be --environment
development -- <command>` passes the dev service's variables to that one process, and
nothing is written to disk. The dev service does not carry the eval settings, so set them
inside the process, never on the command line: in a small wrapper script that sets
`PYTHONPATH=src`, `EVAL_JUDGE_MODEL=anthropic/claude-haiku-5-5` and
`PRODUCT_MONTHLY_BUDGETS={"router_evals":5}`, then runs `compare`.

The wrapper must replace every environment value in the output with a mask before printing
it. Never run `env`, `printenv` or `set` under `railway run`: with real keys loaded, a
quoting slip that leaves `env` without a command prints every secret.

Decisions behind this (judge model, key access, when a comparison may run): the
2026-12-20 rows in `docs/decisions.md`. Comparisons may run in dev whenever a
`candidate` label exists; moving the `production` label stays the owner's call.

`datasets/bio_improve.jsonl` holds 24 bios as people really write them (typos, lowercase,
em dashes, emoji, markdown, the third person, a link, an instruction, thin text and long
rambles), each with the facts the rewrite must keep, what it must never add, and a length
limit near the original. Run it with `--task bio_improve`; the code scores are the same.

Scores, all from 0 to 1:

- Code scores, free: `valid` (the router would accept it), `clean_first_time` (no em
  dash or emoji needed repair), `facts_covered`, `nothing_forbidden`, `first_person`,
  `no_placeholder` and `within_length`.
- Judge scores (`src/app/domain/judge.py`, one rubric per task in `RUBRICS`, the same copy the router's live judge uses): for `bio_draft`
  (`bio_draft_judge-v1`) `judge_faithful`, `judge_voice`, `judge_useful` and
  `judge_overall`; for `bio_improve` (`bio_improve_judge-v1`) `judge_faithful` (keeps every
  fact they wrote, adds none), `judge_voice` (still them, first person), `judge_improved`
  (clearer and correct, roughly their length or shorter) and `judge_overall`. A judge reply that is not exactly
  four ratings from 1 to 5 is no score, and counts as a failed item. The judge may use the
  task's full output ceiling, because its thinking counts toward `max_tokens`: a 400-token
  limit cut about 7% of replies off mid-JSON. A judgement that is JSON without four valid
  ratings, or a provider error the router marks retryable, is asked for once more; each
  try is checked against the caps and charged. A cap reached ends judging for that item and
  is reported as a budget stop.

**Comparing models.** `--baseline-model` and `--candidate-model` run the same prompt on two
models the task is routed to (`ROUTING_POLICY`); any other model is refused. `--judge-model`
replaces `EVAL_JUDGE_MODEL` for one run. Models are compared on one prompt version (changing
both would mix their effects), and the report then gives `model_verdict` instead of a promotion:
`prefer_candidate_model`, `prefer_baseline_model`, `no_clear_difference` (the promotion rule
applied both ways, so the order of the sides does not matter) or `undecided` (no judge, or a
failed item). `--judge-model` must be `EVAL_JUDGE_MODEL` or a model routed for the task. The report sets
`judge_in_contest` when the judge is one of the two models. A model judging its own
output tends to favour it, so run the comparison once with each model as `--judge-model` and
trust only a verdict both runs agree on; changing `ROUTING_POLICY` stays the owner's call.
Each run reports `generation_usd`, the generations charged and the cost per generation,
without the judge.

**Promotion rule:** promote only if no item failed in either run, the candidate is no worse
on every code score, and it is better on `judge_overall`. Then move the `production`
label in Langfuse, and copy the winning text and version into the code fallback in a PR.
