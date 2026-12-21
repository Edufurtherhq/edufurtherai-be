"""Compare two Langfuse prompt versions of a task on its test set.

With PYTHONPATH=src (evaluations/README.md):

    uv run python evaluations/experiment.py seed --task bio_draft            # dry run
    uv run python evaluations/experiment.py seed --task bio_draft --apply
    uv run python evaluations/experiment.py compare --task bio_draft \
        --baseline production --candidate candidate

`compare` runs every dataset item through the router's provider with each
label's prompt, scores the replies (`bio_scorers.py`, then the judge in
`judge.py`), records both runs in Langfuse as experiment runs on the dataset,
and prints whether the candidate should be promoted. It never moves a label:
promotion is a person's decision in Langfuse.

Spend is charged to its own caller, `router_evals`, through the router's
budget rule and store, so it counts inside ROUTER_MONTHLY_BUDGET_USD and stops
at PRODUCT_MONTHLY_BUDGETS["router_evals"]. It refuses to start without that
cap. The cap holds across runs only with DATABASE_URL set (the shared store);
without it, the in-memory store forgets spend when the run ends.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from bio_scorers import CODE_SCORES, JUDGE_SCORE, bio_text, means, score_bio, verdict
from judge import RUBRICS, judge_source
from langfuse import Evaluation
from langfuse.api import NotFoundError

from app.core.config import settings
from app.domain.ai_router import POLICIES, CompletionResult, ProviderError, Task
from app.domain.budget import blocked_by, caps_for, charge, log_crossings
from app.infra.database import create_database
from app.infra.prompts import check_langfuse_prompt, prompt_name
from app.infra.providers import LiteLLMProvider, request_bytes
from app.infra.store import MemoryStore, PostgresStore

EVAL_PRODUCT = "router_evals"
DATASETS = {
    task: Path(__file__).parent / "datasets" / f"{task.value}.jsonl"
    for task in (Task.BIO_DRAFT, Task.BIO_IMPROVE)
}


def eval_store() -> MemoryStore | PostgresStore:
    """The router's shared store when DATABASE_URL is set, so the eval cap holds
    across runs; unpooled, because each run has its own event loop."""
    url = settings.database_url.get_secret_value()
    return PostgresStore(create_database(url, pooled=False)[1]) if url else MemoryStore()


class BudgetStop(Exception):
    """The eval cap, or a cap above it, is reached, or spend could not be saved."""


@dataclass
class EvalBudget:
    """The router's own budget rule and store, for the eval caller."""

    store: Any
    task: Task
    spent_usd: float = 0.0
    #: Set when spend could not be saved: every later call is refused, because
    #: a cap that cannot count is no cap.
    broken: str | None = None

    async def check(self) -> None:
        if self.broken:
            raise BudgetStop(self.broken)
        now = datetime.now(UTC)
        spend = await self.store.spend(EVAL_PRODUCT, self.task.value, now)
        if scope := blocked_by(spend, caps_for(settings, EVAL_PRODUCT, self.task.value)):
            raise BudgetStop(scope)

    async def record(self, billed: CompletionResult, model: str, *, input_ceiling: int) -> float:
        """Charge one call against the caps and save it; the cost charged."""
        cost, _ = charge(
            billed.estimated_cost_usd,
            billed.input_tokens,
            billed.output_tokens,
            input_ceiling=input_ceiling,
            output_ceiling=POLICIES[self.task].max_output_tokens,
        )
        self.spent_usd += cost
        try:
            await self._save(billed, model, cost)
        except Exception as exc:
            self.broken = "spend_not_saved"
            raise BudgetStop(self.broken) from exc
        return cost

    async def _save(self, billed: CompletionResult, model: str, cost: float) -> None:
        """Through the router's own request path: a request row under the eval
        caller (Postgres needs it as the usage row's parent), the usage, then
        the request settled, as the execute loop does."""
        request_id = f"eval_{uuid4().hex}"
        payload = {
            "feature_id": "prompt_experiment",
            "task": self.task.value,
            "taskrelation_id": request_id,
        }
        if isinstance(self.store, PostgresStore):
            await self.store.claim(
                EVAL_PRODUCT, request_id, payload, request_id, settings.model_policy_version
            )
        await self.store.record_usage(
            {
                "request_id": request_id,
                "product_id": EVAL_PRODUCT,
                "task": self.task.value,
                "provider": model.split("/", 1)[0],
                "model": model,
                "input_tokens": billed.input_tokens,
                "output_tokens": billed.output_tokens,
                "estimated_cost_usd": cost,
                "attempts": 1,
                "budget_usd": caps_for(settings, EVAL_PRODUCT, self.task.value).task_day,
            },
            datetime.now(UTC),
        )
        await self.store.put(EVAL_PRODUCT, request_id, payload, {"status": "completed"})
        now = datetime.now(UTC)
        spent = await self.store.spend(EVAL_PRODUCT, self.task.value, now)
        log_crossings(
            spent,
            cost,
            caps_for(settings, EVAL_PRODUCT, self.task.value),
            product=EVAL_PRODUCT,
            task=self.task.value,
        )


@dataclass
class Prompt:
    label: str
    text: str
    version: str
    client: Any


@dataclass
class Run:
    prompt: Prompt
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    model: str = ""
    #: What the generations cost, without the judge: the price of the model
    #: under test, per run.
    generation_usd: float = 0.0
    #: Generations that were charged, failed ones included, so the cost per
    #: generation is never inflated by items that failed after being billed.
    generations: int = 0


def load_items(task: Task) -> list[dict[str, Any]]:
    """The task's local test set, checked: synthetic or public text only."""
    rows = []
    for number, line in enumerate(DATASETS[task].read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("task") != task.value or not isinstance(row.get("source_data"), dict):
            raise ValueError(f"line {number}: not a {task.value} item")
        rows.append(row)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("item ids repeat")
    return rows


def dataset_name(task: Task) -> str:
    return prompt_name(task)


def item_id(task: Task, row_id: str) -> str:
    # Langfuse item ids are unique across every dataset in the project.
    return f"{dataset_name(task).replace('/', '-')}-{row_id}"


def seed(client: Any, task: Task, *, apply: bool) -> int:
    """Upsert the local test set into the task's Langfuse dataset."""
    rows = load_items(task)
    name = dataset_name(task)
    try:
        client.get_dataset(name)
        exists = True
    except NotFoundError:
        exists = False
    print(f"{name}: {'exists' if exists else 'missing'}, {len(rows)} item(s) to upsert")
    if not apply:
        return 0
    if not exists:
        client.create_dataset(name=name, description=f"Synthetic test set for {task.value}")
    for row in rows:
        client.create_dataset_item(
            dataset_name=name,
            id=item_id(task, row["id"]),
            input=row["source_data"],
            expected_output=row["expected"],
            metadata={"id": row["id"], "notes": row.get("notes", "")},
        )
    client.flush()
    print(f"{name}: upserted {len(rows)} item(s)")
    return 0


def item_keys(items: list[Any]) -> list[str]:
    """Each item's `metadata.id`, which ties its scores to it. An item without
    one, or sharing one, would merge with another item's results silently, so
    the whole set is refused instead."""
    keys = [_meta(item).get("id") for item in items]
    if not all(isinstance(key, str) and key for key in keys):
        raise SystemExit("every dataset item needs a metadata.id; add items with 'seed'")
    if len(set(keys)) != len(keys):
        raise SystemExit("dataset items share a metadata.id")
    return keys


def resolve(client: Any, task: Task, label: str) -> Prompt:
    """The prompt under `label`, held to the same checks the router applies."""
    found = client.get_prompt(
        prompt_name(task), label=label, type="text", cache_ttl_seconds=0, max_retries=0
    )
    if reason := check_langfuse_prompt(task, found.prompt, found.config):
        raise SystemExit(f"{prompt_name(task)}@{label}: the router would refuse it ({reason})")
    return Prompt(label, found.prompt, found.config["version"], found)


def run_label(
    client: Any,
    provider: Any,
    budget: EvalBudget,
    task: Task,
    prompt: Prompt,
    items: list[Any],
    *,
    model: str,
    judge_model: str | None,
) -> Run:
    run = Run(prompt, model=model)
    keys = item_keys(items)

    async def generate(*, item: Any, **_: Any) -> Any:
        key = _meta(item).get("id", "?")
        source = _field(item, "input")
        ceiling = request_bytes(prompt.text, source)
        try:
            await budget.check()
            result = await provider.complete(
                task=task,
                source_data=source,
                model=model,
                max_tokens=POLICIES[task].max_output_tokens,
                system_prompt=prompt.text,
            )
            # Await first, then add: two items run at once, and += across an await
            # would lose one item's cost.
            cost = await budget.record(result, model, input_ceiling=ceiling)
            run.generation_usd += cost
            run.generations += 1
        except BudgetStop as exc:
            run.failures[key] = f"budget:{exc}"
            return None
        except ProviderError as exc:
            run.failures[key] = exc.category
            if exc.billed is not None:
                try:
                    cost = await budget.record(exc.billed, model, input_ceiling=ceiling)
                    run.generation_usd += cost
                    run.generations += 1
                except BudgetStop as stop:
                    run.failures[key] = f"budget:{stop}"
            return None
        return result.output

    async def evaluate(*, input: Any, output: Any, expected_output: Any, metadata: Any, **_: Any):
        key = (metadata or {}).get("id", "?")
        if key in run.failures:
            # It never ran: no score at all, rather than zeros that read as a
            # regression in Langfuse.
            return []
        scores = score_bio(task, output, expected_output)
        text = bio_text(task, output)
        if judge_model and key not in run.failures:
            if text is None:
                # Refused by the router: the worst judge score, so both runs
                # are judged over the same items.
                scores.update({f"judge_{name}": 0.0 for name in RUBRICS[task].ratings})
            else:
                try:
                    judged = await _judge(provider, budget, task, input, text, judge_model)
                except BudgetStop as exc:
                    run.failures[key] = f"budget:{exc}"
                    return []
                if judged is None:
                    run.failures[key] = "judge_failed"
                else:
                    scores.update(judged)
        run.scores[key] = scores
        return [Evaluation(name=name, value=value) for name, value in scores.items()]

    # Called with no running event loop: the SDK runs the async task and
    # evaluator on a loop of its own, one per run.
    result = client.run_experiment(
        name=f"{prompt_name(task)} {prompt.label} {model}",
        # The model is in the name so two runs of one label on two models never
        # merge in Langfuse; the suffix keeps runs started in one second apart.
        run_name=(
            f"{prompt.label} {prompt.version} {model} "
            f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%S} {uuid4().hex[:6]}"
        ),
        description=f"{task.value} prompt {prompt.version} ({prompt.label}) on {model}",
        data=items,
        task=generate,
        evaluators=[evaluate],
        max_concurrency=2,
        metadata={
            "prompt_label": prompt.label,
            "prompt_version": prompt.version,
            "model": model,
            "judge": RUBRICS[task].version if judge_model else "none",
        },
    )
    run.url = getattr(result, "dataset_run_url", None)
    for key in keys:
        if key not in run.scores and key not in run.failures:
            run.failures[key] = "not_scored"
    return run


#: A judge reply that can't be read is asked for once more, when a second try
#: can help: well-formed JSON without four ratings from 1 to 5, or a provider
#: error the router itself marks retryable (a timeout, a rate limit). Errors the
#: router calls final, including a reply that is not JSON at all, follow its
#: rule and are not retried. One stray failure would otherwise block the
#: whole comparison. Each try is checked against the caps and charged.
JUDGE_ATTEMPTS = 2


async def _judge(
    provider: Any, budget: EvalBudget, task: Task, facts: Any, text: str, model: str
) -> dict[str, float] | None:
    """The judge's scores, or None. A cap reached raises BudgetStop, so the
    item reports the budget stop and nothing more is tried."""
    for _ in range(JUDGE_ATTEMPTS):
        scores, worth_retrying = await _judge_once(provider, budget, task, facts, text, model)
        if scores is not None or not worth_retrying:
            return scores
    return None


async def _judge_once(
    provider: Any, budget: EvalBudget, task: Task, facts: Any, text: str, model: str
) -> tuple[dict[str, float] | None, bool]:
    """One judge call: its scores, and whether another try could help."""
    rubric = RUBRICS[task]
    source = judge_source(facts if isinstance(facts, dict) else {}, text)
    ceiling = request_bytes(rubric.prompt, source)
    await budget.check()
    try:
        result = await provider.complete(
            task=task,
            source_data=source,
            model=model,
            max_tokens=rubric.max_tokens,
            system_prompt=rubric.prompt,
        )
    except ProviderError as exc:
        if exc.billed is not None:
            await budget.record(exc.billed, model, input_ceiling=ceiling)
        return None, exc.retryable
    await budget.record(result, model, input_ceiling=ceiling)
    scores = rubric.parse(result.output)
    # Well-formed JSON without valid ratings is worth one more try.
    return scores, scores is None


def report(
    task: Task, baseline: Run, candidate: Run, *, judged: bool, spent: float
) -> dict[str, Any]:
    base, cand = means(baseline.scores.values()), means(candidate.scores.values())
    failures = len(baseline.failures) + len(candidate.failures)
    promote, reason = verdict(base, cand, failures=failures, judged=judged)
    order = [*CODE_SCORES, *(n for n in sorted(set(base) | set(cand)) if n not in CODE_SCORES)]
    return {
        "task": task.value,
        "promote": promote,
        "reason": reason,
        "spent_usd": round(spent, 4),
        "scores": {n: {"baseline": base.get(n), "candidate": cand.get(n)} for n in order},
        "key_score": JUDGE_SCORE,
        "runs": {
            side: {
                "label": run.prompt.label,
                "version": run.prompt.version,
                "model": run.model,
                "generation_usd": round(run.generation_usd, 4),
                "generations": run.generations,
                "generation_usd_per_item": round(run.generation_usd / max(run.generations, 1), 5),
                "failures": run.failures,
                "url": run.url,
            }
            for side, run in (("baseline", baseline), ("candidate", candidate))
        },
    }


def model_verdict(baseline: Run, candidate: Run, *, judged: bool) -> tuple[str, str]:
    """Which of two models to prefer, by the promotion rule applied both ways.

    "undecided" whenever the evidence is incomplete (no judge, no scores, or any
    failed item), and "no_clear_difference" when neither side wins under the rule.
    """
    failures = len(baseline.failures) + len(candidate.failures)
    if not judged or failures or not baseline.scores or not candidate.scores:
        return "undecided", "model comparison: no judge scores or failed items; rerun first"
    base, cand = means(baseline.scores.values()), means(candidate.scores.values())
    if verdict(base, cand, failures=0, judged=True)[0]:
        return "prefer_candidate_model", f"model comparison: {candidate.model} wins under the rule"
    if verdict(cand, base, failures=0, judged=True)[0]:
        return "prefer_baseline_model", f"model comparison: {baseline.model} wins under the rule"
    return "no_clear_difference", "model comparison: neither model wins under the rule"


def compare(client: Any, args: argparse.Namespace) -> int:
    from app.main import ordered_models

    task = Task(args.task)
    if EVAL_PRODUCT not in settings.product_monthly_budgets:
        print(f'Set PRODUCT_MONTHLY_BUDGETS["{EVAL_PRODUCT}"] first: evals never run uncapped.')
        return 1
    judge_model = None if args.no_judge else (args.judge_model or settings.eval_judge_model or None)
    if not args.no_judge and judge_model is None:
        print("Set EVAL_JUDGE_MODEL, or pass --no-judge (then no verdict is given).")
        return 1
    if not settings.database_url.get_secret_value():
        if not args.allow_memory_store:
            print(
                "Set DATABASE_URL to the router's database so the eval cap holds across runs, "
                "or pass --allow-memory-store (the cap then holds within this run only)."
            )
            return 1
        print("Warning: no DATABASE_URL; the eval cap holds within this run only.")
    models = ordered_models(task.value)
    if not models:
        print(f"No model is configured for {task.value}.")
        return 1
    # Only models the router would route this task to: a comparison is about
    # what the router could serve, and an unrouted model has no agreed price.
    # The judge is the configured one or a model routed for this task: a model
    # with no agreed price is never called, by the judge either.
    if judge_model is not None and judge_model not in (settings.eval_judge_model, *models):
        print(f"--judge-model must be EVAL_JUDGE_MODEL or routed for {task.value}.")
        return 1
    base_model = args.baseline_model or models[0]
    cand_model = args.candidate_model or models[0]
    for chosen in (base_model, cand_model):
        if chosen not in models:
            print(f"{chosen} is not routed for {task.value}; routed: {', '.join(models)}.")
            return 1
    baseline, candidate = (
        resolve(client, task, args.baseline),
        resolve(client, task, args.candidate),
    )
    if baseline.version == candidate.version and base_model == cand_model:
        print(f"Both sides are {baseline.version} on {base_model}: nothing to compare.")
        return 1
    if base_model != cand_model and baseline.version != candidate.version:
        print(
            "Compare models on one prompt version, or prompts on one model: "
            "changing both mixes their effects."
        )
        return 1
    items = (
        [
            {
                "input": r["source_data"],
                "expected_output": r["expected"],
                "metadata": {"id": r["id"]},
            }
            for r in load_items(task)
        ]
        if args.local
        else client.get_dataset(dataset_name(task)).items
    )
    budget = EvalBudget(eval_store(), task)
    provider = LiteLLMProvider()
    runs = [
        run_label(
            client, provider, budget, task, prompt, items, model=model, judge_model=judge_model
        )
        for prompt, model in ((baseline, base_model), (candidate, cand_model))
    ]
    client.flush()
    out = report(task, *runs, judged=judge_model is not None, spent=budget.spent_usd)
    out["judge_model"] = judge_model
    if base_model != cand_model:
        # A model comparison: no prompt to promote, and routing is changed by
        # the owner, never by this tool. The verdict is symmetric, so it never
        # depends on which model was named baseline.
        out["promote"] = None
        out["model_verdict"], out["reason"] = model_verdict(*runs, judged=judge_model is not None)
        # A judge grading its own model's bios tends to favour them: run once
        # with each model as judge and trust only an agreeing verdict.
        out["judge_in_contest"] = judge_model in (base_model, cand_model)
    print(json.dumps(out, indent=2))
    return 0


def _meta(item: Any) -> dict[str, Any]:
    value = _field(item, "metadata")
    return value if isinstance(value, dict) else {}


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def main(argv: list[str]) -> int:
    from app.infra.observability import LangfuseTracer

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    seed_cmd = sub.add_parser("seed", help="upsert the local test set into Langfuse")
    seed_cmd.add_argument("--task", required=True, choices=[t.value for t in DATASETS])
    seed_cmd.add_argument("--apply", action="store_true", help="write to Langfuse")
    cmp_cmd = sub.add_parser("compare", help="run two prompt labels and give a verdict")
    cmp_cmd.add_argument("--task", required=True, choices=[t.value for t in DATASETS])
    cmp_cmd.add_argument("--baseline", default="production")
    cmp_cmd.add_argument("--candidate", required=True)
    cmp_cmd.add_argument("--baseline-model", help="a model routed for the task; default the first")
    cmp_cmd.add_argument("--candidate-model", help="a model routed for the task; default the first")
    cmp_cmd.add_argument("--judge-model", help="overrides EVAL_JUDGE_MODEL for this run")
    cmp_cmd.add_argument("--no-judge", action="store_true", help="code scores only, no verdict")
    cmp_cmd.add_argument("--local", action="store_true", help="use the local file, not Langfuse")
    cmp_cmd.add_argument(
        "--allow-memory-store",
        action="store_true",
        help="run without DATABASE_URL; the cap then holds within this run only",
    )
    args = parser.parse_args(argv)

    client = LangfuseTracer().client
    if client is None:
        print("Langfuse is not configured: set LANGFUSE_ENABLED and its keys.")
        return 1
    if args.command == "seed":
        return seed(client, Task(args.task), apply=args.apply)
    return compare(client, args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
