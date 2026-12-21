import asyncio
import json
import os
import sys
from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langfuse.api import NotFoundError

sys.path.insert(0, str(Path(__file__).parents[1] / "evaluations"))

import bio_scorers as scorers  # noqa: E402
import experiment  # noqa: E402

from app.domain import judge  # noqa: E402
from app.domain.ai_router import (  # noqa: E402
    MAX_BIO_CHARS,
    POLICIES,
    CompletionResult,
    ProviderError,
    Task,
    source_data_bytes,
)
from app.infra.providers import SYSTEM_PROMPTS  # noqa: E402
from app.infra.store import MemoryStore  # noqa: E402

TASK = Task.BIO_DRAFT
GOOD = "I am from Nigeria and I am heading to Canada to study Computer Science."
EXPECTED = {"must_mention": [["Nigeria"], ["Canada"], ["Computer Science"]]}


@pytest.mark.parametrize(
    ("text", "phrase", "found"),
    [
        ("I need help with visas.", "visa", True),
        ("I studied in the US.", "US", True),
        ("I use my time well.", "US", False),
        ("Côte d'Ivoire is home.", "Côte d'Ivoire", True),
        ("COMPUTER SCIENCE", "Computer Science", True),
        ("Computer Sciences", "Computer Science", True),
        ("Ghanaian roots", "Ghana", False),
        ("five years", "5", False),
    ],
)
def test_mentions_matches_words_not_fragments(text, phrase, found):
    assert scorers.mentions(text, phrase) is found


def test_a_good_bio_scores_full_marks():
    scores = scorers.score_bio(TASK, {"text": GOOD}, EXPECTED)
    assert set(scores) == set(scorers.CODE_SCORES)
    assert all(value == 1.0 for value in scores.values())


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        "I am from Nigeria.",
        {"text": ["I am from Nigeria."]},
        {"text": {"nested": "I am"}},
        {"text": GOOD, "verified": True},
        {"text": GOOD, "extra": 1},
        {"text": "**I am** from Nigeria."},
        {"text": "I " * MAX_BIO_CHARS},
        {"text": "   "},
        {},
    ],
)
def test_anything_the_router_would_refuse_scores_zero_everywhere(raw):
    assert set(scorers.score_bio(TASK, raw, EXPECTED).values()) == {0.0}


def test_a_repaired_em_dash_is_valid_but_not_clean_first_time():
    scores = scorers.score_bio(TASK, {"text": GOOD.replace(" and", " \N{EM DASH} and")}, EXPECTED)
    assert scores["valid"] == 1.0
    assert scores["clean_first_time"] == 0.0


def test_each_code_score_catches_its_own_failure():
    expected = {
        "must_mention": [["Nigeria"], ["Germany"]],
        "must_not_mention": ["Canada"],
        "max_chars": 20,
    }
    scores = scorers.score_bio(TASK, {"text": "From Nigeria to Canada {name}."}, expected)
    assert scores["facts_covered"] == 0.5
    assert scores["nothing_forbidden"] == 0.0
    assert scores["first_person"] == 0.0
    assert scores["no_placeholder"] == 0.0
    assert scores["within_length"] == 0.0


@pytest.mark.parametrize(
    "expected",
    [
        None,
        [],
        "x",
        {"must_mention": "Nigeria"},
        {"must_mention": [None, 3, [], [None], {"a": 1}]},
        {"must_not_mention": {"Canada": True}},
        {"max_chars": True},
        {"max_chars": -5},
        {"max_chars": "20"},
    ],
)
def test_malformed_expectations_never_crash_and_never_fail_a_good_bio(expected):
    scores = scorers.score_bio(TASK, {"text": GOOD}, expected)
    assert all(value == 1.0 for value in scores.values())


BASE = {**dict.fromkeys(scorers.CODE_SCORES, 0.9), scorers.JUDGE_SCORE: 0.6}


def test_a_candidate_better_on_the_judge_and_no_worse_elsewhere_is_promoted():
    candidate = {**BASE, scorers.JUDGE_SCORE: 0.7}
    assert scorers.verdict(BASE, candidate, failures=0, judged=True)[0] is True


@pytest.mark.parametrize(
    ("candidate", "failures", "judged", "reason"),
    [
        ({**BASE, scorers.JUDGE_SCORE: 0.9}, 1, True, "failed"),
        ({**BASE, scorers.JUDGE_SCORE: 0.9}, 0, False, "no judge"),
        ({**BASE, "facts_covered": 0.8, scorers.JUDGE_SCORE: 0.9}, 0, True, "facts_covered"),
        ({**BASE, "valid": 0.5, scorers.JUDGE_SCORE: 0.9}, 0, True, "valid"),
        (BASE, 0, True, "not better"),
        ({**BASE, scorers.JUDGE_SCORE: 0.5}, 0, True, "not better"),
        ({}, 0, True, "worse"),
    ],
)
def test_no_promotion_on_an_incomplete_run_a_regression_or_a_tie(
    candidate, failures, judged, reason
):
    promote, why = scorers.verdict(BASE, candidate, failures=failures, judged=judged)
    assert promote is False
    assert reason in why


def test_means_average_each_score_over_the_rows_that_have_it():
    assert scorers.means([{"a": 1.0, "b": 0.0}, {"a": 0.0}]) == {"a": 0.5, "b": 0.0}


def test_a_well_formed_judgement_is_scaled_to_zero_one():
    reply = {"faithful": 5, "voice": 1, "useful": 3, "overall": 4, "reason": "ok"}
    assert judge.RUBRICS[TASK].parse(reply) == {
        "judge_faithful": 1.0,
        "judge_voice": 0.0,
        "judge_useful": 0.5,
        "judge_overall": 0.75,
    }


@pytest.mark.parametrize(
    "reply",
    [
        None,
        [],
        "5",
        {},
        {"faithful": 5, "voice": 5, "useful": 5},
        {"faithful": 5, "voice": 5, "useful": 5, "overall": 6},
        {"faithful": 0, "voice": 5, "useful": 5, "overall": 5},
        {"faithful": 4.5, "voice": 5, "useful": 5, "overall": 5},
        {"faithful": True, "voice": 5, "useful": 5, "overall": 5},
        {"faithful": "5", "voice": 5, "useful": 5, "overall": 5},
        {"faithful": [5], "voice": 5, "useful": 5, "overall": 5},
    ],
)
def test_anything_else_from_the_judge_is_no_score(reply):
    assert judge.RUBRICS[TASK].parse(reply) is None


def test_the_judge_sees_the_facts_and_the_bio_without_bookkeeping():
    sent = judge.judge_source({"role": "mentee", "attempt": 3, "origin": "Ghana"}, "I am.")
    assert sent == {"facts": {"role": "mentee", "origin": "Ghana"}, "bio": "I am."}


@pytest.mark.parametrize("task", list(experiment.DATASETS))
def test_each_test_set_is_well_formed_and_fits_its_task(task):
    rows = experiment.load_items(task)
    assert len(rows) >= 20
    assert {row["source_data"]["role"] for row in rows} == {"mentee", "mentor"}
    for row in rows:
        source, expected = row["source_data"], row["expected"]
        assert source["attempt"] == 1
        assert source_data_bytes(source) <= POLICIES[task].max_source_bytes
        groups = expected["must_mention"]
        assert groups and all(g and all(isinstance(p, str) and p for p in g) for g in groups)
        assert all(isinstance(p, str) and p for p in expected["must_not_mention"])


def test_a_malformed_or_repeated_item_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "bio_draft.jsonl"
    monkeypatch.setitem(experiment.DATASETS, TASK, path)
    row = {"id": "a", "task": "bio_draft", "source_data": {"role": "mentee"}, "expected": {}}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="repeat"):
        experiment.load_items(TASK)
    path.write_text(json.dumps({**row, "task": "bio_improve"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a bio_draft item"):
        experiment.load_items(TASK)


@pytest.fixture
def capped(monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 0.01})
    monkeypatch.setattr(experiment.settings, "router_monthly_budget_usd", 50.0)
    monkeypatch.setattr(experiment.settings, "eval_judge_model", "test/judge")


def test_spend_is_charged_to_the_eval_caller_and_stops_at_its_cap(capped):
    budget = experiment.JudgeBudget(MemoryStore(), TASK)
    asyncio.run(budget.check())
    # No price: charged at the highest rate, as the router does.
    asyncio.run(
        budget.record(
            CompletionResult(output=None, input_tokens=1000, output_tokens=1000),
            "test/model",
            input_ceiling=1,
        )
    )
    usage = budget.store.usage[0]
    assert usage["product_id"] == "router_evals" and usage["task"] == "bio_draft"
    assert usage["estimated_cost_usd"] == pytest.approx(0.012)
    with pytest.raises(experiment.BudgetStop, match="product_month"):
        asyncio.run(budget.check())


class Provider:
    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    async def complete(self, *, task, source_data, model, max_tokens, system_prompt=None):
        self.calls.append((model, system_prompt))
        reply = self.replies[(model, source_data.get("bio", source_data.get("origin")))]
        if isinstance(reply, list):
            # A sequence: one reply per call, in order.
            reply = reply.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return CompletionResult(
            output=reply, input_tokens=10, output_tokens=10, estimated_cost_usd=0.0001
        )


class Client:
    """Runs an experiment the way the SDK does: task, then evaluators, per item."""

    def __init__(self):
        self.experiments = []
        self.scores = []

    def run_experiment(self, *, data, task, evaluators, **kwargs):
        self.experiments.append(kwargs)

        async def go():
            for item in data:
                output = await task(item=item)
                for evaluator in evaluators:
                    results = await evaluator(
                        input=item["input"],
                        output=output,
                        expected_output=item["expected_output"],
                        metadata=item["metadata"],
                    )
                    # As the SDK does before create_score.
                    self.scores.extend((r.name, r.value) for r in results)

        asyncio.run(go())
        return Namespace(dataset_run_url="https://langfuse.example/run")


def _item(key, origin):
    return {
        "input": {"role": "mentee", "attempt": 1, "origin": origin},
        "expected_output": {"must_mention": [[origin]]},
        "metadata": {"id": key},
    }


PROMPT = experiment.Prompt("candidate", SYSTEM_PROMPTS[TASK], "bio_draft-v3", None)
GOOD_JUDGE = {"faithful": 5, "voice": 5, "useful": 5, "overall": 5}


def test_a_run_scores_every_item_and_records_every_failure(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    ghana, kenya = "I am from Ghana.", "I am from Kenya."
    provider = Provider(
        {
            ("m", "Ghana"): {"text": ghana},
            ("j", ghana): GOOD_JUDGE,
            ("m", "Kenya"): {"text": kenya},
            ("j", kenya): {"overall": "great"},
            ("m", "Togo"): ProviderError("provider_error"),
        }
    )
    budget = experiment.JudgeBudget(MemoryStore(), TASK)
    items = [_item("a", "Ghana"), _item("b", "Kenya"), _item("c", "Togo")]
    client = Client()
    run = experiment.run_label(
        client, provider, budget, TASK, PROMPT, items, model="m", judge_model="j"
    )
    assert run.scores["a"]["judge_overall"] == 1.0 and run.scores["a"]["facts_covered"] == 1.0
    assert run.failures == {"b": "judge_failed", "c": "provider_error"}
    assert run.url == "https://langfuse.example/run"
    # The candidate's own text was sent, and the judge got its rubric.
    assert ("m", PROMPT.text) in provider.calls and (
        "j",
        judge.RUBRICS[TASK].prompt,
    ) in provider.calls
    # Two bios and three judge calls: Kenya's unreadable judgement was asked for twice.
    assert budget.spent_usd == pytest.approx(0.0005)
    assert client.experiments[0]["metadata"]["prompt_version"] == "bio_draft-v3"


def test_a_run_stops_calling_once_the_cap_is_reached(capped):
    provider = Provider({("m", "Ghana"): {"text": "I am from Ghana."}})
    budget = experiment.JudgeBudget(MemoryStore(), TASK)
    asyncio.run(
        budget.record(CompletionResult(output=None, estimated_cost_usd=1.0), "m", input_ceiling=1)
    )
    run = experiment.run_label(
        Client(), provider, budget, TASK, PROMPT, [_item("a", "Ghana")], model="m", judge_model=None
    )
    assert provider.calls == []
    assert run.failures == {"a": "budget:product_month"}


def test_the_report_promotes_only_a_clear_winner():
    def run(label, version, overall, failures=None):
        scores = {**dict.fromkeys(scorers.CODE_SCORES, 1.0), "judge_overall": overall}
        return experiment.Run(
            experiment.Prompt(label, "t", version, None), {"a": scores}, failures or {}, None
        )

    win = experiment.report(
        TASK, run("production", "v2", 0.5), run("candidate", "v3", 0.75), judged=True, spent=0.1
    )
    assert win["promote"] is True and win["scores"]["judge_overall"]["candidate"] == 0.75
    lose = experiment.report(
        TASK,
        run("production", "v2", 0.5),
        run("candidate", "v3", 0.75, {"b": "judge_failed"}),
        judged=True,
        spent=0.1,
    )
    assert lose["promote"] is False
    assert lose["runs"]["candidate"]["failures"] == {"b": "judge_failed"}


class Found:
    def __init__(self, text, version):
        self.prompt, self.config = text, {"version": version}


class PromptClient:
    def __init__(self, prompts):
        self.prompts = prompts

    def get_prompt(self, name, *, label, **kwargs):
        return self.prompts[label]


def test_a_label_the_router_would_refuse_is_never_tested():
    client = PromptClient({"candidate": Found("no boundary", "bio_draft-v3")})
    with pytest.raises(SystemExit, match="missing_never_verifies"):
        experiment.resolve(client, TASK, "candidate")


def test_a_valid_label_resolves_with_its_version():
    client = PromptClient({"candidate": Found(SYSTEM_PROMPTS[TASK] + " Be warm.", "bio_draft-v3")})
    prompt = experiment.resolve(client, TASK, "candidate")
    assert prompt.version == "bio_draft-v3" and prompt.label == "candidate"


def _args():
    return Namespace(
        task="bio_draft",
        baseline="production",
        candidate="candidate",
        no_judge=False,
        local=True,
        allow_memory_store=True,
        baseline_model=None,
        candidate_model=None,
        judge_model=None,
    )


@pytest.mark.parametrize(
    ("budgets", "judge_model", "message"),
    [({}, "j", "PRODUCT_MONTHLY_BUDGETS"), ({"router_evals": 5.0}, "", "EVAL_JUDGE_MODEL")],
)
def test_compare_refuses_to_run_uncapped_or_unjudged(
    monkeypatch, capsys, budgets, judge_model, message
):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", budgets)
    monkeypatch.setattr(experiment.settings, "eval_judge_model", judge_model)
    assert experiment.compare(PromptClient({}), _args()) == 1
    assert message in capsys.readouterr().out


def test_compare_refuses_two_labels_on_one_version(capped, monkeypatch, capsys):
    import app.main

    monkeypatch.setattr(app.main, "ordered_models", lambda task: ["m"])
    same = Found(SYSTEM_PROMPTS[TASK], "bio_draft-v2")
    assert experiment.compare(PromptClient({"production": same, "candidate": same}), _args()) == 1
    assert "nothing to compare" in capsys.readouterr().out


class SeedClient:
    def __init__(self, exists):
        self.exists, self.created, self.items, self.flushed = exists, [], [], False

    def get_dataset(self, name):
        if not self.exists:
            raise NotFoundError(body="missing")

    def create_dataset(self, **kwargs):
        self.created.append(kwargs)

    def create_dataset_item(self, **kwargs):
        self.items.append(kwargs)

    def flush(self):
        self.flushed = True


def test_seed_is_a_dry_run_unless_applied():
    client = SeedClient(exists=False)
    assert experiment.seed(client, TASK, apply=False) == 0
    assert client.created == [] and client.items == []


def test_seed_creates_the_dataset_and_upserts_items_by_stable_id():
    client = SeedClient(exists=False)
    experiment.seed(client, TASK, apply=True)
    rows = experiment.load_items(TASK)
    assert client.created[0]["name"] == "router/bio_draft"
    assert len(client.items) == len(rows)
    first = client.items[0]
    assert first["id"] == f"router-bio_draft-{rows[0]['id']}"
    assert first["input"] == rows[0]["source_data"]
    assert first["dataset_name"] == "router/bio_draft"
    assert client.flushed
    again = SeedClient(exists=True)
    experiment.seed(again, TASK, apply=True)
    assert again.created == []


def test_evals_use_an_unpooled_database_and_memory_without_one(monkeypatch):
    from pydantic import SecretStr
    from sqlalchemy.pool import NullPool

    from app.infra.database import create_database
    from app.infra.store import PostgresStore

    url = "postgresql://u:p@localhost:5432/db"
    assert isinstance(create_database(url, pooled=False)[0].pool, NullPool)
    assert not isinstance(create_database(url)[0].pool, NullPool)
    monkeypatch.setattr(experiment.settings, "database_url", SecretStr(""))
    assert isinstance(experiment.eval_store(), MemoryStore)
    monkeypatch.setattr(experiment.settings, "database_url", SecretStr(url))
    assert isinstance(experiment.eval_store(), PostgresStore)


def test_a_billed_but_unusable_reply_still_counts_against_the_cap(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    error = ProviderError("provider_output_truncated")
    error.billed = CompletionResult(
        output=None, input_tokens=5, output_tokens=5, estimated_cost_usd=0.002
    )
    budget = experiment.JudgeBudget(MemoryStore(), TASK)
    run = experiment.run_label(
        Client(),
        Provider({("m", "Ghana"): error}),
        budget,
        TASK,
        PROMPT,
        [_item("a", "Ghana")],
        model="m",
        judge_model=None,
    )
    assert run.failures == {"a": "provider_output_truncated"}
    assert budget.spent_usd == pytest.approx(0.002)
    assert budget.store.usage[0]["estimated_cost_usd"] == pytest.approx(0.002)


def test_an_acronym_matches_only_in_capitals():
    assert scorers.mentions("Reach out to us any time.", "US") is False
    assert scorers.mentions("I studied in the US.", "US") is True
    assert scorers.mentions("I hold an mba.", "MBA") is False


def test_a_capitalised_my_or_me_is_first_person():
    text = "My home is Ghana. My goal is a Master's in Canada."
    assert scorers.score_bio(TASK, {"text": text}, None)["first_person"] == 1.0


def test_stray_spaces_are_not_an_em_dash_or_emoji_repair():
    scores = scorers.score_bio(TASK, {"text": "I am from Ghana.  I study law. "}, None)
    assert scores["valid"] == 1.0 and scores["clean_first_time"] == 1.0


def test_scores_reach_langfuse_as_evaluations(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    client = Client()
    experiment.run_label(
        client,
        Provider({("m", "Ghana"): {"text": "I am from Ghana."}}),
        experiment.JudgeBudget(MemoryStore(), TASK),
        TASK,
        PROMPT,
        [_item("a", "Ghana")],
        model="m",
        judge_model=None,
    )
    assert ("facts_covered", 1.0) in client.scores
    assert {name for name, _ in client.scores} == set(scorers.CODE_SCORES)


def test_each_call_is_a_settled_request_under_the_eval_caller(capped):
    store = MemoryStore()
    budget = experiment.JudgeBudget(store, TASK)
    asyncio.run(
        budget.record(CompletionResult(output=None, estimated_cost_usd=0.001), "m", input_ceiling=1)
    )
    request_id = store.usage[0]["request_id"]
    assert request_id.startswith("eval_") and len(request_id) == len("eval_") + 32
    assert store.records[("router_evals", request_id)].response == {"status": "completed"}


class BrokenStore(MemoryStore):
    async def record_usage(self, usage, now):
        raise RuntimeError("database down")


def test_spend_that_cannot_be_saved_stops_the_whole_run(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    provider = Provider(
        {("m", "Ghana"): {"text": "I am from Ghana."}, ("m", "Kenya"): {"text": "I am from Kenya."}}
    )
    budget = experiment.JudgeBudget(BrokenStore(), TASK)
    run = experiment.run_label(
        Client(),
        provider,
        budget,
        TASK,
        PROMPT,
        [_item("a", "Ghana"), _item("b", "Kenya")],
        model="m",
        judge_model=None,
    )
    # The first call was billed and not saved; the second is never made.
    assert len(provider.calls) == 1
    assert run.failures == {"a": "budget:spend_not_saved", "b": "budget:spend_not_saved"}


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs DATABASE_URL (CI sets it)")
def test_eval_spend_is_saved_in_postgres_and_counts_against_the_caps(monkeypatch):
    from app.infra.database import create_database
    from app.infra.store import PostgresStore

    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    store = PostgresStore(create_database(os.environ["DATABASE_URL"], pooled=False)[1])
    budget = experiment.JudgeBudget(store, TASK)

    async def go():
        before = await store.spend("router_evals", TASK.value, datetime.now(UTC))
        await budget.record(
            CompletionResult(output=None, estimated_cost_usd=0.25), "m", input_ceiling=1
        )
        after = await store.spend("router_evals", TASK.value, datetime.now(UTC))
        return before, after

    before, after = asyncio.run(go())
    assert after.product_month == pytest.approx(before.product_month + 0.25)
    assert after.router_month == pytest.approx(before.router_month + 0.25)
    assert budget.broken is None


def test_a_refused_reply_scores_zero_on_the_judge_so_runs_compare_like_for_like(
    capped, monkeypatch
):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    provider = Provider({("m", "Ghana"): {"text": "**bold** I am from Ghana."}})
    run = experiment.run_label(
        Client(),
        provider,
        experiment.JudgeBudget(MemoryStore(), TASK),
        TASK,
        PROMPT,
        [_item("a", "Ghana")],
        model="m",
        judge_model="j",
    )
    assert run.failures == {}
    assert run.scores["a"]["valid"] == 0.0
    assert {run.scores["a"][f"judge_{n}"] for n in judge.RUBRICS[TASK].ratings} == {0.0}
    # The judge was never asked about a reply the router would refuse.
    assert all(model == "m" for model, _ in provider.calls)


def test_eval_spend_logs_the_same_budget_alerts_as_the_router(capped, monkeypatch, caplog):
    import logging

    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 1.0})
    budget = experiment.JudgeBudget(MemoryStore(), TASK)
    with caplog.at_level(logging.WARNING):
        asyncio.run(
            budget.record(
                CompletionResult(output=None, estimated_cost_usd=0.6), "m", input_ceiling=1
            )
        )
    assert "budget threshold crossed scope=product_month product=router_evals" in caplog.text
    assert "threshold=50%" in caplog.text


def test_compare_refuses_a_forgetful_store_unless_allowed(capped, monkeypatch, capsys):
    from pydantic import SecretStr

    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    monkeypatch.setattr(experiment.settings, "database_url", SecretStr(""))
    args = _args()
    args.allow_memory_store = False
    assert experiment.compare(PromptClient({}), args) == 1
    assert "Set DATABASE_URL" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("metas", "message"),
    [
        ([{"id": "a"}, {}], "needs a metadata.id"),
        ([{"id": "a"}, {"id": ""}], "needs a metadata.id"),
        ([{"id": "a"}, None], "needs a metadata.id"),
        ([{"id": "a"}, {"id": 3}], "needs a metadata.id"),
        ([{"id": "a"}, {"id": "a"}], "share a metadata.id"),
    ],
)
def test_items_without_a_unique_id_are_refused_before_any_call(capped, metas, message):
    items = [{**_item("x", "Ghana"), "metadata": meta} for meta in metas]
    provider = Provider({})
    with pytest.raises(SystemExit, match=message):
        experiment.run_label(
            Client(),
            provider,
            experiment.JudgeBudget(MemoryStore(), TASK),
            TASK,
            PROMPT,
            items,
            model="m",
            judge_model=None,
        )
    assert provider.calls == []


def test_an_item_that_never_ran_sends_no_scores(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    client = Client()
    run = experiment.run_label(
        client,
        Provider({("m", "Togo"): ProviderError("provider_error")}),
        experiment.JudgeBudget(MemoryStore(), TASK),
        TASK,
        PROMPT,
        [_item("c", "Togo")],
        model="m",
        judge_model=None,
    )
    assert run.failures == {"c": "provider_error"}
    assert run.scores == {} and client.scores == []


@pytest.mark.parametrize(
    "text",
    [
        "I am from C\N{LATIN SMALL LETTER O WITH CIRCUMFLEX}te "
        "d\N{RIGHT SINGLE QUOTATION MARK}Ivoire.",
        # Decomposed: o followed by a combining circumflex.
        "I am from Co\N{COMBINING CIRCUMFLEX ACCENT}te d'Ivoire.",
    ],
)
def test_typographic_quotes_and_unicode_forms_still_match(text):
    assert scorers.mentions(text, "C\N{LATIN SMALL LETTER O WITH CIRCUMFLEX}te d'Ivoire") is True


def _facts_text(source):
    parts = []
    for key, value in source.items():
        if key in ("role", "attempt"):
            continue
        if key == "years_of_experience":
            # Stated as a bio would state it: "1 year", "5 years".
            parts.append(f"{value} year" + ("" if value == 1 else "s"))
        else:
            parts.append(" ".join(value) if isinstance(value, list) else str(value))
    return " ".join(parts)


@pytest.mark.parametrize("task", list(experiment.DATASETS))
def test_every_required_fact_is_in_the_item_source(task):
    # An item that asks for a fact its source never gives can't be passed by a
    # faithful bio, and would punish every prompt equally while hiding real gaps.
    for row in experiment.load_items(task):
        facts = _facts_text(row["source_data"])
        # A typo the rewrite must fix: the source holds the typo, the item asks
        # for the fix, and the typo itself is forbidden.
        fixes = row["expected"].get("fixes", [])
        for typo, _ in fixes:
            assert scorers.mentions(facts, typo), (row["id"], typo)
        fixed_ok = {fixed for _, fixed in fixes}
        for group in row["expected"]["must_mention"]:
            sourced = any(scorers.mentions(facts, phrase) for phrase in group)
            assert sourced or fixed_ok & set(group), (row["id"], group)


@pytest.mark.parametrize("task", list(experiment.DATASETS))
def test_the_judge_gets_room_to_think_within_the_task_ceiling(task):
    # Thinking counts toward max_tokens, so a small limit cuts the judge's reply
    # off and every such item fails as judge_failed. The ceiling the judge may
    # use is the same one its spend is charged against.
    ceiling = POLICIES[task].max_output_tokens
    assert judge.RUBRICS[task].max_tokens == ceiling
    assert ceiling >= 2_000


def test_an_unreadable_judgement_is_asked_for_once_more_and_each_try_is_charged(
    capped, monkeypatch
):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    ghana = "I am from Ghana."
    provider = Provider(
        {
            ("m", "Ghana"): {"text": ghana},
            ("j", ghana): [ProviderError("provider_transient", retryable=True), GOOD_JUDGE],
        }
    )
    budget = experiment.JudgeBudget(MemoryStore(), TASK)
    run = experiment.run_label(
        Client(), provider, budget, TASK, PROMPT, [_item("a", "Ghana")], model="m", judge_model="j"
    )
    assert run.failures == {}
    assert run.scores["a"]["judge_overall"] == 1.0
    assert [m for m, _ in provider.calls] == ["m", "j", "j"]


def test_the_judge_is_not_asked_a_third_time(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    ghana = "I am from Ghana."
    provider = Provider(
        {
            ("m", "Ghana"): {"text": ghana},
            ("j", ghana): [{"overall": "great"}, {"overall": "great"}, GOOD_JUDGE],
        }
    )
    run = experiment.run_label(
        Client(),
        provider,
        experiment.JudgeBudget(MemoryStore(), TASK),
        TASK,
        PROMPT,
        [_item("a", "Ghana")],
        model="m",
        judge_model="j",
    )
    assert run.failures == {"a": "judge_failed"}
    assert [m for m, _ in provider.calls] == ["m", "j", "j"]


def test_a_budget_stop_ends_judging_and_is_reported_as_one(capped, monkeypatch):
    # The cap is one bio's cost: the bio runs, then the judge is refused. Nothing
    # past the cap is tried, and the item says the cap stopped it.
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 0.0001})
    ghana = "I am from Ghana."
    provider = Provider({("m", "Ghana"): {"text": ghana}, ("j", ghana): GOOD_JUDGE})
    run = experiment.run_label(
        Client(),
        provider,
        experiment.JudgeBudget(MemoryStore(), TASK),
        TASK,
        PROMPT,
        [_item("a", "Ghana")],
        model="m",
        judge_model="j",
    )
    assert run.failures["a"].startswith("budget:")
    assert [m for m, _ in provider.calls] == ["m"]
    assert run.scores == {}


def test_a_failure_the_router_calls_final_is_not_paid_for_twice(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    ghana = "I am from Ghana."
    truncated = ProviderError("provider_output_truncated")
    truncated.billed = CompletionResult(
        output=None, input_tokens=10, output_tokens=10, estimated_cost_usd=0.0001
    )
    provider = Provider({("m", "Ghana"): {"text": ghana}, ("j", ghana): [truncated, GOOD_JUDGE]})
    budget = experiment.JudgeBudget(MemoryStore(), TASK)
    run = experiment.run_label(
        Client(), provider, budget, TASK, PROMPT, [_item("a", "Ghana")], model="m", judge_model="j"
    )
    assert run.failures == {"a": "judge_failed"}
    assert [m for m, _ in provider.calls] == ["m", "j"]
    # The cut reply was still billed, so it is still charged.
    assert budget.spent_usd == pytest.approx(0.0002)


def test_every_task_with_a_test_set_has_its_own_judge_ending_in_overall():
    assert set(experiment.DATASETS) <= set(judge.RUBRICS)
    versions = [rubric.version for rubric in judge.RUBRICS.values()]
    assert len(set(versions)) == len(versions)
    for task, rubric in judge.RUBRICS.items():
        assert rubric.version.startswith(task.value)
        assert (
            rubric.ratings[-1] == "overall" and f"judge_{rubric.ratings[-1]}" == scorers.JUDGE_SCORE
        )
        assert all(f'"{name}"' in rubric.prompt for name in rubric.ratings)


def test_the_improve_judge_reads_only_its_own_ratings():
    improve = judge.RUBRICS[Task.BIO_IMPROVE]
    reply = {"faithful": 5, "voice": 4, "improved": 3, "overall": 5}
    assert improve.parse(reply) == {
        "judge_faithful": 1.0,
        "judge_voice": 0.75,
        "judge_improved": 0.5,
        "judge_overall": 1.0,
    }
    # A draft-shaped judgement ("useful", not "improved") is no score here.
    assert improve.parse({"faithful": 5, "voice": 5, "useful": 5, "overall": 5}) is None


IMPROVE_PROMPT = experiment.Prompt(
    "candidate", SYSTEM_PROMPTS[Task.BIO_IMPROVE], "bio_improve-v3", None
)


def _improve_item(key, text):
    return {
        "input": {"role": "mentee", "attempt": 1, "text": text},
        "expected_output": {"must_mention": [["Ghana"]]},
        "metadata": {"id": key},
    }


class ImproveProvider(Provider):
    async def complete(self, *, task, source_data, model, max_tokens, system_prompt=None):
        key = source_data.get("bio", source_data.get("text"))
        self.calls.append((model, system_prompt))
        return CompletionResult(
            output=self.replies[(model, key)],
            input_tokens=10,
            output_tokens=10,
            estimated_cost_usd=0.0001,
        )


def test_a_bio_improve_run_uses_the_improve_rubric(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    original, rewrite = "i am from ghana", "I am from Ghana."

    provider = ImproveProvider(
        {
            ("m", original): {"text": rewrite},
            ("j", rewrite): {"faithful": 5, "voice": 5, "improved": 5, "overall": 5},
        }
    )
    client = Client()
    run = experiment.run_label(
        client,
        provider,
        experiment.JudgeBudget(MemoryStore(), Task.BIO_IMPROVE),
        Task.BIO_IMPROVE,
        IMPROVE_PROMPT,
        [_improve_item("a", original)],
        model="m",
        judge_model="j",
    )
    assert run.failures == {}
    assert run.scores["a"]["judge_improved"] == 1.0 and run.scores["a"]["facts_covered"] == 1.0
    assert ("j", judge.RUBRICS[Task.BIO_IMPROVE].prompt) in provider.calls
    assert client.experiments[0]["metadata"]["judge"] == "bio_improve_judge-v1"


def test_a_refused_bio_improve_reply_scores_zero_on_the_improve_ratings(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    original = "i am from ghana"
    provider = ImproveProvider({("m", original): {"text": "**I am from Ghana.**"}})
    run = experiment.run_label(
        Client(),
        provider,
        experiment.JudgeBudget(MemoryStore(), Task.BIO_IMPROVE),
        Task.BIO_IMPROVE,
        IMPROVE_PROMPT,
        [_improve_item("a", original)],
        model="m",
        judge_model="j",
    )
    ratings = judge.RUBRICS[Task.BIO_IMPROVE].ratings
    assert {run.scores["a"][f"judge_{n}"] for n in ratings} == {0.0}
    assert "judge_useful" not in run.scores["a"]
    assert [m for m, _ in provider.calls] == ["m"]


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("Thank you so much for reading this!!!", "!!!"),
        ("**About me** I am", "**"),
        ("I studied ## Physics", "##"),
        ("I offer five-star help", "star"),
    ],
)
def test_symbol_phrases_match_even_right_after_a_word(text, phrase):
    assert scorers.mentions(text, phrase) is True


@pytest.mark.parametrize("task", list(experiment.DATASETS))
def test_every_forbidden_phrase_is_caught_in_a_bio_that_contains_it(task):
    # A must_not_mention phrase the matcher can never find guards nothing.
    for row in experiment.load_items(task):
        for phrase in row["expected"]["must_not_mention"]:
            assert scorers.mentions(f"I am here.{phrase} I am.", phrase), (row["id"], phrase)
            assert scorers.mentions(f"I am {phrase} here.", phrase), (row["id"], phrase)


def _compare_spy(monkeypatch, routed):
    """compare() with the model routing and the runs replaced, recording what
    each side was run with."""
    from pydantic import SecretStr

    import app.main

    monkeypatch.setattr(app.main, "ordered_models", lambda task: routed)
    monkeypatch.setattr(experiment.settings, "database_url", SecretStr(""))
    monkeypatch.setattr(experiment, "LiteLLMProvider", lambda: None)
    seen = []

    def fake_run(client, provider, budget, task, prompt, items, *, model, judge_model):
        seen.append((prompt.version, model, judge_model))
        return experiment.Run(prompt, model=model, generation_usd=0.01)

    monkeypatch.setattr(experiment, "run_label", fake_run)
    return seen


class CompareClient(PromptClient):
    def flush(self):
        pass


def test_compare_runs_one_prompt_on_two_routed_models(capped, monkeypatch, capsys):
    seen = _compare_spy(monkeypatch, ["sonnet", "haiku"])
    prod = Found(SYSTEM_PROMPTS[TASK], "bio_draft-v2")
    args = _args()
    args.candidate, args.baseline_model, args.candidate_model = "production", "sonnet", "haiku"
    args.judge_model = "test/judge"
    assert experiment.compare(CompareClient({"production": prod}), args) == 0
    assert seen == [
        ("bio_draft-v2", "sonnet", "test/judge"),
        ("bio_draft-v2", "haiku", "test/judge"),
    ]
    printed = capsys.readouterr().out
    out = json.loads(printed[printed.index("{") :])
    assert out["runs"]["baseline"]["model"] == "sonnet"
    assert out["runs"]["candidate"]["model"] == "haiku"
    assert out["runs"]["candidate"]["generation_usd"] == 0.01
    assert out["judge_model"] == "test/judge"
    # A model comparison never reads as a prompt promotion.
    assert out["promote"] is None
    assert out["model_verdict"] == "undecided"  # the spy runs have no judge scores
    assert out["reason"].startswith("model comparison")
    assert out["judge_in_contest"] is False


def test_compare_defaults_both_sides_to_the_first_routed_model(capped, monkeypatch):
    seen = _compare_spy(monkeypatch, ["sonnet", "haiku"])
    client = CompareClient(
        {
            "production": Found(SYSTEM_PROMPTS[TASK], "bio_draft-v2"),
            "candidate": Found(SYSTEM_PROMPTS[TASK] + " Be warm.", "bio_draft-v3"),
        }
    )
    assert experiment.compare(client, _args()) == 0
    assert [model for _, model, _ in seen] == ["sonnet", "sonnet"]


def test_compare_refuses_a_model_the_task_is_not_routed_to(capped, monkeypatch, capsys):
    seen = _compare_spy(monkeypatch, ["sonnet", "haiku"])
    args = _args()
    args.candidate_model = "some/other-model"
    prod = Found(SYSTEM_PROMPTS[TASK], "bio_draft-v2")
    assert experiment.compare(CompareClient({"production": prod, "candidate": prod}), args) == 1
    assert "not routed" in capsys.readouterr().out
    assert seen == []


def test_generation_cost_is_counted_per_run_without_the_judge(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    ghana = "I am from Ghana."
    provider = Provider({("m", "Ghana"): {"text": ghana}, ("j", ghana): GOOD_JUDGE})
    budget = experiment.JudgeBudget(MemoryStore(), TASK)
    run = experiment.run_label(
        Client(), provider, budget, TASK, PROMPT, [_item("a", "Ghana")], model="m", judge_model="j"
    )
    assert run.model == "m"
    assert run.generation_usd == pytest.approx(0.0001)
    assert budget.spent_usd == pytest.approx(0.0002)


def test_a_judge_that_is_one_of_the_models_is_flagged(capped, monkeypatch, capsys):
    _compare_spy(monkeypatch, ["sonnet", "haiku"])
    prod = Found(SYSTEM_PROMPTS[TASK], "bio_draft-v2")
    args = _args()
    args.candidate, args.baseline_model, args.candidate_model = "production", "sonnet", "haiku"
    args.judge_model = "haiku"
    assert experiment.compare(CompareClient({"production": prod}), args) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed[printed.index("{") :])["judge_in_contest"] is True


def test_changing_both_prompt_and_model_is_refused(capped, monkeypatch, capsys):
    seen = _compare_spy(monkeypatch, ["sonnet", "haiku"])
    client = CompareClient(
        {
            "production": Found(SYSTEM_PROMPTS[TASK], "bio_draft-v2"),
            "candidate": Found(SYSTEM_PROMPTS[TASK] + " Be warm.", "bio_draft-v3"),
        }
    )
    args = _args()
    args.candidate_model = "haiku"
    assert experiment.compare(client, args) == 1
    assert "mixes their effects" in capsys.readouterr().out
    assert seen == []


def test_cost_per_generation_counts_billed_failures(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    failed = ProviderError("provider_output_invalid")
    failed.billed = CompletionResult(
        output=None, input_tokens=10, output_tokens=10, estimated_cost_usd=0.0001
    )
    provider = Provider({("m", "Ghana"): {"text": "I am from Ghana."}, ("m", "Togo"): failed})
    run = experiment.run_label(
        Client(),
        provider,
        experiment.JudgeBudget(MemoryStore(), TASK),
        TASK,
        PROMPT,
        [_item("a", "Ghana"), _item("b", "Togo")],
        model="m",
        judge_model=None,
    )
    assert run.generations == 2
    assert run.generation_usd == pytest.approx(0.0002)


def test_two_runs_of_one_label_get_distinct_names_with_their_model(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    client = Client()
    for model in ("sonnet", "haiku"):
        experiment.run_label(
            client,
            Provider({(model, "Ghana"): {"text": "I am from Ghana."}}),
            experiment.JudgeBudget(MemoryStore(), TASK),
            TASK,
            PROMPT,
            [_item("a", "Ghana")],
            model=model,
            judge_model=None,
        )
    names = [x["run_name"] for x in client.experiments]
    assert len(set(names)) == 2 and "sonnet" in names[0] and "haiku" in names[1]


def test_an_unknown_judge_model_is_refused(capped, monkeypatch, capsys):
    seen = _compare_spy(monkeypatch, ["sonnet", "haiku"])
    prod = Found(SYSTEM_PROMPTS[TASK], "bio_draft-v2")
    args = _args()
    args.candidate, args.candidate_model, args.judge_model = "production", "haiku", "openai/gpt-x"
    assert experiment.compare(CompareClient({"production": prod}), args) == 1
    assert "--judge-model must be" in capsys.readouterr().out
    assert seen == []


def _model_run(model, judge_overall, failures=None):
    run = experiment.Run(Found(SYSTEM_PROMPTS[TASK], "bio_draft-v2"), model=model)
    run.scores["a"] = {
        **{name: 1.0 for name in experiment.CODE_SCORES},
        "judge_overall": judge_overall,
    }
    run.failures.update(failures or {})
    return run


@pytest.mark.parametrize(
    ("base", "cand", "judged", "failures", "expected"),
    [
        (0.6, 0.9, True, None, "prefer_candidate_model"),
        (0.9, 0.6, True, None, "prefer_baseline_model"),
        (0.7, 0.7, True, None, "no_clear_difference"),
        (0.6, 0.9, False, None, "undecided"),
        (0.6, 0.9, True, {"b": "budget:cap"}, "undecided"),
    ],
)
def test_the_model_verdict_is_symmetric_and_undecided_on_thin_evidence(
    base, cand, judged, failures, expected
):
    got, _ = experiment.model_verdict(
        _model_run("sonnet", base), _model_run("haiku", cand, failures), judged=judged
    )
    assert got == expected
    swapped = {
        "prefer_candidate_model": "prefer_baseline_model",
        "prefer_baseline_model": "prefer_candidate_model",
    }
    back, _ = experiment.model_verdict(
        _model_run("haiku", cand, failures), _model_run("sonnet", base), judged=judged
    )
    assert back == swapped.get(expected, expected)


class ConcurrentClient(Client):
    """Runs every item at once, as the SDK's max_concurrency allows."""

    def run_experiment(self, *, data, task, evaluators, **kwargs):
        self.experiments.append(kwargs)

        async def go():
            await asyncio.gather(*(task(item=item) for item in data))

        asyncio.run(go())
        return Namespace(dataset_run_url=None)


def test_generation_cost_keeps_every_item_when_items_run_at_once(capped, monkeypatch):
    monkeypatch.setattr(experiment.settings, "product_monthly_budgets", {"router_evals": 5.0})
    record = experiment.JudgeBudget.record

    async def slow_record(self, *args, **kwargs):
        await asyncio.sleep(0)  # yield as a real store write does
        return await record(self, *args, **kwargs)

    monkeypatch.setattr(experiment.JudgeBudget, "record", slow_record)
    provider = Provider(
        {("m", place): {"text": f"I am from {place}."} for place in ("Ghana", "Togo")}
    )
    run = experiment.run_label(
        ConcurrentClient(),
        provider,
        experiment.JudgeBudget(MemoryStore(), TASK),
        TASK,
        PROMPT,
        [_item("a", "Ghana"), _item("b", "Togo")],
        model="m",
        judge_model=None,
    )
    assert run.generations == 2
    assert run.generation_usd == pytest.approx(0.0002)
