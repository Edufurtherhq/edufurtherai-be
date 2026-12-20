import importlib.util
from pathlib import Path

import pytest

from app.domain.ai_router import PROMPT_VERSIONS, Task
from app.infra.providers import SYSTEM_PROMPTS

SPEC = importlib.util.spec_from_file_location(
    "push_prompts", Path(__file__).parents[1] / "evaluations" / "push_prompts.py"
)
push = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(push)


class Existing:
    def __init__(self, text, version):
        self.prompt, self.config, self.version = text, {"version": version}, 1


class Client:
    def __init__(self, existing):
        self.existing, self.created, self.flushed = existing, [], False

    def get_prompt(self, name, **kwargs):
        if name not in self.existing:
            raise LookupError(name)
        return self.existing[name]

    def create_prompt(self, **kwargs):
        self.created.append(kwargs)
        return Existing(kwargs["prompt"], kwargs["config"]["version"])

    def flush(self):
        self.flushed = True


@pytest.fixture
def client(monkeypatch):
    same = Task.BIO_DRAFT
    fake = Client({"router/bio_draft": Existing(SYSTEM_PROMPTS[same], PROMPT_VERSIONS[same])})
    monkeypatch.setattr(push, "LangfuseTracer", lambda: type("T", (), {"client": fake})())
    return fake


def test_dry_run_writes_nothing(client, capsys):
    assert push.main([]) == 0
    assert client.created == []
    out = capsys.readouterr().out
    assert "router/bio_draft: already bio_draft-v2, skipped" in out
    assert "router/bio_improve: would create bio_improve-v2" in out


def test_apply_creates_each_missing_prompt_with_its_version(client):
    assert push.main(["--apply", "--label", "production"]) == 0
    assert len(client.created) == len(Task) - 1
    created = {c["name"]: c for c in client.created}
    improve = created["router/bio_improve"]
    assert improve["prompt"] == SYSTEM_PROMPTS[Task.BIO_IMPROVE]
    assert improve["config"] == {"version": PROMPT_VERSIONS[Task.BIO_IMPROVE]}
    assert improve["labels"] == ["production"] and improve["type"] == "text"
    assert client.flushed


def test_no_labels_unless_asked(client):
    push.main(["--apply"])
    assert all(c["labels"] == [] for c in client.created)


def test_refuses_to_publish_a_prompt_the_router_would_refuse(client, monkeypatch, capsys):
    monkeypatch.setitem(push.SYSTEM_PROMPTS, Task.SCHOLARSHIP_EXTRACTION, "no boundary")
    assert push.main(["--apply"]) == 1
    assert client.created == []
    assert "missing_never_verifies" in capsys.readouterr().out


def test_unconfigured_langfuse_exits_nonzero(monkeypatch):
    monkeypatch.setattr(push, "LangfuseTracer", lambda: type("T", (), {"client": None})())
    assert push.main([]) == 1
