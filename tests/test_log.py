import json
import logging

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.domain.ai_router import ProviderError, Task
from app.infra import log
from app.infra.log import REDACTED, configure_logging, scrub
from app.infra.providers import _parse_output

PROVIDER_KEY = "sk-ant-api03-" + "A1b2C3d4E5f6G7h8I9j0" * 3
ODD_SECRET = "plain-looking-provider-secret-42"
LANGFUSE_SECRET = "sk-lf-" + "0123456789abcdef" * 2
DB_PASSWORD = "n3on-Pa55word"


def _settings() -> Settings:
    return Settings(
        provider_keys={"anthropic": SecretStr(PROVIDER_KEY), "openrouter": SecretStr(ODD_SECRET)},
        langfuse_secret_key=SecretStr(LANGFUSE_SECRET),
        database_url=SecretStr(f"postgresql+asyncpg://router:{DB_PASSWORD}@db.example/router"),
    )


@pytest.fixture
def configured(capsys):
    configure_logging(_settings())
    capsys.readouterr()
    yield
    configure_logging(Settings())


def test_secrets_never_appear_in_settings_repr_or_dump():
    settings = _settings()
    for text in (repr(settings), str(settings), settings.model_dump_json()):
        for secret in (PROVIDER_KEY, ODD_SECRET, LANGFUSE_SECRET, DB_PASSWORD):
            assert secret not in text
    # The value is still there for the code that needs it.
    assert settings.provider_keys["anthropic"].get_secret_value() == PROVIDER_KEY


@pytest.mark.parametrize(
    "text, secret",
    [
        (f"AuthenticationError: invalid x-api-key {PROVIDER_KEY}", PROVIDER_KEY),
        ("Authorization: Bearer eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJl", "eyJhbGci"),
        ("token eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJl rejected", "eyJzdWIi"),
        (f"could not connect to postgresql://router:{DB_PASSWORD}@db.example/router", DB_PASSWORD),
        ("-----BEGIN PRIVATE KEY-----\nMIIEv\n-----END PRIVATE KEY-----", "MIIEv"),
        ("mentor jane.doe@example.org wrote in", "jane.doe@example.org"),
        ("GET /v1/x?api_key=abc123secret&task=bio", "abc123secret"),
    ],
)
def test_scrub_masks_credentials_by_shape(text, secret):
    masked = scrub(text)
    assert secret not in masked
    assert REDACTED in masked


def test_scrub_masks_a_url_password_that_is_not_configured(monkeypatch):
    monkeypatch.setattr(log, "_known", ())
    masked = scrub("connect failed: postgresql://reader:Unlisted9Pass@replica.example/db")
    assert "Unlisted9Pass" not in masked
    assert "postgresql://reader:[REDACTED]@replica.example/db" in masked


def test_scrub_masks_a_configured_secret_whatever_its_shape(configured):
    masked = scrub(f"provider said: key {ODD_SECRET} is not valid")
    assert ODD_SECRET not in masked
    assert REDACTED in masked


def test_scrub_masks_sensitive_keys_and_leaves_ordinary_text():
    event = {
        "event": "provider call failed model=anthropic/claude-sonnet-5-5 task=bio_draft",
        "source_data": {"facts": "my own words"},
        "api_key": "anything",
        "input_tokens": 120,
        "max_output_tokens": 4000,
        "refresh_token": "still-secret",
    }
    masked = scrub(event)
    assert masked["source_data"] == REDACTED
    assert masked["api_key"] == REDACTED
    # The positive case: what operators need is untouched.
    assert masked["event"] == event["event"]
    assert masked["refresh_token"] == REDACTED
    assert masked["input_tokens"] == 120
    assert masked["max_output_tokens"] == 4000


def test_log_lines_are_json_and_scrubbed_including_tracebacks(configured, capsys):
    logger = logging.getLogger("app.infra.providers")
    try:
        raise RuntimeError(f"401 from provider: {PROVIDER_KEY}")
    except RuntimeError:
        logger.warning("provider call failed model=%s", "anthropic/x", exc_info=True)
    out = capsys.readouterr().out.strip().splitlines()[-1]
    line = json.loads(out)
    assert line["event"] == "provider call failed model=anthropic/x"
    assert line["level"] == "warning"
    assert PROVIDER_KEY not in out
    assert REDACTED in line["exception"]


def test_configuring_twice_keeps_one_handler(configured):
    configure_logging(_settings())
    ours = [h for h in logging.getLogger().handlers if getattr(h, log._OURS, False)]
    assert len(ours) == 1


@pytest.mark.parametrize(
    "given, expected", [("info", "INFO"), (" Debug ", "DEBUG"), ("ERROR", "ERROR")]
)
def test_log_level_accepts_any_case(given, expected):
    assert Settings(log_level=given).log_level == expected


def test_log_level_rejects_an_unknown_name_at_settings_load():
    with pytest.raises(ValueError):
        Settings(log_level="verbose")


def test_scrub_masks_the_repr_of_an_object_that_is_not_a_string(configured):
    error = RuntimeError(f"401: key {ODD_SECRET} rejected")
    masked = scrub({"error": error, "count": 3, "ok": True, "none": None})
    assert ODD_SECRET not in masked["error"]
    assert REDACTED in masked["error"]
    assert masked["count"] == 3 and masked["ok"] is True and masked["none"] is None


def test_a_percent_encoded_database_password_is_masked_in_both_forms(capsys):
    password = "p@ss:W0rd-long"
    encoded = "p%40ss%3AW0rd-long"
    configure_logging(
        Settings(database_url=SecretStr(f"postgresql+asyncpg://router:{encoded}@db/router"))
    )
    try:
        assert password not in scrub(f"auth failed for password {password}")
        assert encoded not in scrub(f"dsn router:{encoded} refused")
    finally:
        configure_logging(Settings())


def test_exception_summary_names_the_fault_without_its_text():
    from app.core.errors import exception_summary

    class BadRequestError(Exception):
        status_code = 400

    try:
        raise BadRequestError("messages=[{'content': 'Ada Lovelace mentors in Lagos'}]")
    except BadRequestError as exc:
        summary = exception_summary(exc)
    assert "Ada Lovelace" not in summary
    assert summary.startswith("BadRequestError status=400 at test_log.py:")


def test_unparseable_reply_is_logged_by_length_not_text(caplog):
    reply = "Here is the bio: Ada Lovelace mentors in Lagos and loves maths"
    with caplog.at_level(logging.WARNING), pytest.raises(ProviderError):
        _parse_output(reply, "stop", "anthropic/x", Task.BIO_DRAFT)
    assert "Ada Lovelace" not in caplog.text
    assert f"length={len(reply)}" in caplog.text
