"""Logs: JSON on stdout through structlog, every line scrubbed.

Adapted 2026-12-19 from the EduFurther core backend's
`infra/observability.py` (`scrub`, `configure_logging`), so both services
redact the same way, plus what only the router holds: provider keys, the
Langfuse secret, the database password and caller service JWTs.

Every existing `logging.getLogger(__name__)` call, and every library's
(LiteLLM, SQLAlchemy, uvicorn), goes through the same pipeline, so a key in an
exception message or traceback is masked before it is written.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

import structlog
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from app.core.config import Settings

REDACTED = "[REDACTED]"

#: Keys whose value is never written, whatever it holds.
SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "cookie",
        "set-cookie",
        "email",
        "phone",
        "password",
        "api_key",
        "access_token",
        "refresh_token",
        "private_key",
        "dsn",
        "database_url",
        "source_data",
        "messages",
    }
)
#: Key fragments that mark a value sensitive wherever they appear in the name.
SENSITIVE_PARTS = ("password", "secret", "signature")
#: And a name ending in one of these: `refresh_token`, not `token_count`.
SENSITIVE_SUFFIXES = ("token", "tokens")
#: Token counts, not tokens: usage figures every model call logs.
_TOKEN_COUNT = re.compile(
    r"(?:^|_)(?:input|output|prompt|completion|total|cached|reasoning|max|max_output)_tokens$"
)

_EMAIL = re.compile(r"[\w.+%-]+(?:@|%40)[\w-]+(?:\.[\w-]+)+")
_BEARER = re.compile(r"(?i)\bbearer\s+[\w\-.~+/]+=*")
#: A signed token on its own: header.payload.signature, base64url.
_JWT = re.compile(r"\beyJ[\w-]{5,}\.[\w-]{5,}\.[\w-]+")
#: Provider and Langfuse key shapes: sk-..., sk-ant-..., sk-lf-..., pk-lf-...,
#: gsk_..., AIza... (Google).
_API_KEY = re.compile(r"\b(?:sk|pk|gsk|rk)[-_][\w-]{12,}|\bAIza[\w-]{30,}")
#: The password in a URL's userinfo: scheme://user:password@host.
_URL_PASSWORD = re.compile(r"(\b[a-zA-Z][a-zA-Z0-9+.-]*://[^:/\s@]*:)[^@\s/]+(@)")
_PEM = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)
#: A query parameter carrying a credential.
_QUERY_SECRET = re.compile(
    r"(?i)([?&](?:code|state|key|api_key|sig|signature|[a-z_]*token[a-z_]*)=)[^&#\s\"']+"
)

#: Marks the handler this module installs, so a second call replaces it.
_OURS = "_edufurther_router_logging"

#: Exact secret values from settings, masked wherever they appear, whatever
#: their shape. Set by `configure_logging`.
_known: tuple[str, ...] = ()


def _secret_values(settings: Settings) -> tuple[str, ...]:
    values = [secret.get_secret_value() for secret in settings.provider_keys.values()]
    values.append(settings.langfuse_secret_key.get_secret_value())
    url = settings.database_url.get_secret_value()
    if url:
        # The same parser the database layer uses, so a password holding "@"
        # or ":" is found whole. Both forms: a log may quote either.
        try:
            password = make_url(url).password
        except ArgumentError:
            password = None
        if password:
            values += [str(password), quote(str(password), safe="")]
    # Longest first, so a key that contains another is masked whole. Short
    # values are left to the patterns: masking "a" would mask every word.
    return tuple(sorted({v for v in values if len(v) >= 8}, key=len, reverse=True))


def _is_sensitive(key: object) -> bool:
    name = str(key).lower()
    return (
        name in SENSITIVE_KEYS
        or any(part in name for part in SENSITIVE_PARTS)
        or (name.endswith(SENSITIVE_SUFFIXES) and not _TOKEN_COUNT.search(name))
    )


def scrub_text(text: str) -> str:
    for secret in _known:
        text = text.replace(secret, REDACTED)
    text = _PEM.sub(REDACTED, text)
    text = _URL_PASSWORD.sub(rf"\1{REDACTED}\2", text)
    text = _QUERY_SECRET.sub(rf"\1{REDACTED}", text)
    text = _BEARER.sub(f"Bearer {REDACTED}", text)
    text = _JWT.sub(REDACTED, text)
    text = _API_KEY.sub(REDACTED, text)
    return _EMAIL.sub(REDACTED, text)


def scrub(value: Any) -> Any:
    """`value` with every credential and address masked, and every sensitive
    key's value replaced. The one rule for every log line."""
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, Mapping):
        return {k: REDACTED if _is_sensitive(k) else scrub(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(scrub(item) for item in value)
    if isinstance(value, set | frozenset):
        return [scrub(item) for item in value]
    if value is None or isinstance(value, bool | int | float):
        return value
    # Anything else (an exception, a model, a custom object) would be written
    # by the renderer as its repr, after this scrub. Scrub that text instead.
    return scrub_text(repr(value))


def _redact(_logger: Any, _name: str, event_dict: Any) -> Any:
    return scrub(event_dict)


class _Stdout(logging.StreamHandler):  # type: ignore[type-arg]
    """Writes to whatever `sys.stdout` is when it writes, so a test runner
    that swaps stdout does not leave it writing to a closed stream."""

    @property  # type: ignore[override]
    def stream(self) -> Any:
        return sys.stdout

    @stream.setter
    def stream(self, _value: Any) -> None:
        pass


def configure_logging(settings: Settings) -> None:
    """Route every log record (ours, uvicorn's, a library's) through one
    structlog pipeline to stdout as JSON. Safe to call again: it replaces its
    own handler and touches no other."""
    global _known
    _known = _secret_values(settings)
    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.ExtraAdder(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    handler = _Stdout()
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.format_exc_info,
                _redact,
                structlog.processors.JSONRenderer(),
            ],
        )
    )
    setattr(handler, _OURS, True)

    root = logging.getLogger()
    for existing in [h for h in root.handlers if getattr(h, _OURS, False)]:
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(settings.log_level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        named = logging.getLogger(name)
        named.handlers.clear()
        named.propagate = True

    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
