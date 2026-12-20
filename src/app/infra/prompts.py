"""System prompts: Langfuse first, the code copy whenever Langfuse cannot be trusted.

Prompts are edited, tested and promoted in Langfuse (`router/<task>`, label
`LANGFUSE_PROMPT_LABEL`, default `production`), so a prompt change no longer
needs a deploy. The code copy (`SYSTEM_PROMPTS`, `PROMPT_VERSIONS`) stays as
the fallback, and is refreshed by PR from the Langfuse version that won its
tests.

A Langfuse prompt is used only when it passes `check_langfuse_prompt`:

- it is text, not empty and at most `MAX_PROMPT_CHARS`;
- it carries `NEVER_VERIFIES` word for word (CLAUDE.md non-negotiable 5);
- it has no `{{variable}}`: the router does not fill templates, so one would
  reach the model raw;
- its config names its version, `{"version": "<task>-v<N>"}`, in the pattern the
  platform stores, and that name means one text: below the code copy's number
  it is retired and refused; equal to it, the text must be the code copy's;
  above it, the first text seen for that name in this process is the only one
  accepted, and every generation records the text's sha256, so a reused name is
  visible in traces even across restarts.

Anything else (Langfuse off, unreachable, slow or wrong) uses the code copy and
reports the code copy's version, so stored provenance is never a guess.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any

from app.core.config import settings
from app.core.errors import exception_summary
from app.domain.ai_router import PROMPT_VERSIONS, Task
from app.infra.providers import NEVER_VERIFIES, SYSTEM_PROMPTS

logger = logging.getLogger(__name__)

PROMPT_NAME_PREFIX = "router/"
MAX_PROMPT_CHARS = 32_768
LANGFUSE = "langfuse"
CODE = "code"


@dataclass(frozen=True)
class ResolvedPrompt:
    text: str
    #: What the response reports as `prompt_version`.
    version: str
    source: str
    #: The Langfuse prompt object, to link generations to it in traces.
    client: Any = None
    langfuse_version: int | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def prompt_name(task: Task) -> str:
    return PROMPT_NAME_PREFIX + task.value


def code_prompt(task: Task) -> ResolvedPrompt:
    return ResolvedPrompt(SYSTEM_PROMPTS[task], PROMPT_VERSIONS[task], CODE)


def check_langfuse_prompt(task: Task, text: object, config: object) -> str | None:
    """Why a Langfuse prompt must not be used, or None if it may."""
    if not isinstance(text, str) or not text.strip():
        return "not_text"
    if len(text) > MAX_PROMPT_CHARS:
        return "too_long"
    if NEVER_VERIFIES not in text:
        return "missing_never_verifies"
    if "{{" in text:
        return "unfilled_variable"
    version = config.get("version") if isinstance(config, dict) else None
    # Nine digits at most: a version number is never bigger, and an unbounded
    # one could exceed Python's int() digit limit and raise.
    pattern = rf"{re.escape(task.value)}-v([0-9]{{1,9}})"
    match = re.fullmatch(pattern, version) if isinstance(version, str) else None
    if match is None:
        return "bad_version"
    code_match = re.fullmatch(pattern, PROMPT_VERSIONS[task])
    code_number = int(code_match.group(1)) if code_match else 0
    number = int(match.group(1))
    if number < code_number:
        return "retired_version"
    if number == code_number and text != SYSTEM_PROMPTS[task]:
        return "version_not_bumped"
    return None


class PromptSource:
    def __init__(self, client: Any = None) -> None:
        self.client = client
        #: version name -> sha256 of the first text served under it.
        self.seen: dict[str, str] = {}

    async def resolve(self, task: Task) -> ResolvedPrompt:
        if self.client is None or not settings.langfuse_prompts_enabled:
            return code_prompt(task)
        try:
            # The SDK caches each prompt for LANGFUSE_PROMPT_CACHE_SECONDS, so
            # most calls never leave the process. A miss is a blocking HTTP
            # call, so it runs off the event loop.
            timeout = settings.langfuse_prompt_timeout_seconds
            prompt = await asyncio.wait_for(
                asyncio.to_thread(
                    self.client.get_prompt,
                    prompt_name(task),
                    label=settings.langfuse_prompt_label,
                    type="text",
                    cache_ttl_seconds=settings.langfuse_prompt_cache_seconds,
                    max_retries=0,
                    fetch_timeout_seconds=timeout,
                ),
                # The SDK's own timeout covers the HTTP call; this one covers
                # everything else, so a slow Langfuse never holds a request.
                timeout=timeout + 1,
            )
        except Exception as exc:
            logger.warning(
                "langfuse prompt unavailable, using the code copy task=%s error=%s",
                task.value,
                exception_summary(exc),
            )
            return code_prompt(task)
        langfuse_version = getattr(prompt, "version", None)
        try:
            reason = self._reason_to_refuse(task, prompt)
        except Exception as exc:
            # Whatever Langfuse returned, a check that fails is a refusal,
            # never an error for the request.
            reason = f"check_failed:{type(exc).__name__}"
        if reason:
            logger.warning(
                "langfuse prompt rejected, using the code copy task=%s langfuse_version=%s "
                "reason=%s",
                task.value,
                langfuse_version,
                reason,
            )
            return code_prompt(task)
        return ResolvedPrompt(
            text=prompt.prompt,
            version=prompt.config["version"],
            source=LANGFUSE,
            client=prompt,
            langfuse_version=langfuse_version if isinstance(langfuse_version, int) else None,
        )

    def _reason_to_refuse(self, task: Task, prompt: Any) -> str | None:
        if getattr(prompt, "is_fallback", False):
            return "sdk_fallback"
        reason = check_langfuse_prompt(
            task, getattr(prompt, "prompt", None), getattr(prompt, "config", None)
        )
        if reason is None:
            digest = hashlib.sha256(prompt.prompt.encode()).hexdigest()
            if self.seen.setdefault(prompt.config["version"], digest) != digest:
                return "version_reused"
        return reason
