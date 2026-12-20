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
  platform stores, and a version equal to the code copy's carries the code
  copy's exact text (an edit that forgot to bump is refused).

Anything else (Langfuse off, unreachable, slow or wrong) uses the code copy and
reports the code copy's version, so stored provenance is never a guess.
"""

from __future__ import annotations

import asyncio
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
    if not isinstance(version, str) or not re.fullmatch(
        rf"{re.escape(task.value)}-v[0-9]+", version
    ):
        return "bad_version"
    if version == PROMPT_VERSIONS[task] and text != SYSTEM_PROMPTS[task]:
        return "version_not_bumped"
    return None


class PromptSource:
    def __init__(self, client: Any = None) -> None:
        self.client = client

    async def resolve(self, task: Task) -> ResolvedPrompt:
        if self.client is None or not settings.langfuse_prompts_enabled:
            return code_prompt(task)
        try:
            # The SDK caches each prompt for LANGFUSE_PROMPT_CACHE_SECONDS, so
            # most calls never leave the process. A miss is a blocking HTTP
            # call, so it runs off the event loop.
            prompt = await asyncio.to_thread(
                self.client.get_prompt,
                prompt_name(task),
                label=settings.langfuse_prompt_label,
                type="text",
                cache_ttl_seconds=settings.langfuse_prompt_cache_seconds,
                max_retries=0,
            )
        except Exception as exc:
            logger.warning(
                "langfuse prompt unavailable, using the code copy task=%s error=%s",
                task.value,
                exception_summary(exc),
            )
            return code_prompt(task)
        langfuse_version = getattr(prompt, "version", None)
        if getattr(prompt, "is_fallback", False):
            reason: str | None = "sdk_fallback"
        else:
            reason = check_langfuse_prompt(
                task, getattr(prompt, "prompt", None), getattr(prompt, "config", None)
            )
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
