"""Pins each code prompt's text to its version.

CLAUDE.md non-negotiable 6: change a prompt's text, bump its PROMPT_VERSIONS
entry. This fails when the text changes and the pin does not, so the change
has to come with a new version and a new pin in the same PR. The code copy is
also the Langfuse fallback: refresh it from the Langfuse version that won its
tests, with that version's name (see README "Prompts").
"""

import hashlib

import pytest

from app.domain.ai_router import PROMPT_VERSIONS, Task
from app.infra.providers import SYSTEM_PROMPTS

#: task: (version, sha256 of the prompt text)
PINNED = {
    Task.SCHOLARSHIP_EXTRACTION: (
        "scholarship_extraction-v1",
        "a6b94aea3f89a7dd6b9409c30f71e6e91afe5bb1097ecb90cb0c6342f50e07bf",
    ),
    Task.MATCH_EXPLANATION: (
        "match_explanation-v1",
        "d4baf44122cd87f77622252323b027f73b01821cf0fe2d2525e04d613195d861",
    ),
    Task.CLASSIFY_SOURCE_PAGE: (
        "classify_source_page-v1",
        "b045398a521976e913cde8f20c98cd3c1c073a8a8ceab59b9d9198af20521915",
    ),
    Task.SPLIT_LIST_CANDIDATES: (
        "split_list_candidates-v1",
        "1d207a6c89c458cd0e2cefdc2db5cad3495fc3132bab0a58d80882147ab8e7b0",
    ),
    Task.EXTRACT_SCHOLARSHIP_FACTS: (
        "extract_scholarship_facts-v1",
        "d5340b7b14e3e2850003590d124bc43252ea10ba31a19ee007980e4381d1f367",
    ),
    Task.COMPARE_OFFICIAL_EVIDENCE: (
        "compare_official_evidence-v1",
        "192b94a9641ab03df42d31010cb41facf1c15141e3c36c612a5eb82408b54e3a",
    ),
    Task.EXTRACT_ELIGIBILITY_REQUIREMENTS: (
        "extract_eligibility_requirements-v1",
        "c5fb80a2d407153272c9b2c25174e16d0073d44a62047dcd0b86c99eaf5c9fdd",
    ),
    Task.BIO_DRAFT: (
        "bio_draft-v2",
        "c7b791b6a68b9558de190afedd6c6947dceabcca867f6bb3ef4d761171f50ca0",
    ),
    Task.BIO_IMPROVE: (
        "bio_improve-v2",
        "e7b01e2a54332644b4673fcd8c6a48a5e0ea5b3059701124b632e3a5560ba515",
    ),
}


@pytest.mark.parametrize("task", list(Task))
def test_prompt_text_is_pinned_to_its_version(task):
    version, digest = PINNED[task]
    assert hashlib.sha256(SYSTEM_PROMPTS[task].encode()).hexdigest() == digest, (
        f"{task.value}: the prompt text changed. Bump PROMPT_VERSIONS[{task.value}] and "
        "update its pin here."
    )
    assert PROMPT_VERSIONS[task] == version, (
        f"{task.value}: the version changed without its pin; update the pin with the new text."
    )


def test_every_task_is_pinned():
    assert set(PINNED) == set(Task)
