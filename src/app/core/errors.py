"""What may be logged about an exception: its type and where it was raised.

Never its message or traceback text. A provider error can echo the request it
was sent, and a normalizer or validator error can quote the raw model output,
both of which may hold a caller's own text. The type and the raising frame are
enough to find the fault.
"""

from __future__ import annotations

import traceback
from pathlib import Path


def exception_summary(exc: BaseException) -> str:
    """`TypeName at file.py:123 in function`, plus an HTTP status when the
    exception carries one. Safe to log: nothing from the exception's text."""
    summary = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        summary += f" status={status}"
    frames = traceback.extract_tb(exc.__traceback__)
    if frames:
        last = frames[-1]
        summary += f" at {Path(last.filename).name}:{last.lineno} in {last.name}"
    return summary
