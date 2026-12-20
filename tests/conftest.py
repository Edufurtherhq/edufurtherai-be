"""Test-wide setup.

LiteLLM loads a local `.env` into the process environment when it is first
imported, unless LITELLM_MODE is set to something other than DEV
(litellm/_process_defaults.py). On a developer machine with a `.env`, that made
any test building its own `Settings(_env_file=None, ...)` after a LiteLLM
import read that file anyway (SERVICE_CALLERS, budgets), so results depended
on test order. Tests read settings only from what they pass in.
"""

import os

os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
