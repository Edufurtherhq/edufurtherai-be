"""Copy the code prompts into Langfuse, once, as each task's starting version.

With PYTHONPATH=src, as for run.py (evaluations/README.md):

    uv run python evaluations/push_prompts.py            # dry run: what would change
    uv run python evaluations/push_prompts.py --apply    # create the missing versions
    uv run python evaluations/push_prompts.py --apply --label production

Needs LANGFUSE_ENABLED=true and the Langfuse keys in the environment (the same
settings the router reads). Each prompt is `router/<task>`, text type, with
`{"version": "<PROMPT_VERSIONS entry>"}` in its config, which the router
requires. A task whose Langfuse prompt already carries the same text and
version is skipped. Without --label the new versions get no label, so nothing
is served until someone promotes them in Langfuse.
"""

import argparse
import sys

from app.domain.ai_router import PROMPT_VERSIONS, Task
from app.infra.observability import LangfuseTracer
from app.infra.prompts import check_langfuse_prompt, prompt_name
from app.infra.providers import SYSTEM_PROMPTS


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write to Langfuse")
    parser.add_argument("--label", action="append", default=[], help="label to add, repeatable")
    args = parser.parse_args(argv)

    client = LangfuseTracer().client
    if client is None:
        print("Langfuse is not configured: set LANGFUSE_ENABLED and its keys.")
        return 1
    for task in Task:
        name, text, version = prompt_name(task), SYSTEM_PROMPTS[task], PROMPT_VERSIONS[task]
        # The router would refuse it; never publish what it would refuse.
        if reason := check_langfuse_prompt(task, text, {"version": version}):
            print(f"{name}: code copy fails the router's check ({reason}); fix it first.")
            return 1
        try:
            latest = client.get_prompt(name, type="text", cache_ttl_seconds=0, max_retries=0)
            same = latest.prompt == text and (latest.config or {}).get("version") == version
        except Exception:
            same = False  # not in Langfuse yet
        if same:
            print(f"{name}: already {version}, skipped")
            continue
        if not args.apply:
            print(f"{name}: would create {version}")
            continue
        created = client.create_prompt(
            name=name,
            prompt=text,
            type="text",
            config={"version": version},
            labels=args.label,
            commit_message=f"Code copy {version}",
        )
        print(f"{name}: created Langfuse version {created.version} as {version}")
    client.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
