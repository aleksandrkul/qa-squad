from __future__ import annotations

import logging
import sys
import uuid
from collections.abc import Callable

from qa_squad.config import load_config
from qa_squad.github import GitHubClient
from qa_squad.index import connect_qdrant
from qa_squad.llm import LLMClient


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    try:
        config = load_config()
    except Exception as e:
        print(f"FAIL  config: {e}")
        return 1
    print(f"OK    config: {config.repo}")

    failures = 0
    run_id = uuid.uuid4().hex[:8]          # unique per run → first call always hits the API, not the cache.

    def check(name: str, fn: Callable[[], str]) -> None:
        nonlocal failures
        try:
            print(f"OK    {name}: {fn()}")
        except Exception as e:
            failures += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")

    try:
        llm = LLMClient(config)
    except RuntimeError as e:
        llm = None
        failures += 1
        print(f"FAIL  llm client: {e}")

    def models() -> str:
        ids = {m.id for m in llm.client.models.list()}
        wanted = [*config.models.chat, config.models.embeddings]
        missing = [m for m in wanted if m not in ids]
        if missing:
            raise RuntimeError(f"not on the proxy: {missing}")
        return f"{len(ids)} models on the proxy, configured ones present"

    def chat(model: str) -> Callable[[], str]:
        def run() -> str:
            args = (model, "You are a smoke test.", f'Return {{"ok": true, "run": "{run_id}"}}.')
            first, second = llm.chat(*args), llm.chat(*args)
            if "_error" in first.data:
                raise RuntimeError(first.data["_error"])
            if first.usage.cached or not second.usage.cached:
                raise RuntimeError(f"cache misbehaves: first={first.usage.cached}, second={second.usage.cached}")
            u = first.usage
            return f"{first.data}, {u.prompt_tokens}+{u.completion_tokens} tokens, {u.seconds:.1f}s; repeat cached"
        return run

    def embed() -> str:
        texts = [f"smoke {run_id}", "save as copy throws 403"]
        (vectors, first), (_, second) = llm.embed(texts), llm.embed(texts)
        if len(vectors) != len(texts) or not all(vectors):
            raise RuntimeError("missing vectors")
        if first.cached or not second.cached:
            raise RuntimeError(f"cache misbehaves: first={first.cached}, second={second.cached}")
        return f"{len(vectors)} vectors × {len(vectors[0])} dims, {first.seconds:.1f}s; repeat cached"

    def github() -> str:
        gh = GitHubClient(config.repo)
        # Newest issue of any repo (no hard-coded number); skip PRs, then fetch it by number.
        latest = next(i for i in gh.paginate(f"/repos/{config.repo}/issues", {"state": "all"}) if "pull_request" not in i)
        issue = gh.get_issue(latest["number"])
        return f"#{issue['number']} {issue['title']!r}, labels={[l['name'] for l in issue['labels']]}"

    def qdrant() -> str:
        names = [c.name for c in connect_qdrant().get_collections().collections]
        return f"reachable, collections: {names or 'none yet'}"

    if llm is not None:
        check("proxy models", models)
        for model in config.models.chat:
            check(f"chat {model}", chat(model))
        check("embeddings", embed)
    check("github", github)
    check("qdrant", qdrant)

    print("\nall checks passed" if not failures else f"\n{failures} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())