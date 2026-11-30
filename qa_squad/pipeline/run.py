"""The "QA Lead": a fixed triage pipeline for one issue (not an agent)."""
from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any, TypeVar

from qa_squad.config import Config
from qa_squad.github import GitHubClient
from qa_squad.init.download import load_issues, to_issue
from qa_squad.issue_form import load_template
from qa_squad.llm import LLMClient
from qa_squad.models import Card, Issue
from qa_squad.pipeline.card import reply_draft
from qa_squad.pipeline.classifier import classify
from qa_squad.pipeline.completeness import check
from qa_squad.pipeline.normalizer import normalize

log = logging.getLogger(__name__)
T = TypeVar("T")


def triage(number: int, config: Config, from_file: bool = False) -> Card:
    issue = fetch(number, config, from_file)
    llm = LLMClient(config)
    usage: dict[str, Any] = {}

    normalized, usage["normalize"] = _with_usage(_safe("normalize", normalize, issue, llm, config))
    fields = load_template(config)
    with ThreadPoolExecutor(max_workers=2) as pool:      # phase 5 adds search here
        f_complete = pool.submit(_safe, "completeness", check, issue, fields, config, normalized)
        f_classify = pool.submit(_safe, "classify", classify, issue, normalized, llm, config)
    completeness = f_complete.result()
    classification, usage["classify"] = _with_usage(f_classify.result())

    return Card(
        issue=issue,
        completeness=completeness,
        classification=classification,
        duplicate=None,
        reply_draft=reply_draft(completeness) if completeness else "",
        usage=usage,
    )


def fetch(number: int, config: Config, from_file: bool) -> Issue:
    """The issue from GitHub, or from issues.json with --from-file (no network)."""
    if from_file:
        for issue in load_issues(config):
            if issue.number == number:
                return issue
        raise LookupError(f"#{number} is not in issues.json — drop --from-file to fetch it from GitHub")
    return to_issue(GitHubClient(config.repo).get_issue(number), config.label_aliases)


def _safe(step: str, fn: Callable[..., T], *args: Any) -> T | None:
    """A failed step becomes None ("unavailable" on the card); the run itself does not crash."""
    try:
        return fn(*args)
    except Exception:
        log.exception("step %s failed", step)
        return None


def _with_usage(result: tuple[Any, Any] | None) -> tuple[Any, dict | None]:
    if result is None:
        return None, None
    value, usage = result
    return value, asdict(usage)
