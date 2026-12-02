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
from qa_squad.issue_form import TemplateField, load_template
from qa_squad.llm import LLMClient
from qa_squad.models import Candidate, Card, Issue, Usage
from qa_squad.pipeline.card import reply_draft
from qa_squad.pipeline.classifier import classify
from qa_squad.pipeline.completeness import check
from qa_squad.pipeline.judge import judge
from qa_squad.pipeline.normalizer import normalize
from qa_squad.pipeline.search import load_index, search

log = logging.getLogger(__name__)
T = TypeVar("T")


def triage(number: int, config: Config, from_file: bool = False) -> Card:
    """Search needs no normalization, so it starts right away; the judge runs alongside the classifier.

    t=0 ─┬─ normalize ──┬─ classify ──────────────┐
         │              ├─ completeness ──────────┼─► card
         └─ search ─────┴─ judge (needs both) ────┘
    """
    issue = fetch(number, config, from_file)
    llm = LLMClient(config)
    fields = load_template(config)
    usage: dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_search = pool.submit(_safe, "search", _search, issue, llm, fields, config)
        normalized, usage["normalize"] = _with_usage(_safe("normalize", normalize, issue, llm, config))
        f_complete = pool.submit(_safe, "completeness", check, issue, fields, config, normalized)
        f_classify = pool.submit(_safe, "classify", classify, issue, normalized, llm, config)

        candidates, usage["search"] = _with_usage(f_search.result())
        # candidates is None → search failed (no index, Qdrant down): duplicate stays None → "unavailable"
        f_judge = (
            pool.submit(_safe, "judge", judge, issue, normalized, candidates, fields, llm, config)
            if candidates is not None else None
        )
        completeness = f_complete.result()
        classification, usage["classify"] = _with_usage(f_classify.result())
        duplicate, usage["judge"] = _with_usage(f_judge.result()) if f_judge else (None, None)

    return Card(
        issue=issue,
        completeness=completeness,
        classification=classification,
        feature=normalized.feature if normalized else None,
        duplicate=duplicate,
        candidates=candidates or [],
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


def _search(issue: Issue, llm: LLMClient, fields: list[TemplateField], config: Config) -> tuple[list[Candidate], Usage]:
    return search(issue, load_index(config), llm, fields)


def _safe(step: str, fn: Callable[..., T], *args: Any) -> T | None:
    """A failed step becomes None ("unavailable" on the card); the run itself does not crash."""
    try:
        return fn(*args)
    except Exception as e:
        if isinstance(e, RuntimeError):          # expected setup problems: one clear line, no traceback
            log.warning("step %s unavailable: %s", step, e)
        else:
            log.exception("step %s failed", step)
        return None


def _with_usage(result: tuple[Any, Any] | None) -> tuple[Any, dict | None]:
    if result is None:
        return None, None
    value, usage = result
    return value, asdict(usage) if usage else None
