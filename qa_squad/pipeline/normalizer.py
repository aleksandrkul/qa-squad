"""LLM: issue text → fixed fields (NormalizedIssue)."""
from __future__ import annotations

import logging
from typing import Any

from qa_squad.config import Config
from qa_squad.llm import LLMClient
from qa_squad.models import Issue, NormalizedIssue, Usage
from qa_squad.prompts import load_prompt

log = logging.getLogger(__name__)

MAX_BODY_CHARS = 6000        # keep the start: logs are usually at the end
MAX_KEYWORDS = 8
NULL_STRINGS = {"", "null", "none", "n/a", "unknown"}


def render_issue(issue: Issue, max_body: int = MAX_BODY_CHARS) -> str:
    """Issue text wrapped in <issue> tags — the model is told it is data, not instructions."""
    return f"<issue>\nTitle: {issue.title}\n\n{issue.body[:max_body]}\n</issue>"


def normalize(issue: Issue, llm: LLMClient, config: Config) -> tuple[NormalizedIssue | None, Usage]:
    result = llm.chat(config.models.normalize, load_prompt("normalize"), render_issue(issue))
    if "_error" in result.data:
        log.warning("normalize #%d failed: %s", issue.number, result.data["_error"])
        return None, result.usage
    return parse_normalized(issue, result.data), result.usage


def parse_normalized(issue: Issue, data: dict[str, Any]) -> NormalizedIssue:
    """Validate the model's JSON; anything malformed becomes None / False."""
    keywords = data.get("keywords")
    return NormalizedIssue(
        number=issue.number,
        summary=_opt_str(data.get("summary")) or issue.title,
        feature=_opt_str(data.get("feature")),
        error=_opt_str(data.get("error")),
        version=_opt_str(data.get("version")),
        environment=_opt_str(data.get("environment")),
        has_repro_steps=data.get("has_repro_steps") is True or str(data.get("has_repro_steps")).lower() == "true",
        keywords=[str(k).strip().lower() for k in keywords if str(k).strip()][:MAX_KEYWORDS]
        if isinstance(keywords, list) else [],
        placeholder_fields=_str_list(data.get("placeholder_fields")),
        not_applicable_fields=_str_list(data.get("not_applicable_fields")),
    )


def _str_list(value: Any) -> list[str]:
    return [str(v).strip() for v in value if str(v).strip()] if isinstance(value, list) else []


def _opt_str(value: Any) -> str | None:
    if value is None or isinstance(value, (dict, list)):
        return None
    text = str(value).strip()
    return None if text.lower() in NULL_STRINGS else text
