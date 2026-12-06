"""LLM: is one of the search candidates THE SAME bug as the new issue? (not just a similar symptom)"""
from __future__ import annotations

import logging
import re
from typing import Any

from qa_squad.config import Config
from qa_squad.issue_form import TemplateField, description
from qa_squad.llm import LLMClient
from qa_squad.models import Candidate, DuplicateVerdict, Issue, NormalizedIssue, Usage
from qa_squad.prompts import load_prompt

log = logging.getLogger(__name__)

DESCRIPTION_CHARS = 1200
MAX_REASON_CHARS = 300
COMPARISON_KEYS = ("new_action", "candidate_action", "same_action", "new_symptom", "candidate_symptom", "same_symptom")


def judge(
    issue: Issue,
    normalized: NormalizedIssue | None,
    candidates: list[Candidate],
    fields: list[TemplateField],
    llm: LLMClient,
    config: Config,
) -> tuple[DuplicateVerdict | None, Usage | None]:
    """None verdict = the check failed ("unavailable"); DuplicateVerdict(None, …) = checked, no duplicate."""
    if not candidates:
        return DuplicateVerdict(None, "no similar older issues"), None
    result = llm.chat(config.models.judge, load_prompt("judge"), build_user_message(issue, normalized, candidates, fields))
    if "_error" in result.data:
        log.warning("judge #%d failed: %s", issue.number, result.data["_error"])
        return None, result.usage
    return parse_verdict(result.data, candidates), result.usage


def parse_verdict(data: dict[str, Any], candidates: list[Candidate]) -> DuplicateVerdict:
    """duplicate_of must be one of the candidates (the model cannot invent one) and be confirmed
    by same_action + same_symptom."""
    allowed = {c.number for c in candidates}
    number = _to_number(data.get("duplicate_of"))
    if number is not None and number not in allowed:
        log.warning("judge answered #%s, which is not a candidate — ignored", number)
        number = None
    comparison = {key: data.get(key) for key in COMPARISON_KEYS if key in data}
    # The decision is made here, not by the model: same action AND same symptom, both strictly true.
    if number is not None and not (data.get("same_action") is True and data.get("same_symptom") is True):
        log.info("judge suggested #%s but action/symptom differ — not a duplicate", number)
        number = None
    reason = str(data.get("reason") or "").strip()[:MAX_REASON_CHARS]
    return DuplicateVerdict(duplicate_of=number, reason=reason, comparison=comparison)


def build_user_message(
    issue: Issue, normalized: NormalizedIssue | None, candidates: list[Candidate], fields: list[TemplateField]
) -> str:
    facts = ""
    if normalized is not None:
        facts = "".join(
            f"{name}: {value}\n"
            for name, value in (("Summary", normalized.summary), ("Feature", normalized.feature), ("Error", normalized.error))
            if value
        )
    new = f"<issue>\nTitle: {issue.title}\n{facts}Description: {description(issue.body, fields, DESCRIPTION_CHARS)}\n</issue>"
    shown = "\n".join(
        f'<candidate number="{c.number}">\nTitle: {c.title}\n{c.snippet}\n</candidate>' for c in candidates
    )
    return f"{new}\n\nCandidates (older issues found by search, most similar first):\n{shown}"


def _to_number(value: Any) -> int | None:
    """123, "123", "#123" → 123; null / anything else → None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    match = re.fullmatch(r"\s*#?(\d+)\s*", str(value))
    return int(match.group(1)) if match else None
