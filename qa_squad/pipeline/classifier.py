"""LLM: severity on the configured scale, with a reason."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import Any

from qa_squad.config import Config, SeverityLevel
from qa_squad.llm import LLMClient
from qa_squad.models import Classification, Issue, NormalizedIssue, Usage
from qa_squad.pipeline.normalizer import render_issue
from qa_squad.prompts import load_prompt

log = logging.getLogger(__name__)

MAX_BODY_CHARS = 2000        # normalized fields carry the essentials; the raw start adds context
NOT_FACTS = {"number", "placeholder_fields", "not_applicable_fields"}   # NormalizedIssue fields that say nothing about the bug itself


def classify(
    issue: Issue, normalized: NormalizedIssue | None, llm: LLMClient, config: Config
) -> tuple[Classification, Usage]:
    user = build_user_message(issue, normalized, config)
    result = llm.chat(config.models.classify, load_prompt("classify"), user)
    if "_error" in result.data:
        log.warning("classify #%d failed: %s", issue.number, result.data["_error"])
    classification = parse_classification(result.data, config)
    if not classification.valid:
        log.warning("classify #%d: invalid answer %s", issue.number, result.raw[:200])
    return classification, result.usage


def parse_classification(data: dict[str, Any], config: Config) -> Classification:
    """The severity must be one of the configured levels."""
    severity = data.get("severity") if data.get("severity") in config.severity_names else None
    return Classification(
        severity=severity,
        severity_reason=str(data.get("severity_reason") or ""),
        valid=severity is not None,
    )


def build_user_message(issue: Issue, normalized: NormalizedIssue | None, config: Config) -> str:
    """Severity definitions, extracted facts and the issue.
    No few-shot examples from the team's history: they would teach its labelling habits."""
    parts = []
    parts.append("Allowed severity levels with definitions, from low to high (choose exactly one):\n"
                 + _level_lines(config.bug_severity))
    if normalized is not None:
        facts = {k: v for k, v in asdict(normalized).items() if k not in NOT_FACTS and v not in (None, [])}
        parts.append("Extracted facts:\n" + json.dumps(facts, ensure_ascii=False))
    parts.append(render_issue(issue, MAX_BODY_CHARS))
    return "\n\n".join(parts)


def _level_lines(levels: list[SeverityLevel]) -> str:
    return "\n".join(f"- {l.name}: {l.description}" if l.description else f"- {l.name}" for l in levels)
