"""LLM: severity (+ area labels when the config has them), with reasons (mode `full`)."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from typing import Any

from qa_squad.config import Config, LabelDef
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
    """Keep only labels allowed by the config; valid = a severity, plus at least one area if areas are configured."""
    raw_areas = data.get("areas")
    if isinstance(raw_areas, str):
        raw_areas = [raw_areas]
    areas = list(dict.fromkeys(a for a in raw_areas or [] if a in config.area_names))
    severity = data.get("severity") if data.get("severity") in config.severity_names else None
    return Classification(
        areas=areas,
        severity=severity,
        area_reason=str(data.get("area_reason") or ""),
        severity_reason=str(data.get("severity_reason") or ""),
        valid=severity is not None and (bool(areas) or not config.area_names),
    )


def build_user_message(issue: Issue, normalized: NormalizedIssue | None, config: Config) -> str:
    """Label definitions (standard severity + area descriptions), extracted facts and the issue.
    No few-shot examples from the team's history: they would teach its labelling habits."""
    parts = []
    if config.area_labels:
        parts.append("Allowed areas (choose one or more):\n" + _label_lines(config.area_labels))
    else:
        parts.append("No area labels are used: return \"areas\": [] and an empty area_reason.")
    parts.append("Allowed severity levels with definitions, from low to high (choose exactly one):\n"
                 + _label_lines(config.bug_severity))
    if normalized is not None:
        facts = {k: v for k, v in asdict(normalized).items() if k not in NOT_FACTS and v not in (None, [])}
        parts.append("Extracted facts:\n" + json.dumps(facts, ensure_ascii=False))
    parts.append(render_issue(issue, MAX_BODY_CHARS))
    return "\n\n".join(parts)


def _label_lines(labels: list[LabelDef]) -> str:
    return "\n".join(f"- {l.name}: {l.description}" if l.description else f"- {l.name}" for l in labels)
