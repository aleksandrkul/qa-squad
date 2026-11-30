"""LLM: area + impact labels with reasons (mode `full`)."""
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
EXAMPLES_FILE = "examples.json"  # written by pick_examples (phase 4)


def classify(
    issue: Issue, normalized: NormalizedIssue | None, llm: LLMClient, config: Config
) -> tuple[Classification, Usage]:
    user = build_user_message(issue, normalized, load_examples(config, before=issue.created_at), config)
    result = llm.chat(config.models.main, load_prompt("classify"), user)
    if "_error" in result.data:
        log.warning("classify #%d failed: %s", issue.number, result.data["_error"])
    classification = parse_classification(result.data, config)
    if not classification.valid:
        log.warning("classify #%d: invalid answer %s", issue.number, result.raw[:200])
    return classification, result.usage


def parse_classification(data: dict[str, Any], config: Config) -> Classification:
    """Keep only labels allowed by the config; valid = at least one area and one impact."""
    raw_areas = data.get("areas")
    if isinstance(raw_areas, str):
        raw_areas = [raw_areas]
    areas = list(dict.fromkeys(a for a in raw_areas or [] if a in config.area_names))
    impact = data.get("impact") if data.get("impact") in config.impact_names else None
    return Classification(
        areas=areas,
        impact=impact,
        area_reason=str(data.get("area_reason") or ""),
        impact_reason=str(data.get("impact_reason") or ""),
        valid=bool(areas) and impact is not None,
    )


def load_examples(config: Config, before: str) -> list[dict[str, Any]]:
    """Few-shot examples created strictly before the classified issue (spec §6.10); none → zero-shot."""
    path = config.data_dir / EXAMPLES_FILE
    if not path.exists():
        return []
    return [e for e in json.loads(path.read_text(encoding="utf-8")) if e["created_at"] < before]


def build_user_message(
    issue: Issue, normalized: NormalizedIssue | None, examples: list[dict[str, Any]], config: Config
) -> str:
    parts = [
        "Allowed areas (choose one or more):\n" + _label_lines(config.area_labels),
        "Allowed impact levels, from low to high (choose exactly one):\n" + _label_lines(config.impact_labels),
    ]
    if examples:
        shown = "\n".join(
            f"<example>\nTitle: {e['title']}\n{e['text']}\nAreas: {', '.join(e['areas'])}\nImpact: {e['impact']}\n</example>"
            for e in examples
        )
        parts.append("Past bugs labelled by the team:\n" + shown)
    if normalized is not None:
        facts = {k: v for k, v in asdict(normalized).items() if k != "number" and v not in (None, [])}
        parts.append("Extracted facts:\n" + json.dumps(facts, ensure_ascii=False))
    parts.append(render_issue(issue, MAX_BODY_CHARS))
    return "\n\n".join(parts)


def _label_lines(labels: list[LabelDef]) -> str:
    return "\n".join(f"- {l.name}: {l.description}" if l.description else f"- {l.name}" for l in labels)
