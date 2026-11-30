"""Render the triage card and the reply draft. No LLM."""
from __future__ import annotations

import json
import textwrap
from dataclasses import asdict

from qa_squad.models import Card, Completeness

WIDTH = 60
INDENT = " " * 12
RULE = "─" * WIDTH
UNAVAILABLE = "unavailable"


def reply_draft(c: Completeness) -> str:
    """One polite template sentence per gap; empty when nothing is missing."""
    sentences = []
    if c.too_short:
        sentences.append(f"Could you add more detail to: {_join(c.too_short)}?")
    missing = c.missing_required + c.missing_optional
    if missing:
        sentences.append(f"Could you {'also ' if sentences else ''}add the {_join(missing)}?")
    if c.unclear_repro and not c.too_short:       # a too-short report already asks for details
        sentences.append("Could you also describe the exact steps to reproduce the problem?")
    return " ".join(["Thanks for the report!", *sentences]) if sentences else ""


def render(card: Card) -> str:
    issue = card.issue
    lines = [RULE, f"#{issue.number}  {issue.title}", issue.url, RULE]
    lines += _row("Duplicate:", "not checked yet" if card.duplicate is None else str(card.duplicate))
    lines += _row("Missing:", _missing(card.completeness))

    cls = card.classification
    if cls is None or not cls.valid:
        lines += _row("Area:", UNAVAILABLE) + _row("Impact:", UNAVAILABLE)
    else:
        lines += _row("Area:", ", ".join(cls.areas), cls.area_reason)
        lines += _row("Impact:", cls.impact or UNAVAILABLE, cls.impact_reason)

    if card.reply_draft:
        lines += ["", "Reply draft:", *textwrap.wrap(card.reply_draft, WIDTH, initial_indent="  ", subsequent_indent="  ")]
    lines += [RULE, "Suggestions only — you decide what to label, ask or close.", _usage_line(card.usage)]
    return "\n".join(lines)


def to_json(card: Card) -> str:
    return json.dumps(asdict(card), ensure_ascii=False, indent=2)


def _row(title: str, value: str, reason: str = "") -> list[str]:
    rows = [f"{title:<12}{value}"]
    if reason:
        rows += textwrap.wrap(reason, WIDTH, initial_indent=INDENT, subsequent_indent=INDENT)
    return rows


def _missing(c: Completeness | None) -> str:
    if c is None:
        return UNAVAILABLE
    parts = (
        [f"{f} (too short)" for f in c.too_short]
        + [f"{f} (required)" for f in c.missing_required]
        + [f"{f} (optional)" for f in c.missing_optional]
    )
    if c.unclear_repro and not c.too_short:
        parts.append("clear steps to reproduce")
    return ", ".join(parts) or "nothing"


def _usage_line(usage: dict) -> str:
    calls = [u for u in usage.values() if u]
    tokens = sum(u["prompt_tokens"] + u["completion_tokens"] for u in calls)
    seconds = sum(u["seconds"] for u in calls)
    cached = sum(u["cached"] for u in calls)
    note = f", {cached} cached" if cached else ""
    return f"{len(calls)} LLM calls{note} · {tokens:,} tokens · {seconds:.1f}s"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
