"""Render the triage card and the reply draft. No LLM."""
from __future__ import annotations

import json
import textwrap
from dataclasses import asdict

from qa_squad.models import Candidate, Card, Completeness, Issue

WIDTH = 60
INDENT = " " * 12
RULE = "─" * WIDTH
UNAVAILABLE = "unavailable"


def reply_draft(c: Completeness) -> str:
    """One polite template sentence per gap; empty when nothing is missing."""
    sentences = []
    if c.too_short:
        sentences.append(f"Could you add more detail to: {_join(c.too_short)}?")
    missing = c.missing_required + c.missing_optional + c.no_answer
    if missing:
        sentences.append(f"Could you {'also ' if sentences else ''}add the {_join(missing)}?")
    if c.unclear_repro:
        sentences.append("Could you also describe the exact steps to reproduce the problem?")
    return " ".join(["Thanks for the report!", *sentences]) if sentences else ""


def render(card: Card) -> str:
    issue = card.issue
    lines = [RULE, f"#{issue.number}  {issue.title}", issue.url, RULE]
    lines += _duplicate(card)
    lines += _row("Missing:", _missing(card.completeness))

    cls = card.classification
    if cls is not None and cls.areas:                 # area labels configured and chosen
        lines += _row("Area:", ", ".join(cls.areas), cls.area_reason)
    elif card.feature:                                # no area labels: the feature in plain words
        lines += _row("Feature:", card.feature)
    if cls is not None and cls.severity:
        lines += _row("Severity:", cls.severity, cls.severity_reason)
    else:
        lines += _row("Severity:", UNAVAILABLE)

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


def _duplicate(card: Card) -> list[str]:
    """Found → number, title, link, reason; checked and nothing found → "none found"; failed → "unavailable"."""
    verdict = card.duplicate
    if verdict is None:
        return _row("Duplicate:", UNAVAILABLE)
    if verdict.duplicate_of is None:
        return _row("Duplicate:", "none found")
    n = verdict.duplicate_of
    original = next((c for c in card.candidates if c.number == n), None)
    title = original.title if original else ""
    state = f"  ({state_label(original)})" if original and original.state else ""
    rows = [f"{'Duplicate:':<12}likely duplicate of #{n}{state}"]
    rows += textwrap.wrap(title, WIDTH, initial_indent=INDENT, subsequent_indent=INDENT)
    rows.append(INDENT + issue_url(card.issue, n))                  # never wrapped: must stay clickable
    rows += textwrap.wrap(verdict.reason, WIDTH, initial_indent=INDENT, subsequent_indent=INDENT)
    if original and original.state:
        rows += textwrap.wrap("→ " + next_step(original), WIDTH, initial_indent=INDENT, subsequent_indent=INDENT + "  ")
    return rows


def next_step(c: Candidate) -> str:
    """What the original's state means for this report: link it, check the version, or the team already declined."""
    if c.state != "closed":
        return f"Already reported in #{c.number}, still open — link this report to it."
    if c.state_reason == "completed":
        return f"Already reported in #{c.number}, fixed — check the reporter's version, or it is a regression."
    if c.state_reason == "not_planned":
        return f"Already reported in #{c.number}, closed as not planned."
    if c.state_reason == "duplicate":
        return f"Already reported in #{c.number}, itself closed as a duplicate — follow its link to the original."
    return f"Already reported in #{c.number}, closed."


def state_label(c: Candidate) -> str:
    """Open → link the new report to it; closed → the reporter may only need to upgrade (or it regressed)."""
    if c.state != "closed":
        return c.state
    return f"closed — {c.state_reason.replace('_', ' ')}" if c.state_reason else "closed"


def issue_url(issue: Issue, number: int) -> str:
    """Link to another issue of the same repo, built from this issue's own URL (no repo name needed)."""
    return f"{issue.url.rsplit('/', 1)[0]}/{number}"


def missing_items(c: Completeness) -> list[str]:
    """What to ask the reporter for, one item per gap (the card line and the web page show the same list)."""
    items = (
        [f"{f} (too short)" for f in c.too_short]
        + [f"{f} (required)" for f in c.missing_required]
        + [f"{f} (optional)" for f in c.missing_optional]
        + [f"{f} (no real answer)" for f in c.no_answer]
    )
    if c.unclear_repro:
        items.append("clear steps to reproduce")
    return items


def _missing(c: Completeness | None) -> str:
    return UNAVAILABLE if c is None else ", ".join(missing_items(c)) or "nothing"


def _usage_line(usage: dict) -> str:
    calls = [u for u in usage.values() if u]
    tokens = sum(u["prompt_tokens"] + u["completion_tokens"] for u in calls)
    seconds = sum(u["seconds"] for u in calls)
    cached = sum(u["cached"] for u in calls)
    note = f", {cached} cached" if cached else ""
    costs = {step: u["cost"] for step, u in usage.items() if u and u.get("cost") is not None}
    price = f" · ${sum(costs.values()):.4f}" if costs else ""
    line = f"{len(calls)} LLM calls{note} · {tokens:,} tokens{price} · {seconds:.1f}s"
    if not costs:
        return line
    steps = " · ".join(f"{step} ${cost:.4f}" for step, cost in costs.items())
    return f"{line}\n{steps}"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
