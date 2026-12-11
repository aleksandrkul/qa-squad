"""Which form fields the reporter left empty, too short or without a real answer."""
from __future__ import annotations

from qa_squad.config import Config
from qa_squad.issue_form import (
    FREE_TEXT_TYPES,
    TemplateField,
    has_number,
    is_empty,
    is_too_short,
    is_version_field,
    split_sections,
)
from qa_squad.models import Completeness, Issue, NormalizedIssue

FREE_TEXT_BODY = "description"   # name used when a report without form sections is too short
PLACEHOLDER_TYPES = {"textarea", "input"}   # typed by the reporter; dropdown and checkbox options come from the form


def check(
    issue: Issue, fields: list[TemplateField], config: Config, normalized: NormalizedIssue | None
) -> Completeness:
    # Only the form's own headings count; a report without them is free text.
    sections = split_sections(issue.body, [f.label for f in fields])
    skip = set(normalized.not_applicable_fields) if normalized else set()
    required = [f.label for f in fields if f.required and f.label not in skip]
    optional = [f for f in config.extra_important_fields if f not in required and f not in skip]
    # Versions are checked by the number rule below, not by length.
    free_text = [f.label for f in fields if f.type in FREE_TEXT_TYPES and (f.label in required or f.label in optional)
                 and not is_version_field(f.label)]

    if sections:
        too_short = [f for f in free_text if is_too_short(sections.get(f))]
    else:
        too_short = [FREE_TEXT_BODY] if is_empty(issue.body) or is_too_short(issue.body) else []

    claimed = set(normalized.placeholder_fields) if normalized else set()
    no_answer = []
    for f in fields:
        value = sections.get(f.label)
        if f.type not in PLACEHOLDER_TYPES or (f.label not in required and f.label not in optional) \
                or is_empty(value) or f.label in too_short:
            continue
        if not has_number(value) if is_version_field(f.label) else f.label in claimed:
            no_answer.append(f.label)

    return Completeness(
        missing_required=[f for f in required if is_empty(sections.get(f))] if sections else [],
        missing_optional=[f for f in optional if is_empty(sections.get(f))],
        too_short=too_short,
        unclear_repro=normalized is not None and not normalized.has_repro_steps and not too_short,
        no_answer=no_answer,
    )
