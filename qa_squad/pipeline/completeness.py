"""Rules, no LLM: which template fields the reporter left empty or filled with a placeholder."""
from __future__ import annotations

from qa_squad.config import Config
from qa_squad.issue_form import FREE_TEXT_TYPES, TemplateField, is_empty, is_too_short, split_sections
from qa_squad.models import Completeness, Issue, NormalizedIssue

FREE_TEXT_BODY = "description"   # name used when a report without form sections is too short


def check(
    issue: Issue, fields: list[TemplateField], config: Config, normalized: NormalizedIssue | None
) -> Completeness:
    sections = split_sections(issue.body)
    required = [f.label for f in fields if f.required]
    optional = [f for f in config.extra_important_fields if f not in required]
    free_text = [f.label for f in fields if f.type in FREE_TEXT_TYPES]

    if sections:
        too_short = [f for f in free_text if is_too_short(sections.get(f))]
    else:
        # Free-text reports (no form sections) are not asked for every form field — only for a real description.
        too_short = [FREE_TEXT_BODY] if is_empty(issue.body) or is_too_short(issue.body) else []

    return Completeness(
        uses_template=bool(sections),
        missing_required=[f for f in required if is_empty(sections.get(f))] if sections else [],
        missing_optional=[f for f in optional if is_empty(sections.get(f))],
        too_short=too_short,
        # Unknown if normalization failed — never flag on missing data.
        # A too-short report is already asked for more detail, so repro steps are not asked separately.
        unclear_repro=normalized is not None and not normalized.has_repro_steps and not too_short,
    )
