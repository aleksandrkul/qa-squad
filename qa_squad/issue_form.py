"""GitHub issue forms: template fields and `### Field` sections of an issue body."""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

import yaml

from qa_squad.config import Config

log = logging.getLogger(__name__)

TEMPLATE_FILE = "issue_template.yml"
GITHUB_NO_RESPONSE = "_no response_"             # what GitHub writes into an unanswered form field
MIN_TEXT_CHARS = 10                              # shorter free-text answers are placeholders ("1", "test")
FREE_TEXT_TYPES = {"textarea"}
SECTION_RE = re.compile(r"^###\s+(.+?)\s*$", re.MULTILINE)
CODE_BLOCK_RE = re.compile(r"```.*?(```|$)", re.DOTALL)     # an unclosed block runs to the end
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)       # hidden template hints
VERSION_LABEL_RE = re.compile(r"\bversion\b", re.IGNORECASE)


@dataclass
class TemplateField:
    label: str
    type: str                # textarea | input | dropdown | checkboxes
    required: bool


def parse_template(text: str) -> list[TemplateField]:
    """Fields of a GitHub issue form; markdown blocks are skipped."""
    data = yaml.safe_load(text) or {}
    fields: list[TemplateField] = []
    for item in data.get("body") or []:
        if not isinstance(item, dict) or item.get("type") == "markdown":
            continue
        label = (item.get("attributes") or {}).get("label")
        if label:
            required = bool((item.get("validations") or {}).get("required"))
            fields.append(TemplateField(label=str(label).strip(), type=str(item.get("type")), required=required))
    return fields


def load_template(config: Config) -> list[TemplateField]:
    path = config.data_dir / TEMPLATE_FILE
    if not path.exists():
        return []
    try:
        return parse_template(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        log.warning("cannot parse %s: %s", path, e)
        return []


def split_sections(body: str, labels: Iterable[str] | None = None) -> dict[str, str]:
    """`### Field` sections → {field: value}. With `labels`, only the form's own headings split the body,
    so a reporter's sub-headings stay inside their field."""
    matches = list(SECTION_RE.finditer(body or ""))
    if labels is not None:
        known = set(labels)
        matches = [m for m in matches if m.group(1) in known]
    sections: dict[str, str] = {}
    for m, nxt in zip(matches, matches[1:] + [None]):
        end = nxt.start() if nxt else len(body)
        sections[m.group(1)] = body[m.end():end].strip()
    return sections


def is_empty(value: str | None) -> bool:
    """GitHub's "_No response_", or no letter or digit at all ("-", "...")."""
    if value is None:
        return True
    text = value.strip()
    return text.lower() == GITHUB_NO_RESPONSE or not any(ch.isalnum() for ch in text)


def is_too_short(value: str | None) -> bool:
    """Answered, but too short to mean anything. For free-text fields only: "v1.2" is a fine short input."""
    return not is_empty(value) and len(value.strip()) < MIN_TEXT_CHARS


def is_version_field(label: str) -> bool:
    return VERSION_LABEL_RE.search(label) is not None


def has_number(value: str | None) -> bool:
    """A version needs a number: "latest" or "stable" does not say which."""
    return value is not None and any(ch.isdigit() for ch in value)


def description(body: str, fields: list[TemplateField], max_chars: int) -> str:
    """The form's free-text sections (or the whole body), without code, template comments and empty fields."""
    sections = split_sections(body)
    free_text = [f.label for f in fields if f.type in FREE_TEXT_TYPES]
    if sections and free_text:
        parts = [sections[f] for f in free_text if not is_empty(sections.get(f))]
    else:
        parts = [body or ""]
    text = "\n\n".join(parts)
    text = CODE_BLOCK_RE.sub(" ", HTML_COMMENT_RE.sub(" ", text))
    return " ".join(text.split())[:max_chars]
