"""GitHub issue forms: template fields and `### Field` sections of an issue body."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import yaml

from qa_squad.config import Config

log = logging.getLogger(__name__)

TEMPLATE_FILE = "issue_template.yml"            # saved by `init` into data_dir
EMPTY_VALUES = {"", "_no response_", "-", "n/a", "none"}
MIN_TEXT_CHARS = 10                              # a free-text answer shorter than this is a placeholder ("1", "test")
FREE_TEXT_TYPES = {"textarea"}
SECTION_RE = re.compile(r"^###\s+(.+?)\s*$", re.MULTILINE)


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
    """Fields of the template saved by `init`; no template → []."""
    path = config.data_dir / TEMPLATE_FILE
    if not path.exists():
        return []
    try:
        return parse_template(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        log.warning("cannot parse %s: %s", path, e)
        return []


def split_sections(body: str) -> dict[str, str]:
    """`### Field` headings of an issue-form body → {field: value}."""
    matches = list(SECTION_RE.finditer(body or ""))
    sections: dict[str, str] = {}
    for m, nxt in zip(matches, matches[1:] + [None]):
        end = nxt.start() if nxt else len(body)
        sections[m.group(1)] = body[m.end():end].strip()
    return sections


def is_empty(value: str | None) -> bool:
    return value is None or value.strip().lower() in EMPTY_VALUES


def is_too_short(value: str | None) -> bool:
    """Filled, but too short to describe anything."""
    return not is_empty(value) and len(value.strip()) < MIN_TEXT_CHARS
