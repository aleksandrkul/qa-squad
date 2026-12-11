"""Download the bug issue form and the bugs of the configured repo into data_dir."""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import requests
import yaml

from qa_squad.config import Config
from qa_squad.github import GitHubClient
from qa_squad.issue_form import TEMPLATE_FILE, TemplateField, parse_template
from qa_squad.models import Issue

log = logging.getLogger(__name__)

ISSUES_FILE = "issues.json"
TEMPLATE_DIR = ".github/ISSUE_TEMPLATE"


def download(config: Config, gh: GitHubClient) -> None:
    out = config.data_dir
    out.mkdir(parents=True, exist_ok=True)
    save_template(gh, config, out)
    save_issues(gh, config, out)


def write_json(path: Path, data: Any) -> None:
    """Atomic write: an interrupted run leaves the previous file, never a truncated one."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def save_template(gh: GitHubClient, config: Config, out: Path) -> list[TemplateField]:
    """Download and parse the bug issue form: the one named in the config, else the one found in the repo.
    No form is a warning, not an error — completeness then checks only the description."""
    (out / TEMPLATE_FILE).unlink(missing_ok=True)       # never keep a previous repo's / run's template
    found = _configured_form(gh, config) or _detect_form(gh, config)
    if found is None:
        log.warning("no bug issue form — no required fields; doc_text will use the whole body")
        return []
    name, text, fields, how = found
    (out / TEMPLATE_FILE).write_text(text, encoding="utf-8")
    print(f"Template fields ({name}, {how}):")
    for f in fields:
        print(f"  {'required' if f.required else 'optional':8}  {f.type:10}  {f.label}")
    return fields


def _configured_form(gh: GitHubClient, config: Config) -> tuple[str, str, list[TemplateField], str] | None:
    name = config.template_file
    if not name:
        return None
    if not name.endswith((".yml", ".yaml")):
        log.warning("template %s is not an issue form (.yml) — looking for one in the repo", name)
        return None
    try:
        text = gh.get_file(f"{TEMPLATE_DIR}/{name}")
        fields = parse_template(text)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            log.warning("template %s not found in the repo — looking for the bug form automatically", name)
            return None
        raise
    except yaml.YAMLError as e:
        log.warning("template %s is not valid YAML (%s) — looking for one in the repo", name, e)
        return None
    if not fields:
        log.warning("template %s has no form fields — looking for one in the repo", name)
        return None
    return name, text, fields, "from config"


def _detect_form(gh: GitHubClient, config: Config) -> tuple[str, str, list[TemplateField], str] | None:
    """The repo's bug form: highest score wins; a tie is not guessed — a wrong form would demand foreign fields."""
    try:
        names = gh.list_dir(TEMPLATE_DIR)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return None
        raise
    scored = []
    for name in sorted(names):
        if not name.endswith((".yml", ".yaml")) or name.rsplit(".", 1)[0] == "config":
            continue
        text = gh.get_file(f"{TEMPLATE_DIR}/{name}")
        try:
            data = yaml.safe_load(text)
            fields = parse_template(text)
        except yaml.YAMLError:
            continue
        if isinstance(data, dict) and fields and (score := _bug_form_score(name, data, config)):
            scored.append((score, name, text, fields))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    best = [x for x in scored if x[0] == scored[0][0]]
    if len(best) > 1:
        log.warning("several issue forms look like the bug form (%s) — set template.file in qa-squad.yaml",
                    ", ".join(x[1] for x in best))
        return None
    _, name, text, fields = best[0]
    return name, text, fields, "auto-detected"


def _bug_form_score(name: str, form: dict[str, Any], config: Config) -> int:
    """Same issue type as the bug filter (strong) · a bug label (medium) · "bug" in the file or form name (weak)."""
    score = 0
    if config.bug_type and str(form.get("type") or "").lower() == config.bug_type.lower():
        score += 4
    labels = form.get("labels") or []
    labels = [l.strip().lower() for l in (labels.split(",") if isinstance(labels, str) else labels) if isinstance(l, str)]
    wanted = config.bug_label.lower() if config.bug_label else "bug"
    if any(wanted in l for l in labels):
        score += 2
    if "bug" in f"{name} {form.get('name') or ''}".lower():
        score += 1
    return score


def to_issue(raw: dict[str, Any]) -> Issue:
    return Issue(
        number=raw["number"],
        title=raw.get("title") or "",
        body=raw.get("body") or "",                          # GitHub returns null for empty bodies
        created_at=raw["created_at"],
        state=raw["state"],
        state_reason=raw.get("state_reason"),
        url=raw["html_url"],
    )


def bug_filter_passes(config: Config) -> list[dict[str, str]]:
    """One list_issues pass per configured key; label + type → two passes whose results are merged (union)."""
    passes: list[dict[str, str]] = []
    if config.bug_label:
        passes.append({"label": config.bug_label})
    if config.bug_type:
        passes.append({"issue_type": config.bug_type})
    return passes or [{}]                                    # no filter → all issues


def load_issues(config: Config) -> list[Issue]:
    path = config.data_dir / ISSUES_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run 'qa-squad init' first")
    keys = {f.name for f in fields(Issue)}             # files from older versions may carry extra keys
    return [Issue(**{k: v for k, v in d.items() if k in keys}) for d in json.loads(path.read_text(encoding="utf-8"))]


def save_issues(gh: GitHubClient, config: Config, out: Path) -> list[Issue]:
    by_number: dict[int, Issue] = {}
    for kwargs in bug_filter_passes(config):
        seen = new = 0
        for raw in gh.list_issues(config.since, **kwargs):
            seen += 1
            if raw["number"] not in by_number:
                by_number[raw["number"]] = to_issue(raw)
                new += 1
            if seen % 200 == 0:
                log.info("%s: downloaded %d issues…", kwargs or "all issues", seen)
        log.info("%s: %d issues, %d new", kwargs or "all issues", seen, new)
    issues = sorted(by_number.values(), key=lambda i: i.number)
    write_json(out / ISSUES_FILE, [asdict(i) for i in issues])
    log.info("issues: %d (label=%s, type=%s, since %s)", len(issues), config.bug_label, config.bug_type, config.since)
    if not issues:
        log.warning("no issues matched — check data.bug_filter and data.since")
    return issues
