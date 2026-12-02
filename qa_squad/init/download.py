"""Export labels, the issue form and the bug corpus of the configured repo into data_dir."""
from __future__ import annotations

import json
import logging
import os
from collections import Counter
from dataclasses import asdict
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


def download(config: Config, gh: GitHubClient) -> None:
    out = config.data_dir
    out.mkdir(parents=True, exist_ok=True)
    labels = save_labels(gh, out)
    save_template(gh, config, out)
    issues = save_issues(gh, config, out)
    check_configured_labels(issues, labels, config)


def write_json(path: Path, data: Any) -> None:
    """Atomic write: an interrupted run leaves the previous file, never a truncated one."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def save_labels(gh: GitHubClient, out: Path) -> list[dict[str, str]]:
    labels = [{"name": l["name"], "description": l.get("description") or ""} for l in gh.get_labels()]
    write_json(out / "labels.json", labels)
    log.info("labels: %d", len(labels))
    return labels


def save_template(gh: GitHubClient, config: Config, out: Path) -> list[TemplateField]:
    """Download and parse the issue form. A missing or non-form template is a warning, not an error."""
    (out / TEMPLATE_FILE).unlink(missing_ok=True)       # never keep a previous repo's / run's template
    name = config.template_file
    if not name:
        log.warning("template.file not set — no required fields; doc_text will use the whole body")
        return []
    if not name.endswith((".yml", ".yaml")):
        log.warning("template %s is not an issue form (.yml) — fields cannot be parsed", name)
        return []
    try:
        text = gh.get_file(f".github/ISSUE_TEMPLATE/{name}")
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            log.warning("template %s not found in the repo — continuing without it", name)
            return []
        raise
    try:
        fields = parse_template(text)
    except yaml.YAMLError as e:
        log.warning("template %s is not valid YAML (%s) — continuing without fields", name, e)
        return []
    (out / TEMPLATE_FILE).write_text(text, encoding="utf-8")
    if not fields:
        log.warning("template %s has no form fields", name)
    print(f"Template fields ({name}):")
    for f in fields:
        print(f"  {'required' if f.required else 'optional':8}  {f.type:10}  {f.label}")
    return fields


def to_issue(raw: dict[str, Any], aliases: dict[str, str]) -> Issue:
    return Issue(
        number=raw["number"],
        title=raw.get("title") or "",
        body=raw.get("body") or "",                          # GitHub returns null for empty bodies
        labels=[aliases.get(l["name"], l["name"]) for l in raw.get("labels") or []],
        created_at=raw["created_at"],
        closed_at=raw.get("closed_at"),
        state=raw["state"],
        state_reason=raw.get("state_reason"),
        duplicate_of=None,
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
    return [Issue(**d) for d in json.loads(path.read_text(encoding="utf-8"))]


def save_issues(gh: GitHubClient, config: Config, out: Path) -> list[Issue]:
    by_number: dict[int, Issue] = {}
    for kwargs in bug_filter_passes(config):
        seen = new = 0
        for raw in gh.list_issues(config.since, **kwargs):
            seen += 1
            if raw["number"] not in by_number:
                by_number[raw["number"]] = to_issue(raw, config.label_aliases)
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


def check_configured_labels(issues: list[Issue], repo_labels: list[dict[str, str]], config: Config) -> None:
    """Counts of the configured labels + warnings about labels missing in the repo, broken aliases, no impact history."""
    counts = Counter(label for issue in issues for label in issue.labels)
    print(f"\nConfigured labels ({len(issues)} issues):")
    for kind, names in (("impact", config.impact_names), ("area", config.area_names)):
        if not names:
            print(f"  {kind:6}  not configured — the card shows the affected feature in plain words")
            continue
        print(f"  {kind:6}  " + " · ".join(f"{name} {counts[name]}" for name in names))

    existing = {l["name"] for l in repo_labels}
    warnings: list[str] = []
    for name in config.area_names:
        if name not in existing:
            warnings.append(f"area label {name!r} does not exist in the repo — typo?")
    missing_impact = [name for name in config.impact_names if name not in existing]
    if missing_impact == config.impact_names:
        # A repo without a severity scale is normal: the standard definitions in the config are used.
        print("  impact labels are not used in this repo — severity comes from the definitions in the config")
    else:
        warnings += [f"impact label {name!r} does not exist in the repo — typo?" for name in missing_impact]
    for old, new in config.label_aliases.items():
        if new not in existing:
            warnings.append(f"alias {old!r} → {new!r}: {new!r} does not exist in the repo")
    if issues and not any(counts[name] for name in config.impact_names):
        warnings.append("no issues with impact labels — classifier evaluation will be unavailable")
    for w in warnings:
        print(f"⚠ {w}")
