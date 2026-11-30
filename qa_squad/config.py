from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

DEFAULT_CONFIG_PATH = Path("qa-squad.yaml")


@dataclass(frozen=True)
class LabelDef:
    name: str
    description: str = ""


@dataclass(frozen=True)
class Models:
    main: str
    cheap: str
    embeddings: str


@dataclass(frozen=True)
class Config:
    repo: str
    models: Models
    bug_label: str | None              # bugs = issues with this label, or
    bug_type: str | None               # with this GitHub Issue Type; both None → all issues
    since: str
    example_pool_share: float
    impact_labels: list[LabelDef]
    area_labels: list[LabelDef]
    label_aliases: dict[str, str]
    template_file: str | None          # inside .github/ISSUE_TEMPLATE/; None → repo has no issue form
    extra_important_fields: list[str]
    top_k: int
    rrf_k: int
    config_path: Path
    data_dir: Path

    @property
    def impact_names(self) -> list[str]:
        return [label.name for label in self.impact_labels]

    @property
    def area_names(self) -> list[str]:
        return [label.name for label in self.area_labels]

    def impact_level(self, name: str) -> int:
        """Position in impact_labels (low → high). Raises ValueError for unknown names."""
        return self.impact_names.index(name)


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set — add it to .env")
    return value


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _required_str(section: dict[str, Any], key: str, path: str) -> str:
    value = section.get(key)
    if value is None or not str(value).strip():
        raise ValueError(f"{path} is missing")
    return str(value).strip()


def _model(section: dict[str, Any], key: str) -> str:
    value = _required_str(section, key, f"models.{key}")
    if value.startswith("<"):
        raise ValueError(f"models.{key} is a placeholder — fill it from client.models.list()")
    return value


def _positive_int(section: dict[str, Any], key: str, default: int, path: str) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{path} must be a positive integer, got {value!r}")
    return value


def _labels(raw: dict[str, Any], key: str) -> list[LabelDef]:
    items = raw.get(key)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{key} must be a non-empty list")
    labels: list[LabelDef] = []
    seen: set[str] = set()
    for i, item in enumerate(items):
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            raise ValueError(f"{key}[{i}] must be a mapping with 'name'")
        name = str(item.get("name") or "").strip()
        if not name:
            raise ValueError(f"{key}[{i}].name is empty")
        if name in seen:
            raise ValueError(f"{key}[{i}].name {name!r} is duplicated")
        seen.add(name)
        labels.append(LabelDef(name=name, description=str(item.get("description") or "").strip()))
    return labels


def _parse(raw: dict[str, Any], config_path: Path) -> Config:
    models = _section(raw, "models")
    data = _section(raw, "data")
    template = _section(raw, "template")
    search = _section(raw, "search")

    repo = _required_str(raw, "repo", "repo")
    if repo.count("/") != 1:
        raise ValueError(f"repo must be 'owner/name', got {repo!r}")

    # Unquoted YAML dates (since: 2023-01-01) are parsed as datetime.date.
    since_raw = data.get("since")
    since = since_raw.isoformat() if isinstance(since_raw, date) else _required_str(data, "since", "data.since")
    try:
        date.fromisoformat(since)
    except ValueError:
        raise ValueError(f"data.since must be YYYY-MM-DD, got {since!r}") from None

    share = data.get("example_pool_share", 0.3)
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share < 1:
        raise ValueError(f"data.example_pool_share must be between 0 and 1, got {share!r}")

    aliases = raw.get("label_aliases") or {}
    if not isinstance(aliases, dict):
        raise ValueError("label_aliases must be a mapping old → new")

    bug_filter = _section(data, "bug_filter")
    unknown = set(bug_filter) - {"label", "type"}
    if unknown:
        raise ValueError(f"data.bug_filter supports only 'label' or 'type', got {sorted(unknown)}")
    if "label" in bug_filter and "type" in bug_filter:
        raise ValueError("data.bug_filter: set either 'label' or 'type', not both")
    bug_label = _required_str(bug_filter, "label", "data.bug_filter.label") if "label" in bug_filter else None
    bug_type = _required_str(bug_filter, "type", "data.bug_filter.type") if "type" in bug_filter else None

    template_file = str(template.get("file") or "").strip() or None

    return Config(
        repo=repo,
        models=Models(
            main=_model(models, "main"),
            cheap=_model(models, "cheap"),
            embeddings=_model(models, "embeddings"),
        ),
        bug_label=bug_label,
        bug_type=bug_type,
        since=since,
        example_pool_share=float(share),
        impact_labels=_labels(raw, "impact_labels"),
        area_labels=_labels(raw, "area_labels"),
        label_aliases={str(k): str(v) for k, v in aliases.items()},
        template_file=template_file,
        extra_important_fields=[str(f) for f in template.get("extra_important_fields") or []],
        top_k=_positive_int(search, "top_k", 10, "search.top_k"),
        rrf_k=_positive_int(search, "rrf_k", 60, "search.rrf_k"),
        config_path=config_path,
        data_dir=config_path.parent / ".qa-squad",
    )


def load_config(path: Path | str | None = None) -> Config:
    config_path = Path(path or os.environ.get("QA_SQUAD_CONFIG") or DEFAULT_CONFIG_PATH).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path} (run from the project root or set QA_SQUAD_CONFIG)")
    load_dotenv(config_path.parent / ".env")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path}: top level must be a mapping")
    return _parse(raw, config_path)
