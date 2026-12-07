"""Local web UI: the same triage as the CLI, rendered as a page. No triage logic here — only presentation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from qa_squad.config import Config
from qa_squad.init.download import load_issues
from qa_squad.models import Card
from qa_squad.pipeline.card import issue_url, missing_items, next_step, state_label
from qa_squad.pipeline.run import triage

TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")   # autoescape on: report text is untrusted
RECENT_OPEN = 15
TRIAGE_ERRORS = (LookupError, ValueError, RuntimeError, FileNotFoundError, requests.HTTPError)


def create_app(config: Config) -> FastAPI:
    app = FastAPI(title="QA Squad")

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return TEMPLATES.TemplateResponse(request, "index.html", {"repo": config.repo, **_corpus(config)})

    @app.post("/triage", response_class=HTMLResponse)
    def triage_fragment(request: Request, issue: str = Form(...)):
        """htmx: the card as an HTML fragment, swapped into the page."""
        return TEMPLATES.TemplateResponse(request, "card.html", _triage_view(config, issue))

    @app.get("/issue/{number}", response_class=HTMLResponse)
    def issue_page(request: Request, number: str):
        """The card as a full page — a direct link for demos."""
        return TEMPLATES.TemplateResponse(request, "page.html", {"repo": config.repo, **_triage_view(config, number)})

    return app


def _corpus(config: Config) -> dict[str, Any]:
    """Newest open bugs of the downloaded corpus, for one-click triage."""
    try:
        issues = load_issues(config)
    except FileNotFoundError:
        return {"recent": [], "corpus_size": 0}
    recent = sorted((i for i in issues if i.state == "open"), key=lambda i: i.created_at, reverse=True)[:RECENT_OPEN]
    return {"recent": recent, "corpus_size": len(issues)}


def _triage_view(config: Config, raw_number: str) -> dict[str, Any]:
    number = raw_number.strip().lstrip("#")
    if not number.isdigit():
        return {"error": f"«{raw_number}» is not an issue number"}
    n = int(number)
    try:
        known = any(i.number == n for i in load_issues(config))
    except FileNotFoundError:
        known = False
    try:
        card = triage(n, config, from_file=known)         # from issues.json when we have it, else from GitHub
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return {"error": f"#{n} does not exist in {config.repo}"}
        return {"error": f"GitHub error: {e}"}
    except TRIAGE_ERRORS as e:
        return {"error": str(e) or type(e).__name__}
    return {"card": _card_view(card, config)}


def _card_view(card: Card, config: Config) -> dict[str, Any]:
    issue, d, cls = card.issue, card.duplicate, card.classification
    duplicate: dict[str, Any] | None = None
    if d is not None and d.duplicate_of is not None:
        original = next((c for c in card.candidates if c.number == d.duplicate_of), None)
        duplicate = {
            "number": d.duplicate_of,
            "url": issue_url(issue, d.duplicate_of),
            "title": original.title if original else "",
            "state": state_label(original) if original and original.state else "",
            "state_kind": _state_kind(original.state, original.state_reason) if original else "",
            "reason": d.reason,
            "next_step": next_step(original) if original and original.state else "",
        }
    severity_level = config.severity_names.index(cls.severity) if cls and cls.severity in config.severity_names else None
    usage = {step: u for step, u in card.usage.items() if u}
    costs = [u["cost"] for u in usage.values() if u.get("cost") is not None]
    return {
        "issue": issue,
        "duplicate": duplicate,
        "duplicate_checked": d is not None,
        "missing": missing_items(card.completeness) if card.completeness else None,
        "area": ", ".join(cls.areas) if cls and cls.areas else "",
        "area_reason": cls.area_reason if cls and cls.areas else "",
        "feature": card.feature,
        "severity": cls.severity if cls else None,
        "severity_reason": cls.severity_reason if cls else "",
        "severity_level": severity_level,                          # 0 = lowest — colour of the badge
        "severity_levels": len(config.severity_names),
        "reply_draft": card.reply_draft,
        "candidates": [
            {"number": c.number, "url": issue_url(issue, c.number), "title": c.title,
             "state": state_label(c) if c.state else "", "picked": duplicate is not None and c.number == duplicate["number"]}
            for c in card.candidates
        ],
        "usage": usage,
        "total_cost": sum(costs) if costs else None,
        "total_seconds": sum(u["seconds"] for u in usage.values()),
        "total_tokens": sum(u["prompt_tokens"] + u["completion_tokens"] for u in usage.values()),
        "cached": sum(bool(u.get("cached")) for u in usage.values()),   # answers reused from the disk cache: free
    }


def _state_kind(state: str, reason: str | None) -> str:
    """CSS class of the original's state badge."""
    if state != "closed":
        return "open"
    return "fixed" if reason == "completed" else "declined"
