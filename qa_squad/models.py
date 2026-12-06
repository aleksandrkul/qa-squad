from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Issue:
    number: int
    title: str
    body: str
    labels: list[str]          # after aliasing
    created_at: str            # ISO 8601 "Z"; compared as strings
    state: str                 # open | closed
    state_reason: str | None   # completed | not_planned | duplicate | ...
    url: str


@dataclass
class NormalizedIssue:
    number: int
    summary: str               # one sentence, English
    feature: str | None        # affected feature / component
    error: str | None          # main error message or status code
    version: str | None
    environment: str | None    # OS, browser, database, deployment — whatever the report gives
    has_repro_steps: bool
    keywords: list[str]
    placeholder_fields: list[str]  # form sections answered with "unknown", "no idea", …
    not_applicable_fields: list[str]  # form sections that do not concern this bug (e.g. mobile version for a web bug)


@dataclass
class Classification:
    areas: list[str]           # subset of area_labels
    severity: str | None         # one of bug_severity
    area_reason: str
    severity_reason: str
    valid: bool                # False if the model's answer failed validation


@dataclass
class Completeness:
    missing_required: list[str]
    missing_optional: list[str]
    too_short: list[str]       # free-text fields filled with a placeholder (< MIN_TEXT_CHARS)
    unclear_repro: bool        # no concrete repro steps (NormalizedIssue) and not already too_short
    no_answer: list[str]       # required / important fields answered with a placeholder (NormalizedIssue)


@dataclass
class Candidate:
    number: int
    title: str
    snippet: str               # start of the bug description, for the judge and the card
    score: float               # RRF score
    ranks: dict[str, int]      # place in each retriever, e.g. {"bm25": 3, "vector": 1}
    state: str = ""            # open | closed — as of the last `init`
    state_reason: str | None = None  # completed | not_planned | duplicate | ...


@dataclass
class DuplicateVerdict:
    duplicate_of: int | None   # one of the candidate numbers, or None
    reason: str                # card shows it only for a found duplicate; kept in --json / logs
    comparison: dict = field(default_factory=dict)  # judge's action / symptom comparison, for --json and logs


@dataclass
class Card:
    issue: Issue
    completeness: Completeness | None        # None → step failed, shown as "unavailable"
    classification: Classification | None
    feature: str | None                      # affected feature in plain words (normalizer); shown when no area labels
    duplicate: DuplicateVerdict | None       # None → search or judge failed, shown as "unavailable"
    candidates: list[Candidate]              # top-k from search ([] if it failed): duplicate's title, full list in --json
    reply_draft: str
    usage: dict                # step → tokens and seconds


@dataclass
class Usage:
    """Cost and latency of one LLM call."""
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    cached: bool               # True → served from disk cache
    cost: float | None         # USD reported by the proxy; 0 when cached, None when the proxy does not report it
