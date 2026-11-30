from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Issue:
    number: int
    title: str
    body: str
    labels: list[str]          # after aliasing
    created_at: str            # ISO 8601 "Z"; compared as strings
    closed_at: str | None
    state: str                 # open | closed
    state_reason: str | None   # completed | not_planned | duplicate | ...
    duplicate_of: int | None   # original issue, if known
    url: str


@dataclass
class Usage:
    """Cost and latency of one LLM call."""
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    cached: bool               # True → served from disk cache
