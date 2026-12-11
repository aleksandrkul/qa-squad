"""Search index: what text is indexed and the connection to the Qdrant server (vector DB in Docker)."""
from __future__ import annotations

import re
from datetime import datetime

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from qa_squad.config import Config, require_env
from qa_squad.issue_form import TemplateField, description
from qa_squad.models import Issue

TIMEOUT = 10
DOC_MAX_CHARS = 2000          # title + description; logs and form metadata are not embedded
SNIPPET_CHARS = 300           # candidate text for the judge
COLLECTION_PREFIX = "issues__"  # + embedding model: the name itself records which model built the vectors
BM25_FILE = "bm25.pkl"
TOKEN_RE = re.compile(r"[a-z0-9_]+")


def connect_qdrant() -> QdrantClient:
    """Client for QDRANT_URL; fails fast with a clear message if the server is not running."""
    url = require_env("QDRANT_URL")
    client = QdrantClient(url=url, timeout=TIMEOUT)
    try:
        client.get_collections()
    except ApiException as e:
        raise RuntimeError(f"Qdrant is not reachable at {url} — run 'docker compose up -d' ({type(e).__name__})") from None
    return client


def doc_text(issue: Issue, fields: list[TemplateField]) -> str:
    """Text that is embedded for the vector search — the same function for the index and for the query."""
    return f"{issue.title}\n\n{description(issue.body, fields, DOC_MAX_CHARS)}".strip()


def tokenize(text: str) -> list[str]:
    """BM25 tokens: lowercase words / identifiers (snake_case kept), 2+ chars. Code blocks are kept on purpose."""
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]


def bm25_text(issue: Issue) -> str:
    """Full text for BM25: exact error strings, field names and codes often live in logs."""
    return f"{issue.title}\n{issue.body}"


def to_ts(created_at: str) -> int:
    """ISO 8601 "…Z" → unix seconds (Qdrant range filters need numbers)."""
    return int(datetime.fromisoformat(created_at).timestamp())


def collection_name(config: Config) -> str:
    """One collection per embedding model, so vectors from different models are never mixed."""
    return COLLECTION_PREFIX + re.sub(r"[^A-Za-z0-9_.-]", "_", config.models.embeddings)


def check_index(config: Config, client: QdrantClient) -> str:
    """Name of the collection for the current embedding model; clear error if it was never built."""
    name = collection_name(config)
    if not client.collection_exists(name):
        raise RuntimeError(f"no search index for {config.models.embeddings} — run 'qa-squad init'")
    return name
