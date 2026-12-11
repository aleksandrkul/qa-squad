"""Search index: what text is indexed, and the Qdrant connection."""
from __future__ import annotations

import re
from datetime import datetime

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from qa_squad.config import Config, require_env
from qa_squad.issue_form import TemplateField, description
from qa_squad.models import Issue

TIMEOUT = 10
DOC_MAX_CHARS = 2000          # logs are not embedded
SNIPPET_CHARS = 300           # candidate text for the judge
COLLECTION_PREFIX = "issues__"
BM25_FILE = "bm25.pkl"
TOKEN_RE = re.compile(r"[a-z0-9_]+")


def connect_qdrant() -> QdrantClient:
    url = require_env("QDRANT_URL")
    client = QdrantClient(url=url, timeout=TIMEOUT)
    try:
        client.get_collections()
    except ApiException as e:
        raise RuntimeError(f"Qdrant is not reachable at {url} — run 'docker compose up -d' ({type(e).__name__})") from None
    return client


def doc_text(issue: Issue, fields: list[TemplateField]) -> str:
    """Embedded text — the same for the index and the query."""
    return f"{issue.title}\n\n{description(issue.body, fields, DOC_MAX_CHARS)}".strip()


def tokenize(text: str) -> list[str]:
    """Lowercase words and identifiers, 2+ chars."""
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]


def bm25_text(issue: Issue) -> str:
    """Full text, logs included: exact error strings often live there."""
    return f"{issue.title}\n{issue.body}"


def to_ts(created_at: str) -> int:
    """Unix seconds: Qdrant range filters need numbers."""
    return int(datetime.fromisoformat(created_at).timestamp())


def collection_name(config: Config) -> str:
    """One collection per embedding model, so vectors of different models never mix."""
    return COLLECTION_PREFIX + re.sub(r"[^A-Za-z0-9_.-]", "_", config.models.embeddings)


def check_index(config: Config, client: QdrantClient) -> str:
    name = collection_name(config)
    if not client.collection_exists(name):
        raise RuntimeError(f"no search index for {config.models.embeddings} — run 'qa-squad init'")
    return name
