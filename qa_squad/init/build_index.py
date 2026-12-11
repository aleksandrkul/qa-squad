"""Build the search index from issues.json: Qdrant vectors over doc_text + BM25 over the full text. No chat LLM."""
from __future__ import annotations

import logging
import os
import pickle

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from qa_squad.config import Config
from qa_squad.index import (
    BM25_FILE,
    COLLECTION_PREFIX,
    SNIPPET_CHARS,
    bm25_text,
    collection_name,
    connect_qdrant,
    doc_text,
    to_ts,
    tokenize,
)
from qa_squad.issue_form import TemplateField, description, load_template
from qa_squad.llm import LLMClient
from qa_squad.models import Issue

log = logging.getLogger(__name__)

UPSERT_BATCH = 256


def build_index(config: Config, llm: LLMClient, issues: list[Issue]) -> None:
    if not issues:
        log.warning("no issues to index — run 'qa-squad init' without --skip-download first")
        return
    fields = load_template(config)
    client = connect_qdrant()
    dim = build_vector_index(config, client, llm, issues, fields)
    build_bm25(config, issues)
    print(f"\nIndex: {len(issues)} issues → Qdrant '{collection_name(config)}' ({dim} dims) + BM25")


def build_vector_index(
    config: Config, client: QdrantClient, llm: LLMClient, issues: list[Issue], fields: list[TemplateField]
) -> int:
    vectors, usage = llm.embed([doc_text(i, fields) for i in issues])     # batched and cached per text
    dim = len(vectors[0])
    log.info("embeddings: %d texts, %d tokens%s", len(vectors), usage.prompt_tokens, " (all cached)" if usage.cached else "")

    name = collection_name(config)
    _ensure_collection(client, name, dim)
    points = [
        PointStruct(
            id=issue.number,                                               # upsert by number → re-runs never duplicate
            vector=vector,
            payload={
                "number": issue.number,
                "title": issue.title,
                "created_at_ts": to_ts(issue.created_at),
                "snippet": description(issue.body, fields, SNIPPET_CHARS),
                "state": issue.state,                                      # shown on the card: open vs already closed
                "state_reason": issue.state_reason,
            },
        )
        for issue, vector in zip(issues, vectors)
    ]
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(name, points=points[start:start + UPSERT_BATCH])
    _remove_stale(client, name, {i.number for i in issues})
    _drop_other_models(client, keep=name)
    log.info("qdrant: %d points in '%s'", client.count(name).count, name)
    return dim


def build_bm25(config: Config, issues: list[Issue]) -> None:
    """Rebuilt from scratch on every init — takes seconds."""
    index = {
        "bm25": BM25Okapi([tokenize(bm25_text(i)) for i in issues]),
        "numbers": [i.number for i in issues],                            # position → issue number
        "created_at": [i.created_at for i in issues],                     # for the date filter
    }
    path = config.data_dir / BM25_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(index))
    os.replace(tmp, path)
    log.info("bm25: %d documents", len(issues))


def _ensure_collection(client: QdrantClient, name: str, dim: int) -> None:
    if client.collection_exists(name):
        if client.get_collection(name).config.params.vectors.size == dim:
            return
        log.warning("'%s' has another vector size — recreating it", name)
        client.delete_collection(name)
    client.create_collection(name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
    client.create_payload_index(name, field_name="created_at_ts", field_schema=PayloadSchemaType.INTEGER)


def _drop_other_models(client: QdrantClient, keep: str) -> None:
    """Collections built with a previous embedding model are no longer usable — remove them."""
    for c in client.get_collections().collections:
        if c.name.startswith(COLLECTION_PREFIX) and c.name != keep:
            client.delete_collection(c.name)
            log.info("qdrant: removed '%s' (built with another embedding model)", c.name)


def _remove_stale(client: QdrantClient, name: str, keep: set[int]) -> None:
    """Drop points of issues no longer in the corpus (e.g. bug_filter or since changed)."""
    existing: set[int] = set()
    offset = None
    while True:
        points, offset = client.scroll(name, limit=1000, offset=offset, with_payload=False, with_vectors=False)
        existing.update(int(p.id) for p in points)
        if offset is None:
            break
    stale = sorted(existing - keep)
    if stale:
        client.delete(name, points_selector=PointIdsList(points=stale))
        log.info("qdrant: removed %d stale points", len(stale))
