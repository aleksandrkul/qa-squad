"""Similar older issues: BM25 (exact words) + Qdrant (meaning), merged with Reciprocal Rank Fusion. One embedding, no chat LLM."""
from __future__ import annotations

import pickle
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, HasIdCondition, Range
from rank_bm25 import BM25Okapi

from qa_squad.config import Config
from qa_squad.index import (
    BM25_FILE,
    bm25_text,
    check_index,
    connect_qdrant,
    doc_text,
    to_ts,
    tokenize,
)
from qa_squad.issue_form import TemplateField
from qa_squad.llm import LLMClient
from qa_squad.models import Candidate, Issue, Usage

TOP_K = 10                   # candidates handed to the judge
RRF_K = 60                   # standard RRF constant: dampens the weight of top ranks
PER_RETRIEVER = 50           # how deep each retriever looks before fusion


@dataclass
class SearchIndex:
    bm25: BM25Okapi
    numbers: list[int]       # BM25 position → issue number
    created_at: list[str]    # for the BM25 date filter
    client: QdrantClient
    collection: str          # issues__<embedding model>


def load_index(config: Config) -> SearchIndex:
    path = config.data_dir / BM25_FILE
    if not path.exists():
        raise RuntimeError("search index not built — run 'qa-squad init'")
    data = pickle.loads(path.read_bytes())          # our own file, written by build_index
    client = connect_qdrant()
    return SearchIndex(data["bm25"], data["numbers"], data["created_at"], client, check_index(config, client))


def search(
    issue: Issue, index: SearchIndex, llm: LLMClient, fields: list[TemplateField]
) -> tuple[list[Candidate], Usage]:
    vector_ids, usage = vector_ranking(issue, index, llm, fields)
    fused = rrf({"bm25": bm25_ranking(issue, index), "vector": vector_ids})[:TOP_K]
    if not fused:
        return [], usage
    payloads = {int(p.id): p.payload for p in index.client.retrieve(index.collection, ids=[n for n, _, _ in fused])}
    candidates = [
        Candidate(
            number=n, title=payloads[n]["title"], snippet=payloads[n]["snippet"], score=score, ranks=ranks,
            state=payloads[n].get("state", ""), state_reason=payloads[n].get("state_reason"),
        )
        for n, score, ranks in fused
    ]
    return candidates, usage


def bm25_ranking(issue: Issue, index: SearchIndex, k: int = PER_RETRIEVER) -> list[int]:
    """Older issues sharing exact words with the full text (logs included); the issue itself excluded."""
    query = list(dict.fromkeys(tokenize(bm25_text(issue))))      # unique: a repeated log line must not dominate
    scores = index.bm25.get_scores(query)
    ranked = sorted(range(len(scores)), key=lambda pos: scores[pos], reverse=True)
    return [
        index.numbers[pos] for pos in ranked
        if scores[pos] > 0 and index.created_at[pos] < issue.created_at and index.numbers[pos] != issue.number
    ][:k]


def vector_ranking(
    issue: Issue, index: SearchIndex, llm: LLMClient, fields: list[TemplateField], k: int = PER_RETRIEVER
) -> tuple[list[int], Usage]:
    """Older issues closest in meaning to doc_text — the same text function the index was built with."""
    vectors, usage = llm.embed([doc_text(issue, fields)])
    hits = index.client.query_points(
        index.collection,
        query=vectors[0],
        limit=k,
        query_filter=Filter(
            must=[FieldCondition(key="created_at_ts", range=Range(lt=to_ts(issue.created_at)))],
            must_not=[HasIdCondition(has_id=[issue.number])],
        ),
    ).points
    return [int(p.id) for p in hits], usage


def rrf(rankings: dict[str, list[int]], k: int = RRF_K) -> list[tuple[int, float, dict[str, int]]]:
    """Reciprocal Rank Fusion: score = Σ 1 / (k + rank), rank from 1. Ranks, not raw scores: BM25 and cosine
    scores live on different scales. Ties → best single rank, then number (deterministic)."""
    scores: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}
    for name, ranking in rankings.items():
        for rank, number in enumerate(ranking, start=1):
            scores[number] = scores.get(number, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(number, {})[name] = rank
    order = sorted(scores, key=lambda n: (-scores[n], min(ranks[n].values()), n))
    return [(n, scores[n], ranks[n]) for n in order]
