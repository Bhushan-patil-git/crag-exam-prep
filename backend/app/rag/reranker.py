"""Lightweight CPU cross-encoder reranker using FlashRank."""

import tempfile
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from flashrank import Ranker, RerankRequest

from app.config import get_settings
from app.rag.qdrant_client import RetrievedChunk


@lru_cache
def get_reranker() -> Ranker:
    """Return a cached FlashRank Ranker instance (singleton for 512 MB RAM)."""
    settings = get_settings()
    cache_dir = Path(tempfile.gettempdir()) / "flashrank_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return Ranker(model_name=settings.reranker_model, cache_dir=str(cache_dir))


def rerank_chunks( 
    query: str,
    chunks: List[RetrievedChunk],
    top_k: Optional[int] = None,
) -> List[RetrievedChunk]:
    """Re-score candidate chunks against the rewritten query and return top_k."""
    if not chunks:
        return []

    settings = get_settings()
    k = top_k or settings.rerank_top_k

    passages = [
        {"id": idx, "text": chunk.metadata.text}
        for idx, chunk in enumerate(chunks)
    ]

    ranker = get_reranker()
    reranked = ranker.rerank(RerankRequest(query=query, passages=passages))

    results: List[RetrievedChunk] = []
    for item in reranked[:k]:
        orig_chunk = chunks[int(item["id"])]
        results.append(
            RetrievedChunk(
                metadata=orig_chunk.metadata,
                score=float(item["score"]),
            )
        )
    return results
