"""Qdrant Cloud hybrid search (Dense + Sparse BM25 with RRF) and metadata filtering."""

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from app.config import get_settings
from app.schemas import ChunkMetadata, DocType, Subject, WorkspaceMode


@dataclass
class RetrievedChunk:
    """A retrieved Qdrant chunk paired with its retrieval/rerank score."""

    metadata: ChunkMetadata
    score: float


@lru_cache
def get_qdrant_client() -> QdrantClient:
    """Return a cached QdrantClient (supports Cloud/Docker URLs or local disk path)."""
    settings = get_settings()
    if settings.qdrant_url.startswith(("http://", "https://")):
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    local_path = settings.qdrant_url or "./qdrant_data"
    return QdrantClient(path=local_path)


@lru_cache
def get_dense_model() -> TextEmbedding:
    """Return a cached FastEmbed dense embedding model (singleton for 512 MB RAM)."""
    settings = get_settings()
    return TextEmbedding(model_name=settings.dense_embedding_model)


@lru_cache
def get_sparse_model() -> SparseTextEmbedding:
    """Return a cached FastEmbed BM25 sparse embedding model (singleton for 512 MB RAM)."""
    settings = get_settings()
    return SparseTextEmbedding(model_name=settings.sparse_embedding_model)


def build_metadata_filter(
    workspace_mode: WorkspaceMode,
    subject: Optional[Subject] = None,
    doc_type: Optional[DocType] = None,
    year: Optional[int] = None,
    session_id: Optional[str] = None,
) -> Optional[models.Filter]:
    """Build a strict Qdrant payload filter for Demo or Custom Workspace queries."""
    settings = get_settings()
    must_conditions: List[models.Condition] = []

    if workspace_mode == WorkspaceMode.CUSTOM:
        if session_id:
            must_conditions.append(
                models.FieldCondition(
                    key="session_id",
                    match=models.MatchValue(value=session_id),
                )
            )
    else:
        if subject and subject != Subject.CUSTOM:
            must_conditions.append(
                models.FieldCondition(
                    key="subject",
                    match=models.MatchValue(value=subject.value),
                )
            )
        elif settings.enabled_subjects:
            must_conditions.append(
                models.FieldCondition(
                    key="subject",
                    match=models.MatchAny(any=settings.enabled_subjects),
                )
            )

    if doc_type:
        must_conditions.append(
            models.FieldCondition(
                key="doc_type",
                match=models.MatchValue(value=doc_type.value),
            )
        )

    if year:
        must_conditions.append(
            models.FieldCondition(
                key="year",
                match=models.MatchValue(value=year),
            )
        )

    return models.Filter(must=must_conditions) if must_conditions else None


def _get_collection_name(workspace_mode: WorkspaceMode) -> str:
    """Resolve the target Qdrant collection for Demo vs. Custom Workspace mode."""
    settings = get_settings()
    if workspace_mode == WorkspaceMode.CUSTOM:
        return settings.qdrant_custom_collection_name
    return settings.qdrant_collection_name


def hybrid_search(
    query: str,
    workspace_mode: WorkspaceMode = WorkspaceMode.DEMO,
    subject: Optional[Subject] = None,
    doc_type: Optional[DocType] = None,
    year: Optional[int] = None,
    session_id: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[RetrievedChunk]:
    """Run Qdrant Hybrid Search (Dense + BM25 Sparse) fused via Reciprocal Rank Fusion (RRF)."""
    settings = get_settings()
    client = get_qdrant_client()
    collection = _get_collection_name(workspace_mode)
    fetch_limit = limit or settings.hybrid_prefetch_limit

    if not client.collection_exists(collection):
        return []

    dense_vec = list(get_dense_model().embed([query]))[0].tolist()
    sparse_raw = list(get_sparse_model().embed([query]))[0]
    sparse_vec = models.SparseVector(
        indices=sparse_raw.indices.tolist(),
        values=sparse_raw.values.tolist(),
    )

    q_filter = build_metadata_filter(
        workspace_mode=workspace_mode,
        subject=subject,
        doc_type=doc_type,
        year=year,
        session_id=session_id,
    )

    response = client.query_points(
        collection_name=collection,
        prefetch=[
            models.Prefetch(
                query=dense_vec,
                using="dense",
                filter=q_filter,
                limit=fetch_limit,
            ),
            models.Prefetch(
                query=sparse_vec,
                using="sparse",
                filter=q_filter,
                limit=fetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=fetch_limit,
        with_payload=True,
    )

    results: List[RetrievedChunk] = []
    for point in response.points:
        if point.payload:
            results.append(
                RetrievedChunk(
                    metadata=ChunkMetadata(**point.payload),
                    score=float(point.score),
                )
            )
    return results


def dense_only_search(
    query: str,
    subject: Optional[Subject] = None,
    limit: int = 5,
) -> List[RetrievedChunk]:
    """Run Naive Dense-only vector search (used by the RAGAS baseline evaluator)."""
    settings = get_settings()
    client = get_qdrant_client()
    collection = settings.qdrant_collection_name
    if not client.collection_exists(collection):
        return []

    dense_vec = list(get_dense_model().embed([query]))[0].tolist()
    q_filter = build_metadata_filter(workspace_mode=WorkspaceMode.DEMO, subject=subject)

    response = client.query_points(
        collection_name=collection,
        query=dense_vec,
        using="dense",
        query_filter=q_filter,
        limit=limit,
        with_payload=True,
    )

    return [
        RetrievedChunk(metadata=ChunkMetadata(**p.payload), score=float(p.score))
        for p in response.points
        if p.payload
    ]
