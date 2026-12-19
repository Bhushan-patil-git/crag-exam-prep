"""Lightweight PDF upload & indexing handler for Custom Workspace mode."""

import gc
import io
import uuid
from typing import List

from fastapi import HTTPException, UploadFile
from pypdf import PdfReader
from qdrant_client import models

from app.config import get_settings
from app.rag.qdrant_client import get_dense_model, get_qdrant_client, get_sparse_model
from app.schemas import ChunkMetadata, DocType, Subject, UploadResponse


def _ensure_custom_collection() -> str:
    """Create the shared custom_workspaces collection and session_id index if missing."""
    settings = get_settings()
    client = get_qdrant_client()
    collection = settings.qdrant_custom_collection_name

    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config={
                "dense": models.VectorParams(size=384, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )

    client.create_payload_index(
        collection_name=collection,
        field_name="session_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    return collection


def _chunk_text(text: str, chunk_size: int = 1500, overlap: int = 200) -> List[str]:
    """Split extracted PDF text into overlapping character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunk = cleaned[start:end].strip()
        if len(chunk) >= 40:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = end - overlap
    return chunks


async def process_custom_pdf(file: UploadFile) -> UploadResponse:
    """Validate, parse, and index a user-uploaded PDF into an isolated session."""
    settings = get_settings()

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"PDF exceeds the {settings.max_upload_size_mb} MB limit.",
        )

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted PDF: {exc}") from exc

    page_count = len(reader.pages)
    if page_count == 0:
        raise HTTPException(status_code=400, detail="The uploaded PDF has no pages.")
    if page_count > settings.max_upload_pages:
        raise HTTPException(
            status_code=400,
            detail=f"PDF has {page_count} pages; maximum allowed is {settings.max_upload_pages}.",
        )

    session_id = str(uuid.uuid4())
    chunks_meta: List[ChunkMetadata] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for c_idx, chunk_text in enumerate(_chunk_text(page_text)):
            chunk_id = f"custom_{session_id[:8]}_p{page_idx}_c{c_idx}"
            chunks_meta.append(
                ChunkMetadata(
                    chunk_id=chunk_id,
                    doc_type=DocType.NOTES,
                    subject=Subject.CUSTOM,
                    unit=f"Page {page_idx}",
                    exam_source=file.filename,
                    text=chunk_text,
                    session_id=session_id,
                )
            )

    if not chunks_meta:
        raise HTTPException(
            status_code=400,
            detail="Could not extract readable text from the PDF (it may be scanned images).",
        )

    collection = _ensure_custom_collection()
    client = get_qdrant_client()
    dense_model = get_dense_model()
    sparse_model = get_sparse_model()

    # Batch embed + upsert (32 chunks at a time) so 100+ page PDFs stay flat in RAM
    batch_size = 32
    for start in range(0, len(chunks_meta), batch_size):
        batch = chunks_meta[start : start + batch_size]
        texts = [c.text for c in batch]
        dense_vecs = list(dense_model.embed(texts))
        sparse_vecs = list(sparse_model.embed(texts))

        points = [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector={
                    "dense": d_vec.tolist(),
                    "sparse": models.SparseVector(
                        indices=s_vec.indices.tolist(),
                        values=s_vec.values.tolist(),
                    ),
                },
                payload=meta.model_dump(mode="json"),
            )
            for meta, d_vec, s_vec in zip(batch, dense_vecs, sparse_vecs)
        ]
        client.upsert(collection_name=collection, points=points)
        del dense_vecs, sparse_vecs, points

    del file_bytes, reader
    gc.collect()

    return UploadResponse(
        session_id=session_id,
        filename=file.filename,
        pages_processed=page_count,
        chunks_indexed=len(chunks_meta),
        message="PDF indexed into isolated session.",
    )
