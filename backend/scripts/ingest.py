"""Offline PDF ingestion pipeline using Docling HybridChunker and Qdrant Hybrid Indexing.

Run locally from the `backend/` directory:
    python -m scripts.ingest --subject DBMS
"""

import argparse
import logging
import re
import sys
import uuid
from pathlib import Path
from typing import Iterable, List, Optional

# Ensure `backend/app` is importable when running as a script
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from app.config import Settings, get_settings
from app.rag.qdrant_client import get_qdrant_client
from app.schemas import ChunkMetadata, DocType, QuestionType, Subject

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest")

DOC_TYPE_FOLDERS = {
    "syllabus": DocType.SYLLABUS,
    "pyqs": DocType.PYQ,
    "notes": DocType.NOTES,
}

SQL_PATTERN = re.compile(r"\b(SELECT|CREATE\s+TABLE|INSERT\s+INTO|JOIN|GROUP\s+BY|HAVING)\b", re.I)
YEAR_PATTERN = re.compile(r"\b(20[1-3]\d)\b")
MARKS_PATTERN = re.compile(r"(?:\(|\[)?(\d{1,2})\s*(?:marks?|M)\b(?:\)|\])?", re.I)
FORMULA_OR_TABLE_PATTERN = re.compile(r"(\|.*\|.*\n\|[-:\s|]+\|)|(\$.*\$)|[→σπ⋈∪∩]")


def ensure_collection(client: QdrantClient, collection_name: str, dense_dim: int = 384) -> None:
    """Create the Qdrant collection with named dense + sparse BM25 vectors and payload indexes."""
    if not client.collection_exists(collection_name):
        logger.info("Creating Qdrant collection '%s' (dense_dim=%d)...", collection_name, dense_dim)
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(size=dense_dim, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )

    # Idempotent payload indexes for fast metadata filtering
    for field_name, field_schema in [
        ("subject", models.PayloadSchemaType.KEYWORD),
        ("doc_type", models.PayloadSchemaType.KEYWORD),
        ("year", models.PayloadSchemaType.INTEGER),
    ]:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=field_schema,
        )


def infer_year(filename: str, text: str) -> Optional[int]:
    """Extract a 4-digit exam year from filename first, then chunk text."""
    for source in (filename, text[:300]):
        match = YEAR_PATTERN.search(source)
        if match:
            return int(match.group(1))
    return None


def infer_marks(text: str) -> Optional[int]:
    """Extract question marks (e.g., '7 Marks', '[10M]') if present."""
    match = MARKS_PATTERN.search(text)
    return int(match.group(1)) if match else None


def infer_question_type(text: str, doc_type: DocType) -> QuestionType:
    """Heuristically classify chunk content for DBMS/OS/CN/SE."""
    if SQL_PATTERN.search(text):
        return QuestionType.SQL
    if doc_type == DocType.PYQ and re.search(r"\b(calculate|find|schedule|normalize|decompose|cidr|subnet)\b", text, re.I):
        return QuestionType.NUMERICAL
    return QuestionType.THEORY


def extract_topics(headings: List[str], text: str) -> List[str]:
    """Derive concise topic tags from Docling headings and key technical terms."""
    topics: List[str] = [h.strip() for h in headings if h.strip()]
    keywords = ["BCNF", "3NF", "2NF", "1NF", "Lossless Join", "Dependency Preservation", "ACID", "2PL", "B+ Tree", "SQL", "Normalization", "Deadlock", "Serializability"]
    for kw in keywords:
        if re.search(rf"\b{re.escape(kw)}\b", text, re.I) and kw not in topics:
            topics.append(kw)
    return topics[:6]


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx"}


def iter_source_files(data_dir: Path, subjects: List[str]) -> Iterable[tuple[Path, DocType, Subject]]:
    """Yield (file_path, doc_type, subject) for supported PDF/DOCX/PPTX files."""
    for folder_name, doc_type in DOC_TYPE_FOLDERS.items():
        base = data_dir / folder_name
        if not base.exists():
            continue
        for subject_str in subjects:
            subject_dir = base / subject_str
            if not subject_dir.exists():
                continue
            subject_enum = Subject(subject_str)
            for file_path in sorted(subject_dir.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    yield file_path, doc_type, subject_enum


def parse_and_chunk_pdf(
    pdf_path: Path,
    doc_type: DocType,
    subject: Subject,
    converter: DocumentConverter,
    chunker: HybridChunker,
) -> List[ChunkMetadata]:
    """Convert a PDF with Docling and chunk it while preserving headings and tables."""
    logger.info("Parsing %s (%s / %s)...", pdf_path.name, subject.value, doc_type.value)
    result = converter.convert(str(pdf_path))
    doc = result.document

    chunks_meta: List[ChunkMetadata] = []
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", pdf_path.stem.lower()).strip("_")

    for idx, chunk in enumerate(chunker.chunk(dl_doc=doc)):
        contextualized_text = chunker.contextualize(chunk=chunk).strip()
        if len(contextualized_text) < 40:
            continue

        headings = list(getattr(chunk.meta, "headings", None) or [])
        unit = headings[0] if headings else ""
        year = infer_year(pdf_path.name, contextualized_text)
        marks = infer_marks(contextualized_text) if doc_type == DocType.PYQ else None
        q_type = infer_question_type(contextualized_text, doc_type)
        has_table_or_formula = bool(FORMULA_OR_TABLE_PATTERN.search(contextualized_text))
        topics = extract_topics(headings, contextualized_text)

        chunk_id = f"{subject.value.lower()}_{doc_type.value}_{stem}_c{idx:04d}"
        chunks_meta.append(
            ChunkMetadata(
                chunk_id=chunk_id,
                doc_type=doc_type,
                subject=subject,
                unit=unit,
                topics=topics,
                exam_source=pdf_path.stem,
                year=year,
                marks=marks,
                question_type=q_type,
                has_table_or_formula=has_table_or_formula,
                text=contextualized_text,
            )
        )
    logger.info("Extracted %d chunks from %s", len(chunks_meta), pdf_path.name)
    return chunks_meta


def upsert_chunks(
    client: QdrantClient,
    collection_name: str,
    chunks: List[ChunkMetadata],
    dense_model: TextEmbedding,
    sparse_model: SparseTextEmbedding,
    batch_size: int = 32,
) -> None:
    """Embed chunks with FastEmbed (Dense + BM25 Sparse) and upsert to Qdrant."""
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c.text for c in batch]

        dense_vectors = list(dense_model.embed(texts))
        sparse_vectors = list(sparse_model.embed(texts))

        points: List[models.PointStruct] = []
        for meta, d_vec, s_vec in zip(batch, dense_vectors, sparse_vectors):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, meta.chunk_id))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": d_vec.tolist(),
                        "sparse": models.SparseVector(
                            indices=s_vec.indices.tolist(),
                            values=s_vec.values.tolist(),
                        ),
                    },
                    payload=meta.model_dump(mode="json"),
                )
            )

        client.upsert(collection_name=collection_name, points=points)
        logger.info("Upserted batch %d–%d (%d points)", start + 1, start + len(batch), len(points))


def run_ingestion(settings: Settings, subjects: List[str], data_dir: Path) -> None:
    """Run full offline ingestion for the requested subjects."""
    source_items = list(iter_source_files(data_dir, subjects))
    if not source_items:
        logger.warning("No PDF/DOCX/PPTX files found under %s for subjects=%s", data_dir, subjects)
        return

    client = get_qdrant_client()
    ensure_collection(client, settings.qdrant_collection_name)

    converter = DocumentConverter()
    chunker = HybridChunker(max_tokens=512, merge_peers=True)
    dense_model = TextEmbedding(model_name=settings.dense_embedding_model)
    sparse_model = SparseTextEmbedding(model_name=settings.sparse_embedding_model)

    total_chunks = 0
    for file_path, doc_type, subject in source_items:
        chunks = parse_and_chunk_pdf(file_path, doc_type, subject, converter, chunker)
        if chunks:
            upsert_chunks(client, settings.qdrant_collection_name, chunks, dense_model, sparse_model)
            total_chunks += len(chunks)

    logger.info("Ingestion complete! Total chunks upserted: %d", total_chunks)


def main() -> None:
    """CLI entrypoint for offline PDF ingestion."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ingest syllabus, PYQ, and notes PDFs into Qdrant.")
    parser.add_argument(
        "--subject",
        nargs="+",
        default=settings.enabled_subjects,
        help="Subject(s) to ingest (default: ENABLED_SUBJECTS from .env).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Root data directory containing syllabus/, pyqs/, and notes/.",
    )
    args = parser.parse_args()
    run_ingestion(settings, args.subject, args.data_dir)


if __name__ == "__main__":
    main()
