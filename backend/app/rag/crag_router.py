"""Corrective RAG (CRAG) router: query rewrite, hybrid+rerank, relevance grading, and SSE streaming."""

import json
import logging
from typing import AsyncGenerator, List, Optional, Tuple

from google import genai
from google.genai import types

from app.config import get_settings
from app.rag.prompts import (
    GRADER_SYSTEM_PROMPT,
    ROUTER_SYSTEM_PROMPT,
    format_context_chunks,
    get_generation_system_prompt,
)
from app.rag.qdrant_client import RetrievedChunk, hybrid_search
from app.rag.reranker import rerank_chunks
from app.schemas import (
    AnswerSource,
    Citation,
    CRAGGradeResult,
    InteractionMode,
    QueryRequest,
    QueryRewriteResult,
    WorkspaceMode,
)

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.5


def _get_genai_client(api_key_override: Optional[str] = None) -> genai.Client:
    """Create a Gemini client using the BYOK header key or server default."""
    settings = get_settings()
    api_key = api_key_override or settings.gemini_api_key
    if not api_key:
        raise ValueError("Gemini API key is missing. Set GEMINI_API_KEY or pass X-Gemini-API-Key.")
    return genai.Client(api_key=api_key)


def _format_sse(event: str, data: dict) -> str:
    """Format a Server-Sent Event payload."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _to_citations(chunks: List[RetrievedChunk]) -> List[Citation]:
    """Convert retrieved chunks into frontend-ready Citation objects."""
    citations: List[Citation] = []
    for item in chunks:
        m = item.metadata
        snippet = m.text[:280] + ("..." if len(m.text) > 280 else "")
        citations.append(
            Citation(
                chunk_id=m.chunk_id,
                subject=m.subject,
                doc_type=m.doc_type,
                unit=m.unit,
                exam_source=m.exam_source,
                year=m.year,
                marks=m.marks,
                topics=m.topics,
                score=round(item.score, 4),
                text_snippet=snippet,
            )
        )
    return citations


def rewrite_and_extract_filters(
    client: genai.Client,
    request: QueryRequest,
) -> QueryRewriteResult:
    """Use the fast router LLM to rewrite the query and extract implicit metadata filters."""
    settings = get_settings()
    try:
        response = client.models.generate_content(
            model=settings.router_model,
            contents=f"Student query: {request.query}",
            config=types.GenerateContentConfig(
                system_instruction=ROUTER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=QueryRewriteResult,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        parsed = QueryRewriteResult.model_validate_json(response.text)
    except Exception as exc:
        logger.warning("Query router fallback due to error: %s", exc)
        parsed = QueryRewriteResult(rewritten_query=request.query)

    # Explicit UI subject filter always takes precedence over inferred subject
    if request.subject is not None:
        parsed.subject = request.subject

    # In Custom Workspace mode, avoid demo subject/year filters hiding uploaded PDF chunks
    if request.workspace_mode == WorkspaceMode.CUSTOM:
        parsed.subject = None
        parsed.doc_type = None
        parsed.year = None

    return parsed


def grade_relevance(
    client: genai.Client,
    query: str,
    chunks: List[RetrievedChunk],
) -> CRAGGradeResult:
    """Evaluate whether the reranked chunks actually answer the user's question."""
    if not chunks:
        return CRAGGradeResult(
            is_relevant=False,
            confidence=0.0,
            reason="No matching chunks were retrieved from the corpus.",
        )

    # Fast short-circuit: skip Grader LLM call when FlashRank top score is clearly off-topic
    if chunks[0].score < 0.10:
        return CRAGGradeResult(
            is_relevant=False,
            confidence=round(chunks[0].score, 2),
            reason="Top reranked chunk score is below relevance threshold.",
        )

    settings = get_settings()
    context_text = format_context_chunks(chunks)
    prompt = f"Question: {query}\n\nRetrieved Chunks:\n{context_text}"

    try:
        response = client.models.generate_content(
            model=settings.router_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=GRADER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=CRAGGradeResult,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        return CRAGGradeResult.model_validate_json(response.text)
    except Exception as exc:
        logger.warning("CRAG grader fallback due to error: %s", exc)
        # Conservative fallback: treat retrieved chunks as relevant if grader call fails
        return CRAGGradeResult(is_relevant=True, confidence=0.6, reason="Grader fallback.")


def retrieve_and_grade(
    client: genai.Client,
    request: QueryRequest,
) -> Tuple[QueryRewriteResult, List[RetrievedChunk], CRAGGradeResult, AnswerSource]:
    """Run Steps 1–3 of CRAG: rewrite, hybrid search + rerank, and relevance grading."""
    settings = get_settings()
    rewrite = rewrite_and_extract_filters(client, request)

    candidates = hybrid_search(
        query=rewrite.rewritten_query,
        workspace_mode=request.workspace_mode,
        subject=rewrite.subject,
        doc_type=rewrite.doc_type,
        year=rewrite.year,
        session_id=request.session_id,
        limit=settings.hybrid_prefetch_limit,
    )

    top_k = 8 if request.mode == InteractionMode.TOPIC_BRIEF else settings.rerank_top_k
    reranked = rerank_chunks(rewrite.rewritten_query, candidates, top_k=top_k)

    grade = grade_relevance(client, request.query, reranked)
    is_grounded = grade.is_relevant and grade.confidence >= CONFIDENCE_THRESHOLD
    source = AnswerSource.SYLLABUS_GROUNDED if is_grounded else AnswerSource.GENERAL_AI

    return rewrite, reranked, grade, source


def _build_generation_contents(
    request: QueryRequest,
    chunks: List[RetrievedChunk],
    grounded: bool,
) -> str:
    """Assemble the user prompt for the final generator LLM."""
    if grounded:
        context_block = format_context_chunks(chunks)
        return f"Context:\n{context_block}\n\nStudent Request:\n{request.query}"
    return f"Student Request:\n{request.query}"


async def stream_crag_response(
    request: QueryRequest,
    api_key_override: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """Execute full CRAG pipeline and stream metadata + tokens as SSE events."""
    settings = get_settings()
    try:
        client = _get_genai_client(api_key_override)
        rewrite, reranked, grade, source = retrieve_and_grade(client, request)
        grounded = source == AnswerSource.SYLLABUS_GROUNDED

        citations = _to_citations(reranked) if grounded else []
        yield _format_sse(
            "metadata",
            {
                "source": source.value,
                "rewritten_query": rewrite.rewritten_query,
                "confidence": grade.confidence,
                "grade_reason": grade.reason,
                "citations": [c.model_dump(mode="json") for c in citations],
            },
        )

        system_prompt = get_generation_system_prompt(request.mode, grounded=grounded)
        user_contents = _build_generation_contents(request, reranked, grounded=grounded)

        stream = client.models.generate_content_stream(
            model=settings.generator_model,
            contents=user_contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.3 if grounded else 0.5,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )

        for chunk in stream:
            if chunk.text:
                yield _format_sse("token", {"text": chunk.text})

        yield _format_sse("done", {})
    except Exception as exc:
        logger.exception("CRAG streaming error: %s", exc)
        yield _format_sse("error", {"message": str(exc)})


def run_crag_sync(
    request: QueryRequest,
    api_key_override: Optional[str] = None,
) -> Tuple[str, List[RetrievedChunk], AnswerSource]:
    """Non-streaming CRAG execution helper for automated RAGAS evaluation."""
    settings = get_settings()
    client = _get_genai_client(api_key_override)
    _, reranked, _, source = retrieve_and_grade(client, request)
    grounded = source == AnswerSource.SYLLABUS_GROUNDED

    system_prompt = get_generation_system_prompt(request.mode, grounded=grounded)
    user_contents = _build_generation_contents(request, reranked, grounded=grounded)

    response = client.models.generate_content(
        model=settings.generator_model,
        contents=user_contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2 if grounded else 0.4,
        ),
    )
    return response.text or "", (reranked if grounded else []), source
