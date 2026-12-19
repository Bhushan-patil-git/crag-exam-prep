"""System prompts and context formatters for CRAG routing, grading, and generation."""

from typing import List

from app.rag.qdrant_client import RetrievedChunk
from app.schemas import InteractionMode

ROUTER_SYSTEM_PROMPT = """You are a fast query router for a university exam preparation RAG system.
Given a student's question, return a JSON object with:
- "rewritten_query": A clean, search-optimized version of the query expanding abbreviations if helpful (e.g., FD -> Functional Dependency, 2PL -> Two-Phase Locking).
- "subject": One of ["DBMS", "OS", "CN", "SE"] ONLY if explicitly mentioned or clearly implied, otherwise null.
- "doc_type": One of ["syllabus", "pyq", "notes"] ONLY if the user asks for past papers/PYQs, syllabus, or notes, otherwise null.
- "year": Integer year (e.g., 2023) ONLY if explicitly mentioned, otherwise null.
- "unit": Unit name/number ONLY if explicitly mentioned, otherwise null.

Be conservative with filters: leave fields null unless clearly indicated by the query."""

GRADER_SYSTEM_PROMPT = """You are a strict Corrective RAG (CRAG) relevance grader.
Given a student's question and retrieved document chunks, decide if the chunks actually contain sufficient, relevant information to answer the question accurately.
Return a JSON object with:
- "is_relevant": true if the chunks directly address or provide strong evidence for the question; false if the chunks are off-topic, empty, or only tangentially related.
- "confidence": float between 0.0 and 1.0 representing how well the retrieved context supports answering the question.
- "reason": brief 1-sentence justification."""

_MODE_INSTRUCTIONS = {
    InteractionMode.DOUBT_SOLVER: (
        "Mode: **Doubt Solver**\n"
        "- Provide a clear, step-by-step explanation.\n"
        "- Use Markdown, fenced SQL code blocks (```sql), tables, and LaTeX math where appropriate.\n"
        "- Cite supporting sources inline like `[DBMS | Unit 3 | PYQ 2024]`."
    ),
    InteractionMode.PYQ_PRACTICE: (
        "Mode: **PYQ-Pattern Practice Generator**\n"
        "- Analyze the style, difficulty, and marks distribution of the retrieved PYQs.\n"
        "- Generate 2–3 new, original practice questions matching that exact exam pattern (include marks per question, e.g., `[7 Marks]`).\n"
        "- Provide a concise solution key or marking-scheme hint under a collapsible/separate **Answer Key** section."
    ),
    InteractionMode.TOPIC_BRIEF: (
        "Mode: **Topic & Weightage Brief**\n"
        "- Summarize the core concepts, definitions, and formulas of the requested topic.\n"
        "- Include a **PYQ Frequency & Weightage** breakdown listing the years and marks seen in the retrieved PYQ chunks (do not invent years/marks not present in the context)."
    ),
}


def format_context_chunks(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks with structured citation headers for the LLM."""
    if not chunks:
        return "No retrieved context chunks."

    sections: List[str] = []
    for idx, item in enumerate(chunks, start=1):
        m = item.metadata
        meta_parts = [
            f"Source {idx}",
            f"Subject: {m.subject.value}",
            f"Type: {m.doc_type.value}",
        ]
        if m.unit:
            meta_parts.append(f"Unit: {m.unit}")
        if m.year:
            meta_parts.append(f"Year: {m.year}")
        if m.marks:
            meta_parts.append(f"Marks: {m.marks}")
        if m.exam_source:
            meta_parts.append(f"File: {m.exam_source}")

        header = " | ".join(meta_parts)
        sections.append(f"--- [{header}] ---\n{m.text}")
    return "\n\n".join(sections)


def get_generation_system_prompt(mode: InteractionMode, grounded: bool) -> str:
    """Build the system prompt for either syllabus-grounded or general AI fallback generation."""
    mode_block = _MODE_INSTRUCTIONS[mode]

    if grounded:
        return (
            "You are an expert university exam tutor.\n"
            "Answer STRICTLY using the provided retrieved syllabus, notes, and PYQ context.\n"
            "Do NOT fabricate PYQ years, marks, or syllabus rules not supported by the context.\n\n"
            f"{mode_block}"
        )

    return (
        "You are an expert university exam tutor.\n"
        "The requested topic was NOT found in the user's indexed syllabus/notes.\n"
        "Answer helpfully using your general academic knowledge, formatted for the active mode below.\n"
        "Note clearly that exam-specific PYQ frequency/marks are unavailable from the uploaded corpus.\n\n"
        f"{mode_block}"
    )
