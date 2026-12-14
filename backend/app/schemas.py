"""Pydantic schemas for chunk metadata, API requests/responses, and CRAG routing."""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class Subject(str, Enum):
    """Supported academic subjects (plus CUSTOM for user-uploaded PDFs)."""

    DBMS = "DBMS"
    OS = "OS"
    CN = "CN"
    SE = "SE"
    CUSTOM = "CUSTOM"


class DocType(str, Enum):
    """Document categories indexed in the corpus."""

    SYLLABUS = "syllabus"
    PYQ = "pyq"
    NOTES = "notes"


class QuestionType(str, Enum):
    """Question or content classification for exam chunks."""

    THEORY = "theory"
    NUMERICAL = "numerical"
    SQL = "sql"
    DIAGRAM = "diagram"
    SCENARIO = "scenario"
    UNKNOWN = "unknown"


class InteractionMode(str, Enum):
    """Student interaction modes supported by the CRAG engine."""

    DOUBT_SOLVER = "doubt_solver"
    PYQ_PRACTICE = "pyq_practice"
    TOPIC_BRIEF = "topic_brief"


class WorkspaceMode(str, Enum):
    """Public demo corpus vs. isolated user-uploaded PDF workspace."""

    DEMO = "demo"
    CUSTOM = "custom"


class AnswerSource(str, Enum):
    """CRAG routing outcome indicating grounding status."""

    SYLLABUS_GROUNDED = "syllabus_grounded"
    GENERAL_AI = "general_ai"


class ChunkMetadata(BaseModel):
    """Unified Qdrant payload schema for every indexed chunk."""

    chunk_id: str
    doc_type: DocType
    subject: Subject
    unit: str = ""
    topics: List[str] = Field(default_factory=list)
    exam_source: str = ""
    year: Optional[int] = None
    marks: Optional[int] = None
    question_type: QuestionType = QuestionType.UNKNOWN
    has_table_or_formula: bool = False
    text: str
    session_id: Optional[str] = None


class QueryRequest(BaseModel):
    """Incoming student query payload for the SSE streaming endpoint."""

    query: str = Field(..., min_length=2, max_length=2000)
    mode: InteractionMode = InteractionMode.DOUBT_SOLVER
    workspace_mode: WorkspaceMode = WorkspaceMode.DEMO
    subject: Optional[Subject] = None
    session_id: Optional[str] = None


class QueryRewriteResult(BaseModel):
    """Structured output from the fast router LLM for query & filter extraction."""

    rewritten_query: str
    subject: Optional[Subject] = None
    doc_type: Optional[DocType] = None
    year: Optional[int] = None
    unit: Optional[str] = None


class CRAGGradeResult(BaseModel):
    """Structured relevance judgment from the CRAG grader LLM."""

    is_relevant: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = ""


class Citation(BaseModel):
    """Source citation metadata returned to the frontend for Citation Cards."""

    chunk_id: str
    subject: Subject
    doc_type: DocType
    unit: str = ""
    exam_source: str = ""
    year: Optional[int] = None
    marks: Optional[int] = None
    topics: List[str] = Field(default_factory=list)
    score: float = 0.0
    text_snippet: str


class UploadResponse(BaseModel):
    """Response returned after indexing a Custom Workspace PDF."""

    session_id: str
    filename: str
    pages_processed: int
    chunks_indexed: int
    message: str


class HealthResponse(BaseModel):
    """Health check response exposing active demo subjects."""

    status: str = "ok"
    enabled_subjects: List[str]
