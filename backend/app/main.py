"""FastAPI entrypoint for the Advanced Corrective RAG (CRAG) Exam Preparation Platform."""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.rag.crag_router import stream_crag_response
from app.rag.qdrant_client import get_dense_model, get_sparse_model
from app.rag.reranker import get_reranker
from app.schemas import HealthResponse, QueryRequest, UploadResponse, WorkspaceMode
from app.services.upload_handler import process_custom_pdf

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Pre-warm ONNX embedding and reranker models once at startup."""
    get_dense_model()
    get_sparse_model()
    get_reranker()
    yield


app = FastAPI(
    title="CRAG Exam Preparation API",
    description="Hybrid Search + FlashRank Reranking + Corrective RAG Exam Assistant",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return service health and currently enabled demo subjects."""
    return HealthResponse(status="ok", enabled_subjects=settings.enabled_subjects)


@app.post("/api/query")
async def query_rag(
    request: QueryRequest,
    x_gemini_api_key: Optional[str] = Header(default=None, alias="X-Gemini-API-Key"),
) -> StreamingResponse:
    """Stream CRAG metadata and answer tokens over Server-Sent Events (SSE)."""
    if request.workspace_mode == WorkspaceMode.CUSTOM and not request.session_id:
        raise HTTPException(
            status_code=400,
            detail="session_id is required when workspace_mode is 'custom'.",
        )

    return StreamingResponse(
        stream_crag_response(request, api_key_override=x_gemini_api_key),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/upload", response_model=UploadResponse)
async def upload_custom_pdf(file: UploadFile = File(...)) -> UploadResponse:
    """Upload and index a student PDF into an isolated Custom Workspace session."""
    return await process_custom_pdf(file)
