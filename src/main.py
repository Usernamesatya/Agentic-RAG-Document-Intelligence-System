"""
main.py  — FastAPI Application
--------------------------------
REST API Endpoints:

  POST /ingest          — Upload + index a document
  POST /query           — Ask a question
  GET  /health          — System health check
  GET  /metrics         — Prometheus metrics
  GET  /vectordb/stats  — Vector DB statistics

Swagger UI: http://localhost:8000/docs
"""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel

from src.pipeline.rag_pipeline import RAGPipeline
from src.utils.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger   = get_logger(__name__)

# Global pipeline instance — startup pe ek baar initialize hoga
pipeline: Optional[RAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan — startup aur shutdown hooks."""
    global pipeline
    logger.info("app_startup")
    pipeline = RAGPipeline()          # LLM + vector DB load here
    logger.info("pipeline_loaded")
    yield
    logger.info("app_shutdown")


app = FastAPI(
    title="Agentic RAG Document Intelligence API",
    description="Production-grade LLM-powered document Q&A system",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response Schemas ───────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None    # override default retrieval k


class QueryResponse(BaseModel):
    query:       str
    answer:      str
    confidence:  float
    sources:     list[str]
    query_type:  str
    elapsed_sec: float


class IngestResponse(BaseModel):
    file:        str
    chunks:      int
    elapsed_sec: float


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/ingest", response_model=IngestResponse, tags=["Document Management"])
async def ingest_document(file: UploadFile = File(...)):
    """
    Document upload karo aur index karo.
    
    Supported: PDF, PNG, JPG, DOCX, TXT
    """
    try:
        contents = await file.read()
        result = pipeline.ingest_bytes(contents, file.filename)
        return IngestResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("ingest_error", error=str(e))
        raise HTTPException(status_code=500, detail="Ingestion failed")


@app.post("/query", response_model=QueryResponse, tags=["Q&A"])
async def query_document(req: QueryRequest):
    """
    Indexed documents se question ka answer lo.
    
    Returns answer with confidence score aur source citations.
    """
    try:
        result = pipeline.query(req.question)
        return QueryResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("query_error", error=str(e))
        raise HTTPException(status_code=500, detail="Query failed")


@app.get("/health", tags=["System"])
async def health_check():
    """System health aur stats."""
    return pipeline.get_health()


@app.get("/metrics", tags=["Monitoring"])
async def prometheus_metrics():
    """Prometheus scrape endpoint."""
    data, content_type = pipeline.metrics.prometheus_output()
    return Response(content=data, media_type=content_type)


@app.get("/vectordb/stats", tags=["System"])
async def vectordb_stats():
    """Vector DB statistics — FAISS aur ChromaDB dono."""
    return pipeline.vector_store.get_stats()


# ── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
        log_level=settings.log_level.lower(),
    )
