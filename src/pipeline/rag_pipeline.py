"""
pipeline/rag_pipeline.py
-------------------------
End-to-End RAG Pipeline.

Yeh file saare components ko ek saath jodti hai:
  DocumentParser → VectorRouter → AgentOrchestrator

Do main operations:
  1. ingest(file_path)  — document process karke index karo
  2. query(question)    — question ka answer do
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from src.ocr.document_parser import DocumentParser
from src.vectordb.vector_router import VectorRouter
from src.llm.hf_llm import HuggingFaceLLM
from src.agents.orchestrator import AgentOrchestrator
from src.monitoring.metrics import MetricsCollector
from src.utils.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


class RAGPipeline:
    """
    Production RAG Pipeline.
    
    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest("report.pdf")
        result = pipeline.query("What are the key findings?")
        print(result["answer"])
    """

    def __init__(self):
        settings.ensure_data_dirs()

        logger.info("pipeline_init_start")

        self.parser       = DocumentParser()
        self.vector_store = VectorRouter()
        self.llm          = HuggingFaceLLM()
        self.orchestrator = AgentOrchestrator(self.vector_store, self.llm)
        self.metrics      = MetricsCollector()

        logger.info("pipeline_ready")

    # ── Ingestion ────────────────────────────────────────────────────────

    def ingest(self, file_path: str) -> dict:
        """
        Document ingest karta hai:
          1. Parse + OCR
          2. Chunk
          3. Embed + Index
        
        Returns ingestion summary.
        """
        start = time.time()
        path  = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info("ingest_start", file=path.name)

        # Step 1: Parse document into chunks
        chunks = self.parser.parse_file(file_path)

        if not chunks:
            raise ValueError(f"No text extracted from {file_path}")

        # Step 2: Index into vector DB
        self.vector_store.add_chunks(chunks)

        elapsed = time.time() - start
        self.metrics.record_ingestion(len(chunks), elapsed)

        result = {
            "file":         path.name,
            "chunks":       len(chunks),
            "elapsed_sec":  round(elapsed, 2),
            "db_stats":     self.vector_store.get_stats(),
        }
        logger.info("ingest_complete", **result)
        return result

    def ingest_bytes(self, file_bytes: bytes, filename: str) -> dict:
        """API endpoint ke liye — bytes directly ingest karo."""
        start  = time.time()
        chunks = self.parser.parse_bytes(file_bytes, filename)

        if not chunks:
            raise ValueError(f"No text extracted from {filename}")

        self.vector_store.add_chunks(chunks)
        elapsed = time.time() - start

        return {
            "file":        filename,
            "chunks":      len(chunks),
            "elapsed_sec": round(elapsed, 2),
        }

    # ── Query ────────────────────────────────────────────────────────────

    def query(self, question: str) -> dict:
        """
        Question ka answer do.
        
        Returns:
            answer      : str  — generated answer
            confidence  : float — 0–1 confidence score
            sources     : list  — cited source files
            query_type  : str  — "factual" / "analytical" / "unknown"
            elapsed_sec : float
        """
        if not question.strip():
            raise ValueError("Empty question provided")

        start = time.time()
        logger.info("query_start", question=question[:80])

        result = self.orchestrator.run(question)

        elapsed = time.time() - start
        result["elapsed_sec"] = round(elapsed, 2)

        self.metrics.record_query(result["confidence"], elapsed)
        logger.info("query_complete", confidence=result["confidence"],
                    elapsed=elapsed)
        return result

    # ── Stats ────────────────────────────────────────────────────────────

    def get_health(self) -> dict:
        return {
            "status":   "healthy",
            "db_stats": self.vector_store.get_stats(),
            "metrics":  self.metrics.get_summary(),
        }
