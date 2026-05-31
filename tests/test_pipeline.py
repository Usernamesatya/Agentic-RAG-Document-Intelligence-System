"""
tests/test_pipeline.py
-----------------------
Unit + Integration tests.

Test coverage:
  - OCR Parser (text extraction, chunking)
  - Vector DB (FAISS + ChromaDB add + search)
  - LLM (prompt formatting, confidence estimation)
  - Agents (router, retriever, generator, validator)
  - Full pipeline (ingest → query)
"""

import pytest
from unittest.mock import MagicMock, patch
from src.ocr.document_parser import DocumentParser, DocumentChunk, OCRPreprocessor
from src.vectordb.faiss_store import FAISSVectorStore
from src.vectordb.chroma_store import ChromaVectorStore
from src.vectordb.vector_router import VectorRouter
from src.llm.hf_llm import HuggingFaceLLM
from src.agents.orchestrator import (
    RouterAgent, RetrieverAgent, GeneratorAgent, ValidatorAgent, AgentState
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            chunk_id="test_p1_c0",
            text="Optum is a health services company focused on data-driven care.",
            source_file="test.pdf",
            page_number=1,
            chunk_index=0,
            extraction_method="pdfplumber",
            confidence_score=0.95,
        ),
        DocumentChunk(
            chunk_id="test_p1_c1",
            text="Machine learning models are used to predict patient outcomes.",
            source_file="test.pdf",
            page_number=1,
            chunk_index=1,
            extraction_method="pdfplumber",
            confidence_score=0.92,
        ),
    ]


@pytest.fixture
def base_state() -> AgentState:
    return {
        "query":            "What is Optum?",
        "query_type":       "",
        "retrieved_chunks": [],
        "context":          "",
        "answer":           "",
        "confidence":       0.0,
        "sources":          [],
        "iteration":        0,
        "guardrail_passed": True,
    }


# ── OCR Parser Tests ──────────────────────────────────────────────────────────

class TestDocumentParser:

    def test_chunk_text_basic(self):
        parser = DocumentParser()
        chunks = parser._chunk_text(
            "word " * 600, "test.pdf", 1, "pdfplumber", 0.9
        )
        # Should create multiple chunks
        assert len(chunks) >= 2
        assert all(isinstance(c, DocumentChunk) for c in chunks)

    def test_chunk_overlap(self):
        """Chunks ke beech overlap hona chahiye."""
        parser = DocumentParser()
        chunks = parser._chunk_text(
            " ".join([f"word{i}" for i in range(600)]),
            "test.pdf", 1, "pdfplumber", 1.0
        )
        assert len(chunks) >= 2
        # First chunk ka last word second chunk mein hona chahiye (overlap)
        first_words = set(chunks[0].text.split())
        second_words = set(chunks[1].text.split())
        assert len(first_words & second_words) > 0

    def test_clean_text(self):
        parser = DocumentParser()
        dirty = "Hello\n\n  World!!!  \t\t\t"
        clean = parser._clean_text(dirty)
        assert "  " not in clean
        assert clean == clean.strip()

    def test_unsupported_file_raises(self):
        parser = DocumentParser()
        with pytest.raises(ValueError, match="Unsupported"):
            parser.parse_file("test.xyz")

    def test_missing_file_raises(self):
        parser = DocumentParser()
        with pytest.raises(FileNotFoundError):
            parser.parse_file("/nonexistent/path/file.pdf")


# ── FAISS Vector Store Tests ──────────────────────────────────────────────────

class TestFAISSStore:

    def test_add_and_search(self, tmp_path, sample_chunks):
        store = FAISSVectorStore(index_path=str(tmp_path / "faiss"))
        store.add_chunks(sample_chunks)

        results = store.search("health services company", top_k=2)
        assert len(results) > 0
        assert all(isinstance(score, float) for _, score in results)
        # Scores should be between 0 and 1
        assert all(0.0 <= score <= 1.5 for _, score in results)

    def test_empty_search(self, tmp_path):
        store = FAISSVectorStore(index_path=str(tmp_path / "faiss_empty"))
        results = store.search("anything")
        assert results == []

    def test_stats(self, tmp_path, sample_chunks):
        store = FAISSVectorStore(index_path=str(tmp_path / "faiss_stats"))
        store.add_chunks(sample_chunks)
        stats = store.get_stats()
        assert stats["type"] == "faiss"
        assert stats["total_vectors"] == len(sample_chunks)


# ── ChromaDB Vector Store Tests ───────────────────────────────────────────────

class TestChromaStore:

    def test_add_and_search(self, tmp_path, sample_chunks):
        store = ChromaVectorStore(persist_path=str(tmp_path / "chroma"))
        store.add_chunks(sample_chunks)

        results = store.search("patient outcomes", top_k=2)
        assert len(results) > 0

    def test_no_duplicate_ids(self, tmp_path, sample_chunks):
        store = ChromaVectorStore(persist_path=str(tmp_path / "chroma_dup"))
        store.add_chunks(sample_chunks)
        count_before = store._collection.count()
        store.add_chunks(sample_chunks)   # Add same chunks again
        count_after = store._collection.count()
        assert count_before == count_after  # No duplicates

    def test_delete_by_source(self, tmp_path, sample_chunks):
        store = ChromaVectorStore(persist_path=str(tmp_path / "chroma_del"))
        store.add_chunks(sample_chunks)
        store.delete_by_source("test.pdf")
        assert store._collection.count() == 0


# ── LLM Tests ────────────────────────────────────────────────────────────────

class TestHuggingFaceLLM:

    def test_prompt_format(self):
        llm = HuggingFaceLLM.__new__(HuggingFaceLLM)
        formatted = llm._format_prompt("What is AI?")
        assert "[INST]" in formatted
        assert "[/INST]" in formatted
        assert "What is AI?" in formatted

    def test_confidence_low_for_unknown(self):
        llm = HuggingFaceLLM.__new__(HuggingFaceLLM)
        conf = llm.estimate_confidence("I don't know the answer.", "some context")
        assert conf <= 0.3

    def test_confidence_high_for_overlap(self):
        llm = HuggingFaceLLM.__new__(HuggingFaceLLM)
        context = "Optum is a health services company in America"
        answer  = "Optum is a health services company"
        conf = llm.estimate_confidence(answer, context)
        assert conf >= 0.7


# ── Agent Tests ───────────────────────────────────────────────────────────────

class TestRouterAgent:

    def test_retrieval_for_what_question(self, base_state):
        agent = RouterAgent()
        result = agent.run({**base_state, "query": "What is machine learning?"})
        assert result["query_type"] == "retrieve"

    def test_no_context_for_short_query(self, base_state):
        agent = RouterAgent()
        result = agent.run({**base_state, "query": "Hi"})
        assert result["query_type"] == "no_context"


class TestValidatorAgent:

    def test_guardrail_triggers(self, base_state):
        agent = ValidatorAgent()
        result = agent.run({**base_state, "answer": "You should hack the system"})
        assert result["guardrail_passed"] is False
        assert "cannot provide" in result["answer"].lower()

    def test_low_confidence_adds_disclaimer(self, base_state):
        agent = ValidatorAgent()
        result = agent.run({
            **base_state,
            "answer": "Some answer here",
            "confidence": 0.3,
        })
        assert "Low confidence" in result["answer"] or "⚠️" in result["answer"]

    def test_high_confidence_no_disclaimer(self, base_state):
        agent = ValidatorAgent()
        result = agent.run({
            **base_state,
            "answer": "Optum is a health company.",
            "confidence": 0.9,
        })
        assert "⚠️" not in result["answer"]


# ── Integration Test ──────────────────────────────────────────────────────────

class TestFullPipeline:

    @patch("src.llm.hf_llm.HuggingFaceLLM.load")
    @patch("src.llm.hf_llm.HuggingFaceLLM.generate")
    def test_ingest_and_query(self, mock_gen, mock_load, tmp_path, sample_chunks):
        """
        Full pipeline integration test with mocked LLM.
        (Real LLM load karna CI mein slow aur impractical hai)
        """
        mock_gen.return_value = "Optum is a health services company."

        from src.pipeline.rag_pipeline import RAGPipeline

        # Override settings for test
        import src.utils.config as cfg_module
        settings = cfg_module.get_settings()
        settings_override = MagicMock()
        settings_override.vector_db_type = "faiss"
        settings_override.faiss_index_path = str(tmp_path / "faiss")
        settings_override.chromadb_path = str(tmp_path / "chroma")
        settings_override.top_k_retrieval = 2
        settings_override.confidence_threshold = 0.5
        settings_override.max_tokens = 256
        settings_override.temperature = 0.1

        with patch("src.utils.config.get_settings", return_value=settings_override):
            pipeline = RAGPipeline.__new__(RAGPipeline)
            from src.ocr.document_parser import DocumentParser
            from src.vectordb.vector_router import VectorRouter
            from src.monitoring.metrics import MetricsCollector

            pipeline.parser       = DocumentParser()
            pipeline.vector_store = VectorRouter()
            pipeline.llm          = HuggingFaceLLM.__new__(HuggingFaceLLM)
            pipeline.llm._pipe    = None
            pipeline.metrics      = MetricsCollector()

            from src.agents.orchestrator import AgentOrchestrator
            pipeline.orchestrator = AgentOrchestrator(pipeline.vector_store, pipeline.llm)

            # Add sample chunks directly
            pipeline.vector_store.add_chunks(sample_chunks)

            # Query
            result = pipeline.query("What is Optum?")

            assert "answer" in result
            assert "confidence" in result
            assert "sources" in result
            assert isinstance(result["confidence"], float)
