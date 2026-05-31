"""
vectordb/vector_router.py
-------------------------
Unified Vector DB Interface — FAISS aur ChromaDB dono handle karta hai.

VECTOR_DB_TYPE = "faiss"   → sirf FAISS
VECTOR_DB_TYPE = "chromadb" → sirf ChromaDB  
VECTOR_DB_TYPE = "both"    → dono mein index, FAISS se retrieve (faster),
                              ChromaDB backup/comparison ke liye

Comparison mode mein dono ke results merge karke
reciprocal rank fusion (RRF) se final ranking banata hai.
"""

from __future__ import annotations

from typing import List, Tuple, Optional

from src.vectordb.faiss_store import FAISSVectorStore
from src.vectordb.chroma_store import ChromaVectorStore
from src.ocr.document_parser import DocumentChunk
from src.utils.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


class VectorRouter:
    """
    Strategy pattern — DB choice ko pipeline se decouple karta hai.
    Baaki code ko pata hi nahi ki andar FAISS hai ya ChromaDB.
    """

    def __init__(self):
        self.db_type = settings.vector_db_type.lower()
        self._faiss: Optional[FAISSVectorStore] = None
        self._chroma: Optional[ChromaVectorStore] = None
        self._init_stores()

    def _init_stores(self):
        if self.db_type in ("faiss", "both"):
            self._faiss = FAISSVectorStore()
            logger.info("faiss_store_ready")
        if self.db_type in ("chromadb", "both"):
            self._chroma = ChromaVectorStore()
            logger.info("chroma_store_ready")

    # ── Ingestion ────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[DocumentChunk]):
        """Configured DB(s) mein chunks add karta hai."""
        if self._faiss:
            self._faiss.add_chunks(chunks)
        if self._chroma:
            self._chroma.add_chunks(chunks)

    # ── Retrieval ────────────────────────────────────────────────────────

    def search(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Tuple[dict, float]]:
        """
        Query execute karta hai.
        "both" mode mein Reciprocal Rank Fusion se results merge karta hai.
        """
        k = top_k or settings.top_k_retrieval

        if self.db_type == "faiss":
            return self._faiss.search(query, k)

        if self.db_type == "chromadb":
            return self._chroma.search(query, k)

        # "both" mode — RRF fusion
        faiss_results  = self._faiss.search(query, k * 2)
        chroma_results = self._chroma.search(query, k * 2)
        return self._reciprocal_rank_fusion(faiss_results, chroma_results, k)

    # ── RRF Fusion ───────────────────────────────────────────────────────

    def _reciprocal_rank_fusion(
        self,
        results_a: List[Tuple[dict, float]],
        results_b: List[Tuple[dict, float]],
        top_k: int,
        k: int = 60,         # RRF constant — higher k = softer ranking
    ) -> List[Tuple[dict, float]]:
        """
        Reciprocal Rank Fusion (RRF) algorithm.
        
        Formula: RRF_score(d) = Σ 1 / (k + rank(d))
        
        Kyun RRF?
          - Simple score averaging unfair hota hai jab dono DBs
            ke score scales alag hon
          - RRF sirf rank position use karta hai → scale-invariant
          - Research mein proven ki simple fusion se behtar kaam karta hai
        """
        rrf_scores: dict[str, float] = {}
        meta_map:   dict[str, dict]  = {}

        for rank, (meta, _) in enumerate(results_a):
            uid = meta.get("chunk_id") or meta.get("text", "")[:50]
            rrf_scores[uid] = rrf_scores.get(uid, 0) + 1 / (k + rank + 1)
            meta_map[uid] = meta

        for rank, (meta, _) in enumerate(results_b):
            uid = meta.get("chunk_id") or meta.get("text", "")[:50]
            rrf_scores[uid] = rrf_scores.get(uid, 0) + 1 / (k + rank + 1)
            meta_map[uid] = meta

        # Sort by RRF score descending
        sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        return [(meta_map[uid], score) for uid, score in sorted_items[:top_k]]

    # ── Stats ────────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        stats = {"mode": self.db_type}
        if self._faiss:
            stats["faiss"] = self._faiss.get_stats()
        if self._chroma:
            stats["chromadb"] = self._chroma.get_stats()
        return stats
