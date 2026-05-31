"""
vectordb/faiss_store.py
-----------------------
FAISS Vector Store — Fast, in-memory similarity search.

Kab use karo FAISS:
  - Latency priority hai
  - RAM mein fit hota ho data
  - Cloud dependency nahi chahiye

Flow:
  text chunks → sentence-transformer embeddings → FAISS IndexFlatIP
              → query time: embed query → cosine search → top-k chunks
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import List, Tuple, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.ocr.document_parser import DocumentChunk
from src.utils.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


class FAISSVectorStore:
    """
    Sentence-Transformer embeddings + FAISS IndexFlatIP.
    
    IndexFlatIP = Inner Product index (cosine similarity
    ke liye vectors normalize karke use karo).
    """

    INDEX_FILE = "faiss.index"
    META_FILE  = "faiss_meta.pkl"

    def __init__(self, index_path: Optional[str] = None):
        self.index_path = Path(index_path or settings.faiss_index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)

        self._embedder = SentenceTransformer(settings.embedding_model_name)
        self._dim = self._embedder.get_sentence_embedding_dimension()

        # Metadata store: FAISS sirf vectors store karta hai,
        # text aur source info alag rakhna padta hai
        self._metadata: List[dict] = []
        self._index: Optional[faiss.IndexFlatIP] = None

        # Load existing index if available
        if self._index_exists():
            self.load()
        else:
            self._init_new_index()

    # ── Index Management ─────────────────────────────────────────────────

    def _init_new_index(self):
        """Naya FAISS index banata hai."""
        self._index = faiss.IndexFlatIP(self._dim)
        self._metadata = []
        logger.info("faiss_new_index", dim=self._dim)

    def _index_exists(self) -> bool:
        return (self.index_path / self.INDEX_FILE).exists()

    def save(self):
        """Index disk pe persist karta hai."""
        faiss.write_index(self._index, str(self.index_path / self.INDEX_FILE))
        with open(self.index_path / self.META_FILE, "wb") as f:
            pickle.dump(self._metadata, f)
        logger.info("faiss_saved", vectors=self._index.ntotal)

    def load(self):
        """Disk se index load karta hai."""
        self._index = faiss.read_index(str(self.index_path / self.INDEX_FILE))
        with open(self.index_path / self.META_FILE, "rb") as f:
            self._metadata = pickle.load(f)
        logger.info("faiss_loaded", vectors=self._index.ntotal)

    # ── Ingestion ────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[DocumentChunk]):
        """
        DocumentChunk list ko embed karke index mein add karta hai.
        
        Steps:
          1. Text extract karo
          2. Batch embed karo (GPU pe fast)
          3. L2 normalize (cosine similarity ke liye)
          4. FAISS mein add karo
          5. Metadata store karo
        """
        if not chunks:
            return

        texts = [c.text for c in chunks]
        logger.info("faiss_embedding", count=len(texts))

        # Batch encoding — sentence-transformers auto-batches
        embeddings = self._embedder.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,   # cosine similarity ke liye zaruri
            convert_to_numpy=True,
        ).astype(np.float32)

        self._index.add(embeddings)

        # Metadata save karo for each vector
        for chunk in chunks:
            self._metadata.append({
                "chunk_id":    chunk.chunk_id,
                "text":        chunk.text,
                "source_file": chunk.source_file,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "method":      chunk.extraction_method,
                "confidence":  chunk.confidence_score,
            })

        self.save()
        logger.info("faiss_indexed", total=self._index.ntotal)

    # ── Retrieval ────────────────────────────────────────────────────────

    def search(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Tuple[dict, float]]:
        """
        Query ke liye similar chunks dhundta hai.
        Returns: List of (metadata_dict, similarity_score)
        """
        k = top_k or settings.top_k_retrieval

        if self._index.ntotal == 0:
            logger.warning("faiss_empty_index")
            return []

        query_vec = self._embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        scores, indices = self._index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:          # FAISS returns -1 for unfilled slots
                continue
            meta = self._metadata[idx]
            results.append((meta, float(score)))

        logger.info("faiss_search", query_len=len(query), results=len(results))
        return results

    def get_stats(self) -> dict:
        return {
            "type": "faiss",
            "total_vectors": self._index.ntotal if self._index else 0,
            "dimension": self._dim,
            "index_path": str(self.index_path),
        }
