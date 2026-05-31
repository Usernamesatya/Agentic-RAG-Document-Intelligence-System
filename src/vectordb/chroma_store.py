"""
vectordb/chroma_store.py
------------------------
ChromaDB Vector Store — Persistent, metadata-rich vector DB.

Kab use karo ChromaDB:
  - Metadata filtering chahiye (source, date, page filter)
  - Persistent storage chahiye bina manual save ke
  - REST API ya client-server mode chahiye

FAISS vs ChromaDB:
  FAISS   → blazing fast, in-memory, manual persistence
  ChromaDB → slightly slower, auto-persistent, better metadata filtering
"""

from __future__ import annotations

from typing import List, Tuple, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from src.ocr.document_parser import DocumentChunk
from src.utils.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

COLLECTION_NAME = "document_intelligence"


class ChromaVectorStore:
    """
    ChromaDB wrapper with SentenceTransformer embeddings.
    
    ChromaDB apna embedding function bhi support karta hai,
    lekin yahan manual embedding karte hain consistent
    behavior ke liye FAISS ke saath.
    """

    def __init__(self, persist_path: Optional[str] = None):
        path = persist_path or settings.chromadb_path

        # Persistent client — disk pe save hota hai automatically
        self._client = chromadb.PersistentClient(
            path=path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        self._embedder = SentenceTransformer(settings.embedding_model_name)

        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},   # cosine distance use karo
        )

        logger.info(
            "chroma_init",
            collection=COLLECTION_NAME,
            existing_docs=self._collection.count(),
        )

    # ── Ingestion ────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[DocumentChunk]):
        """
        Chunks ko embed karke ChromaDB mein add karta hai.
        
        ChromaDB ko chahiye:
          - ids:        unique string IDs
          - embeddings: float vectors
          - documents:  raw text (optional but useful)
          - metadatas:  filterable metadata dicts
        """
        if not chunks:
            return

        # Duplicate chunk IDs skip karo
        existing_ids = set(self._collection.get()["ids"])
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]

        if not new_chunks:
            logger.info("chroma_no_new_chunks")
            return

        texts = [c.text for c in new_chunks]
        logger.info("chroma_embedding", count=len(texts))

        embeddings = self._embedder.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

        self._collection.add(
            ids=[c.chunk_id for c in new_chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {
                    "source_file": c.source_file,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "method":      c.extraction_method,
                    "confidence":  c.confidence_score,
                }
                for c in new_chunks
            ],
        )

        logger.info("chroma_indexed", total=self._collection.count())

    # ── Retrieval ────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        where: Optional[dict] = None,    # metadata filter e.g. {"source_file": "report.pdf"}
    ) -> List[Tuple[dict, float]]:
        """
        Semantic search with optional metadata filtering.
        
        Returns: List of (metadata_dict, similarity_score)
        Score = 1 - cosine_distance (higher = more similar)
        """
        k = top_k or settings.top_k_retrieval

        if self._collection.count() == 0:
            logger.warning("chroma_empty_collection")
            return []

        query_vec = self._embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

        query_kwargs = {
            "query_embeddings": query_vec,
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        results = self._collection.query(**query_kwargs)

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            similarity = 1.0 - dist        # distance → similarity
            meta_with_text = {**meta, "text": doc}
            output.append((meta_with_text, float(similarity)))

        logger.info("chroma_search", query_len=len(query), results=len(output))
        return output

    def delete_by_source(self, source_file: str):
        """Specific file ke saare chunks delete karo (re-ingestion ke liye)."""
        self._collection.delete(where={"source_file": source_file})
        logger.info("chroma_deleted", source=source_file)

    def get_stats(self) -> dict:
        return {
            "type": "chromadb",
            "total_documents": self._collection.count(),
            "collection": COLLECTION_NAME,
        }
