"""
monitoring/metrics.py
---------------------
Observability Layer — Prometheus metrics + structured logging.

Kya track karte hain:
  - Documents ingested (count + latency)
  - Queries answered (count + latency + confidence distribution)
  - Error rates
  - Vector DB size over time

Prometheus metrics FastAPI ke /metrics endpoint se expose hote hain.
Azure Monitor / Grafana se visualize karo.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Optional

from prometheus_client import (
    Counter, Histogram, Gauge, Summary, generate_latest, CONTENT_TYPE_LATEST
)

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Prometheus Metrics Definitions ───────────────────────────────────────────

DOCS_INGESTED = Counter(
    "rag_documents_ingested_total",
    "Total number of document chunks ingested"
)

INGEST_LATENCY = Histogram(
    "rag_ingest_latency_seconds",
    "Document ingestion latency",
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]
)

QUERIES_TOTAL = Counter(
    "rag_queries_total",
    "Total queries processed",
    labelnames=["confidence_band"]   # "high" | "medium" | "low"
)

QUERY_LATENCY = Histogram(
    "rag_query_latency_seconds",
    "Query end-to-end latency",
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
)

CONFIDENCE_GAUGE = Gauge(
    "rag_last_query_confidence",
    "Confidence score of the last answered query"
)

ERRORS_TOTAL = Counter(
    "rag_errors_total",
    "Total errors",
    labelnames=["error_type"]
)


class MetricsCollector:
    """
    Wrapper around Prometheus metrics + in-memory summary stats.
    """

    def __init__(self):
        self._total_ingestions  = 0
        self._total_queries     = 0
        self._confidence_sum    = 0.0
        self._error_counts: dict = defaultdict(int)

    def record_ingestion(self, chunk_count: int, elapsed: float):
        DOCS_INGESTED.inc(chunk_count)
        INGEST_LATENCY.observe(elapsed)
        self._total_ingestions += chunk_count
        logger.info("metric_ingestion", chunks=chunk_count, elapsed=elapsed)

    def record_query(self, confidence: float, elapsed: float):
        band = self._confidence_band(confidence)
        QUERIES_TOTAL.labels(confidence_band=band).inc()
        QUERY_LATENCY.observe(elapsed)
        CONFIDENCE_GAUGE.set(confidence)
        self._total_queries    += 1
        self._confidence_sum   += confidence
        logger.info("metric_query", confidence=confidence, band=band, elapsed=elapsed)

    def record_error(self, error_type: str):
        ERRORS_TOTAL.labels(error_type=error_type).inc()
        self._error_counts[error_type] += 1
        logger.error("metric_error", error_type=error_type)

    def get_summary(self) -> dict:
        avg_conf = (self._confidence_sum / self._total_queries
                    if self._total_queries > 0 else 0.0)
        return {
            "total_ingestions":     self._total_ingestions,
            "total_queries":        self._total_queries,
            "avg_confidence":       round(avg_conf, 3),
            "errors":               dict(self._error_counts),
        }

    def prometheus_output(self) -> tuple[bytes, str]:
        """FastAPI /metrics endpoint ke liye."""
        return generate_latest(), CONTENT_TYPE_LATEST

    @staticmethod
    def _confidence_band(score: float) -> str:
        if score >= 0.8:
            return "high"
        if score >= 0.5:
            return "medium"
        return "low"
