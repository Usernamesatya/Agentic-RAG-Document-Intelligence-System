"""
utils/config.py
---------------
Central config loader using Pydantic BaseSettings.
Sab environment variables yahan se load hote hain —
ek jagah change karo, poore project mein reflect hoga.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache
from pathlib import Path


class Settings(BaseSettings):
    # ── HuggingFace ──────────────────────────────────────────────────────
    huggingface_token: str = Field(default="", env="HUGGINGFACE_TOKEN")
    llm_model_name: str = Field(
        default="mistralai/Mistral-7B-Instruct-v0.2", env="LLM_MODEL_NAME"
    )
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", env="EMBEDDING_MODEL_NAME"
    )

    # ── Vector DB ────────────────────────────────────────────────────────
    vector_db_type: str = Field(default="both", env="VECTOR_DB_TYPE")
    faiss_index_path: str = Field(default="./data/faiss_index", env="FAISS_INDEX_PATH")
    chromadb_path: str = Field(default="./data/chromadb", env="CHROMADB_PATH")

    # ── Azure ────────────────────────────────────────────────────────────
    azure_storage_connection_string: str = Field(default="", env="AZURE_STORAGE_CONNECTION_STRING")
    azure_container_name: str = Field(default="documents", env="AZURE_CONTAINER_NAME")
    azure_form_recognizer_endpoint: str = Field(default="", env="AZURE_FORM_RECOGNIZER_ENDPOINT")
    azure_form_recognizer_key: str = Field(default="", env="AZURE_FORM_RECOGNIZER_KEY")

    # ── App ──────────────────────────────────────────────────────────────
    app_host: str = Field(default="0.0.0.0", env="APP_HOST")
    app_port: int = Field(default=8000, env="APP_PORT")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    max_tokens: int = Field(default=1024, env="MAX_TOKENS")
    temperature: float = Field(default=0.1, env="TEMPERATURE")
    top_k_retrieval: int = Field(default=5, env="TOP_K_RETRIEVAL")
    confidence_threshold: float = Field(default=0.65, env="CONFIDENCE_THRESHOLD")

    # ── Monitoring ───────────────────────────────────────────────────────
    prometheus_port: int = Field(default=9090, env="PROMETHEUS_PORT")
    enable_tracing: bool = Field(default=True, env="ENABLE_TRACING")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

    def ensure_data_dirs(self):
        """Required data directories create karta hai agar exist na karein."""
        for path_str in [self.faiss_index_path, self.chromadb_path, "./data/uploads"]:
            Path(path_str).mkdir(parents=True, exist_ok=True)


# Singleton pattern — settings ek hi baar load hogi
@lru_cache()
def get_settings() -> Settings:
    return Settings()
