import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Load .env file from project root if present
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")
except ImportError:
    # Built-in lightweight fallback parser for .env without external dependencies
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        try:
            with env_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k and k not in os.environ:
                        os.environ[k] = v
        except Exception:
            pass

# Ensure offline operation by default for cached Hugging Face models
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from pydantic import BaseModel, Field

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "knowledge-base" / "data"
DEFAULT_QDRANT_PATH = Path(__file__).resolve().parent.parent / "knowledge-base" / "qdrant_db"


class Settings(BaseModel):
    """Application settings and configuration."""

    project_name: str = "CareerPilot"
    version: str = "0.1.0"
    environment: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    host: str = Field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = Field(default_factory=lambda: int(os.getenv("PORT", "8000")))
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(",")
            if origin.strip()
        ]
    )

    # Gemini / LLM Synthesis Settings
    gemini_api_key: str | None = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    )
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    )

    # Qdrant & Embedding Settings
    embedding_model_name: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
    )
    dense_vector_dim: int = 1024
    collection_name: str = Field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION_NAME", "career_pilot_jobs")
    )
    qdrant_path: str = Field(
        default_factory=lambda: os.getenv("QDRANT_PATH", str(DEFAULT_QDRANT_PATH))
    )
    qdrant_url: str | None = Field(
        default_factory=lambda: (os.getenv("QDRANT_URL") or "").strip() or None
    )
    qdrant_api_key: str | None = Field(
        default_factory=lambda: (os.getenv("QDRANT_API_KEY") or "").strip() or None
    )

    # Reranker Settings
    reranker_model_name: str = Field(
        default_factory=lambda: os.getenv("RERANKER_MODEL_NAME", "BAAI/bge-reranker-v2-m3")
    )
    rerank_top_k: int = Field(
        default_factory=lambda: int(os.getenv("RERANK_TOP_K", "5"))
    )
    rerank_prefetch_limit: int = Field(
        default_factory=lambda: int(os.getenv("RERANK_PREFETCH_LIMIT", "15"))
    )
    rerank_max_chunks_per_job: int = Field(
        default_factory=lambda: int(os.getenv("RERANK_MAX_CHUNKS_PER_JOB", "1"))
    )
    rerank_use_fp16: bool = Field(
        default_factory=lambda: os.getenv("RERANK_USE_FP16", "false").lower() in ("true", "1")
    )
    rerank_max_length: int = Field(
        default_factory=lambda: int(os.getenv("RERANK_MAX_LENGTH", "192"))
    )
    rerank_min_score: float | None = Field(
        default_factory=lambda: (
            float(os.getenv("RERANK_MIN_SCORE"))
            if os.getenv("RERANK_MIN_SCORE") is not None
            else None
        )
    )
    max_cv_upload_mb: int = Field(
        default_factory=lambda: int(os.getenv("MAX_CV_UPLOAD_MB", "10"))
    )


def get_settings() -> Settings:
    """Returns application configuration instance."""
    return Settings()
