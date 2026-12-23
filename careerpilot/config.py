import logging
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
_logger = logging.getLogger(__name__)

# Load .env file from project root if present; fall back to existing env vars / defaults
try:
    load_dotenv(ROOT_DIR / ".env")
except OSError as exc:
    _logger.warning(
        "Could not load .env file (%s); using existing environment variables.", exc
    )

def _models_are_cached() -> bool:
    """Return True when both required Hugging Face model snapshots exist locally."""
    hub_dir_env = os.getenv("HF_HUB_CACHE")
    if hub_dir_env:
        hub_dir = Path(hub_dir_env)
    else:
        hf_home = Path(os.getenv("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        hub_dir = hf_home / "hub"

    for repo_dir in ("models--BAAI--bge-m3", "models--BAAI--bge-reranker-v2-m3"):
        snapshots = hub_dir / repo_dir / "snapshots"
        if not snapshots.is_dir() or not any(snapshots.iterdir()):
            return False
    return True


# Default to online (0) unless model weights are already cached locally (1)
_default_offline = "1" if _models_are_cached() else "0"
os.environ.setdefault("HF_HUB_OFFLINE", _default_offline)
os.environ.setdefault("TRANSFORMERS_OFFLINE", _default_offline)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from pydantic import BaseModel, Field


def _get_env_first(*names: str) -> str | None:
    """Return the first non-empty environment variable value among names."""
    for name in names:
        val = os.getenv(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return None


def _parse_optional_bool_env(*names: str) -> bool | None:
    """Parse an optional boolean environment variable, returning None if unset."""
    val = _get_env_first(*names)
    if val is None:
        return None
    return val.lower() in ("true", "1", "yes")


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "knowledge-base" / "data"
DEFAULT_QDRANT_PATH = Path(__file__).resolve().parent.parent / "knowledge-base" / "qdrant_db"


class Settings(BaseModel):
    """Application settings and configuration."""

    project_name: str = "CareerPilot"
    version: str = "0.1.0"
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
    offline_mode: bool | None = Field(
        default_factory=lambda: _parse_optional_bool_env("CAREERPILOT_OFFLINE", "OFFLINE_MODE")
    )
    llm_tool_timeout_s: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TOOL_TIMEOUT_S", "10.0"))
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
    rrf_sparse_weight: float = Field(
        default_factory=lambda: float(os.getenv("RRF_SPARSE_WEIGHT", "3.0"))
    )
    rrf_dense_weight: float = Field(
        default_factory=lambda: float(os.getenv("RRF_DENSE_WEIGHT", "1.0"))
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
    rerank_use_fp16: bool | None = Field(
        default_factory=lambda: _parse_optional_bool_env("RERANKER_USE_FP16", "RERANK_USE_FP16")
    )
    rerank_max_length: int = Field(
        default_factory=lambda: int(_get_env_first("RERANKER_MAX_LENGTH", "RERANK_MAX_LENGTH") or "192")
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

    # CV Matcher Settings
    cv_embed_max_length: int = Field(
        default_factory=lambda: int(os.getenv("CV_EMBED_MAX_LENGTH", "2048"))
    )
    cv_candidate_pool_size: int = Field(
        default_factory=lambda: int(os.getenv("CV_CANDIDATE_POOL_SIZE", "25"))
    )
    cv_fit_shrinkage_prior: int = Field(
        default_factory=lambda: int(os.getenv("CV_FIT_SHRINKAGE_PRIOR", "2"))
    )
    cv_seniority_penalty_gap1: float = Field(
        default_factory=lambda: float(os.getenv("CV_SENIORITY_PENALTY_GAP1", "1.0"))
    )
    cv_seniority_penalty_gap2: float = Field(
        default_factory=lambda: float(os.getenv("CV_SENIORITY_PENALTY_GAP2", "0.25"))
    )
    cv_seniority_penalty_gap3: float = Field(
        default_factory=lambda: float(os.getenv("CV_SENIORITY_PENALTY_GAP3", "0.15"))
    )


def get_settings() -> Settings:
    """Returns application configuration instance."""
    return Settings()


def resolve_runtime_mode(
    offline_override: bool | None = None,
    llm_configured: bool = True,
) -> tuple[str, str | None]:
    """Return ('online', None) or ('offline', reason) consistently across backend services."""
    if offline_override is True:
        return "offline", "offline_env"
    if offline_override is None and get_settings().offline_mode is True:
        return "offline", "offline_env"
    if not llm_configured:
        return "offline", "missing_api_key"
    return "online", None
