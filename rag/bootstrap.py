"""Read configuration and construct application dependencies in one place."""

import math
import os
from pathlib import Path
from urllib.parse import urlsplit

from .contracts import Encoder, Index, ServiceError, Settings
from .service import RagService


def load_settings() -> Settings:
    """Read environment overrides. An unset MIN_SCORE permits index building."""
    defaults = Settings()
    try:
        raw_score = os.environ.get("MIN_SCORE")
        cfg = Settings(
            embed_model=os.environ.get("EMBED_MODEL", defaults.embed_model),
            chat_model=os.environ.get("CHAT_MODEL", defaults.chat_model),
            base_url=os.environ.get("OLLAMA_BASE_URL", defaults.base_url),
            db_path=os.environ.get("DB_PATH", defaults.db_path),
            max_chars=int(os.environ.get("MAX_CHARS", defaults.max_chars)),
            overlap=int(os.environ.get("CHUNK_OVERLAP", defaults.overlap)),
            top_k=int(os.environ.get("TOP_K", defaults.top_k)),
            min_score=None if raw_score is None else float(raw_score),
            timeout_s=int(os.environ.get("TIMEOUT_S", defaults.timeout_s)),
            max_question=int(os.environ.get("MAX_QUESTION", defaults.max_question)),
        )
        _validate_settings(cfg)
        return cfg
    except (TypeError, ValueError) as exc:
        raise ServiceError(f"Invalid StudyRAG configuration: {exc}") from exc


def _validate_settings(cfg: Settings, *, serving: bool = False) -> None:
    if not all(value.strip() for value in (cfg.embed_model, cfg.chat_model, cfg.db_path)):
        raise ValueError("model names and DB_PATH cannot be empty")
    url = urlsplit(cfg.base_url)
    # Accessing port validates malformed and out-of-range numeric port strings.
    _ = url.port
    if any(char.isspace() for char in cfg.base_url):
        raise ValueError("OLLAMA_BASE_URL cannot contain whitespace")
    if (
        url.scheme not in {"http", "https"} or not url.hostname
        or url.username is not None or url.password is not None or url.query or url.fragment
    ):
        raise ValueError("OLLAMA_BASE_URL must be an HTTP(S) address without credentials, query or fragment")
    if cfg.max_chars <= 0 or not 0 <= cfg.overlap < cfg.max_chars:
        raise ValueError("require MAX_CHARS > CHUNK_OVERLAP >= 0")
    if min(cfg.top_k, cfg.timeout_s, cfg.max_question) <= 0:
        raise ValueError("TOP_K, TIMEOUT_S and MAX_QUESTION must be positive")
    if cfg.min_score is None:
        if serving:
            raise ValueError("set MIN_SCORE to the calibrated similarity threshold before serving")
    elif not math.isfinite(cfg.min_score) or not -1 <= cfg.min_score <= 1:
        raise ValueError("MIN_SCORE must be between -1 and 1")


def create_index_components(cfg: Settings) -> tuple[Encoder, Index]:
    """Share the same encoder and index constructors between build and serving."""
    try:
        _validate_settings(cfg)
        from .encoder import OllamaEncoder
        from .index import ChromaIndex
        return OllamaEncoder(cfg), ChromaIndex(cfg)
    except (ImportError, ValueError, TypeError, OSError) as exc:
        raise ServiceError("Cannot initialize encoder/index; check installation and configuration") from exc


def create_ingest_components(cfg: Settings, root: Path):
    """Construct the corpus loader and chunker after the ingestion module is available."""
    try:
        _validate_settings(cfg)
        from .ingest import Chunker, CorpusLoader
        return CorpusLoader(root), Chunker(cfg.max_chars, cfg.overlap)
    except (ImportError, ValueError, TypeError, OSError) as exc:
        raise ServiceError("Cannot initialize the corpus loader and chunker") from exc


def create_service(cfg: Settings) -> RagService:
    """Connect the team's implementations without importing unfinished modules at import time."""
    try:
        _validate_settings(cfg, serving=True)
        from .generation import OllamaGenerator
        from .retrieval import VectorRetriever
        encoder, index = create_index_components(cfg)
        return RagService(cfg, VectorRetriever(cfg, encoder, index), OllamaGenerator(cfg))
    except (ImportError, ValueError, TypeError, OSError) as exc:
        raise ServiceError("Cannot initialize StudyRAG; check dependencies, index and MIN_SCORE") from exc
