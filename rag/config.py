"""Central configuration, loaded from environment variables and an optional `.env` file.

All other modules read settings from here. Secrets are held as `SecretStr` so they
are not printed by accident in logs, reprs or validation errors.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from rag.chunking import validate_chunking

DEFAULT_MAX_FILES = 2000
DEFAULT_MAX_FILE_BYTES = 2_000_000


class ConfigError(RuntimeError):
    """Raised when settings are missing or invalid."""


@dataclass(frozen=True, slots=True)
class LLMCredentials:
    """Validated provider credentials, returned only when the model is needed.

    `api_key` is a SecretStr, so the default repr shows it masked.
    """

    api_key: SecretStr
    model: str


class Settings(BaseSettings):
    """Application settings. Paths are relative to the current working directory."""

    model_config = SettingsConfigDict(
        env_file=".env",
        # "utf-8-sig" also accepts UTF-8 files that start with a byte-order mark,
        # which some Windows editors and PowerShell 5.1 write by default.
        env_file_encoding="utf-8-sig",
        extra="ignore",
        hide_input_in_errors=True,
    )

    # Model provider. Optional at load time so ingestion and search work without a key.
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str | None = None
    request_timeout_seconds: float = Field(default=60.0, gt=0, le=600)

    # Corpus and index locations.
    data_dir: Path = Path("data")
    index_dir: Path = Path("index")
    # Where prebuilt indexes are published, one release per index spec (see
    # rag/index_archive.py). Empty disables downloading.
    index_release_url: str = "https://github.com/imakshug/rag-system/releases/download"

    # Ingestion. The corpus's own exclusions live in `<data_dir>/exclude.txt`;
    # these patterns are added to them. Patterns match paths relative to data_dir
    # with forward slashes; '*' also matches '/'.
    exclude_patterns: tuple[str, ...] = ()
    max_files: int = Field(default=DEFAULT_MAX_FILES, gt=0, le=100_000)
    max_file_bytes: int = Field(default=DEFAULT_MAX_FILE_BYTES, gt=0, le=50_000_000)

    # Local models. The revision pins the exact model files, so an upstream update
    # cannot silently change the vectors of an existing index.
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    embedding_model_revision: str = Field(
        default="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", min_length=1
    )
    embedding_batch_size: int = Field(default=32, gt=0, le=256)
    reranker_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2", min_length=1)
    reranker_model_revision: str = Field(
        default="233902d25c440f23af6f7d6e94d2946bac0bee0a", min_length=1
    )
    # How the app and `python -m rag.answer` search (chosen in Phase 11).
    search_mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    search_rerank: bool = True
    rrf_k: int = Field(default=60, ge=1, le=1000)  # Reciprocal Rank Fusion constant

    # One more model call per answer about an upload: do its passages support each claim?
    # Off: it hid 6 of 81 correct answers and caught 1 of 3 wrong ones (docs/PLAN.md).
    check_claims: bool = False

    # Chunking, measured in characters.
    # Chosen in Phase 11 on dev questions (see docs/PLAN.md).
    chunk_size: int = Field(default=1200, gt=0, le=8000)
    chunk_overlap: int = Field(default=150, ge=0)

    # HTTP API (api/): browser origins allowed to call it, comma-separated. Empty allows none.
    allowed_origins: str = ""
    # Postgres for uploaded documents (e.g. a Neon pooled URL). Unset turns uploads off.
    database_url: SecretStr | None = None
    # Largest upload the API accepts. Cloud Run refuses HTTP/1 requests over 32 MiB before
    # they reach the API, so the deployed service sets 30. Upper bound: rag/parsing.py.
    max_upload_mb: int = Field(default=50, gt=0, le=50)

    @model_validator(mode="after")
    def _check_chunking(self) -> Self:
        validate_chunking(self.chunk_size, self.chunk_overlap)
        return self

    def require_llm(self) -> LLMCredentials:
        """Return provider credentials, or raise ConfigError naming what is missing."""
        key = self.openrouter_api_key.get_secret_value().strip() if self.openrouter_api_key else ""
        model = (self.openrouter_model or "").strip()
        missing = [
            name
            for name, value in (("OPENROUTER_API_KEY", key), ("OPENROUTER_MODEL", model))
            if not value
        ]
        if missing:
            raise ConfigError(
                f"Missing required setting(s): {', '.join(missing)}. "
                "Copy .env.example to .env and fill in the values."
            )
        return LLMCredentials(api_key=SecretStr(key), model=model)


def load_settings(env_file: Path | None = Path(".env")) -> Settings:
    """Load settings, converting every configuration failure into a ConfigError.

    Pass `env_file=None` to read only from environment variables. Relative DATA_DIR
    and INDEX_DIR are made absolute here, against the folder of the `.env` file that
    was read, or the current folder when none was. A later change of working folder
    therefore cannot point an already-loaded configuration at different files.
    """
    try:
        settings = Settings(_env_file=env_file)
    except ValidationError as err:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in e['loc']) or 'settings'}: {e['msg']}"
            for e in err.errors()
        )
        raise ConfigError(f"Invalid configuration: {problems}") from err
    except UnicodeDecodeError as err:
        raise ConfigError(
            f"Could not read {env_file}: it must be saved as UTF-8. "
            "Re-save it as UTF-8 in your editor."
        ) from err
    except (OSError, SettingsError) as err:
        raise ConfigError(f"Could not load settings from {env_file}: {type(err).__name__}") from err
    base = env_file.resolve().parent if env_file is not None and env_file.is_file() else Path.cwd()
    return settings.model_copy(
        update={
            "data_dir": base / settings.data_dir,
            "index_dir": base / settings.index_dir,
        }
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the shared settings instance, loaded once per process."""
    return load_settings()
