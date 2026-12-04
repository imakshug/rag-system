"""Central configuration, loaded from environment variables and an optional `.env` file.

All other modules read settings from here. Secrets are held as `SecretStr` so they
are not printed by accident in logs, reprs or validation errors.
"""

from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError


class ConfigError(RuntimeError):
    """Raised when settings are missing or invalid."""


class LLMCredentials:
    """Validated provider credentials, returned only when the model is needed."""

    __slots__ = ("api_key", "model")

    def __init__(self, api_key: SecretStr, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def __repr__(self) -> str:
        return f"LLMCredentials(api_key=SecretStr('**********'), model={self.model!r})"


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

    # Local models.
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    reranker_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2", min_length=1)

    # Chunking, measured in characters.
    chunk_size: int = Field(default=800, gt=0, le=8000)
    chunk_overlap: int = Field(default=100, ge=0)

    @model_validator(mode="after")
    def _check_chunking(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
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

    Pass `env_file=None` to read only from environment variables.
    """
    try:
        return Settings(_env_file=env_file)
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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the shared settings instance, loaded once per process."""
    return load_settings()
