"""Shared data contracts. Field names are part of the public contract: do not rename them."""

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

_CHUNK_ID = re.compile(r"^[0-9a-f]{16}$")


class Chunk(BaseModel):
    """A piece of one source document, the unit that is indexed and cited."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(description="Stable 16-character hex ID")
    text: str = Field(description="Exact text from the normalized source document")
    source: str = Field(description="Path relative to the data folder, with '/' separators")
    heading: str = Field(description="Heading path such as 'Request Files > Import File'")
    position: int = Field(ge=0, description="Order of the chunk within its document")

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _CHUNK_ID.fullmatch(value):
            raise ValueError("id must be 16 lowercase hex characters")
        return value

    @field_validator("text")
    @classmethod
    def _check_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty")
        return value

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str) -> str:
        parts = value.split("/")
        if not value or "\\" in value or value.startswith("/") or ".." in parts or "" in parts:
            raise ValueError("source must be a relative path with '/' separators")
        return value
