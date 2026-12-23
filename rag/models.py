"""Shared data contracts. Field names are part of the public contract: do not rename them."""

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_CHUNK_ID = re.compile(r"^[0-9a-f]{16}$")

# "summary": every part summary of a document, in order, not ranked.
SearchMethod = Literal["vector", "bm25", "hybrid", "rerank", "summary"]
# "partly": some claims are not supported; "unchecked": the check itself failed.
CheckResult = Literal["supported", "partly", "unchecked"]


class Chunk(BaseModel):
    """A piece of one source document, the unit that is indexed and cited."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(description="Stable 16-character hex ID")
    text: str = Field(description="Exact text from the normalized source document")
    source: str = Field(description="Path relative to the data folder, with '/' separators")
    heading: str = Field(description="Heading path such as 'Request Files > Import File'")
    position: int = Field(ge=0, description="Order of the chunk within its document")
    image: int | None = Field(default=None, ge=1, description="Uploaded image it describes")
    page: int | None = Field(default=None, ge=1, description="First PDF page it is on")
    page_end: int | None = Field(default=None, ge=1, description="Last PDF page it is on")
    summary: bool = Field(default=False, description="Written by the model, not a quote")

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


class SearchResult(BaseModel):
    """One retrieved chunk with the score and method that ranked it.

    Scores are comparable only within one method: a vector score is a cosine
    similarity, not evidence that the chunk answers the question.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: Chunk
    score: float
    method: SearchMethod

    @field_validator("score")
    @classmethod
    def _check_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("score must be a finite number")
        return value


class EvaluationQuestion(BaseModel):
    """One retrieval test case. `evidence` is a short exact quote from `source`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1)
    source: str = Field(min_length=1, description="Path relative to the data folder")
    evidence: str = Field(min_length=1)
    split: Literal["dev", "heldout"]
    topic: str = Field(min_length=1, description="Related questions share a topic and split")


class Answer(BaseModel):
    """A grounded answer. `found` is False for refusals; `citations` are validated chunks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    citations: list[Chunk]
    found: bool
    tokens: int = Field(ge=0)
    seconds: float = Field(ge=0)
    cost: float | None = Field(default=None, ge=0, description="US dollars, when reported")
    withheld: bool = Field(default=False, description="Refused because the draft failed a check")
    check: CheckResult | None = Field(default=None, description="None: not asked for, or refused")
    unsupported: list[str] = Field(default=[], description="Claims their passages do not back")
