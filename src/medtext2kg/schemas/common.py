"""Shared JSON-compatible Graph IR types."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Confidence = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Identifier = Annotated[str, Field(strict=True, min_length=1)]


class IRModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Provenance(IRModel):
    """Text span uses zero-based, half-open character offsets in source_text."""

    document_id: str | None = None
    sentence_id: str | None = None
    text_span: (
        tuple[Annotated[int, Field(strict=True, ge=0)], Annotated[int, Field(strict=True, ge=0)]]
        | None
    ) = None
    source_text: str | None = None
