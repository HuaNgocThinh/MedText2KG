"""HTTP request models for the Release 1 API."""

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator


class APIRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExtractRequest(APIRequest):
    text: str = Field(min_length=1)
    document_id: str | None = None

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace")
        return value


class ProcessRequest(ExtractRequest):
    persist: StrictBool = False
