"""Provider-neutral models for Teacher LLM requests and results."""

from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.schemas.graph import GraphIR


class LLMModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CompletionRequest(LLMModel):
    """Vendor-independent text completion input used by the medical teacher."""

    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0)
    max_tokens: int = Field(default=4096, gt=0)


class CompletionResponse(LLMModel):
    """Normalized provider response containing only the generated text and metadata."""

    content: str = Field(min_length=1)
    model: str | None = None
    finish_reason: str | None = None


class TeacherExtractionRequest(LLMModel):
    medical_text: str = Field(min_length=1)
    document_id: str | None = None


class TeacherExtractionResult(LLMModel):
    """Parsed graph plus non-secret provider metadata useful for tracing."""

    graph: GraphIR
    prompt_version: str = Field(min_length=1)
    provider_model: str | None = None
    finish_reason: str | None = None
