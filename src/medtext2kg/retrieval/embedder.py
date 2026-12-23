"""Embedding abstraction with an optional SentenceTransformer implementation."""

import math
from collections.abc import Sequence
from typing import Any, Protocol

EmbeddingVector = list[float]


class EmbeddingProvider(Protocol):
    model_name: str
    revision: str | None

    def encode(self, texts: Sequence[str]) -> list[EmbeddingVector]: ...


class EmbeddingProviderError(RuntimeError):
    """An embedding provider is unavailable or returned invalid vectors."""


def validate_embeddings(
    embeddings: Sequence[Sequence[float]],
    *,
    expected_count: int,
) -> list[EmbeddingVector]:
    if len(embeddings) != expected_count:
        raise EmbeddingProviderError(
            f"Embedding provider returned {len(embeddings)} vectors for {expected_count} texts"
        )
    if expected_count == 0:
        return []

    dimension = len(embeddings[0])
    if dimension == 0:
        raise EmbeddingProviderError("Embedding vectors must have at least one dimension")
    validated: list[EmbeddingVector] = []
    for row_index, embedding in enumerate(embeddings):
        if len(embedding) != dimension:
            raise EmbeddingProviderError(
                f"Embedding vector {row_index} has dimension {len(embedding)}, expected {dimension}"
            )
        try:
            vector = [float(value) for value in embedding]
        except (TypeError, ValueError) as exc:
            raise EmbeddingProviderError(
                f"Embedding vector {row_index} contains a non-numeric value"
            ) from exc
        if any(not math.isfinite(value) for value in vector):
            raise EmbeddingProviderError(
                f"Embedding vector {row_index} contains a non-finite value"
            )
        validated.append(vector)
    return validated


class SentenceTransformerEmbedder:
    """Lazy optional adapter around sentence-transformers."""

    def __init__(
        self,
        model_name: str,
        *,
        revision: str | None = None,
        device: str | None = None,
        local_files_only: bool = False,
        model: Any | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name must not be blank")
        if revision is not None and not revision.strip():
            raise ValueError("revision must not be blank when provided")
        self.model_name = model_name.strip()
        self.revision = revision.strip() if revision is not None else None
        self.device = device
        if model is not None:
            self._model = model
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingProviderError(
                "sentence-transformers is required; install the retrieval extra with "
                "`uv sync --extra retrieval`"
            ) from exc
        try:
            self._model = SentenceTransformer(
                self.model_name,
                revision=self.revision,
                device=self.device,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            raise EmbeddingProviderError(
                f"Unable to load SentenceTransformer model {self.model_name!r}: {exc}"
            ) from exc

    def encode(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        values = list(texts)
        if not values:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in values):
            raise EmbeddingProviderError("embedding input texts must be non-empty strings")
        try:
            raw_embeddings = self._model.encode(
                values,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
            rows = raw_embeddings.tolist()
        except Exception as exc:
            raise EmbeddingProviderError(f"SentenceTransformer encoding failed: {exc}") from exc
        return validate_embeddings(rows, expected_count=len(values))
