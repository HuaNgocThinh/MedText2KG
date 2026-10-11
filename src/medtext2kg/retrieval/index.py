"""FAISS-backed cosine vector index with JSON document metadata."""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from medtext2kg.retrieval.embedder import EmbeddingVector, validate_embeddings
from medtext2kg.retrieval.models import OntologyDocument, RetrievedOntologyItem


class VectorIndexError(RuntimeError):
    """Vector index construction, persistence, or search failed."""


class VectorBackend(Protocol):
    def build(self, vectors: Sequence[EmbeddingVector]) -> Any: ...

    def search(
        self,
        index: Any,
        query: EmbeddingVector,
        top_k: int,
    ) -> list[tuple[int, float]]: ...

    def save(self, index: Any, path: Path) -> None: ...

    def load(self, path: Path) -> Any: ...

    def dimension(self, index: Any) -> int: ...

    def count(self, index: Any) -> int: ...


class FaissBackend:
    """Production backend using normalized vectors and ``IndexFlatIP``."""

    @staticmethod
    def _modules() -> tuple[Any, Any]:
        try:
            import faiss
            import numpy
        except ImportError as exc:
            raise VectorIndexError(
                "faiss-cpu and numpy are required; install the retrieval extra with "
                "`uv sync --extra retrieval`"
            ) from exc
        return faiss, numpy

    def build(self, vectors: Sequence[EmbeddingVector]) -> Any:
        faiss, numpy = self._modules()
        matrix = numpy.asarray(vectors, dtype="float32")
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        return index

    def search(
        self,
        index: Any,
        query: EmbeddingVector,
        top_k: int,
    ) -> list[tuple[int, float]]:
        _, numpy = self._modules()
        scores, indices = index.search(numpy.asarray([query], dtype="float32"), top_k)
        return [
            (int(document_index), float(score))
            for document_index, score in zip(indices[0], scores[0], strict=True)
            if document_index >= 0
        ]

    def save(self, index: Any, path: Path) -> None:
        faiss, _ = self._modules()
        faiss.write_index(index, str(path))

    def load(self, path: Path) -> Any:
        faiss, _ = self._modules()
        return faiss.read_index(str(path))

    def dimension(self, index: Any) -> int:
        return int(index.d)

    def count(self, index: Any) -> int:
        return int(index.ntotal)


class StoredVectorMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format_version: int = Field(default=1, ge=1, le=1)
    dimension: int = Field(ge=1)
    documents: list[OntologyDocument] = Field(min_length=1)


def _normalize_vector(vector: Sequence[float], *, allow_zero: bool) -> EmbeddingVector:
    values = [float(value) for value in vector]
    if not values or any(not math.isfinite(value) for value in values):
        raise VectorIndexError("vector must be non-empty and contain only finite numbers")
    norm = math.sqrt(math.fsum(value * value for value in values))
    if norm == 0:
        if allow_zero:
            return values
        raise VectorIndexError("document embedding must not be a zero vector")
    return [value / norm for value in values]


class OntologyVectorIndex:
    """Maps an injected vector backend to typed ontology documents."""

    def __init__(
        self,
        *,
        documents: Sequence[OntologyDocument],
        backend_index: Any,
        dimension: int,
        backend: VectorBackend,
    ) -> None:
        self.documents = tuple(documents)
        self._backend_index = backend_index
        self.dimension = dimension
        self._backend = backend

    @classmethod
    def build(
        cls,
        documents: Sequence[OntologyDocument],
        embeddings: Sequence[Sequence[float]],
        *,
        backend: VectorBackend | None = None,
    ) -> "OntologyVectorIndex":
        document_list = list(documents)
        if not document_list:
            raise VectorIndexError("at least one ontology document is required")
        names = [document.name for document in document_list]
        if len(names) != len(set(names)):
            raise VectorIndexError("ontology document names must be unique in an index")
        try:
            validated = validate_embeddings(embeddings, expected_count=len(document_list))
        except RuntimeError as exc:
            raise VectorIndexError(str(exc)) from exc
        normalized = [_normalize_vector(vector, allow_zero=False) for vector in validated]
        selected_backend = backend or FaissBackend()
        backend_index = selected_backend.build(normalized)
        dimension = len(normalized[0])
        if selected_backend.dimension(backend_index) != dimension:
            raise VectorIndexError("vector backend reported an unexpected embedding dimension")
        if selected_backend.count(backend_index) != len(document_list):
            raise VectorIndexError("vector backend did not index every ontology document")
        return cls(
            documents=document_list,
            backend_index=backend_index,
            dimension=dimension,
            backend=selected_backend,
        )

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int,
    ) -> list[RetrievedOntologyItem]:
        if top_k <= 0:
            raise VectorIndexError("top_k must be greater than zero")
        if len(query_embedding) != self.dimension:
            raise VectorIndexError(
                f"query dimension {len(query_embedding)} does not match index dimension "
                f"{self.dimension}"
            )
        query = _normalize_vector(query_embedding, allow_zero=True)
        hits = self._backend.search(
            self._backend_index,
            query,
            min(top_k, len(self.documents)),
        )
        results = []
        for rank, (document_index, score) in enumerate(hits, start=1):
            if document_index < 0 or document_index >= len(self.documents):
                raise VectorIndexError(
                    f"vector backend returned invalid document index {document_index}"
                )
            results.append(
                RetrievedOntologyItem.from_document(
                    self.documents[document_index],
                    inclusion_reason="retrieved",
                    similarity_score=score,
                    rank=rank,
                )
            )
        return results

    def save(self, index_path: str | Path, documents_path: str | Path) -> None:
        binary_path = Path(index_path)
        metadata_path = Path(documents_path)
        binary_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self._backend.save(self._backend_index, binary_path)
        payload = StoredVectorMetadata(
            dimension=self.dimension,
            documents=list(self.documents),
        ).model_dump(mode="json")
        metadata_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        index_path: str | Path,
        documents_path: str | Path,
        *,
        backend: VectorBackend | None = None,
    ) -> "OntologyVectorIndex":
        binary_path = Path(index_path)
        metadata_path = Path(documents_path)
        try:
            metadata = StoredVectorMetadata.model_validate_json(
                metadata_path.read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, ValidationError) as exc:
            raise VectorIndexError(
                f"Unable to load ontology index metadata from {metadata_path}: {exc}"
            ) from exc
        selected_backend = backend or FaissBackend()
        try:
            backend_index = selected_backend.load(binary_path)
        except (OSError, RuntimeError) as exc:
            raise VectorIndexError(
                f"Unable to load vector index from {binary_path}: {exc}"
            ) from exc
        if selected_backend.dimension(backend_index) != metadata.dimension:
            raise VectorIndexError("saved index dimension does not match document metadata")
        if selected_backend.count(backend_index) != len(metadata.documents):
            raise VectorIndexError("saved index count does not match document metadata")
        return cls(
            documents=metadata.documents,
            backend_index=backend_index,
            dimension=metadata.dimension,
            backend=selected_backend,
        )
