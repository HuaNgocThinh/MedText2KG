"""Deterministic retrieval test doubles with no optional dependencies."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from medtext2kg.retrieval.embedder import EmbeddingVector

ENTITY_DIMENSIONS = {
    "Patient": 0,
    "Disease": 1,
    "Drug": 2,
    "Symptom": 3,
}
RELATION_DIMENSIONS = {
    "HAS_DISEASE": 4,
    "HAS_SYMPTOM": 5,
    "TAKES": 6,
    "TREATS": 7,
}


class FakeEmbeddingProvider:
    model_name = "fake-medical-embedder"

    def encode(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        return [self._encode_one(text) for text in texts]

    @staticmethod
    def _encode_one(text: str) -> EmbeddingVector:
        lowered = text.casefold()
        vector = [0.0] * 8
        if lowered.startswith("entity:"):
            for name, dimension in ENTITY_DIMENSIONS.items():
                if lowered.startswith(f"entity: {name.casefold()}."):
                    vector[dimension] = 1.0
                    return vector
        if lowered.startswith("relation:"):
            for name, dimension in RELATION_DIMENSIONS.items():
                if lowered.startswith(f"relation: {name.casefold()}."):
                    vector[dimension] = 1.0
                    return vector

        if "patient" in lowered:
            vector[ENTITY_DIMENSIONS["Patient"]] = 1.0
        if any(term in lowered for term in ("disease", "diagnosed", "flu", "hypertension")):
            vector[ENTITY_DIMENSIONS["Disease"]] = 1.0
        if any(term in lowered for term in ("drug", "medication", "amlodipine", "metformin")):
            vector[ENTITY_DIMENSIONS["Drug"]] = 1.0
        if any(term in lowered for term in ("symptom", "reports", "cough", "fever")):
            vector[ENTITY_DIMENSIONS["Symptom"]] = 1.0
        if "diagnosed" in lowered:
            vector[RELATION_DIMENSIONS["HAS_DISEASE"]] = 2.0
        if any(term in lowered for term in ("reports", "symptom", "cough", "fever")):
            vector[RELATION_DIMENSIONS["HAS_SYMPTOM"]] = 2.0
        if any(term in lowered for term in ("takes", "receives")):
            vector[RELATION_DIMENSIONS["TAKES"]] = 2.0
        if "treats" in lowered:
            vector[RELATION_DIMENSIONS["TREATS"]] = 2.0
        return vector


class FakeVectorBackend:
    """Exact inner-product backend used only to exercise index orchestration."""

    def build(self, vectors: Sequence[EmbeddingVector]) -> list[EmbeddingVector]:
        return [list(vector) for vector in vectors]

    def search(
        self,
        index: list[EmbeddingVector],
        query: EmbeddingVector,
        top_k: int,
    ) -> list[tuple[int, float]]:
        scored = [
            (position, sum(left * right for left, right in zip(vector, query, strict=True)))
            for position, vector in enumerate(index)
        ]
        return sorted(scored, key=lambda item: (-item[1], item[0]))[:top_k]

    def save(self, index: list[EmbeddingVector], path: Path) -> None:
        path.write_text(json.dumps(index), encoding="utf-8")

    def load(self, path: Path) -> list[EmbeddingVector]:
        return json.loads(path.read_text(encoding="utf-8"))

    def dimension(self, index: list[EmbeddingVector]) -> int:
        return len(index[0])

    def count(self, index: list[EmbeddingVector]) -> int:
        return len(index)


def as_backend_index(value: Any) -> list[EmbeddingVector]:
    return value
