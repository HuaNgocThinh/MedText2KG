"""Hierarchical Clinical Entity Resolution Engine for Milestone R4-02."""

from __future__ import annotations

import difflib
import json
import logging
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_DICTIONARY_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "ontology" / "multi_specialty_dictionary.json"
)


class ResolvedEntity(BaseModel):
    """Standardized representation of a resolved clinical entity."""

    canonical_id: str = Field(
        ..., description="Ontology canonical ID, e.g. SNOMED:25064002 or UNRESOLVED"
    )
    preferred_label: str = Field(..., description="Standard display label")
    resolution_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence of the resolution match"
    )
    matched_via: Literal["exact", "alias", "fuzzy", "embedding", "unresolved"] = Field(
        ..., description="Resolution tier that produced the match"
    )
    specialty: str | None = Field(
        default=None, description="Clinical specialty (Cardiology, Respiratory, etc.)"
    )
    category: str | None = Field(
        default=None, description="Entity category (Disease, Symptom, Drug, Test)"
    )
    raw_mention: str = Field(..., description="Original clinical text mention")

    @property
    def is_resolved(self) -> bool:
        return self.canonical_id != "UNRESOLVED"


def normalize_text(text: str) -> str:
    """Normalize text for matching: lowercase, strip punctuation and excessive whitespace."""
    lowered = text.strip().lower()
    cleaned = re.sub(r"[^\w\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


class EntityResolver:
    """Three-tier entity resolution engine.

    Tier 1: Exact & Alias Hash Map Lookup (O(1))
    Tier 2: Fuzzy String Matching with Typo Tolerance (SequenceMatcher)
    Tier 3: Semantic Embedding Matching (Cosine similarity)
    """

    def __init__(
        self,
        dictionary_path: str | Path | None = None,
        embedding_retriever: Any | None = None,
        *,
        fuzzy_threshold: float = 0.85,
        embedding_threshold: float = 0.85,
    ) -> None:
        self.fuzzy_threshold = fuzzy_threshold
        self.embedding_threshold = embedding_threshold
        self.embedding_retriever = embedding_retriever

        self.dict_path = Path(dictionary_path) if dictionary_path else DEFAULT_DICTIONARY_PATH
        self._exact_map: dict[str, dict[str, Any]] = {}
        self._alias_map: dict[str, dict[str, Any]] = {}
        self._all_candidates: list[tuple[str, dict[str, Any]]] = []

        self._load_dictionary()

    def _load_dictionary(self) -> None:
        """Load clinical concepts and populate hierarchical lookup indices."""
        if not self.dict_path.exists():
            logger.warning(
                "Clinical dictionary not found at %s. Resolver running empty.", self.dict_path
            )
            return

        try:
            with open(self.dict_path, "r", encoding="utf-8") as f:
                concepts: list[dict[str, Any]] = json.load(f)

            for concept in concepts:
                pref_norm = normalize_text(concept.get("preferred_label", ""))
                if pref_norm:
                    self._exact_map[pref_norm] = concept
                    self._all_candidates.append((pref_norm, concept))

                aliases = concept.get("aliases", [])
                for alias in aliases:
                    alias_norm = normalize_text(alias)
                    if alias_norm:
                        self._alias_map[alias_norm] = concept
                        self._all_candidates.append((alias_norm, concept))

            logger.info(
                "Loaded %d concepts into EntityResolver from %s", len(concepts), self.dict_path
            )
        except Exception as exc:
            logger.error("Failed to load clinical dictionary from %s: %s", self.dict_path, exc)

    def resolve(
        self,
        mention: str,
        context_label: str | None = None,
    ) -> ResolvedEntity:
        """Resolve a raw medical text mention to a canonical entity.

        Args:
            mention: Raw string mention from text (e.g. 'headache', 'shortness of breath')
            context_label: Optional label filter (e.g. 'Disease', 'Symptom', 'Drug')
        """
        raw = mention.strip()
        if not raw:
            return ResolvedEntity(
                canonical_id="UNRESOLVED",
                preferred_label="",
                resolution_confidence=0.0,
                matched_via="unresolved",
                raw_mention=mention,
            )

        norm_query = normalize_text(raw)

        # -------------------------------------------------------------
        # Tier 1: Exact & Alias Match (O(1))
        # -------------------------------------------------------------
        if norm_query in self._exact_map:
            concept = self._exact_map[norm_query]
            return self._build_resolved(concept, 1.0, "exact", raw)

        if norm_query in self._alias_map:
            concept = self._alias_map[norm_query]
            return self._build_resolved(concept, 0.98, "alias", raw)

        # Also check if query has a prefix like 'disease:asthma'
        if ":" in norm_query:
            _, without_prefix = norm_query.split(":", 1)
            clean_sub = without_prefix.strip().replace("_", " ")
            if clean_sub in self._exact_map:
                return self._build_resolved(self._exact_map[clean_sub], 0.98, "exact", raw)
            if clean_sub in self._alias_map:
                return self._build_resolved(self._alias_map[clean_sub], 0.95, "alias", raw)

        # -------------------------------------------------------------
        # Tier 2: Fuzzy String Matching with Typo & Substring Tolerance
        # -------------------------------------------------------------
        best_score = 0.0
        best_concept: dict[str, Any] | None = None

        for candidate_text, concept in self._all_candidates:
            # Optional category filter
            if context_label and concept.get("category"):
                if context_label.lower() != str(concept["category"]).lower():
                    continue

            # Check substring containment (e.g. 'headache' in 'severe acute headache')
            if len(norm_query) >= 4 and (
                norm_query in candidate_text or candidate_text in norm_query
            ):
                matcher = difflib.SequenceMatcher(None, norm_query, candidate_text)
                ratio = matcher.ratio()
                effective_score = max(ratio, 0.88)
                if effective_score > best_score:
                    best_score = effective_score
                    best_concept = concept
                continue

            # Quick length heuristic before running SequenceMatcher
            if abs(len(candidate_text) - len(norm_query)) > max(6, int(len(norm_query) * 0.5)):
                continue

            matcher = difflib.SequenceMatcher(None, norm_query, candidate_text)
            ratio = matcher.ratio()
            if ratio > best_score:
                best_score = ratio
                best_concept = concept

        if best_concept is not None and best_score >= self.fuzzy_threshold:
            return self._build_resolved(best_concept, round(best_score, 4), "fuzzy", raw)

        # -------------------------------------------------------------
        # Tier 3: Semantic Embedding Matching (if retriever available)
        # -------------------------------------------------------------
        if self.embedding_retriever is not None:
            try:
                emb_res = self._match_embedding(norm_query, context_label)
                if emb_res is not None:
                    return emb_res
            except Exception as exc:
                logger.debug("Embedding match error: %s", exc)

        # -------------------------------------------------------------
        # Fallback: UNRESOLVED (Fail-safe, preserve original mention)
        # -------------------------------------------------------------
        return ResolvedEntity(
            canonical_id="UNRESOLVED",
            preferred_label=raw,
            resolution_confidence=0.0,
            matched_via="unresolved",
            category=context_label,
            raw_mention=raw,
        )

    def _match_embedding(
        self,
        norm_query: str,
        context_label: str | None,
    ) -> ResolvedEntity | None:
        """Optional Tier 3 embedding matching."""
        if hasattr(self.embedding_retriever, "retrieve_top_one"):
            result, score = self.embedding_retriever.retrieve_top_one(norm_query)
            if score >= self.embedding_threshold and isinstance(result, dict):
                return self._build_resolved(result, round(float(score), 4), "embedding", norm_query)
        return None

    def _build_resolved(
        self,
        concept: dict[str, Any],
        confidence: float,
        matched_via: Literal["exact", "alias", "fuzzy", "embedding"],
        raw_mention: str,
    ) -> ResolvedEntity:
        return ResolvedEntity(
            canonical_id=concept["canonical_id"],
            preferred_label=concept["preferred_label"],
            resolution_confidence=confidence,
            matched_via=matched_via,
            specialty=concept.get("specialty"),
            category=concept.get("category"),
            raw_mention=raw_mention,
        )
