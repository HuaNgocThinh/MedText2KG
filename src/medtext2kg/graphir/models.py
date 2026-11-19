"""Pydantic v2 GraphIR models for R4-01 End-to-End Medical Knowledge Graph."""

from __future__ import annotations

import re
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


def normalize_node_id(label: str, raw_name_or_id: str) -> str:
    """Normalize node identifier into deterministic [prefix]:[normalized_name] format.

    Examples:
        normalize_node_id("Disease", "Type 2 Diabetes") -> "disease:type_2_diabetes"
        normalize_node_id("Disease", "disease:type_2_diabetes") -> "disease:type_2_diabetes"
        normalize_node_id("Drug", "Aspirin 81mg") -> "drug:aspirin_81mg"
    """
    cleaned_label = re.sub(r"[^a-zA-Z0-9_]", "", label.strip().lower()) or "entity"
    text = raw_name_or_id.strip()

    # Check if text already has prefix
    if ":" in text:
        prefix, remainder = text.split(":", 1)
        clean_prefix = re.sub(r"[^a-zA-Z0-9_]", "", prefix.strip().lower())
        if clean_prefix in {cleaned_label, "entity"}:
            slug = re.sub(r"[^a-zA-Z0-9_]+", "_", remainder.strip().lower()).strip("_")
            return f"{clean_prefix or cleaned_label}:{slug or 'unknown'}"

    # Generate slug from entire text
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", text.lower()).strip("_")
    return f"{cleaned_label}:{slug or 'unknown'}"


class GraphNode(BaseModel):
    """Normalized medical knowledge graph entity node."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str = Field(
        ...,
        description="Globally unique normalized node identifier [prefix]:[normalized_name]",
    )
    label: str = Field(
        ...,
        description="Ontology label such as Disease, Symptom, Drug, Anatomy, Test, Patient",
    )
    name: str = Field(..., description="Canonical or display entity name")
    canonical_id: str | None = Field(
        default=None,
        description="Standard medical vocabulary identifier, e.g. SNOMED:25064002 or ICD10:R51",
    )
    raw_mention: str | None = Field(
        default=None,
        description="Original clinical text mention prior to entity resolution",
    )
    extraction_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    resolution_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence score of entity resolution matching",
    )
    properties: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional entity properties",
    )
    provenance_span: str | None = Field(
        default=None,
        description="Source clinical text span or substring supporting entity extraction",
    )
    provenance_offsets: tuple[int, int] | None = Field(
        default=None,
        description="Character start and end offsets in sanitized clinical text (start, end)",
    )
    confidence_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Multi-dimensional composite confidence score between 0.0 and 1.0",
    )
    confidence_level: str = Field(
        default="HIGH",
        description="Confidence tier classification: HIGH, MEDIUM, or LOW",
    )
    review_status: str = Field(
        default="AUTO_APPROVED",
        description="Safety review status: AUTO_APPROVED, VERIFIED_WITH_WARNING, or NEEDS_REVIEW",
    )

    @field_validator("id")
    @classmethod
    def validate_id_format(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Node id cannot be empty")
        return trimmed


class GraphEdge(BaseModel):
    """Directed, typed relationship between two GraphNodes."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    source_id: str = Field(..., description="Source node id")
    target_id: str = Field(..., description="Target node id")
    relation_type: str = Field(..., description="Ontology relationship type, e.g. HAS_SYMPTOM")
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Extraction confidence score between 0.0 and 1.0",
    )
    provenance_offsets: tuple[int, int] | None = Field(
        default=None,
        description="Character start and end offsets in sanitized clinical text (start, end)",
    )
    confidence_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Multi-dimensional composite confidence score between 0.0 and 1.0",
    )
    confidence_level: str = Field(
        default="HIGH",
        description="Confidence tier classification: HIGH, MEDIUM, or LOW",
    )
    review_status: str = Field(
        default="AUTO_APPROVED",
        description="Safety review status: AUTO_APPROVED, VERIFIED_WITH_WARNING, or NEEDS_REVIEW",
    )
    properties: dict[str, Any] = Field(
        default_factory=dict,
        description="Relationship properties such as dose, frequency, negation, temporal",
    )

    @field_validator("relation_type")
    @classmethod
    def validate_relation_type(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("relation_type cannot be empty")
        return trimmed


class GraphIRDocument(BaseModel):
    """Complete document-level medical knowledge graph representation."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    document_id: str = Field(..., description="Unique clinical document identifier")
    raw_text: str = Field(..., description="Raw clinical or medical input text")
    nodes: list[GraphNode] = Field(default_factory=list, description="Extracted entity nodes")
    edges: list[GraphEdge] = Field(default_factory=list, description="Extracted relationships")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Pipeline run metadata")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the GraphIRDocument to a pure Python dictionary."""
        return self.model_dump()

    @classmethod
    def from_model_output(
        cls,
        raw_output: dict[str, Any],
        raw_text: str = "",
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GraphIRDocument:
        """Parse raw model output (GraphIR, student dictionary, or JSON) into a GraphIRDocument.

        Handles multiple input formats:
        1. Pre-structured GraphIRDocument dict with 'nodes' and 'edges'.
        2. Schema GraphIR dict with 'entities' and 'relations'.
        3. Model prediction output containing a nested 'graph' dict.
        """
        payload = raw_output
        if isinstance(payload, dict) and "graph" in payload and isinstance(payload["graph"], dict):
            payload = payload["graph"]

        doc_id = document_id or payload.get("document_id") or f"doc-{uuid4().hex[:12]}"
        doc_text = raw_text or payload.get("raw_text") or ""
        doc_metadata = dict(metadata or {})
        if "metadata" in payload and isinstance(payload["metadata"], dict):
            doc_metadata.update(payload["metadata"])

        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        id_mapping: dict[str, str] = {}

        # Format A: Has 'nodes'
        if "nodes" in payload and isinstance(payload["nodes"], list):
            for raw_node in payload["nodes"]:
                if isinstance(raw_node, dict):
                    lbl = str(raw_node.get("label") or "Entity")
                    nm = str(raw_node.get("name") or raw_node.get("id") or "unnamed")
                    nid = str(raw_node.get("id") or normalize_node_id(lbl, nm))
                    if ":" not in nid:
                        nid = normalize_node_id(lbl, nid)
                    extraction_conf = raw_node.get(
                        "extraction_confidence", raw_node.get("confidence")
                    )
                    node_obj = GraphNode(
                        id=nid,
                        label=lbl,
                        name=nm,
                        canonical_id=raw_node.get("canonical_id"),
                        raw_mention=raw_node.get("raw_mention"),
                        extraction_confidence=extraction_conf
                        if extraction_conf is not None
                        else 0.0,
                        resolution_confidence=raw_node.get("resolution_confidence"),
                        confidence_score=0.0,
                        confidence_level="LOW",
                        review_status="PENDING_REVIEW",
                        properties=raw_node.get("properties") or {},
                        provenance_span=raw_node.get("provenance_span"),
                    )
                    nodes.append(node_obj)
                    id_mapping[str(raw_node.get("id"))] = nid

        # Format B: Has 'entities' (e.g. from existing GraphIR)
        elif "entities" in payload and isinstance(payload["entities"], list):
            for raw_ent in payload["entities"]:
                if isinstance(raw_ent, dict):
                    lbl = str(raw_ent.get("type") or raw_ent.get("label") or "Entity")
                    nm = str(
                        raw_ent.get("canonical_name")
                        or raw_ent.get("name")
                        or raw_ent.get("surface_form")
                        or raw_ent.get("id")
                        or "unnamed"
                    )
                    orig_id = str(raw_ent.get("id") or nm)
                    nid = normalize_node_id(lbl, nm)
                    id_mapping[orig_id] = nid

                    props = dict(raw_ent.get("properties") or {})
                    if raw_ent.get("concept_id"):
                        props["concept_id"] = raw_ent["concept_id"]

                    prov = raw_ent.get("provenance")
                    prov_str = raw_ent.get("surface_form") or (
                        prov if isinstance(prov, str) else None
                    )

                    nodes.append(
                        GraphNode(
                            id=nid,
                            label=lbl,
                            name=nm,
                            canonical_id=raw_ent.get("canonical_id") or raw_ent.get("concept_id"),
                            raw_mention=raw_ent.get("raw_mention") or raw_ent.get("surface_form"),
                            extraction_confidence=raw_ent.get("confidence")
                            if raw_ent.get("confidence") is not None
                            else 0.0,
                            resolution_confidence=raw_ent.get("resolution_confidence"),
                            confidence_score=0.0,
                            confidence_level="LOW",
                            review_status="PENDING_REVIEW",
                            properties=props,
                            provenance_span=prov_str,
                        )
                    )

        # Format A Edges: Has 'edges'
        if "edges" in payload and isinstance(payload["edges"], list):
            for raw_edge in payload["edges"]:
                if isinstance(raw_edge, dict):
                    raw_src = str(raw_edge.get("source_id"))
                    raw_tgt = str(raw_edge.get("target_id"))
                    src = id_mapping.get(raw_src, raw_src)
                    tgt = id_mapping.get(raw_tgt, raw_tgt)
                    rtype = str(raw_edge.get("relation_type") or "")
                    conf = raw_edge.get("confidence")
                    edges.append(
                        GraphEdge(
                            source_id=src,
                            target_id=tgt,
                            relation_type=rtype,
                            confidence=conf if conf is not None else 0.0,
                            confidence_score=0.0,
                            confidence_level="LOW",
                            review_status="PENDING_REVIEW",
                            properties=raw_edge.get("properties") or {},
                        )
                    )

        # Format B Relations: Has 'relations' (e.g. from existing GraphIR)
        elif "relations" in payload and isinstance(payload["relations"], list):
            for raw_rel in payload["relations"]:
                if isinstance(raw_rel, dict):
                    src_orig = str(raw_rel.get("source"))
                    tgt_orig = str(raw_rel.get("target"))
                    src = id_mapping.get(src_orig, src_orig)
                    tgt = id_mapping.get(tgt_orig, tgt_orig)
                    raw_type = raw_rel.get("relation") or raw_rel.get("relation_type")
                    rtype = str(raw_type or "")
                    conf = raw_rel.get("confidence")
                    props = dict(raw_rel.get("properties") or {})
                    if "negated" in raw_rel:
                        props["negated"] = raw_rel["negated"]
                    if "temporal" in raw_rel and raw_rel["temporal"]:
                        props["temporal"] = raw_rel["temporal"]

                    edges.append(
                        GraphEdge(
                            source_id=src,
                            target_id=tgt,
                            relation_type=rtype,
                            confidence=conf if conf is not None else 0.0,
                            confidence_score=0.0,
                            confidence_level="LOW",
                            review_status="PENDING_REVIEW",
                            properties=props,
                        )
                    )

        return cls(
            document_id=doc_id,
            raw_text=doc_text,
            nodes=nodes,
            edges=edges,
            metadata=doc_metadata,
        )
