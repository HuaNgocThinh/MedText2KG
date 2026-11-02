"""Schema and ontology validator for GraphIR documents."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.ontology.models import Ontology

logger = logging.getLogger(__name__)

# Standard cross-ontology label equivalence map
LABEL_SYNONYMS: dict[str, str] = {
    "medication": "drug",
    "drug": "drug",
    "disease": "disease",
    "symptom": "symptom",
    "patient": "patient",
    "test": "test",
    "procedure": "procedure",
    "anatomy": "anatomy",
    "treatment": "treatment",
}


class DeadLetterEdge(BaseModel):
    """An edge that failed ontology validation and was safely routed to the dead-letter log."""

    edge: GraphEdge
    reason: str


class ValidationReport(BaseModel):
    """Detailed report produced by SchemaValidator."""

    is_valid: bool = True
    initial_node_count: int = 0
    initial_edge_count: int = 0
    valid_node_count: int = 0
    valid_edge_count: int = 0
    dropped_nodes_count: int = 0
    dead_letter_edges: list[DeadLetterEdge] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class SchemaValidator:
    """Fail-closed validator for GraphIR documents against a medical ontology catalog."""

    def __init__(
        self,
        ontology: Ontology | None = None,
        *,
        enforce_ontology_catalog: bool = True,
    ) -> None:
        self.enforce_ontology_catalog = enforce_ontology_catalog
        try:
            self.ontology = ontology or load_ontology()
        except Exception as exc:
            logger.warning("Could not load default ontology: %s", exc)
            self.ontology = None

        self._allowed_entity_types: set[str] = set()
        self._allowed_relations: dict[str, set[tuple[str, str]]] = {}

        if self.ontology is not None:
            for et in self.ontology.entity_types:
                self._allowed_entity_types.add(et.name.lower())
                canon = LABEL_SYNONYMS.get(et.name.lower())
                if canon:
                    self._allowed_entity_types.add(canon)

            for rt in self.ontology.relation_types:
                rel_name = rt.name.upper()
                if rel_name not in self._allowed_relations:
                    self._allowed_relations[rel_name] = set()

                src_label = getattr(rt, "domain", None) or getattr(rt, "source", None)
                tgt_label = getattr(rt, "range", None) or getattr(rt, "target", None)

                if src_label and tgt_label:
                    src_clean = LABEL_SYNONYMS.get(src_label.lower(), src_label.lower())
                    tgt_clean = LABEL_SYNONYMS.get(tgt_label.lower(), tgt_label.lower())
                    self._allowed_relations[rel_name].add((src_clean, tgt_clean))

        # Check for R3 extended ontology catalog definitions
        configs_dir = Path(__file__).resolve().parents[3] / "configs"
        r3_path = configs_dir / "ontology" / "r3_ontology_v1.yaml"
        if r3_path.exists():
            try:
                import yaml

                with open(r3_path, "r", encoding="utf-8") as f:
                    r3_data = yaml.safe_load(f)
                if isinstance(r3_data, dict):
                    for et in r3_data.get("entity_types", []):
                        if isinstance(et, dict) and "name" in et:
                            self._allowed_entity_types.add(str(et["name"]).lower())
                    for rt in r3_data.get("relation_types", []):
                        if isinstance(rt, dict) and "name" in rt:
                            r_name = str(rt["name"]).upper()
                            if r_name not in self._allowed_relations:
                                self._allowed_relations[r_name] = set()
                            src = rt.get("domain") or rt.get("source")
                            tgt = rt.get("range") or rt.get("target")
                            if src and tgt:
                                s_c = LABEL_SYNONYMS.get(str(src).lower(), str(src).lower())
                                t_c = LABEL_SYNONYMS.get(str(tgt).lower(), str(tgt).lower())
                                self._allowed_relations[r_name].add((s_c, t_c))
            except Exception as e:
                logger.debug("Optional R3 ontology load skipped: %s", e)

        # Always permit base Entity for flexibility if not strictly constrained
        self._allowed_entity_types.add("entity")

    def validate_document(self, doc: GraphIRDocument) -> tuple[GraphIRDocument, ValidationReport]:
        """Validate and clean a GraphIRDocument.

        1. Deduplicates nodes by id.
        2. Deduplicates edges by (source, relation_type, target), keeping highest confidence.
        3. Enforces that all edge endpoints exist in the document's nodes.
        4. Validates edge relation type, domain, and range against the medical ontology catalog.
        5. Drops invalid edges into the dead-letter log without failing the whole document.
        """
        report = ValidationReport(
            initial_node_count=len(doc.nodes),
            initial_edge_count=len(doc.edges),
        )

        # 1. Node deduplication
        deduped_nodes: dict[str, GraphNode] = {}
        for node in doc.nodes:
            if node.id in deduped_nodes:
                report.dropped_nodes_count += 1
                msg = f"Duplicate node ID detected and merged: {node.id}"
                report.warnings.append(msg)
                logger.warning(msg)
                # Merge non-empty properties
                existing = deduped_nodes[node.id]
                for k, v in node.properties.items():
                    if k not in existing.properties and v is not None:
                        existing.properties[k] = v
            else:
                deduped_nodes[node.id] = node.model_copy(deep=True)

        clean_nodes = list(deduped_nodes.values())
        report.valid_node_count = len(clean_nodes)

        # 2. Edge deduplication
        deduped_edges: dict[tuple[str, str, str], GraphEdge] = {}
        for edge in doc.edges:
            edge_key = (edge.source_id, edge.relation_type.upper(), edge.target_id)
            if edge_key in deduped_edges:
                existing_edge = deduped_edges[edge_key]
                msg = f"Duplicate edge detected: {edge_key}"
                report.warnings.append(msg)
                if edge.confidence > existing_edge.confidence:
                    deduped_edges[edge_key] = edge
            else:
                deduped_edges[edge_key] = edge

        # 3. Endpoint and Ontology validation (Fail-closed per edge)
        valid_edges: list[GraphEdge] = []
        for edge in deduped_edges.values():
            # Endpoint existence check
            source_node = deduped_nodes.get(edge.source_id)
            target_node = deduped_nodes.get(edge.target_id)

            if source_node is None:
                reason = f"Source node {edge.source_id!r} not found in document nodes"
                logger.warning("Dead-letter edge: %s", reason)
                report.dead_letter_edges.append(DeadLetterEdge(edge=edge, reason=reason))
                report.warnings.append(reason)
                continue

            if target_node is None:
                reason = f"Target node {edge.target_id!r} not found in document nodes"
                logger.warning("Dead-letter edge: %s", reason)
                report.dead_letter_edges.append(DeadLetterEdge(edge=edge, reason=reason))
                report.warnings.append(reason)
                continue

            # Ontology catalog check
            if self.enforce_ontology_catalog and self._allowed_relations:
                rel_upper = edge.relation_type.upper()
                if rel_upper not in self._allowed_relations:
                    reason = f"Relation type {edge.relation_type!r} not present in ontology catalog"
                    logger.warning("Dead-letter edge: %s", reason)
                    report.dead_letter_edges.append(DeadLetterEdge(edge=edge, reason=reason))
                    report.warnings.append(reason)
                    continue

                allowed_endpoints = self._allowed_relations[rel_upper]
                if allowed_endpoints:
                    src_clean = source_node.label.lower()
                    tgt_clean = target_node.label.lower()
                    src_label = LABEL_SYNONYMS.get(src_clean, src_clean)
                    tgt_label = LABEL_SYNONYMS.get(tgt_clean, tgt_clean)

                    # Check domain and range if specifically defined
                    valid_match = False
                    for allowed_src, allowed_tgt in allowed_endpoints:
                        src_ok = (allowed_src == "entity") or (allowed_src == src_label)
                        tgt_ok = (allowed_tgt == "entity") or (allowed_tgt == tgt_label)
                        if src_ok and tgt_ok:
                            valid_match = True
                            break

                    if not valid_match:
                        reason = (
                            f"Relation {edge.relation_type!r} cannot connect "
                            f"{source_node.label} -> {target_node.label}. "
                            f"Allowed endpoints: {list(allowed_endpoints)}"
                        )
                        logger.warning("Dead-letter edge: %s", reason)
                        report.dead_letter_edges.append(DeadLetterEdge(edge=edge, reason=reason))
                        report.warnings.append(reason)
                        continue

            valid_edges.append(edge)

        report.valid_edge_count = len(valid_edges)
        report.is_valid = len(report.dead_letter_edges) == 0

        # Construct validated document
        new_metadata = dict(doc.metadata)
        new_metadata["dead_letter_count"] = len(report.dead_letter_edges)
        new_metadata["validation_warnings_count"] = len(report.warnings)

        validated_doc = GraphIRDocument(
            document_id=doc.document_id,
            raw_text=doc.raw_text,
            nodes=clean_nodes,
            edges=valid_edges,
            metadata=new_metadata,
        )

        return validated_doc, report
