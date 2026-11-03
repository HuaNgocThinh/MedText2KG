"""Multi-dimensional confidence scoring engine for clinical knowledge graph extraction (R4-04).

Formula:
C_final = w1 * C_ext + w2 * C_res_source + w3 * C_res_target + w4 * C_ont_prior
Default weights: w1=0.4, w2=0.2, w3=0.2, w4=0.2

Tiers:
- C_final >= 0.85: HIGH -> AUTO_APPROVED
- 0.65 <= C_final < 0.85: MEDIUM -> VERIFIED_WITH_WARNING (VERIFIED=False)
- C_final < 0.65: LOW -> NEEDS_REVIEW (routes to Fail-Closed Quarantine Store)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode

logger = logging.getLogger(__name__)

# Standard recognized medical relationship types across clinical domains
KNOWN_RELATION_PRIORS: dict[str, float] = {
    "HAS_SYMPTOM": 1.0,
    "HAS_DISEASE": 1.0,
    "TREATS": 1.0,
    "PRESCRIBED": 1.0,
    "UNDERWENT_TEST": 1.0,
    "INDICATES": 1.0,
    "CONTRAINDICATED_WITH": 1.0,
    "CAUSES": 0.9,
    "ASSOCIATED_WITH": 0.85,
    "LOCATED_IN": 0.9,
    "HAS_RISK_FACTOR": 0.9,
    "PREVENTS": 0.9,
    "DIAGNOSED_WITH": 1.0,
    "ADMINISTERED": 0.95,
}


@dataclass(frozen=True)
class ConfidenceWeights:
    """Configurable weights for multi-dimensional edge confidence scoring."""

    w_extraction: float = 0.4
    w_res_source: float = 0.2
    w_res_target: float = 0.2
    w_ontology_prior: float = 0.2

    def __post_init__(self) -> None:
        total = (
            self.w_extraction
            + self.w_res_source
            + self.w_res_target
            + self.w_ontology_prior
        )
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"Confidence weights must sum to 1.0, got {total:.4f}")


class ConfidenceScorer:
    """Calculates multi-dimensional confidence scores for GraphIR entities and relationships."""

    def __init__(
        self,
        weights: ConfidenceWeights | None = None,
        *,
        high_threshold: float = 0.85,
        medium_threshold: float = 0.65,
    ) -> None:
        self.weights = weights or ConfidenceWeights()
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

        if not (0.0 <= self.medium_threshold < self.high_threshold <= 1.0):
            raise ValueError(
                f"Invalid thresholds: medium ({medium_threshold}) must be < high ({high_threshold})"
            )

    def classify_tier(self, score: float) -> tuple[str, str]:
        """Classify a numerical score into (confidence_level, review_status)."""
        rounded = round(score, 4)
        if rounded >= self.high_threshold:
            return "HIGH", "AUTO_APPROVED"
        if rounded >= self.medium_threshold:
            return "MEDIUM", "VERIFIED_WITH_WARNING"
        return "LOW", "NEEDS_REVIEW"

    def compute_edge_score(
        self,
        extraction_conf: float,
        res_source_conf: float,
        res_target_conf: float,
        ontology_prior: float = 1.0,
    ) -> float:
        """Calculate composite edge confidence score."""
        c_ext = max(0.0, min(1.0, float(extraction_conf)))
        c_src = max(0.0, min(1.0, float(res_source_conf)))
        c_tgt = max(0.0, min(1.0, float(res_target_conf)))
        c_ont = max(0.0, min(1.0, float(ontology_prior)))

        score = (
            self.weights.w_extraction * c_ext
            + self.weights.w_res_source * c_src
            + self.weights.w_res_target * c_tgt
            + self.weights.w_ontology_prior * c_ont
        )
        return round(min(1.0, max(0.0, score)), 4)

    def compute_node_score(
        self,
        extraction_conf: float = 1.0,
        resolution_conf: float | None = None,
        is_canonical: bool = False,
    ) -> float:
        """Calculate composite node confidence score."""
        c_ext = max(0.0, min(1.0, float(extraction_conf)))
        if resolution_conf is not None:
            c_res = max(0.0, min(1.0, float(resolution_conf)))
        elif is_canonical:
            c_res = 1.0
        else:
            c_res = 0.5  # Neutral fallback for un-resolved entities

        # 50% extraction fidelity + 50% ontology resolution confidence
        score = 0.5 * c_ext + 0.5 * c_res
        return round(min(1.0, max(0.0, score)), 4)

    def score_node(self, node: GraphNode) -> GraphNode:
        """Score a single GraphNode and update its confidence attributes."""
        if node.label.lower() == "patient":
            node.confidence_score = 1.0
            node.confidence_level = "HIGH"
            node.review_status = "AUTO_APPROVED"
            return node

        res_conf = node.resolution_confidence
        is_canon = bool(node.canonical_id)
        score = self.compute_node_score(
            extraction_conf=1.0,
            resolution_conf=res_conf,
            is_canonical=is_canon,
        )
        level, status = self.classify_tier(score)
        node.confidence_score = score
        node.confidence_level = level
        node.review_status = status
        return node

    def score_edge(
        self,
        edge: GraphEdge,
        node_map: dict[str, GraphNode],
    ) -> GraphEdge:
        """Score a single GraphEdge using source/target resolution and ontology prior."""
        src_node = node_map.get(edge.source_id)
        tgt_node = node_map.get(edge.target_id)

        # Patient node resolution default is 1.0
        if src_node and src_node.label.lower() == "patient":
            src_conf = 1.0
        elif src_node and src_node.resolution_confidence is not None:
            src_conf = src_node.resolution_confidence
        elif src_node and src_node.canonical_id:
            src_conf = 1.0
        else:
            src_conf = 0.4

        if tgt_node and tgt_node.label.lower() == "patient":
            tgt_conf = 1.0
        elif tgt_node and tgt_node.resolution_confidence is not None:
            tgt_conf = tgt_node.resolution_confidence
        elif tgt_node and tgt_node.canonical_id:
            tgt_conf = 1.0
        else:
            tgt_conf = 0.4

        clean_rel = edge.relation_type.strip().upper()
        ont_prior = KNOWN_RELATION_PRIORS.get(clean_rel, 0.4)

        score = self.compute_edge_score(
            extraction_conf=edge.confidence,
            res_source_conf=src_conf,
            res_target_conf=tgt_conf,
            ontology_prior=ont_prior,
        )
        level, status = self.classify_tier(score)
        edge.confidence_score = score
        edge.confidence_level = level
        edge.review_status = status
        return edge

    def score_document(self, doc: GraphIRDocument) -> GraphIRDocument:
        """Score all nodes and edges in GraphIRDocument, attaching summary metadata."""
        node_map: dict[str, GraphNode] = {n.id: n for n in doc.nodes}

        for node in doc.nodes:
            self.score_node(node)

        for edge in doc.edges:
            self.score_edge(edge, node_map)

        node_scores = [n.confidence_score for n in doc.nodes]
        edge_scores = [e.confidence_score for e in doc.edges]
        all_scores = node_scores + edge_scores
        mean_score = (sum(all_scores) / len(all_scores)) if all_scores else 1.0

        low_nodes = [n for n in doc.nodes if n.confidence_level == "LOW"]
        low_edges = [e for e in doc.edges if e.confidence_level == "LOW"]
        medium_nodes = [n for n in doc.nodes if n.confidence_level == "MEDIUM"]
        medium_edges = [e for e in doc.edges if e.confidence_level == "MEDIUM"]
        high_nodes = [n for n in doc.nodes if n.confidence_level == "HIGH"]
        high_edges = [e for e in doc.edges if e.confidence_level == "HIGH"]

        doc.metadata["confidence_summary"] = {
            "mean_confidence": round(mean_score, 4),
            "high_count": len(high_nodes) + len(high_edges),
            "medium_count": len(medium_nodes) + len(medium_edges),
            "low_count": len(low_nodes) + len(low_edges),
            "quarantine_required": bool(low_nodes or low_edges),
        }

        return doc
