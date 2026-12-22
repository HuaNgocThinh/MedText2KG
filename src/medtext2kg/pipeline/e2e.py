"""End-to-End Medical Knowledge Graph Pipeline (R4-01).

Coordinates:
Raw Clinical Text
  -> Preprocessing & Chunking
  -> FAISS Ontology Retrieval
  -> Student Model C Engine
  -> GraphIR Transformation
  -> Schema & Ontology Validation
  -> Neo4j Knowledge Graph Ingestion
"""

from __future__ import annotations

import logging
import re
from typing import Any, Protocol
from uuid import uuid4

from medtext2kg.benchmark.profiler import LatencyTracker
from medtext2kg.graphir.models import (
    GraphIRDocument,
    normalize_node_id,
)
from medtext2kg.pipeline.engine_factory import get_shared_student_model
from medtext2kg.resolution.entity_resolver import EntityResolver
from medtext2kg.safety.audit import AuditLogger
from medtext2kg.safety.confidence import ConfidenceScorer
from medtext2kg.safety.deid import ClinicalDeidentifier
from medtext2kg.storage.neo4j_sink import Neo4jSink
from medtext2kg.validator.schema_validator import SchemaValidator

logger = logging.getLogger(__name__)


class StudentModelEngine(Protocol):
    """Protocol for student inference models."""

    def predict(self, text: str, *, context: Any = None) -> dict[str, Any] | Any: ...


class OntologyRetrieverProtocol(Protocol):
    """Protocol for FAISS or semantic ontology retrievers."""

    def retrieve(self, query: str, *, top_k: int = 5) -> Any: ...


class MockStudentEngine:
    """Deterministic fallback and testing extraction engine.

    Parses common medical entities and relations from clinical statements
    without requiring external GPU weights or network calls.
    """

    def predict(self, text: str, *, context: Any = None) -> dict[str, Any]:
        lower = text.lower()
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        patient_id = "patient:patient_1"
        nodes.append(
            {
                "id": patient_id,
                "label": "Patient",
                "name": "Patient 1",
                "confidence": 1.0,
                "properties": {"provenance": "clinical_encounter"},
            }
        )

        # Common clinical disease patterns (English)
        diseases = [
            ("bronchitis", "Bronchitis"),
            ("flu", "Flu"),
            ("influenza", "Flu"),
            ("common cold", "Cold"),
            ("cold", "Cold"),
            ("pneumonia", "Pneumonia"),
            ("healthy", "Healthy"),
            ("type 2 diabetes", "Type 2 Diabetes Mellitus"),
            ("diabetes", "Diabetes Mellitus"),
            ("essential hypertension", "Essential Hypertension"),
            ("hypertension", "Essential Hypertension"),
            ("bronchial asthma", "Bronchial Asthma"),
            ("asthma", "Bronchial Asthma"),
            ("copd", "Chronic Obstructive Pulmonary Disease"),
            ("heart failure", "Congestive Heart Failure"),
            ("congestive heart failure", "Congestive Heart Failure"),
            ("covid-19", "COVID-19"),
            ("gerd", "Gastroesophageal Reflux Disease"),
            ("gastritis", "Gastritis"),
        ]
        found_diseases: list[str] = []
        for term, formal_name in diseases:
            if term in lower:
                d_id = normalize_node_id("Disease", term)
                if d_id not in [n["id"] for n in nodes]:
                    nodes.append(
                        {
                            "id": d_id,
                            "label": "Disease",
                            "name": formal_name,
                            "confidence": 0.98,
                            "properties": {"concept_name": formal_name},
                            "provenance_span": term,
                        }
                    )
                    edges.append(
                        {
                            "source_id": patient_id,
                            "target_id": d_id,
                            "relation_type": "HAS_DISEASE",
                            "confidence": 0.98,
                        }
                    )
                    found_diseases.append(d_id)

        # Common clinical symptoms (English)
        symptoms = [
            ("fatigue", "Fatigue"),
            ("tiredness", "Fatigue"),
            ("sore throat", "Sore throat"),
            ("pharyngitis", "Sore throat"),
            ("fever", "Fever"),
            ("pyrexia", "Fever"),
            ("cough", "Cough"),
            ("coughing", "Cough"),
            ("headache", "Headache"),
            ("cephalalgia", "Headache"),
            ("cranial pain", "Headache"),
            ("body ache", "Body ache"),
            ("myalgia", "Body ache"),
            ("runny nose", "Runny nose"),
            ("rhinorrhea", "Runny nose"),
            ("shortness of breath", "Shortness of breath"),
            ("dyspnea", "Shortness of breath"),
            ("chest pain", "Chest Pain"),
            ("dizziness", "Dizziness"),
            ("nausea", "Nausea"),
            ("vomiting", "Vomiting"),
        ]
        for term, formal_name in symptoms:
            if term in lower:
                s_id = normalize_node_id("Symptom", term)
                if s_id not in [n["id"] for n in nodes]:
                    nodes.append(
                        {
                            "id": s_id,
                            "label": "Symptom",
                            "name": formal_name,
                            "confidence": 0.95,
                            "properties": {},
                            "provenance_span": term,
                        }
                    )
                    edges.append(
                        {
                            "source_id": patient_id,
                            "target_id": s_id,
                            "relation_type": "HAS_SYMPTOM",
                            "confidence": 0.95,
                        }
                    )

        # Common drugs (English and Vietnamese)
        drugs = [
            ("metformin", "Metformin"),
            ("lisinopril", "Lisinopril"),
            ("amlodipine", "Amlodipine"),
            ("aspirin", "Aspirin"),
            ("albuterol", "Albuterol"),
            ("atorvastatin", "Atorvastatin"),
            ("insulin", "Insulin"),
            ("paracetamol", "Paracetamol"),
            ("panadol", "Paracetamol"),
        ]
        for term, formal_name in drugs:
            if term in lower:
                dr_id = normalize_node_id("Drug", term)
                if dr_id not in [n["id"] for n in nodes]:
                    nodes.append(
                        {
                            "id": dr_id,
                            "label": "Drug",
                            "name": formal_name,
                            "confidence": 0.96,
                            "properties": {},
                            "provenance_span": term,
                        }
                    )
                    edges.append(
                        {
                            "source_id": patient_id,
                            "target_id": dr_id,
                            "relation_type": "TAKES",
                            "confidence": 0.96,
                        }
                    )
                    # If patient has a found disease, link TREATS
                    if found_diseases:
                        edges.append(
                            {
                                "source_id": dr_id,
                                "target_id": found_diseases[0],
                                "relation_type": "TREATS",
                                "confidence": 0.92,
                            }
                        )

        # Common tests
        tests = [
            ("ecg", "Electrocardiogram"),
            ("ekg", "Electrocardiogram"),
            ("chest x-ray", "Chest X-Ray"),
            ("x-ray", "Radiography"),
            ("hba1c", "Hemoglobin A1c"),
            ("blood culture", "Blood Culture"),
        ]
        for term, formal_name in tests:
            if term in lower:
                t_id = normalize_node_id("Test", term)
                if t_id not in [n["id"] for n in nodes]:
                    nodes.append(
                        {
                            "id": t_id,
                            "label": "Test",
                            "name": formal_name,
                            "confidence": 0.94,
                            "properties": {},
                            "provenance_span": term,
                        }
                    )
                    edges.append(
                        {
                            "source_id": patient_id,
                            "target_id": t_id,
                            "relation_type": "UNDERWENT_TEST",
                            "confidence": 0.94,
                        }
                    )
                    if found_diseases:
                        edges.append(
                            {
                                "source_id": t_id,
                                "target_id": found_diseases[0],
                                "relation_type": "INDICATES",
                                "confidence": 0.88,
                            }
                        )

        return {"nodes": nodes, "edges": edges}


class EndToEndPipeline:
    """Orchestrates text preprocessing, retrieval, inference, validation, and graph storage."""

    def __init__(
        self,
        retriever: OntologyRetrieverProtocol | Any | None = None,
        student_model: StudentModelEngine | Any | None = None,
        validator: SchemaValidator | None = None,
        neo4j_sink: Neo4jSink | None = None,
        entity_resolver: EntityResolver | None = None,
        deidentifier: ClinicalDeidentifier | None = None,
        confidence_scorer: ConfidenceScorer | None = None,
        audit_logger: AuditLogger | None = None,
        latency_tracker: LatencyTracker | None = None,
    ) -> None:
        self.retriever = retriever
        if student_model is None:
            student_model, _engine_mode = get_shared_student_model()
        self.student_model = student_model
        self.validator = validator or SchemaValidator()
        self.neo4j_sink = neo4j_sink
        self.entity_resolver = entity_resolver or EntityResolver()
        self.deidentifier = deidentifier or ClinicalDeidentifier()
        self.confidence_scorer = confidence_scorer or ConfidenceScorer()
        self.audit_logger = audit_logger
        self.latency_tracker = latency_tracker

    def preprocess_text(self, text: str) -> str:
        """Clean clinical text and normalize whitespace."""
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            raise ValueError("Input clinical text cannot be empty or blank")
        return cleaned

    def _resolve_raw_output(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Resolve all entities in raw student dictionary payload before GraphIR creation."""
        target = (
            payload.get("graph", payload) if isinstance(payload.get("graph"), dict) else payload
        )
        if "nodes" in target and isinstance(target["nodes"], list):
            for node in target["nodes"]:
                if isinstance(node, dict):
                    mention = (
                        node.get("provenance_span") or node.get("name") or node.get("id") or ""
                    )
                    resolved = self.entity_resolver.resolve(
                        mention,
                        context_label=node.get("label"),
                    )
                    if resolved.is_resolved:
                        node["canonical_id"] = resolved.canonical_id
                        node["name"] = resolved.preferred_label
                        node["raw_mention"] = mention
                        node["resolution_confidence"] = resolved.resolution_confidence
                    else:
                        node["canonical_id"] = None
                        node["raw_mention"] = mention
                        node["resolution_confidence"] = 0.0

        elif "entities" in target and isinstance(target["entities"], list):
            for ent in target["entities"]:
                if isinstance(ent, dict):
                    mention = (
                        ent.get("surface_form")
                        or ent.get("name")
                        or ent.get("canonical_name")
                        or ent.get("id")
                        or ""
                    )
                    resolved = self.entity_resolver.resolve(
                        mention,
                        context_label=ent.get("type") or ent.get("label"),
                    )
                    if resolved.is_resolved:
                        ent["canonical_id"] = resolved.canonical_id
                        ent["name"] = resolved.preferred_label
                        ent["canonical_name"] = resolved.preferred_label
                        ent["raw_mention"] = mention
                        ent["resolution_confidence"] = resolved.resolution_confidence
                    else:
                        ent["canonical_id"] = None
                        ent["raw_mention"] = mention
                        ent["resolution_confidence"] = 0.0

        return payload

    def _resolve_document_nodes(self, doc: GraphIRDocument) -> GraphIRDocument:
        """Resolve any un-resolved nodes within an existing GraphIRDocument."""
        for node in doc.nodes:
            if not node.canonical_id:
                mention = node.raw_mention or node.provenance_span or node.name
                resolved = self.entity_resolver.resolve(
                    mention,
                    context_label=node.label,
                )
                if resolved.is_resolved:
                    node.canonical_id = resolved.canonical_id
                    node.name = resolved.preferred_label
                    node.raw_mention = mention
                    node.resolution_confidence = resolved.resolution_confidence
                else:
                    node.raw_mention = mention
                    node.resolution_confidence = 0.0
        return doc

    def process_text(
        self,
        text: str,
        document_id: str | None = None,
        *,
        tenant_id: str | None = None,
        ingest: bool = True,
    ) -> GraphIRDocument:
        """Run the end-to-end pipeline on clinical text.

        1. Preprocessing & chunking.
        2. Query FAISS Ontology Index if retriever is attached.
        3. Infer graph representation using Student Model C.
        4. Resolve entities against multi-specialty ontology & build GraphIRDocument.
        5. Validate against medical ontology catalog with fail-closed dead-letter handling.
        6. Ingest into Neo4j Knowledge Graph with unique constraints and MERGE idempotency.
        """
        # Step 1: PII De-identification & Preprocessing
        if self.latency_tracker is not None:
            with self.latency_tracker.measure_stage("t_deid"):
                deid_text, deid_stats = self.deidentifier.sanitize(text)
                clean_text = self.preprocess_text(deid_text)
        else:
            deid_text, deid_stats = self.deidentifier.sanitize(text)
            clean_text = self.preprocess_text(deid_text)

        doc_id = document_id or f"doc-{uuid4().hex[:12]}"

        # Step 2: Retrieval
        context = None

        def _execute_retrieval() -> Any:
            if self.retriever is None:
                return None
            if hasattr(self.retriever, "retrieve"):
                return self.retriever.retrieve(clean_text)
            if hasattr(self.retriever, "get_context"):
                return self.retriever.get_context(clean_text)
            raise TypeError("Unsupported ontology retriever protocol")

        if self.latency_tracker is not None:
            with self.latency_tracker.measure_stage("t_retrieval"):
                context = _execute_retrieval()
        else:
            context = _execute_retrieval()

        # Step 3: Model Inference
        def _execute_inference() -> Any:
            if hasattr(self.student_model, "predict"):
                return self.student_model.predict(clean_text, context=context)
            if callable(self.student_model):
                return self.student_model(clean_text, context=context)
            raise TypeError("Unsupported student model protocol")

        if self.latency_tracker is not None:
            with self.latency_tracker.measure_stage("t_inference"):
                raw_output = _execute_inference()
        else:
            raw_output = _execute_inference()

        # Step 4, 5, 6: Entity Resolution, Validation, & Confidence Scoring
        def _execute_resolution() -> GraphIRDocument:
            if isinstance(raw_output, GraphIRDocument):
                r_doc = self._resolve_document_nodes(raw_output)
            elif hasattr(raw_output, "model_dump"):
                payload = self._resolve_raw_output(raw_output.model_dump())
                r_doc = GraphIRDocument.from_model_output(
                    payload,
                    raw_text=clean_text,
                    document_id=doc_id,
                )
            elif isinstance(raw_output, dict):
                payload = self._resolve_raw_output(dict(raw_output))
                r_doc = GraphIRDocument.from_model_output(
                    payload,
                    raw_text=clean_text,
                    document_id=doc_id,
                )
            else:
                raise ValueError(f"Unexpected student model output type: {type(raw_output)}")

            # Calculate exact character provenance offsets in clean_text
            lower_clean = clean_text.lower()
            node_map = {n.id: n for n in r_doc.nodes}
            for node in r_doc.nodes:
                mention = node.raw_mention or node.provenance_span or node.name
                if mention:
                    idx = lower_clean.find(mention.lower())
                    if idx != -1:
                        node.provenance_offsets = (idx, idx + len(mention))

            for edge in r_doc.edges:
                src_n = node_map.get(edge.source_id)
                tgt_n = node_map.get(edge.target_id)
                if src_n and tgt_n and src_n.provenance_offsets and tgt_n.provenance_offsets:
                    edge.provenance_offsets = (
                        min(src_n.provenance_offsets[0], tgt_n.provenance_offsets[0]),
                        max(src_n.provenance_offsets[1], tgt_n.provenance_offsets[1]),
                    )

            # Schema Validation & Dead-Letter Isolation
            v_doc, report = self.validator.validate_document(r_doc)
            v_doc.metadata["validation_report"] = report.to_dict()
            v_doc.metadata["deid_stats"] = deid_stats

            # Multi-dimensional Confidence Scoring
            return self.confidence_scorer.score_document(v_doc)

        if self.latency_tracker is not None:
            with self.latency_tracker.measure_stage("t_resolution"):
                scored_doc = _execute_resolution()
        else:
            scored_doc = _execute_resolution()

        effective_tenant = tenant_id or scored_doc.metadata.get("tenant_id") or "default_tenant"
        scored_doc.metadata["tenant_id"] = effective_tenant

        quarantine_needed = scored_doc.metadata.get("confidence_summary", {}).get(
            "quarantine_required", False
        )

        # Step 7: Neo4j Knowledge Graph Ingestion (Main vs Quarantine)
        if ingest and self.neo4j_sink is not None:
            try:
                if self.latency_tracker is not None:
                    with self.latency_tracker.measure_stage("t_neo4j_sink"):
                        ingest_res = self.neo4j_sink.ingest_document(scored_doc)
                else:
                    ingest_res = self.neo4j_sink.ingest_document(scored_doc)
                scored_doc.metadata["neo4j_ingestion"] = ingest_res
                logger.info("Successfully ingested document %s into Neo4j", doc_id)
            except Exception:
                logger.error("Neo4j ingestion failed")
                scored_doc.metadata["neo4j_ingestion_error"] = "NEO4J_UNAVAILABLE"
                if self.audit_logger is not None:
                    self.audit_logger.log(
                        document_id=doc_id,
                        tenant_id=effective_tenant,
                        action="REJECTED",
                        status="FAILURE",
                        details={"error_code": "NEO4J_UNAVAILABLE", "stage": "neo4j_ingestion"},
                    )
                raise

        # Record Audit Trail
        if self.audit_logger is not None:
            audit_action = "QUARANTINED" if quarantine_needed else "INGEST_APPROVED"
            self.audit_logger.log(
                document_id=doc_id,
                tenant_id=effective_tenant,
                action=audit_action,
                details={
                    "quarantine_required": quarantine_needed,
                    "confidence_summary": scored_doc.metadata.get("confidence_summary"),
                    "deid_stats": deid_stats,
                },
            )

        return scored_doc
