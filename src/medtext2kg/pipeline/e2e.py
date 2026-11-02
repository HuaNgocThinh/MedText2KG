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

from medtext2kg.graphir.models import (
    GraphIRDocument,
    normalize_node_id,
)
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
                "properties": {"provenance": "clinical_encounter"},
            }
        )

        # Common clinical disease patterns
        diseases = [
            ("type 2 diabetes", "Type 2 Diabetes Mellitus"),
            ("diabetes", "Diabetes Mellitus"),
            ("hypertension", "Essential Hypertension"),
            ("asthma", "Bronchial Asthma"),
            ("pneumonia", "Pneumonia"),
            ("copd", "Chronic Obstructive Pulmonary Disease"),
            ("heart failure", "Congestive Heart Failure"),
            ("covid-19", "COVID-19"),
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

        # Common symptoms
        symptoms = [
            ("fever", "Fever"),
            ("cough", "Cough"),
            ("shortness of breath", "Dyspnea"),
            ("dyspnea", "Dyspnea"),
            ("chest pain", "Chest Pain"),
            ("headache", "Headache"),
            ("fatigue", "Fatigue"),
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

        # Common drugs
        drugs = [
            ("metformin", "Metformin"),
            ("lisinopril", "Lisinopril"),
            ("amlodipine", "Amlodipine"),
            ("aspirin", "Aspirin"),
            ("albuterol", "Albuterol"),
            ("atorvastatin", "Atorvastatin"),
            ("insulin", "Insulin"),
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
    ) -> None:
        self.retriever = retriever
        self.student_model = student_model or MockStudentEngine()
        self.validator = validator or SchemaValidator()
        self.neo4j_sink = neo4j_sink

    def preprocess_text(self, text: str) -> str:
        """Clean clinical text and normalize whitespace."""
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            raise ValueError("Input clinical text cannot be empty or blank")
        return cleaned

    def process_text(
        self,
        text: str,
        document_id: str | None = None,
        *,
        ingest: bool = True,
    ) -> GraphIRDocument:
        """Run the end-to-end pipeline on clinical text.

        1. Preprocessing & chunking.
        2. Query FAISS Ontology Index if retriever is attached.
        3. Infer graph representation using Student Model C.
        4. Transform to typed GraphIRDocument.
        5. Validate against medical ontology catalog with fail-closed dead-letter handling.
        6. Ingest into Neo4j Knowledge Graph with unique constraints and MERGE idempotency.
        """
        # Step 1: Preprocessing
        clean_text = self.preprocess_text(text)
        doc_id = document_id or f"doc-{uuid4().hex[:12]}"

        # Step 2: Retrieval
        context = None
        if self.retriever is not None:
            try:
                if hasattr(self.retriever, "retrieve"):
                    context = self.retriever.retrieve(clean_text)
                elif hasattr(self.retriever, "get_context"):
                    context = self.retriever.get_context(clean_text)
                logger.info("Retrieved ontology context for doc %s", doc_id)
            except Exception as exc:
                logger.warning("Ontology retrieval failed, continuing without context: %s", exc)

        # Step 3: Model Inference
        raw_output: Any
        try:
            if hasattr(self.student_model, "predict"):
                raw_output = self.student_model.predict(clean_text, context=context)
            elif callable(self.student_model):
                raw_output = self.student_model(clean_text, context=context)
            else:
                raise TypeError(f"Unsupported student model type: {type(self.student_model)}")
        except TypeError:
            # Fallback for models without context keyword argument
            if hasattr(self.student_model, "predict"):
                raw_output = self.student_model.predict(clean_text)
            else:
                raw_output = self.student_model(clean_text)

        # Step 4: GraphIR Transformation
        if isinstance(raw_output, GraphIRDocument):
            raw_doc = raw_output
        elif hasattr(raw_output, "model_dump"):
            raw_doc = GraphIRDocument.from_model_output(
                raw_output.model_dump(),
                raw_text=clean_text,
                document_id=doc_id,
            )
        elif isinstance(raw_output, dict):
            raw_doc = GraphIRDocument.from_model_output(
                raw_output,
                raw_text=clean_text,
                document_id=doc_id,
            )
        else:
            raise ValueError(f"Unexpected student model output type: {type(raw_output)}")

        # Step 5: Schema Validation & Dead-Letter Isolation
        validated_doc, report = self.validator.validate_document(raw_doc)
        validated_doc.metadata["validation_report"] = report.to_dict()

        # Step 6: Neo4j Knowledge Graph Ingestion
        if ingest and self.neo4j_sink is not None:
            try:
                ingest_res = self.neo4j_sink.ingest_document(validated_doc)
                validated_doc.metadata["neo4j_ingestion"] = ingest_res
                logger.info("Successfully ingested document %s into Neo4j", doc_id)
            except Exception as exc:
                logger.error("Failed to ingest document %s into Neo4j: %s", doc_id, exc)
                validated_doc.metadata["neo4j_ingestion_error"] = str(exc)
                raise

        return validated_doc
