"""Unit tests for EndToEndPipeline coordination."""

from unittest.mock import MagicMock

import pytest

from medtext2kg.pipeline.e2e import EndToEndPipeline, MockStudentEngine


def test_pipeline_preprocess_empty_text():
    pipeline = EndToEndPipeline()
    with pytest.raises(ValueError, match="cannot be empty"):
        pipeline.process_text("   \n\t  ")


def test_pipeline_with_mock_engine():
    pipeline = EndToEndPipeline(student_model=MockStudentEngine())
    text = "Patient 1 presents with asthma and takes albuterol for wheezing."
    doc = pipeline.process_text(text, document_id="doc-test-mock", ingest=False)

    assert doc.document_id == "doc-test-mock"
    assert len(doc.nodes) >= 2
    assert len(doc.edges) >= 1

    node_ids = {n.id for n in doc.nodes}
    assert "patient:patient_1" in node_ids
    assert "disease:asthma" in node_ids
    assert "drug:albuterol" in node_ids

    # Validation report should be attached
    assert "validation_report" in doc.metadata
    assert doc.metadata["validation_report"]["is_valid"] is True


def test_pipeline_with_retriever_and_sink_mocks():
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = "Retrieved ontology context: Asthma TREATS Albuterol"

    mock_sink = MagicMock()
    mock_sink.ingest_document.return_value = {"status": "success", "nodes_ingested": 3}

    pipeline = EndToEndPipeline(
        retriever=mock_retriever,
        student_model=MockStudentEngine(),
        neo4j_sink=mock_sink,
    )

    doc = pipeline.process_text("Patient with asthma taking albuterol.", ingest=True)

    mock_retriever.retrieve.assert_called_once()
    mock_sink.ingest_document.assert_called_once()
    assert doc.metadata.get("neo4j_ingestion") == {"status": "success", "nodes_ingested": 3}


def test_pipeline_entity_resolution_integration():
    pipeline = EndToEndPipeline(student_model=MockStudentEngine())
    text = "Patient presented with intense cephalalgia and high fever."
    doc = pipeline.process_text(text, document_id="doc-resolution-1", ingest=False)

    symptom_nodes = [n for n in doc.nodes if n.label == "Symptom"]
    assert len(symptom_nodes) >= 1

    headache_node = next(
        (n for n in symptom_nodes if "headache" in n.id or n.canonical_id == "SNOMED:25064002"),
        None,
    )
    assert headache_node is not None
    assert headache_node.canonical_id == "SNOMED:25064002"
    assert headache_node.name == "Headache"
    assert headache_node.raw_mention == "cephalalgia"
    assert headache_node.resolution_confidence >= 0.95


def test_retrieval_failure_does_not_continue_to_inference():
    retriever = MagicMock()
    retriever.retrieve.side_effect = RuntimeError("Retrieval unavailable")
    engine = MagicMock()
    sink = MagicMock()
    pipeline = EndToEndPipeline(retriever=retriever, student_model=engine, neo4j_sink=sink)
    with pytest.raises(RuntimeError, match="Retrieval unavailable"):
        pipeline.process_text("Asthma.", tenant_id="isolated-tenant")
    engine.predict.assert_not_called()
    sink.ingest_document.assert_not_called()


def test_engine_type_error_is_not_retried_without_context():
    engine = MagicMock()
    engine.predict.side_effect = TypeError("Internal inference error")
    sink = MagicMock()
    pipeline = EndToEndPipeline(student_model=engine, neo4j_sink=sink)
    with pytest.raises(TypeError, match="Internal inference error"):
        pipeline.process_text("Asthma.", tenant_id="isolated-tenant")
    engine.predict.assert_called_once()
    sink.ingest_document.assert_not_called()


def test_ingestion_error_audit_excludes_raw_error_and_uses_tenant(tmp_path, caplog):
    from medtext2kg.audit.audit_trail import AuditLogger

    secret = "Synthetic patient identifier 000-11-2222"
    sink = MagicMock()
    sink.ingest_document.side_effect = RuntimeError(secret)
    audit = AuditLogger(tmp_path / "audit.jsonl")
    pipeline = EndToEndPipeline(
        student_model=MockStudentEngine(), neo4j_sink=sink, audit_logger=audit
    )
    with pytest.raises(RuntimeError):
        pipeline.process_text("Asthma.", document_id="error-boundary", tenant_id="isolated-tenant")
    entry = audit.get_logs(tenant_id="isolated-tenant")[0]
    assert entry.status == "FAILURE"
    assert entry.details == {"error_code": "NEO4J_UNAVAILABLE", "stage": "neo4j_ingestion"}
    assert secret not in audit.log_path.read_text()
    assert secret not in caplog.text
