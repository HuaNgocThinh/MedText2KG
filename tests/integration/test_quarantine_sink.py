"""Integration tests for Neo4jSink quarantine storage and HITL approval (R4-04)."""

import pytest

from medtext2kg.config import get_settings
from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.safety.audit import AuditLogger
from medtext2kg.storage.neo4j_sink import Neo4jSink


@pytest.fixture(scope="module")
def live_sink():
    settings = get_settings()
    pw = (
        settings.neo4j_password.get_secret_value()
        if settings.neo4j_password
        else "MedText2KG@2026"
    )
    sink = Neo4jSink(
        uri=settings.neo4j_uri,
        user=settings.neo4j_username,
        password=pw,
    )
    sink.init_constraints()
    sink.init_indexes()
    sink.init_quarantine_constraints()
    yield sink
    sink.close()


def cleanup_quarantine_test_nodes(sink: Neo4jSink):
    with sink.driver.session(database=sink.database) as session:
        session.run(
            "MATCH (n) WHERE n.id STARTS WITH 'test-quarantine-' DETACH DELETE n"
        ).consume()
        session.run(
            "MATCH (d:Document) WHERE d.id STARTS WITH 'doc-quarantine-' DETACH DELETE d"
        ).consume()


def test_main_graph_vs_quarantine_graph_isolation(live_sink: Neo4jSink):
    cleanup_quarantine_test_nodes(live_sink)

    # 1. Approved Document (High confidence)
    approved_doc = GraphIRDocument(
        document_id="doc-quarantine-approved",
        raw_text="Patient has confirmed pneumonia.",
        nodes=[
            GraphNode(
                id="test-quarantine-patient-1",
                label="Patient",
                name="Patient 1",
                confidence_level="HIGH",
                review_status="AUTO_APPROVED",
            ),
            GraphNode(
                id="test-quarantine-disease-pneumonia",
                label="Disease",
                name="Pneumonia",
                canonical_id="SNOMED:233604007",
                resolution_confidence=1.0,
                confidence_level="HIGH",
                review_status="AUTO_APPROVED",
            ),
        ],
        edges=[
            GraphEdge(
                source_id="test-quarantine-patient-1",
                target_id="test-quarantine-disease-pneumonia",
                relation_type="HAS_DISEASE",
                confidence=0.98,
                confidence_level="HIGH",
                review_status="AUTO_APPROVED",
            )
        ],
    )
    live_sink.ingest_document(approved_doc)

    # 2. Quarantined Document (Low confidence / unverified)
    quarantined_doc = GraphIRDocument(
        document_id="doc-quarantine-suspect",
        raw_text="Patient might possibly have suspicious unknown symptom.",
        nodes=[
            GraphNode(
                id="test-quarantine-patient-2",
                label="Patient",
                name="Patient 2",
                confidence_level="HIGH",
                review_status="AUTO_APPROVED",
            ),
            GraphNode(
                id="test-quarantine-symptom-dubious",
                label="Symptom",
                name="Dubious Sensation",
                canonical_id=None,
                resolution_confidence=0.0,
                confidence_level="LOW",
                review_status="NEEDS_REVIEW",
            ),
        ],
        edges=[
            GraphEdge(
                source_id="test-quarantine-patient-2",
                target_id="test-quarantine-symptom-dubious",
                relation_type="HAS_SYMPTOM",
                confidence=0.45,
                confidence_level="LOW",
                review_status="NEEDS_REVIEW",
            )
        ],
    )
    live_sink.ingest_document(quarantined_doc)

    # Verification on Neo4j
    with live_sink.driver.session(database=live_sink.database) as session:
        # Approved entity exists as :Entity (keyed by canonical_id)
        app_res = session.run(
            "MATCH (e:Entity {id: 'SNOMED:233604007'}) RETURN count(e) AS cnt"
        ).single()
        assert app_res["cnt"] == 1

        # Quarantined entity DOES NOT exist as :Entity (Main Graph is completely clean!)
        leak_res = session.run(
            "MATCH (e:Entity {id: 'test-quarantine-symptom-dubious'}) RETURN count(e) AS cnt"
        ).single()
        assert leak_res["cnt"] == 0

        # Quarantined entity exists strictly as :QuarantineEntity
        q_res = session.run(
            "MATCH (q:QuarantineEntity {id: 'test-quarantine-symptom-dubious'}) "
            "RETURN count(q) AS cnt"
        ).single()
        assert q_res["cnt"] == 1

        # Quarantined relation exists as :QUARANTINED_RELATION
        q_rel = session.run(
            "MATCH ()-[r:QUARANTINED_RELATION]->() "
            "WHERE r.original_type = 'HAS_SYMPTOM' RETURN count(r) AS cnt"
        ).single()
        assert q_rel["cnt"] >= 1


def test_approve_quarantined_record_promotes_to_main_graph(live_sink: Neo4jSink, tmp_path):
    audit_log = tmp_path / "test_hitl_audit.jsonl"
    audit_logger = AuditLogger(log_path=audit_log)

    target_id = "test-quarantine-symptom-dubious"

    # Promote quarantined entity via HITL review
    promoted = live_sink.approve_quarantined_record(
        record_id=target_id,
        reviewer_id="DR_HA_PHUC",
        audit_logger=audit_logger,
    )
    assert promoted is True

    with live_sink.driver.session(database=live_sink.database) as session:
        # It is no longer in Quarantine
        q_check = session.run(
            "MATCH (q:QuarantineEntity {id: $id}) RETURN count(q) AS cnt",
            id=target_id,
        ).single()
        assert q_check["cnt"] == 0

        # It is now accessible in Main Graph as :Entity
        main_check = session.run(
            "MATCH (e:Entity {id: $id}) "
            "RETURN e.review_status AS status, e.reviewed_by AS reviewer",
            id=target_id,
        ).single()
        assert main_check is not None
        assert main_check["status"] == "MANUAL_APPROVED"
        assert main_check["reviewer"] == "DR_HA_PHUC"

    # Audit log entry must be present
    records = audit_logger.get_records(action="MANUAL_APPROVED")
    assert len(records) == 1
    assert records[0].actor == "DR_HA_PHUC"
    assert records[0].document_id == target_id
