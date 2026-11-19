"""Live, tenant-isolated quarantine ingestion and adjudication contracts."""

import pytest

from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.quarantine.adjudicator import IdentityConflictError, QuarantineAdjudicator


@pytest.fixture
def live_sink(r5_live):
    tenant, sink, _, audit = r5_live
    approved = GraphIRDocument(
        document_id="doc-quarantine-approved",
        raw_text="Patient has confirmed pneumonia.",
        nodes=[
            GraphNode(id="patient-1", label="Patient", name="Patient 1"),
            GraphNode(
                id="disease-pneumonia",
                label="Disease",
                name="Pneumonia",
                canonical_id="SNOMED:233604007",
                resolution_confidence=1.0,
            ),
        ],
        edges=[
            GraphEdge(
                source_id="patient-1",
                target_id="disease-pneumonia",
                relation_type="HAS_DISEASE",
                confidence=0.98,
            )
        ],
    )
    quarantined = GraphIRDocument(
        document_id="doc-quarantine-suspect",
        raw_text="Patient might possibly have an unknown symptom.",
        nodes=[
            GraphNode(id="patient-2", label="Patient", name="Patient 2"),
            GraphNode(
                id="symptom-dubious",
                label="Symptom",
                name="Dubious Sensation",
                confidence_score=0.45,
                confidence_level="LOW",
                review_status="NEEDS_REVIEW",
            ),
        ],
        edges=[
            GraphEdge(
                source_id="patient-2",
                target_id="symptom-dubious",
                relation_type="HAS_SYMPTOM",
                confidence=0.45,
                confidence_level="LOW",
                review_status="NEEDS_REVIEW",
            )
        ],
    )
    sink.ingest_document(approved, tenant_id=tenant)
    sink.ingest_document(quarantined, tenant_id=tenant)
    return sink, tenant, audit


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("confidence", [None, 0.0, 0.1])
def test_low_or_missing_model_confidence_is_really_quarantined(r5_live, legacy, confidence):
    from medtext2kg.pipeline.e2e import EndToEndPipeline

    tenant, sink, _, audit = r5_live
    node = {
        "id": "disease",
        "label": "Disease",
        "type": "Disease",
        "name": "Asthma",
        "confidence": confidence,
        "confidence_score": 1.0,
        "review_status": "AUTO_APPROVED",
    }

    class ControlledExtractionInput:
        def predict(self, text, *, context=None):
            return {"entities" if legacy else "nodes": [node]}

    doc = EndToEndPipeline(
        student_model=ControlledExtractionInput(), neo4j_sink=sink, audit_logger=audit
    ).process_text(
        "Asthma.",
        document_id="confidence-boundary",
        tenant_id=tenant,
    )
    assert doc.nodes[0].canonical_id == "SNOMED:195967001"
    assert doc.nodes[0].extraction_confidence == (confidence if confidence is not None else 0.0)
    assert doc.nodes[0].review_status == "PENDING_REVIEW"
    listing = QuarantineAdjudicator(sink, audit).list_items(tenant)
    assert listing["total_count"] == 1
    assert listing["items"][0]["confidence_score"] == doc.nodes[0].confidence_score
    with sink.session() as session:
        row = session.run(
            "MATCH (n {tenant_id: $tenant}) WHERE n:Entity OR n:QuarantineEntity "
            "RETURN n:QuarantineEntity AS quarantined, n:Entity AS main, "
            "n.confidence_score AS score",
            tenant=tenant,
        ).single()
    assert row["quarantined"] is True
    assert row["main"] is False
    assert row["score"] < 0.65


def test_main_graph_vs_quarantine_graph_isolation(live_sink):
    sink, tenant, _ = live_sink
    with sink.session() as session:
        assert (
            session.run(
                "MATCH (e:Entity {tenant_id: $tenant, canonical_id: 'SNOMED:233604007'}) "
                "RETURN count(e) AS n",
                tenant=tenant,
            ).single()["n"]
            == 1
        )
        item_id = f"{tenant}:symptom-dubious"
        assert (
            session.run(
                "MATCH (e:Entity {tenant_id: $tenant, id: $id}) RETURN count(e) AS n",
                tenant=tenant,
                id=item_id,
            ).single()["n"]
            == 0
        )
        assert (
            session.run(
                "MATCH (q:QuarantineEntity {tenant_id: $tenant, id: $id}) RETURN count(q) AS n",
                tenant=tenant,
                id=item_id,
            ).single()["n"]
            == 1
        )
        assert (
            session.run(
                "MATCH (s {tenant_id: $tenant})-[r:QUARANTINED_RELATION]->"
                "(t {tenant_id: $tenant}) WHERE r.original_type = 'HAS_SYMPTOM' "
                "RETURN count(r) AS n",
                tenant=tenant,
            ).single()["n"]
            == 1
        )


def test_approve_quarantined_record_promotes_to_main_graph(live_sink):
    sink, tenant, audit = live_sink
    item_id = f"{tenant}:symptom-dubious"
    result = QuarantineAdjudicator(sink, audit).adjudicate(
        item_id=item_id,
        action="APPROVE",
        reviewer_id="reviewer",
        reviewer_role="REVIEWER",
        tenant_id=tenant,
    )
    assert result["status"] == "MANUAL_APPROVED"
    assert result["promoted_edges"] == 1
    with sink.session() as session:
        row = session.run(
            "MATCH (e:Entity {id: $id, tenant_id: $tenant}) "
            "RETURN e.review_status AS status, e.reviewed_by AS reviewer, "
            "e:QuarantineEntity AS pending",
            id=item_id,
            tenant=tenant,
        ).single()
        assert row is not None
        assert row["status"] == "MANUAL_APPROVED"
        assert row["reviewer"] == "reviewer"
        assert row["pending"] is False
        assert (
            session.run(
                "MATCH (:Entity {tenant_id: $tenant})-[:HAS_SYMPTOM]->"
                "(:Entity {id: $id, tenant_id: $tenant}) RETURN count(*) AS n",
                tenant=tenant,
                id=item_id,
            ).single()["n"]
            == 1
        )
    logs = audit.get_logs(tenant_id=tenant)
    assert len(logs) == 1
    assert logs[0].user_id == "reviewer"
    assert logs[0].resource_id == item_id


def test_approve_collision_is_rejected_without_mutating_either_document(live_sink):
    sink, tenant, audit = live_sink
    canonical_id = "SNOMED:999999999"
    approved_doc = GraphIRDocument(
        document_id="doc-collision-approved",
        raw_text="Synthetic approved hypertension mention.",
        nodes=[
            GraphNode(
                id="approved-disease",
                label="Disease",
                name="Hypertension",
                canonical_id=canonical_id,
            )
        ],
    )
    pending_doc = GraphIRDocument(
        document_id="doc-collision-pending",
        raw_text="Synthetic pending hypertension mention.",
        nodes=[
            GraphNode(
                id="pending-disease",
                label="Disease",
                name="Hypertension variant",
                canonical_id=canonical_id,
                confidence_level="LOW",
                review_status="PENDING_REVIEW",
            )
        ],
    )
    sink.ingest_document(approved_doc, tenant_id=tenant)
    sink.ingest_document(pending_doc, tenant_id=tenant)
    item_id = f"{tenant}:{canonical_id}"

    with pytest.raises(IdentityConflictError):
        QuarantineAdjudicator(sink, audit).adjudicate(
            item_id=item_id,
            action="APPROVE",
            reviewer_id="collision-reviewer",
            reviewer_role="REVIEWER",
            tenant_id=tenant,
        )

    with sink.session() as session:
        documents = session.run(
            "MATCH (d:Document {tenant_id: $tenant}) "
            "WHERE d.id IN ['doc-collision-approved', 'doc-collision-pending'] "
            "RETURN d.id AS id ORDER BY id",
            tenant=tenant,
        ).value("id")
        assert documents == ["doc-collision-approved", "doc-collision-pending"]
        labels = session.run(
            "MATCH (n {id: $item_id, tenant_id: $tenant}) "
            "RETURN n:Entity AS approved, n:QuarantineEntity AS pending, "
            "n.review_status AS status",
            item_id=item_id,
            tenant=tenant,
        ).data()
        assert sorted(labels, key=lambda row: row["approved"]) == [
            {"approved": False, "pending": True, "status": "PENDING_REVIEW"},
            {"approved": True, "pending": False, "status": "AUTO_APPROVED"},
        ]
        assert (
            session.run(
                "MATCH (:Document {id: 'doc-collision-approved', tenant_id: $tenant})"
                "-[:MENTIONS]->(:Entity {id: $item_id, tenant_id: $tenant}) "
                "RETURN count(*) AS count",
                tenant=tenant,
                item_id=item_id,
            ).single()["count"]
            == 1
        )
        assert (
            session.run(
                "MATCH (:Document {id: 'doc-collision-pending', tenant_id: $tenant})"
                "-[:QUARANTINED_MENTIONS]->(:QuarantineEntity {id: $item_id, tenant_id: $tenant}) "
                "RETURN count(*) AS count",
                tenant=tenant,
                item_id=item_id,
            ).single()["count"]
            == 1
        )
        assert (
            session.run(
                "MATCH (r:AdjudicationRecord {item_id: $item_id, tenant_id: $tenant}) "
                "RETURN count(r) AS count",
                tenant=tenant,
                item_id=item_id,
            ).single()["count"]
            == 0
        )


@pytest.mark.parametrize("method_name", ["approve_quarantined_record", "reject_quarantined_record"])
@pytest.mark.parametrize("tenant_value", [None, "", "ALL", "system"])
def test_legacy_review_requires_concrete_tenant(live_sink, method_name, tenant_value):
    from medtext2kg.quarantine.adjudicator import TenantRequiredError

    sink, tenant, audit = live_sink
    method = getattr(sink, method_name)
    with pytest.raises(TenantRequiredError):
        method(f"{tenant}:symptom-dubious", "reviewer", audit_logger=audit, tenant_id=tenant_value)
    assert (
        QuarantineAdjudicator(sink, audit).get_item(f"{tenant}:symptom-dubious", tenant)["status"]
        == "PENDING_REVIEW"
    )


@pytest.mark.parametrize("method_name", ["approve_quarantined_record", "reject_quarantined_record"])
def test_legacy_review_rejects_foreign_tenant_and_repeat(live_sink, r5_other_live, method_name):
    from medtext2kg.quarantine.adjudicator import AlreadyAdjudicatedError, ItemNotFoundError

    sink, tenant, audit = live_sink
    item_id = f"{tenant}:symptom-dubious"
    method = getattr(sink, method_name)
    with pytest.raises(ItemNotFoundError):
        method(item_id, "reviewer", audit_logger=audit, tenant_id=r5_other_live[0])
    assert method(item_id, "reviewer", audit_logger=audit, tenant_id=tenant) is True
    with pytest.raises(AlreadyAdjudicatedError):
        method(item_id, "reviewer", audit_logger=audit, tenant_id=tenant)
    with sink.session() as session:
        row = session.run(
            "MATCH (q {id: $id, tenant_id: $tenant}) "
            "OPTIONAL MATCH (p:Entity)-[r:HAS_SYMPTOM]->(q) "
            "RETURN q.review_status AS status, q:QuarantineEntity AS pending, count(r) AS edges",
            id=item_id,
            tenant=tenant,
        ).single()
    approved = method_name == "approve_quarantined_record"
    assert row["status"] == ("MANUAL_APPROVED" if approved else "ADJUDICATED_REJECTED")
    assert row["pending"] is not approved
    assert row["edges"] == (1 if approved else 0)
    history = QuarantineAdjudicator(sink, audit).list_history(tenant)
    assert history["total_count"] == 1


def test_legacy_rejection_audit_excludes_full_rationale(live_sink):
    sink, tenant, audit = live_sink
    rationale = "Synthetic patient identifier 000-11-2222"
    assert (
        sink.reject_quarantined_record(
            f"{tenant}:symptom-dubious",
            "reviewer",
            reason=rationale,
            audit_logger=audit,
            tenant_id=tenant,
        )
        is True
    )
    log = audit.get_logs(tenant_id=tenant)[0]
    assert log.action == "HITL_REJECT"
    assert log.details["rationale_len"] == len(rationale)
    assert log.details["rationale_sha256"]
    assert rationale not in audit.log_path.read_text()


def test_legacy_listing_deduplicates_paginates_past_100_and_scopes_header(r5_live, r5_other_live):
    from fastapi.testclient import TestClient

    from medtext2kg.api.main import app
    from medtext2kg.auth.jwt_validator import get_jwt_validator
    from medtext2kg.auth.models import AuthenticatedUser, UserRole

    tenant, sink, _, _ = r5_live
    other = r5_other_live[0]
    with sink.session() as session:
        session.run(
            "CREATE (d:Document {id: 'list-doc-a', tenant_id: $tenant}), "
            "(d2:Document {id: 'list-doc-b', tenant_id: $tenant}) "
            "WITH d, d2 UNWIND range(0, 120) AS i "
            "CREATE (q:QuarantineEntity {id: 'list-item-' + toString(i), tenant_id: $tenant, "
            "created_at: '2026-11-16T00:00:00Z', review_status: 'PENDING'}) "
            "CREATE (d)-[:QUARANTINED_MENTIONS {tenant_id: $tenant}]->(q) "
            "CREATE (d2)-[:QUARANTINED_MENTIONS {tenant_id: $tenant}]->(q)",
            tenant=tenant,
        ).consume()
        session.run(
            "CREATE (:QuarantineEntity {id: 'other-item', tenant_id: $other, "
            "review_status: 'PENDING_REVIEW'})",
            other=other,
        ).consume()
    validator = get_jwt_validator()
    token = validator.create_access_token(
        AuthenticatedUser(
            user_id="list-reviewer",
            username="list-reviewer",
            roles=[UserRole.REVIEWER],
            tenant_id=tenant,
        )
    )
    admin = validator.create_access_token(
        AuthenticatedUser(
            user_id="list-admin",
            username="list-admin",
            roles=[UserRole.SYSTEM_ADMIN],
            tenant_id="system",
        )
    )
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token}", "X-Tenant-ID": tenant}
    seen = []
    for offset, size in [(0, 100), (100, 21)]:
        response = client.get(
            f"/api/v1/quarantine/records?limit=100&offset={offset}",
            headers=headers,
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["total_records"] == 121
        assert len(data["records"]) == size
        seen.extend(item["record_id"] for item in data["records"])
    assert len(set(seen)) == 121
    forbidden = client.get(
        "/api/v1/quarantine/records",
        headers={**headers, "X-Tenant-ID": other},
    )
    assert forbidden.status_code == 403
    selected = client.get(
        "/api/v1/quarantine/records",
        headers={"Authorization": f"Bearer {admin}", "X-Tenant-ID": other},
    )
    assert selected.status_code == 200, selected.text
    assert selected.json()["total_records"] == 1
    assert selected.json()["records"][0]["record_id"] == "other-item"
