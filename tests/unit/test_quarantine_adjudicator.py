"""Adjudication regression checks against a live tenant-isolated graph."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from medtext2kg.quarantine.adjudicator import (
    AlreadyAdjudicatedError,
    InvalidActionError,
    InvalidConceptCodeError,
    ItemNotFoundError,
    QuarantineAdjudicator,
    TenantRequiredError,
)


@pytest.fixture
def adjudicator(r5_live):
    tenant, sink, _, audit = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (d:Document {id: 'document', tenant_id: $tenant, raw_text: $note}), "
            "(p:Entity {id: 'patient', tenant_id: $tenant, label: 'Patient'}), "
            "(q:QuarantineEntity {id: 'item', tenant_id: $tenant, label: 'Disease', "
            "name: 'Bronchitis', canonical_id: 'SNOMED:old', confidence_score: 0.4, "
            "confidence_level: 'LOW', review_status: 'NEEDS_REVIEW', quarantined: true, "
            "quarantine_reason: 'LOW_CONFIDENCE', provenance_span: 'Bronchitis'}), "
            "(d)-[:QUARANTINED_MENTIONS]->(q), "
            "(p)-[:QUARANTINED_RELATION {original_type: 'HAS_DISEASE'}]->(q), "
            "(p)-[:QUARANTINED_RELATION {original_type: 'EVIL` DELETE n'}]->(q)",
            tenant=tenant,
            note="PRIVATE FULL NOTE " * 50,
        ).consume()
    return QuarantineAdjudicator(sink, audit)


def test_listing_deduplicates_and_counts(adjudicator, r5_live):
    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "MATCH (q:QuarantineEntity {tenant_id: $tenant}) "
            "CREATE (d:Document {id: 'second', tenant_id: $tenant}) "
            "CREATE (d)-[:QUARANTINED_MENTIONS]->(q)",
            tenant=tenant,
        ).consume()
    listing = adjudicator.list_items(tenant, limit=1)
    assert listing["total_count"] == 1
    assert listing["items"][0]["document_ids"] == ["document", "second"]
    assert listing["items"][0]["status"] == "PENDING_REVIEW"
    assert "PRIVATE FULL NOTE" not in str(listing)
    assert adjudicator.list_items(tenant, offset=1)["items"] == []


def test_approve_atomic_cleanup_history_and_conflict(adjudicator, r5_live):
    tenant, sink, _, audit = r5_live
    result = adjudicator.adjudicate(
        item_id="item",
        action="APPROVE",
        reviewer_id="reviewer",
        reviewer_role="REVIEWER",
        tenant_id=tenant,
        rationale="PRIVATE WHY",
    )
    assert result["promoted_edges"] == 1
    assert result["skipped_edges"][0]["reason"] == "NOT_IN_ONTOLOGY_ALLOWLIST"
    with sink.session() as session:
        row = session.run(
            "MATCH (q:Entity {id: 'item', tenant_id: $tenant}) "
            "RETURN properties(q) AS q, q:QuarantineEntity AS pending",
            tenant=tenant,
        ).single()
        assert row["pending"] is False
        assert row["q"]["review_status"] == "MANUAL_APPROVED"
        assert "quarantined" not in row["q"]
        assert "quarantine_reason" not in row["q"]
        assert row["q"]["confidence_score"] == 0.4
        assert (
            session.run(
                "MATCH (:Document {tenant_id: $tenant})-[:MENTIONS]->(:Entity) "
                "RETURN count(*) AS n",
                tenant=tenant,
            ).single()["n"]
            == 1
        )
    assert adjudicator.list_items(tenant)["total_count"] == 0
    assert adjudicator.list_history(tenant)["total_count"] == 1
    with pytest.raises(AlreadyAdjudicatedError):
        adjudicator.adjudicate(
            item_id="item", action="APPROVE", reviewer_id="reviewer", tenant_id=tenant
        )
    assert "PRIVATE WHY" not in audit.log_path.read_text()
    assert audit.get_logs(tenant_id=tenant)[0].status == "DENIED"


def test_remap_merges_existing_and_retains_old_code(adjudicator, r5_live):
    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (:Entity {id: 'existing', tenant_id: $tenant, canonical_id: 'SNOMED:12345'})",
            tenant=tenant,
        ).consume()
    result = adjudicator.adjudicate(
        item_id="item",
        action="REMAP",
        reviewer_id="reviewer",
        tenant_id=tenant,
        new_concept_code="snomed:12345",
    )
    assert adjudicator.list_items(tenant)["items"] == []
    assert result["merged_into"] == "existing"
    assert result["remapped_from"] == "SNOMED:old"
    assert result["promoted_edges"] == 1
    with sink.session() as session:
        assert (
            session.run(
                "MATCH (e:Entity {tenant_id: $tenant, canonical_id: 'SNOMED:12345'}) "
                "RETURN count(e) AS n",
                tenant=tenant,
            ).single()["n"]
            == 1
        )
        assert (
            session.run(
                "MATCH (:Entity {tenant_id: $tenant})-[:HAS_DISEASE]->"
                "(:Entity {id: 'existing', tenant_id: $tenant}) RETURN count(*) AS n",
                tenant=tenant,
            ).single()["n"]
            == 1
        )
    assert adjudicator.list_history(tenant)["total_count"] == 1
    with pytest.raises(AlreadyAdjudicatedError):
        adjudicator.adjudicate(
            item_id="item",
            action="REMAP",
            reviewer_id="reviewer",
            tenant_id=tenant,
            new_concept_code="SNOMED:12345",
        )


def test_remapped_relationship_is_retrievable_but_original_item_is_history(adjudicator, r5_live):
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    tenant, sink, _, _ = r5_live
    result = adjudicator.adjudicate(
        item_id="item",
        action="REMAP",
        reviewer_id="reviewer",
        tenant_id=tenant,
        new_concept_code="SNOMED:12345",
    )
    assert result["promoted_edges"] == 1
    nodes, edges, triplets, citations = {}, [], [], set()
    pipeline = ClinicalGraphRAGPipeline(driver=sink.driver)
    with sink.session() as session:
        pipeline._parse_records(
            session.run(
                "MATCH (p {tenant_id: $tenant})-[r:HAS_DISEASE]->(d {tenant_id: $tenant}) "
                "RETURN p, r, d UNION ALL "
                "MATCH (q:AdjudicationRecord {tenant_id: $tenant}) "
                "RETURN q AS p, null AS r, null AS d",
                tenant=tenant,
            ),
            nodes,
            edges,
            triplets,
            citations,
        )
    assert len(edges) == 1
    assert edges[0]["relation_type"] == "HAS_DISEASE"
    assert edges[0]["target"] == result["merged_into"]
    assert "SNOMED:12345" in citations
    assert "item" not in nodes
    assert "SNOMED:old" not in citations


def test_remap_identity_collision_rolls_back(adjudicator, r5_live):
    from medtext2kg.quarantine.adjudicator import AdjudicationError, tenant_scoped_entity_id

    tenant, sink, _, _ = r5_live
    target_id = tenant_scoped_entity_id("SNOMED:12345", tenant)
    with sink.session() as session:
        session.run(
            "CREATE (:Entity {id: $id, tenant_id: $tenant, canonical_id: 'SNOMED:OTHER'})",
            id=target_id,
            tenant=tenant,
        ).consume()
    with pytest.raises(AdjudicationError, match="identity is ambiguous"):
        adjudicator.adjudicate(
            item_id="item",
            action="REMAP",
            reviewer_id="reviewer",
            tenant_id=tenant,
            new_concept_code="SNOMED:12345",
        )
    assert adjudicator.get_item("item", tenant)["status"] == "PENDING_REVIEW"
    with sink.session() as session:
        row = session.run(
            "MATCH (t:Entity {id: $id, tenant_id: $tenant}) RETURN properties(t) AS props",
            id=target_id,
            tenant=tenant,
        ).single()["props"]
    assert row["canonical_id"] == "SNOMED:OTHER"
    assert "_adjudication_lock" not in row


def test_listing_scopes_persisted_document_metadata(adjudicator, r5_live, r5_other_live):
    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "MATCH (q:QuarantineEntity {id: 'item', tenant_id: $tenant}) "
            "SET q.document_ids = ['foreign-document', 'document'] "
            "CREATE (:Document {id: 'foreign-document', tenant_id: $foreign})",
            tenant=tenant,
            foreign=r5_other_live[0],
        ).consume()
    item = adjudicator.get_item("item", tenant)
    assert item["document_ids"] == ["document"]
    assert item["relationship_count"] == 2


@pytest.mark.parametrize("status", ["PENDING_REVIEW", "ADJUDICATED_REJECTED", "REMAPPED"])
def test_remap_does_not_bypass_target_review(adjudicator, r5_live, status):
    from medtext2kg.quarantine.adjudicator import AdjudicationError

    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (:Entity {id: 'unsafe-target', tenant_id: $tenant, "
            "canonical_id: 'SNOMED:12345', review_status: $status})",
            tenant=tenant,
            status=status,
        ).consume()
    with pytest.raises(AdjudicationError, match="requires separate adjudication"):
        adjudicator.adjudicate(
            item_id="item",
            action="REMAP",
            reviewer_id="reviewer",
            tenant_id=tenant,
            new_concept_code="SNOMED:12345",
        )
    assert adjudicator.get_item("item", tenant)["status"] == "PENDING_REVIEW"
    with sink.session() as session:
        assert (
            session.run(
                "MATCH (t:Entity {id: 'unsafe-target', tenant_id: $tenant}) "
                "RETURN t.review_status AS status",
                tenant=tenant,
            ).single()["status"]
            == status
        )


def test_adjudication_does_not_promote_foreign_links_or_expose_foreign_document_ids(
    adjudicator, r5_live, r5_other_live
):
    tenant, sink, _, _ = r5_live
    foreign = r5_other_live[0]
    with sink.session() as session:
        session.run(
            "MATCH (q:QuarantineEntity {id: 'item', tenant_id: $tenant}), "
            "(p:Entity {id: 'patient', tenant_id: $tenant}) "
            "CREATE (d:Document {id: 'foreign-document', tenant_id: $foreign}), "
            "(d)-[:QUARANTINED_MENTIONS {tenant_id: $foreign}]->(q), "
            "(p)-[:QUARANTINED_RELATION {original_type: 'HAS_SYMPTOM', tenant_id: $foreign}]->(q)",
            tenant=tenant,
            foreign=foreign,
        ).consume()
    result = adjudicator.adjudicate(
        item_id="item", action="APPROVE", reviewer_id="reviewer", tenant_id=tenant
    )
    assert result["promoted_mentions"] == 1
    assert result["promoted_edges"] == 1
    assert {"relation_type": "HAS_SYMPTOM", "reason": "CROSS_TENANT_RELATION"} in result[
        "skipped_edges"
    ]
    assert adjudicator.get_item("item", tenant)["document_ids"] == ["document"]
    with sink.session() as session:
        assert (
            session.run(
                "MATCH (:Document {tenant_id: $foreign})-[m:MENTIONS]->"
                "(:Entity {tenant_id: $tenant}) RETURN count(m) AS n",
                tenant=tenant,
                foreign=foreign,
            ).single()["n"]
            == 0
        )


def test_reject_history(adjudicator, r5_live):
    tenant, _, _, _ = r5_live
    result = adjudicator.adjudicate(
        item_id="item", action="REJECT", reviewer_id="reviewer", tenant_id=tenant
    )
    assert result["status"] == "ADJUDICATED_REJECTED"
    assert adjudicator.list_items(tenant)["items"] == []
    assert adjudicator.list_history(tenant)["items"][0]["rejection_reason"] == "CLINICIAN_REJECTED"


@pytest.mark.parametrize(
    "action,code,error",
    [
        ("INVALID", None, InvalidActionError),
        ("REMAP", "", InvalidConceptCodeError),
        ("REMAP", "SNOMED:1 DELETE n", InvalidConceptCodeError),
    ],
)
def test_invalid_writes_do_not_mutate(adjudicator, r5_live, action, code, error):
    tenant, _, _, _ = r5_live
    with pytest.raises(error):
        adjudicator.adjudicate(
            item_id="item",
            action=action,
            reviewer_id="reviewer",
            tenant_id=tenant,
            new_concept_code=code,
        )
    assert adjudicator.list_items(tenant)["total_count"] == 1


def test_missing_tenant_and_unknown_item(adjudicator, r5_live):
    tenant, _, _, _ = r5_live
    with pytest.raises(TenantRequiredError):
        adjudicator.adjudicate(item_id="item", action="APPROVE", reviewer_id="reviewer")
    with pytest.raises(ItemNotFoundError):
        adjudicator.adjudicate(
            item_id="q-fake", action="APPROVE", reviewer_id="reviewer", tenant_id=tenant
        )
    with pytest.raises(ItemNotFoundError):
        adjudicator.adjudicate(
            item_id="item", action="APPROVE", reviewer_id="reviewer", tenant_id=tenant + "other"
        )


@pytest.mark.parametrize("existing", [False, True])
def test_concurrent_remaps_merge_one_canonical_target(adjudicator, r5_live, existing):
    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "MATCH (d:Document {id: 'document', tenant_id: $tenant}), "
            "(p:Entity {id: 'patient', tenant_id: $tenant}) "
            "CREATE (q:QuarantineEntity {id: 'other-item', tenant_id: $tenant, "
            "name: 'Bronchitis', review_status: 'PENDING_REVIEW'}), "
            "(d)-[:QUARANTINED_MENTIONS]->(q), "
            "(p)-[:QUARANTINED_RELATION {original_type: 'HAS_DISEASE'}]->(q)",
            tenant=tenant,
        ).consume()
        if existing:
            session.run(
                "CREATE (:Entity {id: 'existing-canonical', tenant_id: $tenant, "
                "canonical_id: 'SNOMED:12345'})",
                tenant=tenant,
            ).consume()

    def remap(item):
        return adjudicator.adjudicate(
            item_id=item,
            action="REMAP",
            reviewer_id="reviewer",
            tenant_id=tenant,
            new_concept_code="SNOMED:12345",
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(remap, ["item", "other-item"]))
    targets = {result["merged_into"] for result in results}
    assert len(targets) == 1
    if existing:
        assert targets == {"existing-canonical"}
    assert adjudicator.list_history(tenant)["total_count"] == 2
    with sink.session() as session:
        assert (
            session.run(
                "MATCH (e:Entity {tenant_id: $tenant, canonical_id: 'SNOMED:12345'}) "
                "RETURN count(e) AS n",
                tenant=tenant,
            ).single()["n"]
            == 1
        )
        assert (
            session.run(
                "MATCH (:Document {tenant_id: $tenant})-[:MENTIONS]->"
                "(:Entity {tenant_id: $tenant, canonical_id: 'SNOMED:12345'}) RETURN count(*) AS n",
                tenant=tenant,
            ).single()["n"]
            == 1
        )


def test_concurrent_review_only_one_winner(adjudicator, r5_live):
    tenant, _, _, _ = r5_live

    def approve():
        try:
            adjudicator.adjudicate(
                item_id="item", action="APPROVE", reviewer_id="reviewer", tenant_id=tenant
            )
            return 200
        except AlreadyAdjudicatedError:
            return 409

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: approve(), range(2))) == [200, 409]
