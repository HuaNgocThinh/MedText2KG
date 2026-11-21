"""Live regression coverage for pending quarantine graph statistics."""

from __future__ import annotations

import pytest

from medtext2kg.graphir.models import GraphIRDocument, GraphNode
from medtext2kg.quarantine.adjudicator import QuarantineAdjudicator
from medtext2kg.storage.query_guard import CypherQueryGuard
from medtext2kg.storage.schema_bootstrap import SchemaBootstrapper


def _pending_document(document_id: str, suffix: str) -> GraphIRDocument:
    return GraphIRDocument(
        document_id=document_id,
        raw_text=f"Patient reports synthetic symptom {suffix}.",
        nodes=[
            GraphNode(
                id=f"symptom:{suffix}",
                label="Symptom",
                name=f"Synthetic {suffix}",
                confidence_score=0.4,
                confidence_level="LOW",
                review_status="PENDING_REVIEW",
            )
        ],
        edges=[],
    )


def _pending_count(neo4j_client, tenant: str) -> int:
    query, params = CypherQueryGuard.build_stats_query(tenant)["quarantine"]
    return int(neo4j_client.execute_read(query, params)[0]["c"])


@pytest.mark.integration
def test_quarantine_stats_exclude_rejected_records_and_keep_history(r5_live, neo4j_client):
    tenant, sink, _, audit = r5_live
    SchemaBootstrapper(driver=sink.driver).apply()
    adjudicator = QuarantineAdjudicator(sink, audit)
    item_ids = []

    for index in range(3):
        suffix = f"stats_{index}"
        sink.ingest_document(_pending_document(f"doc-{suffix}", suffix), tenant_id=tenant)
        item_ids.append(f"{tenant}:symptom:{suffix}")

    assert _pending_count(neo4j_client, tenant) == 3

    for item_id in item_ids:
        adjudicator.adjudicate(
            item_id=item_id,
            action="REJECT",
            reviewer_id="synthetic-reviewer",
            tenant_id=tenant,
            rationale="Synthetic regression rejection",
        )
        expected = 2 - item_ids.index(item_id)
        assert _pending_count(neo4j_client, tenant) == expected

    history = adjudicator.list_history(tenant, limit=10)
    assert history["total_count"] == 3
