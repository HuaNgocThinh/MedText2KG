"""Pure regressions for R5-04 security and telemetry hardening.

These tests intentionally do not use the shared Neo4j or Redis fixtures.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from medtext2kg.batch.batch_processor import BatchInputError, ClinicalBatchProcessor
from medtext2kg.batch.job_store import BatchTelemetry
from medtext2kg.common.status import ErrorCode
from medtext2kg.config import Settings
from medtext2kg.graph.client import Neo4jConfigurationError
from medtext2kg.graphir.models import GraphIRDocument, GraphNode
from medtext2kg.storage.neo4j_sink import Neo4jSchemaError, Neo4jSink, entity_identity


class _MemoryStore:
    def __init__(self, telemetry: BatchTelemetry) -> None:
        self.telemetry = telemetry

    def update(self, job_id: str, **fields):
        assert job_id == self.telemetry.job_id
        self.telemetry = self.telemetry.model_copy(update=fields)
        return self.telemetry

    def append_log(self, job_id: str, message: str, level=None) -> None:
        assert job_id == self.telemetry.job_id


class _Pipeline:
    def process_text(self, text: str, *, document_id: str, tenant_id: str | None, ingest: bool):
        return GraphIRDocument(
            document_id=document_id,
            raw_text=text,
            nodes=[
                GraphNode(
                    id="disease:committed",
                    label="Disease",
                    name="Hypertension",
                    canonical_id="SNOMED:38341003",
                    confidence_score=0.9,
                ),
                GraphNode(
                    id="disease:quarantined",
                    label="Disease",
                    name="Unresolved disease",
                    confidence_score=0.4,
                ),
            ],
        )


class _Sink:
    def ingest_document(self, document, *, tenant_id: str | None = None):
        return None


def _processor(store: _MemoryStore | None = None) -> ClinicalBatchProcessor:
    return ClinicalBatchProcessor(
        pipeline=_Pipeline(),
        neo4j_sink=_Sink(),
        store=store or object(),
        concurrency_limit=1,
    )


@pytest.mark.parametrize("password", [None, "", "   "])
def test_neo4j_sink_requires_explicit_password(password):
    settings = Settings(
        neo4j_uri="bolt://localhost:7687",
        neo4j_username="neo4j",
        neo4j_password=password,
    )
    with patch("medtext2kg.storage.neo4j_sink.GraphDatabase.driver") as factory:
        with pytest.raises(Neo4jConfigurationError, match="NEO4J_PASSWORD"):
            Neo4jSink(settings=settings)
    factory.assert_not_called()


def test_required_schema_constraint_failure_fails_closed():
    class FailingResult:
        def consume(self):
            return None

        def single(self):
            return None

    class FailingSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def run(self, query, **_kwargs):
            if "FOR (n:Entity)" in query:
                raise RuntimeError("synthetic constraint failure")
            return FailingResult()

    class FailingDriver:
        def session(self, **_kwargs):
            return FailingSession()

    with pytest.raises(Neo4jSchemaError, match="required Neo4j uniqueness constraint"):
        Neo4jSink(driver=FailingDriver()).init_constraints()


def test_direct_parser_enforces_upload_limit():
    processor = _processor()
    processor.max_upload_bytes = 3
    with pytest.raises(BatchInputError) as exc_info:
        processor.parse_input_file(b"{}{}", "records.jsonl")
    assert exc_info.value.code == ErrorCode.PAYLOAD_TOO_LARGE.value


def test_batch_telemetry_counter_units_are_explicit_and_consistent():
    telemetry = BatchTelemetry(job_id="job-1", tenant_id="tenant-a")
    store = _MemoryStore(telemetry)
    processor = _processor(store)
    items = processor.build_items([{"doc_id": "doc-1", "text": "synthetic note"}])

    result = processor.execute_job("job-1", items, tenant_id="tenant-a", store=store)

    assert result.success_count == result.committed_docs == 1
    assert result.quarantine_count == result.quarantined_docs == 1
    assert result.error_count == result.failed_docs == 0
    assert result.committed_entities == 1
    assert result.quarantined_entities == 1
    assert BatchTelemetry.model_fields["quarantine_count"].description.endswith(
        "measured in documents."
    )


def test_entity_identity_is_tenant_scoped_for_same_canonical_entity():
    node = SimpleNamespace(label="Disease", canonical_id="SNOMED:38341003", id="disease:1")
    tenant_a = entity_identity(node, "doc-1", "tenant-a")
    tenant_b = entity_identity(node, "doc-1", "tenant-b")
    assert tenant_a != tenant_b
    assert tenant_a == "tenant-a:SNOMED:38341003"
    assert tenant_b == "tenant-b:SNOMED:38341003"
