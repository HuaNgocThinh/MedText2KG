"""Pure regressions for R5-04 security and telemetry hardening.

These tests intentionally do not use the shared Neo4j or Redis fixtures.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from neo4j.exceptions import ConstraintError

from medtext2kg.batch.batch_processor import BatchInputError, ClinicalBatchProcessor
from medtext2kg.batch.job_store import BatchTelemetry
from medtext2kg.common.status import ErrorCode
from medtext2kg.config import Settings
from medtext2kg.graph.client import Neo4jConfigurationError
from medtext2kg.graphir.models import GraphIRDocument, GraphNode
from medtext2kg.quarantine.adjudicator import IdentityConflictError, QuarantineAdjudicator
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


def test_legacy_tenant_migration_runs_in_one_write_transaction():
    class Result:
        def __init__(self, migrated):
            self.migrated = migrated

        def single(self):
            return {"migrated": self.migrated}

    class Transaction:
        def __init__(self):
            self.calls = 0

        def run(self, _query):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("synthetic later migration failure")
            return Result(1)

    class Session:
        def __init__(self):
            self.transaction = Transaction()
            self.execute_write_calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute_write(self, work):
            self.execute_write_calls += 1
            return work(self.transaction)

    class Driver:
        def __init__(self):
            self.session_instance = Session()

        def session(self, **_kwargs):
            return self.session_instance

    driver = Driver()
    with pytest.raises(Neo4jSchemaError, match="legacy tenant migration"):
        Neo4jSink(driver=driver).migrate_legacy_tenant_data()
    assert driver.session_instance.execute_write_calls == 1
    assert driver.session_instance.transaction.calls == 2


def test_late_approve_constraint_error_is_reported_as_identity_conflict():
    class Sink:
        def write_transaction(self, _work, **_kwargs):
            raise ConstraintError(
                "Node(0) already exists with label `Entity` and property `id` = 'shared'"
            )

    class Audit:
        def __init__(self):
            self.events = []

        def log(self, **event):
            self.events.append(event)

    audit = Audit()
    with pytest.raises(IdentityConflictError):
        QuarantineAdjudicator(Sink(), audit, allowlist=frozenset({"HAS_DISEASE"})).adjudicate(
            item_id="tenant:shared",
            action="APPROVE",
            reviewer_id="reviewer",
            tenant_id="tenant",
        )
    assert audit.events[0]["status"] == "DENIED"
    assert audit.events[0]["details"]["error_code"] == "QUARANTINE_IDENTITY_CONFLICT"


def test_non_identity_constraint_error_is_not_reported_as_identity_conflict():
    class Sink:
        def write_transaction(self, _work, **_kwargs):
            raise ConstraintError(
                "Node(0) already exists with label `Document` and properties "
                "`tenant_id` = 'tenant', `id` = 'doc'"
            )

    class Audit:
        def __init__(self):
            self.events = []

        def log(self, **event):
            self.events.append(event)

    audit = Audit()
    with pytest.raises(ConstraintError):
        QuarantineAdjudicator(Sink(), audit, allowlist=frozenset({"HAS_DISEASE"})).adjudicate(
            item_id="tenant:shared",
            action="APPROVE",
            reviewer_id="reviewer",
            tenant_id="tenant",
        )
    assert audit.events[0]["status"] == "FAILURE"
    assert audit.events[0]["details"]["error_code"] == ErrorCode.NEO4J_UNAVAILABLE.value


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
