"""Parser, confidence boundaries and durable telemetry regression checks."""

import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from medtext2kg.batch.batch_processor import (
    BatchInputError,
    ClinicalBatchProcessor,
    build_items_from_texts,
)
from medtext2kg.batch.job_store import BatchJobStore, BatchTelemetry
from medtext2kg.graphir.models import GraphNode
from medtext2kg.pipeline.e2e import EndToEndPipeline


@pytest.fixture
def processor(r5_live):
    _, sink, store, _ = r5_live
    return ClinicalBatchProcessor(pipeline=EndToEndPipeline(), neo4j_sink=sink, store=store)


@pytest.mark.parametrize(
    "filename,content",
    [
        ("batch.json", '[{"text":"Bronchitis"},{"text":"Asthma"}]'),
        ("batch.json", '{"text":"Bronchitis"}'),
        ("batch.jsonl", '{"text":"Bronchitis"}\n{"text":"Asthma"}\n'),
        ("batch.csv", "doc_id,text\n1,Bronchitis\n2,Asthma"),
        ("batch.json", "Bronchitis\nAsthma"),
    ],
)
def test_valid_formats(processor, filename, content):
    items = processor.parse_input_file(content.encode(), filename)
    assert items[0].text == "Bronchitis"
    assert len(items) == (1 if content == '{"text":"Bronchitis"}' else 2)
    assert processor.parse_input_file(content.encode(), filename) == items


@pytest.mark.parametrize(
    "filename,content,code",
    [
        ("batch.json", "[oops]", "MALFORMED_PAYLOAD"),
        ("batch.jsonl", '{"text":"Bronchitis"}\ninvalid', "MALFORMED_PAYLOAD"),
        ("batch.json", '[{"text":""}]', "VALIDATION_FAILED"),
        ("batch.txt", "text", "UNSUPPORTED_FILE_FORMAT"),
        ("batch.json", b"[\"invalid\xff\"]", "MALFORMED_PAYLOAD"),
        ("batch.csv", "doc_id,text,text\n1,a,b", "MALFORMED_PAYLOAD"),
        ("batch.csv", "doc_id,text\n1,a,b", "MALFORMED_PAYLOAD"),
        ("batch.csv", "doc_id,text\n1", "MALFORMED_PAYLOAD"),
        ("batch.csv", "doc_id,other\n1,a", "MALFORMED_PAYLOAD"),
        (
            "batch.json",
            '[{"doc_id":"same","text":"a"},{"doc_id":"same","text":"b"}]',
            "DUPLICATE_DOCUMENT_ID",
        ),
    ],
)
def test_invalid_formats(processor, filename, content, code):
    with pytest.raises(BatchInputError) as exc:
        processor.parse_input_file(content, filename)
    assert exc.value.code == code


def test_document_limit_and_duplicate_content(processor):
    with pytest.raises(BatchInputError) as exc:
        processor.parse_input_file(json.dumps([{"text": str(i)} for i in range(501)]), "batch.json")
    assert exc.value.code == "BATCH_LIMIT_EXCEEDED"
    with pytest.raises(BatchInputError):
        build_items_from_texts(["same", "same"])


@pytest.mark.parametrize(
    "score,status,tier",
    [
        (0.85, "AUTO_APPROVED", "HIGH"),
        (0.8499, "VERIFIED_WITH_WARNING", "MEDIUM"),
        (0.65, "VERIFIED_WITH_WARNING", "MEDIUM"),
        (0.6499, "PENDING_REVIEW", "LOW"),
    ],
)
def test_confidence_boundaries_without_rescoring(processor, score, status, tier):
    node = GraphNode(
        id="node",
        label="Disease",
        name="Bronchitis",
        confidence_score=score,
        resolution_confidence=0.9,
        canonical_id="SNOMED:12345",
    )
    assert processor._triage_node(node) == status
    assert node.confidence_level == tier
    assert node.confidence_score == score
    assert bool(node.properties.get("quarantined")) == (tier == "LOW")


def test_redis_cross_instance_ttl_and_log_cap(r5_live):
    tenant, _, store, _ = r5_live
    job_id = uuid4().hex
    store.create(BatchTelemetry(job_id=job_id, tenant_id=tenant, total_docs=2))
    other = BatchJobStore()
    try:
        assert other.get(job_id).total_docs == 2
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i: store.append_log(job_id, f"log {i}"), range(210)))
        assert len(other.get(job_id).logs) == 200
        assert 0 < store._client.ttl(store._key(job_id)) <= 86400
        store._client.expire(store._key(job_id), 60)
        other.mark_interrupted_jobs_failed()
        assert 0 < store._client.ttl(store._key(job_id)) <= 60
        assert store.get(job_id).status == "PENDING"
        store._client.delete("medtext2kg:batch:owner:" + store.owner_id)
        assert other.mark_interrupted_jobs_failed() >= 1
        assert store.get(job_id).status == "UNKNOWN"
    finally:
        other.close()


def test_execute_job_real_pipeline(processor, r5_live):
    tenant, sink, store, _ = r5_live
    items = processor.parse_input_file(b'[{"text":"Patient has asthma."}]', "records.json")
    job_id = uuid4().hex
    store.create(BatchTelemetry(job_id=job_id, tenant_id=tenant))
    result = processor.execute_job(job_id, items, tenant_id=tenant)
    assert result.status == "COMPLETED"
    assert result.processed_docs == 1
    assert result.progress_percent == 100
    with sink.session() as session:
        assert (
            session.run(
                "MATCH (d:Document {tenant_id: $tenant}) RETURN count(d) AS n", tenant=tenant
            ).single()["n"]
            == 1
        )
