"""Unit tests for AuditLogger immutable logging (R4-04)."""

import pytest

from medtext2kg.safety.audit import AuditLogger, AuditRecord


@pytest.fixture
def temp_audit_logger(tmp_path) -> AuditLogger:
    log_file = tmp_path / "test_audit.jsonl"
    return AuditLogger(log_path=log_file)


def test_audit_record_serialization():
    record = AuditRecord(
        document_id="doc-123",
        actor="SYSTEM_PIPELINE",
        action="INGEST_APPROVED",
        details={"nodes": 3, "edges": 2},
    )
    assert record.audit_id.startswith("audit-")
    assert record.document_id == "doc-123"
    assert record.action == "INGEST_APPROVED"

    json_str = record.model_dump_json()
    reconstructed = AuditRecord.model_validate_json(json_str)
    assert reconstructed.audit_id == record.audit_id
    assert reconstructed.details == {"nodes": 3, "edges": 2}


def test_audit_logger_append_and_query(temp_audit_logger: AuditLogger):
    # Log 3 events
    temp_audit_logger.log(
        document_id="doc-1",
        action="INGEST_APPROVED",
        actor="SYSTEM_PIPELINE",
        details={"score": 0.95},
    )
    temp_audit_logger.log(
        document_id="doc-2",
        action="QUARANTINED",
        actor="SYSTEM_PIPELINE",
        details={"reason": "Low confidence"},
    )
    temp_audit_logger.log(
        document_id="doc-2",
        action="MANUAL_APPROVED",
        actor="DR_SMITH",
        details={"review_notes": "Verified clinical accuracy"},
    )

    all_records = temp_audit_logger.get_records()
    assert len(all_records) == 3

    # Filter by document_id
    doc2_records = temp_audit_logger.get_records(document_id="doc-2")
    assert len(doc2_records) == 2

    # Filter by action
    quarantine_records = temp_audit_logger.get_records(action="QUARANTINED")
    assert len(quarantine_records) == 1
    assert quarantine_records[0].document_id == "doc-2"

    # Filter by actor
    human_records = temp_audit_logger.get_records(actor="DR_SMITH")
    assert len(human_records) == 1
    assert human_records[0].action == "MANUAL_APPROVED"


def test_corrupt_audit_record_does_not_expose_payload(temp_audit_logger, caplog):
    event = temp_audit_logger.log(document_id="doc-safe", action="INGEST_APPROVED")
    secret = "SYNTHETIC_PATIENT_IDENTIFIER_88421"
    with temp_audit_logger.log_path.open("a", encoding="utf-8") as stream:
        stream.write(f'{{"sensitive_note": "{secret}"}}\n')
    records = temp_audit_logger.get_records()
    assert [record.audit_id for record in records] == [event.audit_id]
    assert "Corrupt audit record skipped" in caplog.text
    assert secret not in caplog.text
    assert "sensitive_note" not in caplog.text


def test_audit_logger_clear(temp_audit_logger: AuditLogger):
    temp_audit_logger.log(document_id="doc-x", action="INGEST_APPROVED")
    assert len(temp_audit_logger.get_records()) == 1

    temp_audit_logger.clear()
    assert len(temp_audit_logger.get_records()) == 0
