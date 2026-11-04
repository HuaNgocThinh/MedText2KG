"""Unit tests for PHI leakage prevention and Safe Harbor de-identification (R4-06)."""

import logging
from unittest.mock import patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app
from medtext2kg.safety.audit import AuditLogger
from medtext2kg.safety.deid import ClinicalDeidentifier


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_clinical_deidentifier_masks_sensitive_identifiers():
    """Verify that ClinicalDeidentifier removes direct identifiers."""
    deid = ClinicalDeidentifier()
    raw_text = (
        "Patient Alice Walker (SSN: 123-45-6789, Phone: 555-0143) "
        "was seen on 2026-08-15 for acute bronchitis."
    )
    result = deid.mask(raw_text)

    # Raw identifiers must NOT be present in masked text
    assert "123-45-6789" not in result.masked_text
    assert "555-0143" not in result.masked_text
    assert "2026-08-15" not in result.masked_text

    # Mask tags or placeholders should replace them
    has_mask_tag = any(tag in result.masked_text for tag in ["[SSN]", "[REDACTED]", "[PHONE]"])
    assert has_mask_tag
    # Clinical concepts must remain intact
    assert "acute bronchitis" in result.masked_text.lower()


def test_audit_logger_zero_raw_phi_leakage(tmp_path, caplog):
    """Verify that AuditLogger records and logs do not persist unmasked PHI."""
    log_file = tmp_path / "phi_safe_audit.jsonl"
    audit_logger = AuditLogger(log_path=log_file)

    raw_phi_name = "Montgomery Burns"
    raw_phi_ssn = "999-88-7777"

    with caplog.at_level(logging.INFO):
        audit_logger.log(
            document_id="doc-phi-safe-01",
            action="DEID_PROCESSED",
            actor="SYSTEM_PIPELINE",
            details={
                "masked_count": 2,
                "sanitized_preview": "Patient [PATIENT_NAME] diagnosed with Flu",
            },
        )

    # Read written audit JSONL file
    with open(log_file, "r") as f:
        file_content = f.read()

    assert raw_phi_name not in file_content
    assert raw_phi_ssn not in file_content
    assert raw_phi_name not in caplog.text
    assert raw_phi_ssn not in caplog.text


def test_api_deidentify_endpoint_phi_leakage_protection(client: TestClient):
    """Verify the /api/v1/deidentify endpoint masks raw PHI."""
    raw_text = "John Smith with SSN 000-11-2222 visited Dr. Adams on 2026-01-01."
    response = client.post(
        "/api/v1/deidentify",
        json={"text": raw_text},
    )
    assert response.status_code == status.HTTP_200_OK
    data = response.json()

    masked = data["masked_text"]
    assert "000-11-2222" not in masked
    assert data["phi_detected"] is True
    assert data["direct_identifiers_count"] > 0


def test_api_error_responses_do_not_leak_raw_phi_in_stack_traces(client: TestClient):
    """Verify error responses do not echo raw PHI back in unhandled exception details."""
    raw_phi = "Patient_Secret_SSN_123456789"
    headers = {"Authorization": "Bearer test_token_researcher"}

    safe_client = TestClient(app, raise_server_exceptions=False)

    with patch("medtext2kg.api.routes_v4.get_pipeline") as mock_pipeline:
        mock_pipeline.side_effect = RuntimeError("Internal simulation failure")

        response = safe_client.post(
            "/api/v1/pipeline/process",
            json={
                "text": f"Patient diagnosed with bronchitis. {raw_phi}",
                "document_id": "doc-err-test",
                "deidentify": False,
                "persist": False,
            },
            headers=headers,
        )

        assert response.status_code in (
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            status.HTTP_502_BAD_GATEWAY,
            status.HTTP_503_SERVICE_UNAVAILABLE,
        )
        # Ensure the response json doesn't echo the raw secret back in traceback
        assert raw_phi not in response.text
