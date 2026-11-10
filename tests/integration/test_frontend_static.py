"""Integration and Contract Tests for Frontend Static Assets & Telemetry (R4-07A).

Verifies:
- Complete presence of Graph Statistics and Audit Trail DOM components.
- Strict metric scope badge integrity: LIVE vs SESSION vs HISTORICAL.
- Elimination of false LIVE labels on static or session queue metrics (FE-01).
- Backend API contracts for /api/v1/graph/stats and /api/v1/audit/records.
- Handling of Unauthorized (401), Forbidden (403), Error (503), Empty, and Loading states.
- Absolute zero PHI or raw clinical narrative exposure in audit logs.
- Syntactic and HTTP availability of all frontend static assets.
"""

from __future__ import annotations

import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import status
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient

from medtext2kg.api.main import create_app
from medtext2kg.safety.audit import AuditLogger

LEGACY_FRONTEND_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "legacy_frontend"
FRONTEND_ASSET_DIR = LEGACY_FRONTEND_DIR if LEGACY_FRONTEND_DIR.is_dir() else (Path(__file__).resolve().parents[2] / "frontend")


@pytest.fixture
def client() -> TestClient:
    test_app = create_app()
    if LEGACY_FRONTEND_DIR.is_dir():
        test_app.mount("/static", StaticFiles(directory=str(LEGACY_FRONTEND_DIR)), name="static")
        test_app.mount("/", StaticFiles(directory=str(LEGACY_FRONTEND_DIR), html=True), name="frontend")
    return TestClient(test_app)


@pytest.fixture
def auth_researcher() -> dict[str, str]:
    return {"Authorization": "Bearer test_token_researcher"}


@pytest.fixture
def auth_physician() -> dict[str, str]:
    return {"Authorization": "Bearer test_token_physician"}


@pytest.fixture
def auth_admin() -> dict[str, str]:
    return {"Authorization": "Bearer test_token_admin"}


class ElementCollector(HTMLParser):
    """Simple SAX-style HTML parser to collect element IDs, classes, and attributes."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.classes: set[str] = set()
        self.elements_with_id: dict[str, dict[str, str]] = {}
        self.badge_scopes: list[dict[str, str]] = []
        self._current_tag: str | None = None
        self._current_attrs: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_dict = {k: v or "" for k, v in attrs}
        if "id" in attr_dict:
            el_id = attr_dict["id"]
            self.ids.add(el_id)
            self.elements_with_id[el_id] = attr_dict

        if "class" in attr_dict:
            for c in attr_dict["class"].split():
                self.classes.add(c)

        if "metric-scope-badge" in attr_dict.get("class", ""):
            self.badge_scopes.append(attr_dict)


def get_parsed_index_html(client: TestClient) -> tuple[str, ElementCollector]:
    """Retrieve index.html from TestClient and parse its structure."""
    response = client.get("/")
    assert response.status_code == status.HTTP_200_OK
    html_content = response.text
    collector = ElementCollector()
    collector.feed(html_content)
    return html_content, collector


# ==============================================================================
# 1. Frontend DOM Contract & Component Verification
# ==============================================================================

def test_frontend_graph_stats_dom_structure(client: TestClient):
    """Verify all required Graph Statistics DOM elements exist with proper IDs."""
    _, parsed = get_parsed_index_html(client)

    required_graph_ids = [
        "btn-refresh-graph-stats",
        "btn-retry-graph-stats",
        "graph-stats-loading",
        "graph-stats-error",
        "graph-stats-error-msg",
        "graph-stats-empty",
        "graph-stats-grid",
        "graph-stat-nodes",
        "graph-stat-edges",
        "graph-stat-entities",
        "graph-stat-quarantine",
        "graph-stat-db-status",
        "graph-stat-timestamp",
    ]

    for element_id in required_graph_ids:
        assert element_id in parsed.ids, (
            f"Required Graph Stats element #{element_id} missing in index.html"
        )


def test_frontend_audit_trail_dom_structure(client: TestClient):
    """Verify all required Audit Trail Viewer DOM elements exist with proper IDs."""
    _, parsed = get_parsed_index_html(client)

    required_audit_ids = [
        "audit-filter-action",
        "audit-filter-doc",
        "btn-refresh-audit",
        "btn-retry-audit",
        "audit-loading",
        "audit-error",
        "audit-error-msg",
        "audit-empty",
        "audit-table-container",
        "audit-records-tbody",
        "audit-total-shown",
    ]

    for element_id in required_audit_ids:
        assert element_id in parsed.ids, (
            f"Required Audit Trail element #{element_id} missing in index.html"
        )


# ==============================================================================
# 2. Metric Integrity & Scope Verification (FE-01 Remediation)
# ==============================================================================

def test_batch_monitor_metrics_integrity(client: TestClient):
    """Verify Batch Monitor metrics are NOT falsely labeled as LIVE (FE-01)."""
    html_content, _ = get_parsed_index_html(client)

    # val-queue-pending card must use scope-session, NOT scope-live
    pattern_pending = (
        r'<div class="metric-card">\s*'
        r'<span class="metric-scope-badge\s+([^"]+)">([^<]+)</span>\s*'
        r'<div class="metric-value" id="val-queue-pending">'
    )
    pending_block = re.search(pattern_pending, html_content)
    assert pending_block is not None, "val-queue-pending metric card structure not found"
    classes, label = pending_block.groups()
    assert "scope-session" in classes, (
        f"val-queue-pending must have scope-session, found: {classes}"
    )
    assert "scope-live" not in classes, "val-queue-pending must NOT have scope-live badge"
    assert label.strip() == "SESSION"

    # val-queue-dlq card must use scope-session, NOT scope-live
    pattern_dlq = (
        r'<div class="metric-card">\s*'
        r'<span class="metric-scope-badge\s+([^"]+)">([^<]+)</span>\s*'
        r'<div class="metric-value" id="val-queue-dlq"'
    )
    dlq_block = re.search(pattern_dlq, html_content)
    assert dlq_block is not None, "val-queue-dlq metric card structure not found"
    classes_dlq, label_dlq = dlq_block.groups()
    assert "scope-session" in classes_dlq, (
        f"val-queue-dlq must have scope-session, found: {classes_dlq}"
    )
    assert "scope-live" not in classes_dlq, "val-queue-dlq must NOT have scope-live badge"
    assert label_dlq.strip() == "SESSION"


def test_historical_profile_metrics_integrity(client: TestClient):
    """Verify Execution Profile Breakdown is labeled as HISTORICAL PROFILE."""
    html_content, _ = get_parsed_index_html(client)

    assert "HISTORICAL PROFILE" in html_content
    # The breakdown card header should explicitly declare historical scope
    pattern_profile = (
        r'Execution Profile Breakdown.*?'
        r'<span class="metric-scope-badge scope-historical"[^>]*>HISTORICAL PROFILE</span>'
    )
    assert re.search(pattern_profile, html_content, re.DOTALL)


# ==============================================================================
# 3. Knowledge Graph Stats API Contract & States
# ==============================================================================

def test_graph_stats_api_authorized(client: TestClient, auth_researcher: dict[str, str]):
    """Verify GET /api/v1/graph/stats returns 200 with valid schema."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_session.run.return_value.single.side_effect = [
            {"c": 12},  # document_nodes
            {"c": 48},  # canonical_entity_nodes
            {"c": 96},  # total_relationships
            {"c": 3},   # quarantined_records_pending
        ]
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/stats", headers=auth_researcher)
        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert data["document_nodes"] == 12
        assert data["canonical_entity_nodes"] == 48
        assert data["total_relationships"] == 96
        assert data["quarantined_records_pending"] == 3
        assert data["node_count"] == 60
        assert data["edge_count"] == 96
        assert data["database_status"] == "ONLINE"
        assert "timestamp" in data


def test_graph_stats_api_unauthorized_token(client: TestClient):
    """Verify GET /api/v1/graph/stats returns 401 when given an unrecognized token."""
    response = client.get(
        "/api/v1/graph/stats",
        headers={"Authorization": "Bearer invalid_unrecognized_token_xyz"},
    )
    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    detail = response.json().get("detail", {})
    assert detail.get("code") == "INVALID_CREDENTIALS"


def test_graph_stats_api_503_error_state(client: TestClient, auth_researcher: dict[str, str]):
    """Verify GET /api/v1/graph/stats raises 503 when Neo4j is unavailable."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.driver.session.side_effect = RuntimeError("Neo4j connection refused on port 7687")
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/stats", headers=auth_researcher)
        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        data = response.json()
        assert data["detail"]["code"] == "NEO4J_UNAVAILABLE"


# ==============================================================================
# 4. Audit Log Records API Contract & Role Permissions
# ==============================================================================

def test_audit_records_roles_authorized(
    client: TestClient,
    auth_researcher: dict[str, str],
    auth_physician: dict[str, str],
    auth_admin: dict[str, str],
):
    """Verify All registered clinical roles can query the immutable audit records."""
    for headers, role_name in [
        (auth_researcher, "CLINICAL_RESEARCHER"),
        (auth_physician, "PHYSICIAN_REVIEWER"),
        (auth_admin, "SYSTEM_ADMIN"),
    ]:
        res = client.get("/api/v1/audit/records?limit=10", headers=headers)
        assert res.status_code == status.HTTP_200_OK, f"Role {role_name} should be authorized"
        data = res.json()
        assert "records" in data
        assert "total_records" in data


def test_audit_records_unauthenticated_and_invalid(client: TestClient):
    """Verify GET /api/v1/audit/records enforces strict authentication."""
    # No auth header -> 401
    res_no_auth = client.get("/api/v1/audit/records")
    assert res_no_auth.status_code == status.HTTP_401_UNAUTHORIZED
    assert res_no_auth.json()["detail"]["code"] == "AUTHENTICATION_REQUIRED"

    # Invalid token -> 401
    res_invalid = client.get(
        "/api/v1/audit/records",
        headers={"Authorization": "Bearer fake_token_spoof"},
    )
    assert res_invalid.status_code == status.HTTP_401_UNAUTHORIZED
    assert res_invalid.json()["detail"]["code"] == "INVALID_CREDENTIALS"


def test_audit_records_filter_by_action_and_document(
    client: TestClient, auth_researcher: dict[str, str]
):
    """Verify filtering audit records by action and document_id parameters."""
    audit = AuditLogger()
    audit.log(
        document_id="DOC-FILTER-999",
        action="TEST_FILTER_ACTION",
        actor="test_runner",
        details={"status": "ok", "test_id": 999},
    )

    # Filter by specific action
    res_action = client.get(
        "/api/v1/audit/records?action=TEST_FILTER_ACTION", headers=auth_researcher
    )
    assert res_action.status_code == status.HTTP_200_OK
    data_action = res_action.json()
    assert any(r["action"] == "TEST_FILTER_ACTION" for r in data_action["records"])

    # Filter by specific document
    res_doc = client.get(
        "/api/v1/audit/records?document_id=DOC-FILTER-999", headers=auth_researcher
    )
    assert res_doc.status_code == status.HTTP_200_OK
    data_doc = res_doc.json()
    assert any(r["document_id"] == "DOC-FILTER-999" for r in data_doc["records"])


# ==============================================================================
# 5. Security: Zero Raw PHI / Clinical Narrative Exposure
# ==============================================================================

def test_audit_records_zero_phi_leakage(client: TestClient, auth_researcher: dict[str, str]):
    """Verify that audit records contain NO raw patient PHI or clinical narratives."""
    audit = AuditLogger()
    # Log an event with sensitive metadata
    audit.log(
        document_id="DOC-SAFETY-001",
        action="QUARANTINE_ADJUDICATION_AUDIT",
        actor="dr_physician_01",
        details={
            "entities_count": 3,
            "latency_ms": 42.5,
            "quarantine_reason": "Low confidence score: 0.58",
            "decision": "APPROVED",
        },
    )

    res = client.get("/api/v1/audit/records?limit=50", headers=auth_researcher)
    assert res.status_code == status.HTTP_200_OK
    records = res.json()["records"]

    for r in records:
        details = r.get("details", {})
        # Ensure details do not leak narrative fields
        for k, v in details.items():
            assert "patient_name" not in k.lower()
            assert "ssn" not in k.lower()
            assert "raw_narrative" not in k.lower()
            # If string value, ensure it is not an un-redacted clinical sentence with PHI
            if isinstance(v, str):
                assert "SSN:" not in v
                assert "DOB:" not in v


# ==============================================================================
# 6. Static Asset Availability & Syntax Validity
# ==============================================================================

def test_static_assets_http_availability(client: TestClient):
    """Verify all static assets (CSS, JS, Vendor) return HTTP 200 with appropriate mime types."""
    css_res = client.get("/css/style.css")
    assert css_res.status_code == status.HTTP_200_OK
    assert ".hidden" in css_res.text
    assert ".audit-detail-pill" in css_res.text
    assert ".quarantine-banner" in css_res.text
    assert ".char-counter" in css_res.text

    js_res = client.get("/js/app.js")
    assert js_res.status_code == status.HTTP_200_OK
    assert "loadGraphStats" in js_res.text
    assert "loadAuditRecords" in js_res.text
    assert "sessionJobsSubmitted" in js_res.text
    assert "relations-tbody" in js_res.text
    assert "quarantine-warning-banner" in js_res.text

    cy_res = client.get("/vendor/cytoscape.min.js")
    assert cy_res.status_code == status.HTTP_200_OK
    assert len(cy_res.content) > 300_000


# ==============================================================================
# 7. Workbench Completion & Validation Tests (R4-07B)
# ==============================================================================

def test_frontend_workbench_dom_structure(client: TestClient):
    """Verify Workbench DOM contains relationships table, quarantine banner, and char counter."""
    _, parsed = get_parsed_index_html(client)

    required_workbench_ids = [
        "char-counter",
        "narrative-validation-msg",
        "quarantine-warning-banner",
        "quarantine-warning-reason",
        "btn-goto-quarantine",
        "relations-tbody",
        "relations-count-badge",
        "status-badges",
        "pipeline-status-text",
        "btn-process-narrative",
        "btn-clear-narrative",
        "btn-view-in-graph",
    ]

    for element_id in required_workbench_ids:
        assert element_id in parsed.ids, (
            f"Required Workbench element #{element_id} missing in index.html"
        )


def test_workbench_pipeline_validation_contracts(
    client: TestClient, auth_researcher: dict[str, str]
):
    """Verify backend enforces input validation: empty text -> 400, oversized -> 422."""
    # Blank / empty narrative
    res_blank = client.post(
        "/api/v1/pipeline/process",
        json={"text": "   ", "document_id": "doc-blank"},
        headers=auth_researcher,
    )
    assert res_blank.status_code == status.HTTP_400_BAD_REQUEST
    assert res_blank.json()["detail"]["code"] == "EMPTY_CLINICAL_TEXT"

    # Oversized narrative (> 10,000 characters)
    res_oversized = client.post(
        "/api/v1/pipeline/process",
        json={"text": "A" * 10001, "document_id": "doc-oversize"},
        headers=auth_researcher,
    )
    assert res_oversized.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_workbench_pipeline_relationships_and_quarantine_contract(
    client: TestClient, auth_researcher: dict[str, str]
):
    """Verify pipeline response contains entities, relations, and confidence summary."""
    narrative = (
        "Patient presents with fever and fatigue. "
        "Diagnosed with bronchitis. Prescribed amoxicillin."
    )
    res = client.post(
        "/api/v1/pipeline/process",
        json={
            "text": narrative,
            "document_id": "doc-wb-verify",
            "deidentify": True,
            "persist": False,
        },
        headers=auth_researcher,
    )
    assert res.status_code == status.HTTP_200_OK
    data = res.json()

    # Entities and Relations contracts
    assert "entities" in data
    assert "relations" in data
    assert isinstance(data["entities"], list)
    assert isinstance(data["relations"], list)
    assert len(data["entities"]) > 0
    assert len(data["relations"]) > 0

    # Relation schema verification
    for rel in data["relations"]:
        assert "source_id" in rel
        assert "target_id" in rel
        assert "relation_type" in rel
        assert "confidence" in rel

    # Confidence summary contract
    assert "confidence_summary" in data
    conf = data["confidence_summary"]
    assert "mean_confidence" in conf
    assert "quarantine_required" in conf
    assert isinstance(conf["quarantine_required"], bool)


# ==============================================================================
# 6. Quarantine Review & Adjudication Contracts (R4-07C)
# ==============================================================================

def test_frontend_quarantine_dom_structure(client: TestClient):
    """Verify Quarantine Review DOM elements for filtering, pagination, and adjudication."""
    _, parsed = get_parsed_index_html(client)

    required_quarantine_ids = [
        "quarantine-filter-status",
        "btn-refresh-quarantine",
        "quarantine-error",
        "quarantine-error-msg",
        "btn-retry-quarantine",
        "quarantine-loading",
        "quarantine-tbody",
        "quarantine-pagination-container",
        "quarantine-pagination-info",
        "btn-quarantine-prev",
        "btn-quarantine-next",
        "quarantine-auth-notice",
        "quarantine-action-conflict",
        "quarantine-detail-empty",
        "quarantine-detail-view",
        "q-detail-id",
        "q-detail-status",
        "q-detail-doc",
        "q-detail-score",
        "q-detail-reason",
        "q-detail-payload",
        "q-reject-reason",
        "btn-approve-quarantine",
        "btn-reject-quarantine",
        "approve-spinner",
        "reject-spinner",
    ]

    for element_id in required_quarantine_ids:
        assert element_id in parsed.ids, (
            f"Required Quarantine Review element #{element_id} missing in index.html"
        )


def test_quarantine_filter_options(client: TestClient):
    """Verify Quarantine Review status filter contains all backend-supported values."""
    html_content, _ = get_parsed_index_html(client)

    # Check presence of all 4 supported filter values
    assert 'value="PENDING"' in html_content
    assert 'value="APPROVED"' in html_content
    assert 'value="REJECTED"' in html_content
    assert 'value="ALL"' in html_content


def test_quarantine_api_contracts_filtering_and_pagination(
    client: TestClient, auth_physician: dict[str, str]
):
    """Verify GET /api/v1/quarantine/ respects status, limit, offset parameters."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_records = [
            {
                "record_id": f"q-rec-{i}",
                "document_id": f"doc-{i}",
                "quarantined_at": "2026-11-04T12:00:00Z",
                "status": "PENDING",
                "confidence_score": 0.65,
                "entity_count": 1,
                "relationship_count": 0,
                "reason": f"Low confidence entity mention {i}",
            }
            for i in range(25)
        ]
        mock_sink.get_quarantine_records.return_value = mock_records
        mock_sink_fn.return_value = mock_sink

        # Page 1: limit=10, offset=0
        res_p1 = client.get(
            "/api/v1/quarantine/?status=PENDING&limit=10&offset=0",
            headers=auth_physician,
        )
        assert res_p1.status_code == status.HTTP_200_OK
        data_p1 = res_p1.json()
        assert data_p1["total_records"] == 25
        assert data_p1["limit"] == 10
        assert data_p1["offset"] == 0
        assert len(data_p1["records"]) == 10
        assert data_p1["records"][0]["record_id"] == "q-rec-0"
        assert data_p1["records"][-1]["record_id"] == "q-rec-9"

        # Page 2: limit=10, offset=10
        res_p2 = client.get(
            "/api/v1/quarantine/?status=PENDING&limit=10&offset=10",
            headers=auth_physician,
        )
        assert res_p2.status_code == status.HTTP_200_OK
        data_p2 = res_p2.json()
        assert data_p2["total_records"] == 25
        assert data_p2["offset"] == 10
        assert len(data_p2["records"]) == 10
        assert data_p2["records"][0]["record_id"] == "q-rec-10"

        # Page 3 (boundary): limit=10, offset=20
        res_p3 = client.get(
            "/api/v1/quarantine/?status=PENDING&limit=10&offset=20",
            headers=auth_physician,
        )
        assert res_p3.status_code == status.HTTP_200_OK
        data_p3 = res_p3.json()
        assert len(data_p3["records"]) == 5
        assert data_p3["records"][-1]["record_id"] == "q-rec-24"

        # Verify sink received status='PENDING'
        mock_sink.get_quarantine_records.assert_called_with(status="PENDING")


def test_quarantine_api_empty_and_filtered_empty(
    client: TestClient, auth_physician: dict[str, str]
):
    """Verify empty response schema when no quarantine records match filter."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.get_quarantine_records.return_value = []
        mock_sink_fn.return_value = mock_sink

        res = client.get(
            "/api/v1/quarantine/?status=REJECTED&limit=20&offset=0",
            headers=auth_physician,
        )
        assert res.status_code == status.HTTP_200_OK
        data = res.json()
        assert data["total_records"] == 0
        assert data["records"] == []


def test_quarantine_api_roles_and_permissions(
    client: TestClient,
    auth_physician: dict[str, str],
    auth_admin: dict[str, str],
    auth_researcher: dict[str, str],
):
    """Verify role permissions for quarantine listing: Physician/Admin=200, Researcher=403."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.get_quarantine_records.return_value = []
        mock_sink_fn.return_value = mock_sink

        # Physician Reviewer: 200 OK
        res_physician = client.get("/api/v1/quarantine/", headers=auth_physician)
        assert res_physician.status_code == status.HTTP_200_OK

        # System Admin: 200 OK
        res_admin = client.get("/api/v1/quarantine/", headers=auth_admin)
        assert res_admin.status_code == status.HTTP_200_OK

        # Clinical Researcher: 403 Forbidden
        res_researcher = client.get("/api/v1/quarantine/", headers=auth_researcher)
        assert res_researcher.status_code == status.HTTP_403_FORBIDDEN

        # Unauthenticated: 401 Unauthorized
        res_unauth = client.get(
            "/api/v1/quarantine/",
            headers={"Authorization": "Bearer invalid_bad_token"},
        )
        assert res_unauth.status_code == status.HTTP_401_UNAUTHORIZED


def test_quarantine_review_adjudication_contracts_and_anti_spoofing(
    client: TestClient,
    auth_physician: dict[str, str],
    auth_admin: dict[str, str],
    auth_researcher: dict[str, str],
):
    """Verify review actions: approve/reject, anti-spoofing principal, 403 for researcher."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.approve_quarantined_record.return_value = True
        mock_sink.reject_quarantined_record.return_value = True
        mock_sink_fn.return_value = mock_sink

        # Physician approve
        res_app = client.post(
            "/api/v1/quarantine/rec-test-01/review",
            json={"action": "approve"},
            headers=auth_physician,
        )
        assert res_app.status_code == status.HTTP_200_OK
        data_app = res_app.json()
        assert data_app["record_id"] == "rec-test-01"
        assert data_app["action"] == "APPROVE"
        assert data_app["status"] == "APPROVED"
        assert data_app["reviewer_id"] == "dr_physician_01"  # Derived from token

        # Physician reject
        res_rej = client.post(
            "/api/v1/quarantine/rec-test-02/review",
            json={"action": "reject", "notes": "Ambiguous medical entity"},
            headers=auth_physician,
        )
        assert res_rej.status_code == status.HTTP_200_OK
        data_rej = res_rej.json()
        assert data_rej["record_id"] == "rec-test-02"
        assert data_rej["action"] == "REJECT"
        assert data_rej["status"] == "REJECTED"

        # System Admin also has review privileges: 200 OK
        res_admin_review = client.post(
            "/api/v1/quarantine/rec-test-01/review",
            json={"action": "approve"},
            headers=auth_admin,
        )
        assert res_admin_review.status_code == status.HTTP_200_OK

        # Clinical Researcher lacks review privileges: 403 Forbidden
        res_researcher_review = client.post(
            "/api/v1/quarantine/rec-test-01/review",
            json={"action": "approve"},
            headers=auth_researcher,
        )
        assert res_researcher_review.status_code == status.HTTP_403_FORBIDDEN


def test_quarantine_records_zero_phi_leakage(
    client: TestClient, auth_physician: dict[str, str]
):
    """Verify quarantined records do not leak raw clinical narratives or PHI."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_sink.get_quarantine_records.return_value = [
            {
                "record_id": "rec-phi-safe",
                "document_id": "doc-phi-safe",
                "quarantined_at": "2026-11-04T12:00:00Z",
                "status": "PENDING",
                "confidence_score": 0.45,
                "reason": "Unrecognized entity mention",
            }
        ]
        mock_sink_fn.return_value = mock_sink

        res = client.get("/api/v1/quarantine/", headers=auth_physician)
        assert res.status_code == status.HTTP_200_OK
        text = res.text

        phi_patterns = [
            r"\b\d{3}-\d{2}-\d{4}\b",       # SSN
            r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",  # Phone
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # Email
        ]
        for pattern in phi_patterns:
            assert not re.search(
                pattern, text
            ), f"Quarantine listing contains PHI pattern: {pattern}"


# ==============================================================================
# 7. Frontend Directory Restructure & Security Verification (WP2)
# ==============================================================================

def test_frontend_directory_structure_and_assets():
    """Verify top-level frontend/ directory structure and critical files exist."""
    repo_root = Path(__file__).resolve().parents[2]
    frontend_dir = repo_root / "frontend"
    assert frontend_dir.is_dir(), "frontend/ directory must exist at repo root"
    target_dir = FRONTEND_ASSET_DIR
    assert (target_dir / "index.html").is_file(), "index.html must exist"
    assert (target_dir / "css" / "style.css").is_file(), "css/style.css must exist"
    assert (target_dir / "js" / "app.js").is_file(), "js/app.js must exist"
    assert (
        target_dir / "vendor" / "cytoscape.min.js"
    ).is_file(), "vendor/cytoscape.min.js must exist"
    assert (target_dir / "README.md").is_file(), "README.md must exist"

    # Old static path must not exist
    old_static = repo_root / "src" / "medtext2kg" / "api" / "static"
    assert not old_static.exists(), "src/medtext2kg/api/static must no longer exist"


def test_frontend_no_private_files_exposed(client: TestClient):
    """Verify static file mount does NOT expose private repo files (.env, pyproject.toml, etc.)."""
    for private_path in ["/.env", "/pyproject.toml", "/src/medtext2kg/config.py", "/tests"]:
        res = client.get(private_path)
        assert res.status_code in (
            status.HTTP_404_NOT_FOUND,
            status.HTTP_405_METHOD_NOT_ALLOWED,
        ), f"Private file {private_path} must not be exposed (got {res.status_code})"


# ==============================================================================
# 8. Batch Monitor & Auto-Polling Verification (R4-07D)
# ==============================================================================

def test_batch_monitor_dom_structure(client: TestClient):
    """Verify all Batch Monitor DOM elements, tables, badges, and controls exist."""
    html_content, parsed = get_parsed_index_html(client)

    required_batch_ids = [
        "batch-input",
        "batch-priority",
        "batch-doc-prefix",
        "btn-submit-batch",
        "btn-poll-jobs",
        "val-queue-pending",
        "val-queue-completed",
        "val-queue-dlq",
        "val-queue-notfound",
        "inspect-job-id",
        "btn-inspect-job",
        "job-inspect-result",
        "batch-polling-indicator",
        "batch-status-filter",
        "btn-refresh-batch-table",
        "batch-jobs-table",
        "batch-jobs-tbody",
        "batch-jobs-empty",
    ]
    for el_id in required_batch_ids:
        assert el_id in parsed.ids, f"Required Batch Monitor DOM ID '{el_id}' not found"

    # Status filter options
    assert 'value="ALL"' in html_content
    assert 'value="ACTIVE"' in html_content
    assert 'value="SUCCESS"' in html_content
    assert 'value="FAILED"' in html_content
    assert 'value="NOT_FOUND"' in html_content

    # Table headers
    headers = [
        "Job ID",
        "Submitted",
        "Priority",
        "Items / Progress",
        "Duration",
        "Status",
        "Actions",
    ]
    for header in headers:
        assert f"<th>{header}</th>" in html_content, (
            f"Header '{header}' missing from batch jobs table"
        )


def test_batch_monitor_metrics_strict_session_scoping(client: TestClient):
    """Verify Batch Monitor metrics strictly use scope-session and not scope-live."""
    html_content, _ = get_parsed_index_html(client)

    cards = [
        ("val-queue-pending", "Enqueued (Session)"),
        ("val-queue-completed", "Completed (Session)"),
        ("val-queue-dlq", "Failed (Session)"),
        ("val-queue-notfound", "Not Found (Session)"),
    ]
    for metric_id, label in cards:
        pattern = (
            rf'<div class="metric-card">\s*'
            rf'<span class="metric-scope-badge\s+([^"]+)">([^<]+)</span>\s*'
            rf'<div class="metric-value"\s+(?:style="[^"]*"\s+)?id="{metric_id}"'
        )
        match = re.search(pattern, html_content)
        assert match is not None, f"Metric card for {metric_id} not found"
        classes, badge_text = match.groups()
        assert "scope-session" in classes, f"{metric_id} must have scope-session class"
        assert "scope-live" not in classes, f"{metric_id} must NOT have scope-live class"
        assert badge_text.strip() == "SESSION", f"{metric_id} badge must say SESSION"
        assert label in html_content, f"Label '{label}' not found for {metric_id}"


def test_batch_jobs_backend_submit_and_poll_contract(
    client: TestClient,
    auth_researcher: dict[str, str],
):
    """Verify backend contract for /api/v1/jobs/submit and /api/v1/jobs/{job_id}."""
    payload = {
        "items": [
            {"document_id": "TEST-BATCH-001", "text": "Patient with cough and fever."},
            {"document_id": "TEST-BATCH-002", "text": "Patient with chest discomfort."},
        ],
        "priority": "high",
        "batch_size": 32,
    }
    submit_res = client.post("/api/v1/jobs/submit", json=payload, headers=auth_researcher)
    assert submit_res.status_code == status.HTTP_202_ACCEPTED
    submit_data = submit_res.json()

    assert submit_data["job_id"].startswith("job-")
    assert submit_data["status"] == "PENDING"
    assert submit_data["total_documents"] == 2
    assert submit_data["total_items"] == 2
    assert "submitted_at" in submit_data
    assert submit_data["batch_size"] == 32

    # Poll status
    job_id = submit_data["job_id"]
    poll_res = client.get(f"/api/v1/jobs/{job_id}", headers=auth_researcher)
    assert poll_res.status_code == status.HTTP_200_OK
    poll_data = poll_res.json()

    assert poll_data["job_id"] == job_id
    assert poll_data["status"] in ("PENDING", "PROCESSING", "SUCCESS")
    assert poll_data["total_documents"] == 2
    assert "processed_documents" in poll_data
    assert "progress_pct" in poll_data
    assert "duration_seconds" in poll_data
    assert "throughput_docs_per_sec" in poll_data
    assert isinstance(poll_data.get("errors", []), list)

    # Poll 404
    err_res = client.get("/api/v1/jobs/job-non-existent-9999", headers=auth_researcher)
    assert err_res.status_code == status.HTTP_404_NOT_FOUND
    err_data = err_res.json()
    assert err_data["detail"]["code"] == "JOB_NOT_FOUND"


def test_batch_backend_rbac_and_anonymous_rejection(client: TestClient):
    """Verify batch endpoints reject invalid credentials and allow registered principals."""
    # Invalid credentials submit -> 401
    bad_submit = client.post(
        "/api/v1/jobs/submit",
        json={"texts": ["Sample text"]},
        headers={"Authorization": "Bearer invalid_token_xyz"},
    )
    assert bad_submit.status_code == status.HTTP_401_UNAUTHORIZED
    assert bad_submit.json()["detail"]["code"] == "INVALID_CREDENTIALS"

    # Invalid credentials poll -> 401
    bad_poll = client.get(
        "/api/v1/jobs/job-123456789012",
        headers={"Authorization": "Bearer invalid_token_xyz"},
    )
    assert bad_poll.status_code == status.HTTP_401_UNAUTHORIZED
    assert bad_poll.json()["detail"]["code"] == "INVALID_CREDENTIALS"


def test_batch_backend_validation_and_resource_limits(
    client: TestClient,
    auth_researcher: dict[str, str],
):
    """Verify input validation, empty batches, and batch size caps (max 500)."""
    # Empty batch
    empty_res = client.post("/api/v1/jobs/submit", json={"texts": []}, headers=auth_researcher)
    assert empty_res.status_code == status.HTTP_400_BAD_REQUEST
    assert empty_res.json()["detail"]["code"] == "EMPTY_BATCH"

    # Exceed max 500 documents
    huge_texts = ["Sample text"] * 501
    huge_res = client.post(
        "/api/v1/jobs/submit",
        json={"texts": huge_texts},
        headers=auth_researcher,
    )
    assert huge_res.status_code == status.HTTP_400_BAD_REQUEST
    assert huge_res.json()["detail"]["code"] == "BATCH_SIZE_EXCEEDED"

    # ID mismatch
    mismatch_res = client.post(
        "/api/v1/jobs/submit",
        json={"texts": ["Text 1", "Text 2"], "document_ids": ["ID-1"]},
        headers=auth_researcher,
    )
    assert mismatch_res.status_code == status.HTTP_400_BAD_REQUEST
    assert mismatch_res.json()["detail"]["code"] == "DOCUMENT_ID_MISMATCH"


def test_batch_frontend_source_polling_and_concurrency_guards():
    """Verify polling interval, concurrency protection, and lifecycle guards in app.js."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_path = FRONTEND_ASSET_DIR / "js" / "app.js"
    assert app_js_path.is_file(), "frontend/js/app.js must exist"
    app_js_content = app_js_path.read_text(encoding="utf-8")

    # Polling interval is 1.5s (1500ms)
    assert "1500" in app_js_content, "Polling interval 1500ms must be configured"
    assert "setInterval" in app_js_content, "setInterval must be used for polling"
    assert "clearInterval" in app_js_content, "clearInterval must be used for stopping polling"

    # Concurrency guard: prevents overlapping polling requests
    assert "state.isBatchPollingRunning" in app_js_content, (
        "Concurrency flag state.isBatchPollingRunning must exist"
    )
    assert "if (state.isBatchPollingRunning) return;" in app_js_content, (
        "Overlapping poll requests must be rejected via concurrency guard"
    )

    # Polling stops when tab is deactivated or page hidden
    assert "stopBatchPolling();" in app_js_content
    assert "visibilitychange" in app_js_content

    # Duplicate submission prevention
    assert "btnSubmit.disabled = true;" in app_js_content
    assert "btnSubmit.disabled = false;" in app_js_content

    # No fake retry endpoint or fake DLQ API calls
    assert "fetch('/api/v1/jobs/retry" not in app_js_content
    assert "fetch('/api/v1/jobs/dlq" not in app_js_content
    assert "apiFetch('/api/v1/jobs/retry" not in app_js_content
    assert "apiFetch('/api/v1/jobs/dlq" not in app_js_content

    # Status mapping respects backend status
    assert "normStatus === 'SUCCESS'" in app_js_content
    assert "normStatus === 'FAILED'" in app_js_content
    assert "state.sessionCompletedJobIds.add" in app_js_content
    assert "state.sessionFailedJobIds.add" in app_js_content


def test_batch_no_phi_exposure_in_schemas_and_rendering(
    client: TestClient,
    auth_researcher: dict[str, str],
):
    """Verify batch responses and frontend inspector do not expose raw clinical narrative."""
    sensitive_text = "CONFIDENTIAL: Patient Jane Doe SSN 000-11-2222 with acute hypertension."
    payload = {
        "items": [{"document_id": "PHI-AUDIT-BATCH-01", "text": sensitive_text}],
        "priority": "normal",
    }
    res = client.post("/api/v1/jobs/submit", json=payload, headers=auth_researcher)
    assert res.status_code == status.HTTP_202_ACCEPTED
    submit_json = res.json()

    # Submission response must NOT echo the raw clinical text
    assert "CONFIDENTIAL" not in str(submit_json)
    assert "000-11-2222" not in str(submit_json)

    # Status poll response must NOT echo raw clinical narrative
    poll_res = client.get(f"/api/v1/jobs/{submit_json['job_id']}", headers=auth_researcher)
    assert poll_res.status_code == status.HTTP_200_OK
    poll_json = poll_res.json()
    assert "CONFIDENTIAL" not in str(poll_json)
    assert "000-11-2222" not in str(poll_json)

    # Frontend app.js uses escapeHtml for job errors and IDs
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")
    assert "escapeHtml(data.job_id)" in app_js_content
    assert "escapeHtml(job.job_id)" in app_js_content
    assert "escapeHtml(msg)" in app_js_content


def test_batch_404_classified_as_not_found_and_not_dlq():
    """Verify HTTP 404 is classified strictly as NOT_FOUND and not added to FAILED or DLQ."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # In pollActiveBatchJobs
    assert "job.status = 'NOT_FOUND';" in app_js_content
    assert "state.sessionNotFoundJobIds.add(job.job_id);" in app_js_content

    # Ensure 404 does NOT increment failed jobs
    poll_err_block = app_js_content.split("if (err.status === 404 ||")[1].split("} else if")[0]
    assert "state.sessionFailedJobIds.add" not in poll_err_block, (
        "HTTP 404 must NOT be added to sessionFailedJobIds"
    )

    # In inspectJob
    inspect_404_block = app_js_content.split(
        "if (err.status === 404 || (err.message && err.message.includes('404')))"
    )[1].split("renderJobInspector(job);")[0]
    assert "status: 'NOT_FOUND'" in inspect_404_block
    assert "job.status = 'NOT_FOUND';" in inspect_404_block
    assert "state.sessionNotFoundJobIds.add(jobId);" in inspect_404_block
    assert "state.sessionFailedJobIds.add" not in inspect_404_block, (
        "Manual inspect 404 must NOT be added to sessionFailedJobIds"
    )

    # Explanation banner rendered
    assert "Job Not Found (HTTP 404)" in app_js_content
    assert "NOT FOUND" in app_js_content


def test_batch_status_mapping_and_unknown_handling():
    """Verify status mapping: SUCCESS only on SUCCESS/COMPLETED, FAILED only on FAILED."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    assert "if (normStatus === 'SUCCESS' || normStatus === 'COMPLETED')" in app_js_content
    assert "else if (normStatus === 'FAILED')" in app_js_content
    assert "job.status = normStatus || 'UNKNOWN';" in app_js_content


def test_batch_network_and_auth_errors_not_failed():
    """Verify HTTP 401, 403, and network errors do NOT convert job status to FAILED."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # 401/403 branch must not set FAILED
    auth_split = app_js_content.split("else if (err.status === 401 || err.status === 403)")[1]
    auth_err_block = auth_split.split("} else {")[0]
    assert "job.status = 'FAILED'" not in auth_err_block
    assert "state.sessionFailedJobIds.add" not in auth_err_block

    # Network / 5xx error branch must not set FAILED
    net_split = app_js_content.split("// Network or 5xx error - DO NOT MARK JOB AS FAILED")[1]
    net_err_block = net_split.split("state.isBatchPollingRunning = false;")[0]
    assert "job.status = 'FAILED'" not in net_err_block
    assert "state.sessionFailedJobIds.add" not in net_err_block


def test_batch_polling_lifecycle_and_error_backoff():
    """Verify polling only polls active jobs, prevents duplicate intervals, and backs off."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # Only active jobs polled
    assert "j.status === 'PENDING' || j.status === 'PROCESSING'" in app_js_content

    # Duplicate interval prevention
    assert "if (state.batchPollingIntervalId) {" in app_js_content
    assert "return;" in app_js_content

    # 5 error backoff with interactive resume
    assert "state.consecutiveBatchPollErrors >= 5" in app_js_content
    assert "Polling Paused (Network Error - Click to Resume)" in app_js_content


def test_batch_duplicate_submission_protection():
    """Verify duplicate submission flag and keyboard submit handling."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    assert "if (state.isSubmittingBatch) return;" in app_js_content
    assert "state.isSubmittingBatch = true;" in app_js_content
    assert "state.isSubmittingBatch = false;" in app_js_content
    assert "batchInput.addEventListener('keydown'" in app_js_content


# ------------------------------------------------------------------------------
# R4-07E: Knowledge Graph Explorer Completion & FE-02 Edge Inspector Tests
# ------------------------------------------------------------------------------
def test_graph_explorer_dom_structure(client: TestClient):
    """Verify Graph Explorer DOM structure, controls, and accessibility elements."""
    response = client.get("/")
    assert response.status_code == status.HTTP_200_OK
    parser = ElementCollector()
    parser.feed(response.text)

    required_graph_ids = [
        "tab-graph",
        "graph-doc-id",
        "graph-depth",
        "graph-max-nodes",
        "btn-fetch-graph",
        "graph-status-banner",
        "cy",
        "graph-btn-zoom-in",
        "graph-btn-zoom-out",
        "graph-btn-fit",
        "graph-btn-reset",
        "graph-inspector-card",
        "graph-inspector-title",
        "graph-inspector-subtitle",
        "btn-clear-inspector",
        "graph-node-detail",
        "graph-inspector-empty",
    ]
    for element_id in required_graph_ids:
        assert element_id in parser.ids, f"Required graph DOM ID '{element_id}' missing"


def test_graph_subgraph_api_contract_and_limits(client: TestClient):
    """Verify GET /api/v1/graph/subgraph contract, default limits, and parameter constraints."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        mock_session.run.return_value.data.return_value = [
            {
                "e": {
                    "id": "ent-1",
                    "name": "Bronchitis",
                    "label": "Disease",
                    "canonical_id": "SNOMED:32398004",
                    "confidence_score": 0.95,
                },
                "target": {
                    "id": "ent-2",
                    "name": "Amoxicillin",
                    "label": "Drug",
                    "canonical_id": "SNOMED:372687004",
                    "confidence_score": 1.0,
                },
                "r": MagicMock(type="TREATED_WITH"),
            }
        ]
        mock_sink_fn.return_value = mock_sink

        # Valid query
        res = client.get("/api/v1/graph/subgraph?depth=1&limit_nodes=50&limit_edges=100")
        assert res.status_code == status.HTTP_200_OK
        data = res.json()
        assert "document_id" in data
        assert "nodes" in data
        assert "edges" in data
        assert "node_count" in data
        assert "edge_count" in data
        assert "truncated" in data
        assert data["node_count"] == 2
        assert data["edge_count"] == 1
        assert data["truncated"] is False

    # Validation limits
    res_depth_exceeded = client.get("/api/v1/graph/subgraph?depth=3")
    assert res_depth_exceeded.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    res_nodes_exceeded = client.get("/api/v1/graph/subgraph?limit_nodes=101")
    assert res_nodes_exceeded.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    res_edges_exceeded = client.get("/api/v1/graph/subgraph?limit_edges=101")
    assert res_edges_exceeded.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_graph_explorer_node_inspector_source_contract():
    """Verify Node Inspector logic in app.js formats node properties and redaction notice."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    assert "function renderNodeInspector(d)" in app_js_content
    assert "Graph Node" in app_js_content
    assert "escapeHtml(d.name || d.id)" in app_js_content
    assert "escapeHtml(d.canonical_id || 'Unmapped')" in app_js_content
    assert "getBadgeColor(d.type)" in app_js_content
    assert "Extraction Confidence:" in app_js_content
    assert "Provenance / Span:" in app_js_content
    assert "Safe Harbor Notice:" in app_js_content


def test_graph_explorer_edge_inspector_fe02_source_contract():
    """Verify Edge Inspector (Finding FE-02) logic in app.js displays edge details."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    assert "function renderEdgeInspector(d)" in app_js_content
    assert "FE-02: Complete Edge Inspector" in app_js_content
    assert "Graph Edge (Relationship)" in app_js_content
    assert "Relationship Type:" in app_js_content
    assert "Source Node:" in app_js_content
    assert "Target Node:" in app_js_content
    assert "Association Confidence:" in app_js_content
    assert "Provenance Offsets:" in app_js_content

    # Cytoscape edge tap event binding
    assert "state.cy.on('tap', 'edge'" in app_js_content
    assert "renderEdgeInspector(edge.data());" in app_js_content


def test_graph_explorer_selection_switching_and_deselection():
    """Verify deselection, canvas click reset, and reload reset in app.js."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    assert "function resetGraphInspector()" in app_js_content
    assert "state.cy.elements().unselect();" in app_js_content
    assert "if (evt.target === state.cy) {" in app_js_content
    assert "resetGraphInspector();" in app_js_content

    # Clear button
    assert "btnClearInspector.addEventListener('click'" in app_js_content

    # Reload resets inspector
    render_block = app_js_content.split("function renderGraphElements(subgraphData)")[1].split(
        "// Tab 5"
    )[0]
    assert "resetGraphInspector();" in render_block


def test_graph_explorer_error_handling_and_retry():
    """Verify 401, 403, 404, 500 error handling, safety cap banner, and retry controls."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # Error status checks
    assert "err.status === 404" in app_js_content
    assert "err.status === 403" in app_js_content
    assert "err.status === 401" in app_js_content
    assert "err.status === 500" in app_js_content

    # Truncation safety cap warning banner
    assert "Safety Cap Applied:" in app_js_content
    assert "data.truncated" in app_js_content

    # Retry trigger
    assert "btn-retry-graph-fetch" in app_js_content
    assert "loadKnowledgeSubgraph" in app_js_content

    # Error message escaping
    expected_escape = "let errorMsg = escapeHtml(err.message || 'Unknown graph service error');"
    assert expected_escape in app_js_content


def test_graph_error_banner_xss_sanitization():
    """Verify untrusted error messages (e.g. <img>) are escaped before rendering in banner."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # Verify sink in loadKnowledgeSubgraph sanitizes err.message
    expected_escape = "let errorMsg = escapeHtml(err.message || 'Unknown graph service error');"
    assert expected_escape in app_js_content

    # Behavioral test via Node.js verifying escapeHtml neutralizes script and img payloads
    node_script = """
    const { escapeHtml } = require('./tests/fixtures/legacy_frontend/js/app.js');

    const payloads = [
      '<img src=x onerror=alert(1)>',
      '<script>alert("xss")</script>',
      '<a href="javascript:alert(1)">click</a>',
      '"><svg onload=alert(1)>'
    ];

    for (const p of payloads) {
      const escaped = escapeHtml(p);
      if (escaped.includes('<') || escaped.includes('>') || escaped.includes('"')) {
        console.error(`Unescaped characters in output for payload: ${p} -> ${escaped}`);
        process.exit(1);
      }
    }

    if (escapeHtml('<img src=x onerror=alert(1)>') !== '&lt;img src=x onerror=alert(1)&gt;') {
      console.error('escapeHtml output mismatch');
      process.exit(2);
    }

    console.log('XSS_SANITIZATION_PASS');
    process.exit(0);
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node sanitization test failed: {proc.stderr}"
    assert "XSS_SANITIZATION_PASS" in proc.stdout


def test_graph_ownership_isolation_backend_contract(
    client: TestClient,
    auth_physician: dict[str, str],
):
    """Verify backend enforces document ownership isolation (403) and 404 for missing docs."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session

        # Document owned by researcher_01, queried by physician_01 -> 403
        mock_session.run.return_value.single.return_value = {
            "id": "doc-researcher-private",
            "owner_id": "researcher_01",
        }
        mock_sink_fn.return_value = mock_sink

        res = client.get("/api/v1/graph/subgraph/doc-researcher-private", headers=auth_physician)
        assert res.status_code == status.HTTP_403_FORBIDDEN
        assert res.json()["detail"]["code"] == "DOCUMENT_ACCESS_DENIED"

        # Missing document -> 404
        mock_session.run.return_value.single.return_value = None
        res_missing = client.get(
            "/api/v1/graph/subgraph/doc-missing-999", headers=auth_physician
        )
        assert res_missing.status_code == status.HTTP_404_NOT_FOUND
        assert res_missing.json()["detail"]["code"] == "DOCUMENT_NOT_FOUND"


def test_graph_zero_phi_and_html_sanitization():
    """Verify HTML sanitization and zero PHI in graph rendering and schemas."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # Sanitization in inspectors
    assert "escapeHtml(d.name || d.id)" in app_js_content
    assert "escapeHtml(d.id)" in app_js_content
    assert "escapeHtml(relType)" in app_js_content
    assert "escapeHtml(d.source)" in app_js_content
    assert "escapeHtml(d.target)" in app_js_content
    assert "escapeHtml(provText)" in app_js_content


# ==============================================================================
# 9. R4-07F System Dashboard Alignment & System Health Probe Contracts
# ==============================================================================


def test_dashboard_metric_scope_badges_alignment(client: TestClient):
    """Verify Tab 5 metric scope badges correctly align to SESSION and HISTORICAL.

    Strictly ensures:
    - prof-live-latency does NOT use scope-live (uses scope-session).
    - prof-session-docs uses scope-session.
    - Historical benchmark cards use scope-historical with HISTORICAL — R4-05 label.
    - Historical disclaimer footnote is present.
    """
    html_content, _ = get_parsed_index_html(client)

    # 1. prof-live-latency card must use scope-session, NOT scope-live
    pattern_latency = (
        r'<div class="metric-card">\s*'
        r'<span class="metric-scope-badge\s+([^"]+)">([^<]+)</span>\s*'
        r'<div class="metric-value"\s+id="prof-live-latency">.*?</div>\s*'
        r'<div class="metric-label">Last Pipeline Latency \(Workbench Session\)</div>'
    )
    m_lat = re.search(pattern_latency, html_content, re.DOTALL)
    assert m_lat, "prof-live-latency metric card pattern not matched"
    classes_lat = m_lat.group(1).split()
    label_lat = m_lat.group(2).strip()
    assert "scope-session" in classes_lat, "prof-live-latency must use scope-session"
    assert "scope-live" not in classes_lat, "prof-live-latency must NOT use scope-live"
    assert label_lat == "SESSION"

    # 2. Historical benchmark cards must declare HISTORICAL — R4-05
    assert "HISTORICAL — R4-05" in html_content
    pattern_r405_throughput = (
        r'<span class="metric-scope-badge scope-historical">HISTORICAL — R4-05</span>\s*'
        r'<div class="metric-value">134\.44 doc/s</div>'
    )
    assert re.search(pattern_r405_throughput, html_content)

    pattern_r405_sem = (
        r'<span class="metric-scope-badge scope-historical">HISTORICAL — R4-05</span>\s*'
        r'<div class="metric-value">97\.55%</div>'
    )
    assert re.search(pattern_r405_sem, html_content)

    # 3. Mandatory frozen benchmark disclaimer footnote
    disclaimer = (
        "These values are from a frozen R4-05 benchmark and do not "
        "represent current runtime performance."
    )
    assert disclaimer in html_content


def test_dashboard_system_health_dom_structure_and_unexposed_components(client: TestClient):
    """Verify System Infrastructure Health panel DOM structure and unexposed badges."""
    _, parsed = get_parsed_index_html(client)

    expected_health_ids = [
        "system-health-card",
        "btn-refresh-system-health",
        "system-health-loading",
        "system-health-error",
        "system-health-error-msg",
        "btn-retry-system-health",
        "system-health-container",
        "health-status-api",
        "health-status-neo4j",
        "health-status-redis",
        "health-status-worker",
        "health-status-queue",
        "health-status-latency",
        "health-overall-readiness",
        "system-health-timestamp",
    ]
    for el_id in expected_health_ids:
        assert el_id in parsed.ids, f"Required System Health element #{el_id} missing in DOM"

    html_content, _ = get_parsed_index_html(client)

    # Verify accessibility aria attributes
    assert 'aria-label="Refresh system health"' in html_content
    assert 'aria-live="polite"' in html_content

    # Verify unexposed daemon components explicitly marked as UNAVAILABLE
    pattern_worker = (
        r'Async Background Task Worker.*?<span class="metric-scope-badge scope-unavailable"'
        r'.*?>UNAVAILABLE</span>\s*'
        r'<span id="health-status-worker"[^>]*>Not Exposed by API</span>'
    )
    assert re.search(pattern_worker, html_content, re.DOTALL)

    pattern_queue = (
        r'Async Queue Depth &amp; DLQ.*?<span class="metric-scope-badge scope-unavailable"'
        r'.*?>UNAVAILABLE</span>\s*'
        r'<span id="health-status-queue"[^>]*>Not Exposed by API</span>'
    )
    assert re.search(pattern_queue, html_content, re.DOTALL)

    pattern_runtime_lat = (
        r'Server-Wide Runtime Latency.*?<span class="metric-scope-badge scope-unavailable"'
        r'.*?>UNAVAILABLE</span>\s*'
        r'<span id="health-status-latency"[^>]*>Not Exposed by API</span>'
    )
    assert re.search(pattern_runtime_lat, html_content, re.DOTALL)


def test_backend_health_probes_contract(client: TestClient):
    """Verify backend health endpoints /health/live and /health/ready contracts."""
    # 1. Liveness probe
    live_res = client.get("/health/live")
    assert live_res.status_code == status.HTTP_200_OK
    assert live_res.json()["status"] == "live"
    assert live_res.json()["service"] == "medtext2kg"

    # 2. Readiness probe with mocked drivers
    with patch("medtext2kg.api.main.Neo4jClient.from_settings") as mock_neo_factory, patch(
        "redis.Redis.from_url"
    ) as mock_redis_factory:
        mock_neo_client = MagicMock()
        mock_neo_factory.return_value.__enter__.return_value = mock_neo_client

        mock_redis = MagicMock()
        mock_redis_factory.return_value = mock_redis

        ready_res = client.get("/health/ready")
        assert ready_res.status_code == status.HTTP_200_OK
        data = ready_res.json()
        assert data["status"] == "ready"
        assert "neo4j" in data["components"]
        assert data["components"]["neo4j"]["status"] == "ok"
        assert "latency_ms" in data["components"]["neo4j"]
        assert "redis" in data["components"]
        assert data["components"]["redis"]["status"] == "ok"
        assert "latency_ms" in data["components"]["redis"]

        # Failure / degradation case returns 503 with component breakdown
        mock_neo_client.verify_connectivity.side_effect = ConnectionError("Neo4j down")
        fail_res = client.get("/health/ready")
        assert fail_res.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        fail_data = fail_res.json()
        assert fail_data["status"] == "not_ready"
        assert fail_data["components"]["neo4j"]["status"] == "error"
        assert "Neo4j down" in fail_data["components"]["neo4j"]["error"]
        assert fail_data["components"]["redis"]["status"] == "ok"


def test_dashboard_polling_lifecycle_implementation():
    """Verify app.js implements clean lifecycle and guards for dashboard polling."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # Polling state variables
    assert "dashboardPollingIntervalId: null" in app_js_content
    assert "isDashboardPollingRunning: false" in app_js_content
    assert "consecutiveDashboardPollErrors: 0" in app_js_content

    # Lifecycle management functions
    assert "function startDashboardPolling()" in app_js_content
    assert "function stopDashboardPolling()" in app_js_content
    assert "async function pollDashboardLiveMetrics()" in app_js_content
    assert "setInterval(pollDashboardLiveMetrics, 10000)" in app_js_content

    # Concurrency and error guards
    assert "if (state.isDashboardPollingRunning) {" in app_js_content
    assert "if (document.hidden) {" in app_js_content
    assert "if (state.consecutiveDashboardPollErrors >= 5)" in app_js_content

    # Cleanup when switching away from profiling tab
    assert "if (targetTab !== 'profiling') {" in app_js_content
    assert "stopDashboardPolling();" in app_js_content

    # Cleanup on document visibility change
    assert "stopDashboardPolling();" in app_js_content


def test_dashboard_css_classes_and_responsive_rules():
    """Verify CSS has scope-unavailable, scope-disconnected, and 390px mobile rules."""
    repo_root = Path(__file__).resolve().parents[2]
    style_css = (FRONTEND_ASSET_DIR / "css" / "style.css").read_text(encoding="utf-8")

    # Scope badges
    assert ".scope-unavailable" in style_css
    assert ".scope-disconnected" in style_css
    assert ".metric-scope-badge" in style_css

    # Mobile responsive media queries (supports 390px mobile viewports)
    assert "@media (max-width: 480px)" in style_css
    assert "@media (max-width: 1024px)" in style_css


# ==============================================================================
# 11. R4-07G Batch 1: Data Integrity & Privacy Hardening Regression Tests
# ==============================================================================


def test_batch1_g_data_01_confidence_formatting_static_and_runtime():
    """G-DATA-01: Regression test for confidence formatting and elimination of fake 1.0.

    Verifies:
    1. Zero instances of `?? 1.0` fallback remain anywhere in frontend/js/app.js.
    2. formatConfidence helper exists and handles the full test matrix correctly.
    3. Tables, summaries, node inspectors, and edge inspectors use formatConfidence.
    """
    repo_root = Path(__file__).resolve().parents[2]
    app_js_path = FRONTEND_ASSET_DIR / "js" / "app.js"
    app_js_content = app_js_path.read_text(encoding="utf-8")

    # Static assertion 1: Absolutely zero ?? 1.0 fallbacks for confidence
    assert "?? 1.0" not in app_js_content, "Found forbidden '?? 1.0' confidence fallback in app.js"

    # Static assertion 2: formatConfidence definition exists
    assert "function formatConfidence(" in app_js_content

    # Static assertion 3: Used in Workbench tables and summary
    assert "formatConfidence(e.confidence_score)" in app_js_content
    assert "formatConfidence(r.confidence)" in app_js_content
    assert "formatConfidence(confSummary.mean_confidence)" in app_js_content

    # Static assertion 4: Used in Quarantine queue and detail
    assert "formatConfidence(r.confidence_score)" in app_js_content
    assert "formatConfidence(rec.confidence_score)" in app_js_content

    # Static assertion 5: Used in Graph Explorer node and edge inspectors
    assert "formatConfidence(d.confidence_score)" in app_js_content
    assert "formatConfidence(d.confidence)" in app_js_content

    # Runtime assertion via Node.js execution against the mandatory test matrix:
    # | Input | Expected |
    # | null | N/A |
    # | undefined | N/A |
    # | 0 | 0% |
    # | 0.5 | 50% |
    # | 1 | 100% |
    # | 0.987 | 99% |
    # | -0.1 | N/A |
    # | 1.1 | N/A |
    # | NaN | N/A |
    # | Infinity | N/A |
    # | "0.9" | N/A |
    node_script = """
    const { formatConfidence } = require('./tests/fixtures/legacy_frontend/js/app.js');
    const cases = [
      [null, "N/A"],
      [undefined, "N/A"],
      [0, "0%"],
      [0.5, "50%"],
      [1, "100%"],
      [0.987, "99%"],
      [-0.1, "N/A"],
      [1.1, "N/A"],
      [NaN, "N/A"],
      [Infinity, "N/A"],
      ["0.9", "N/A"]
    ];
    for (const [inp, expected] of cases) {
      const res = formatConfidence(inp);
      if (res !== expected) {
        console.error(`Mismatch for ${inp}: expected ${expected}, got ${res}`);
        process.exit(1);
      }
    }
    console.log("MATRIX_PASS");
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node matrix test failed: {proc.stderr}"
    assert "MATRIX_PASS" in proc.stdout


def test_batch1_g_data_02_workbench_to_graph_doc_id_sync():
    """G-DATA-02: Behavioral regression test for Workbench-to-Graph document ID synchronization.

    Exercises the actual initWorkbench event handlers (btnProcess, btnViewInGraph, btnClear):
    1. A successful response updates lastProcessedDocId using the canonical returned document ID.
    2. Editing the input afterward does not change the Graph Explorer target.
    3. A subsequent successful extraction updates the target.
    4. A failed extraction leaves Graph Explorer disabled and cannot navigate using failed doc ID.
    5. Clear resets the state and disables the button.
    6. Missing or malformed document_id is handled according to the verified backend contract.
    """
    repo_root = Path(__file__).resolve().parents[2]
    app_js_path = FRONTEND_ASSET_DIR / "js" / "app.js"
    app_js_content = app_js_path.read_text(encoding="utf-8")

    # Static assertion 1: state.lastProcessedDocId exists
    assert "lastProcessedDocId: null" in app_js_content

    # Static assertion 2: btnViewInGraph reads state.lastProcessedDocId
    assert "const docId = state.lastProcessedDocId;" in app_js_content
    assert "const docId = docIdInput.value.trim();" not in app_js_content

    # Static assertion 3: Cleared on clear and on pipeline failure
    assert "state.lastProcessedDocId = null;" in app_js_content

    # Behavioral execution via Node.js exercising the actual event handlers:
    node_script = """
    function createEl(id) {
      const listeners = {};
      return {
        id,
        value: "",
        checked: false,
        disabled: false,
        textContent: "",
        innerHTML: "",
        style: {},
        dataset: {},
        classList: { add() {}, remove() {}, contains() { return false; } },
        addEventListener(event, fn) {
          listeners[event] = listeners[event] || [];
          listeners[event].push(fn);
        },
        appendChild() {},
        remove() {},
        async click() {
          for (const fn of (listeners["click"] || [])) await fn();
        },
        focus() {}
      };
    }

    const elements = {};
    function getEl(id) {
      if (!elements[id]) elements[id] = createEl(id);
      return elements[id];
    }

    global.document = {
      getElementById: getEl,
      querySelector: getEl,
      querySelectorAll: () => [],
      createElement: (tag) => createEl(tag)
    };
    global.performance = { now: () => 100 };

    let mockFetchResponse = null;
    let mockFetchShouldFail = false;
    global.fetch = async (url, opts) => {
      if (mockFetchShouldFail) {
        return {
          ok: false,
          status: 500,
          json: async () => ({ detail: "Internal pipeline crash" })
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => mockFetchResponse
      };
    };

    const app = require('./tests/fixtures/legacy_frontend/js/app.js');

    // Wire up actual event handlers
    app.initWorkbench();

    async function runBehavioralTest() {
      const narrativeInput = getEl("narrative-input");
      const docIdInput = getEl("doc-id-input");
      const btnProcess = getEl("btn-process-narrative");
      const btnClear = getEl("btn-clear-narrative");
      const btnViewInGraph = getEl("btn-view-in-graph");
      const graphDocInput = getEl("graph-doc-id");

      // 1. Initial state check
      if (app.state.lastProcessedDocId !== null) process.exit(1);
      if (!btnViewInGraph.disabled) process.exit(2);

      // 2. Successful extraction 1: input DOC-USER-100 returns canonical DOC-CANONICAL-200
      narrativeInput.value = "Patient with acute bronchitis.";
      docIdInput.value = "DOC-USER-100";
      mockFetchResponse = {
        document_id: "DOC-CANONICAL-200",
        nodes: [],
        edges: [],
        confidence_summary: { mean_confidence: 0.95 }
      };
      await btnProcess.click();

      if (app.state.lastProcessedDocId !== "DOC-CANONICAL-200") process.exit(3);
      if (btnViewInGraph.disabled) process.exit(4);

      // 3. Mutate input to DOC-MUTATED-300 without processing:
      // Graph Explorer must still query DOC-CANONICAL-200
      docIdInput.value = "DOC-MUTATED-300";
      await btnViewInGraph.click();
      if (graphDocInput.value !== "DOC-CANONICAL-200") process.exit(5);

      // 4. Extraction 2 with DOC-USER-400 succeeds: updates target to DOC-CANONICAL-400
      docIdInput.value = "DOC-USER-400";
      mockFetchResponse = {
        document_id: "DOC-CANONICAL-400",
        nodes: [],
        edges: [],
        confidence_summary: { mean_confidence: 0.88 }
      };
      await btnProcess.click();
      if (app.state.lastProcessedDocId !== "DOC-CANONICAL-400") process.exit(6);

      // 5. Extraction 3 fails: invalidates state, disables button, cannot navigate
      docIdInput.value = "DOC-USER-500";
      mockFetchShouldFail = true;
      await btnProcess.click();
      if (app.state.lastProcessedDocId !== null) process.exit(7);
      if (!btnViewInGraph.disabled) process.exit(8);

      // 6. Clear button resets state and disables button
      app.state.lastProcessedDocId = "DOC-STALE";
      await btnClear.click();
      if (app.state.lastProcessedDocId !== null) process.exit(9);
      if (!btnViewInGraph.disabled) process.exit(10);

      // 7. Missing / malformed document_id handled according to backend contract
      mockFetchShouldFail = false;
      narrativeInput.value = "Valid text";
      docIdInput.value = "";
      mockFetchResponse = { document_id: "", nodes: [], edges: [] };
      await btnProcess.click();
      if (app.state.lastProcessedDocId !== null) process.exit(11);
      if (!btnViewInGraph.disabled) process.exit(12);

      console.log("BEHAVIORAL_PASS");
    }

    runBehavioralTest().catch(() => process.exit(99));
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node behavioral test failed: {proc.stderr}"
    assert "BEHAVIORAL_PASS" in proc.stdout


def test_batch1_g_data_03_quarantine_payload_phi_sanitizer():
    """G-DATA-03: Regression test for PHI protection and payload sanitization in Quarantine.

    Verifies:
    1. sanitizeQuarantineDraftPayload exists and uses an explicit allowlist policy.
    2. No raw clinical narrative, patient name, phone, email, or unvetted nested text is exposed.
    3. Contract-backed token validation blocks free-text smuggling in allowlisted key names.
    4. Safe metadata (document_id, status, confidence, entity_count) is preserved.
    5. Safe handling of empty, stringified, or malformed draft payloads.
    """
    repo_root = Path(__file__).resolve().parents[2]
    app_js_path = FRONTEND_ASSET_DIR / "js" / "app.js"
    app_js_content = app_js_path.read_text(encoding="utf-8")

    # Static assertion 1: sanitizeQuarantineDraftPayload exists
    assert "function sanitizeQuarantineDraftPayload(" in app_js_content
    assert "SAFE_QUARANTINE_PAYLOAD_KEYS" in app_js_content
    assert "SAFE_METADATA_KEYS" in app_js_content

    # Static assertion 2: selectQuarantineRecord uses sanitizeQuarantineDraftPayload and textContent
    assert "sanitizeQuarantineDraftPayload(rec ? rec.draft_payload : null, rec)" in app_js_content
    assert "payloadEl.textContent = JSON.stringify(sanitizedPayload, null, 2);" in app_js_content
    assert "payloadEl.innerHTML" not in app_js_content

    # Runtime assertion via Node.js with the synthetic PHI test fixture
    synthetic_fixture = {
        "document_id": "DOC-SYNTHETIC-001",
        "status": "PENDING",
        "confidence": 0.82,
        "metadata": {
            "source": "synthetic-test",
            "entity_count": 3,
            "pipeline_version": "v4.0.0",
        },
        "clinical_narrative": "SYNTHETIC_RAW_NARRATIVE_MUST_NOT_APPEAR",
        "patient_name": "SYNTHETIC_PATIENT_NAME",
        "phone": "0000000000",
        "email": "synthetic@example.invalid",
        "nested": {
            "raw_text": "SYNTHETIC_NESTED_RAW_TEXT_MUST_NOT_APPEAR",
        },
        "items": [
            {
                "narrative": "SYNTHETIC_ARRAY_NARRATIVE_MUST_NOT_APPEAR",
            }
        ],
        "entities": [
            {
                "id": "e_safe_1",
                "label": "Condition",
                "canonical_id": "SNOMED:195967001",
                "confidence_score": 0.95,
                "provenance_offsets": [10, 25],
            },
            {
                "id": "e_smuggle_label",
                "label": "Smuggled clinical narrative in label",
                "canonical_id": "SNOMED:999",
            },
            {
                "id": "e_smuggle_canon",
                "label": "Medication",
                "canonical_id": "Smuggled patient note in canonical id",
            },
        ],
        "relations": [
            {
                "source": "e_safe_1",
                "target": "e_safe_2",
                "relation": "TREATS",
                "confidence": 0.85,
                "provenance_offsets": [30, 45],
            },
            {
                "source": "e_1",
                "target": "e_2",
                "relation": "SMUGGLED RELATION PREDICATE WITH SPACES",
            },
        ],
    }

    node_script = f"""
    const {{ sanitizeQuarantineDraftPayload }} = require('./tests/fixtures/legacy_frontend/js/app.js');
    const fixture = {json.dumps(synthetic_fixture)};
    const rec = {{
      record_id: 'QR-TEST-001',
      document_id: 'DOC-SYNTHETIC-001',
      confidence_score: 0.82
    }};

    const sanitized = sanitizeQuarantineDraftPayload(fixture, rec);
    const jsonStr = JSON.stringify(sanitized);

    // 1. Safe metadata preserved
    if (sanitized.document_id !== 'DOC-SYNTHETIC-001') process.exit(1);
    if (sanitized.status !== 'PENDING') process.exit(2);
    if (sanitized.confidence !== 0.82) process.exit(3);
    if (!sanitized.metadata || sanitized.metadata.source !== 'synthetic-test') process.exit(4);
    if (sanitized.metadata.entity_count !== 3) process.exit(5);

    // 2. Raw clinical narrative must NOT appear
    if (jsonStr.includes('SYNTHETIC_RAW_NARRATIVE_MUST_NOT_APPEAR')) process.exit(10);

    // 3. Synthetic patient name must NOT appear
    if (jsonStr.includes('SYNTHETIC_PATIENT_NAME')) process.exit(11);

    // 4. Synthetic phone / email must NOT appear
    if (jsonStr.includes('0000000000')) process.exit(12);
    if (jsonStr.includes('synthetic@example.invalid')) process.exit(13);

    // 5. Nested raw text must NOT appear
    if (jsonStr.includes('SYNTHETIC_NESTED_RAW_TEXT_MUST_NOT_APPEAR')) process.exit(14);

    // 6. Array nested narrative must NOT appear
    if (jsonStr.includes('SYNTHETIC_ARRAY_NARRATIVE_MUST_NOT_APPEAR')) process.exit(15);

    // 7. Smuggled text in label/canonical_id/relation must NOT appear
    if (jsonStr.includes('Smuggled clinical narrative in label')) process.exit(16);
    if (jsonStr.includes('Smuggled patient note in canonical id')) process.exit(17);
    if (jsonStr.includes('SMUGGLED RELATION PREDICATE WITH SPACES')) process.exit(18);

    // 8. Safe entities and relations are retained
    if (!jsonStr.includes('Condition')) process.exit(19);
    if (!jsonStr.includes('TREATS')) process.exit(20);

    // 9. Unknown top-level keys must be stripped
    if ('clinical_narrative' in sanitized) process.exit(21);
    if ('patient_name' in sanitized) process.exit(22);
    if ('phone' in sanitized) process.exit(23);
    if ('email' in sanitized) process.exit(24);
    if ('nested' in sanitized) process.exit(25);
    if ('items' in sanitized) process.exit(26);

    // 10. Test when draft_payload is null/missing (fallback safe summary)
    const emptySanitized = sanitizeQuarantineDraftPayload(null, {{
      record_id: 'QR-EMPTY-001',
      document_id: 'DOC-SAFE-001',
      confidence_score: 0.45,
      status: 'PENDING'
    }});
    if (emptySanitized.document_id !== 'DOC-SAFE-001') process.exit(30);
    if (emptySanitized.record_id !== 'QR-EMPTY-001') process.exit(31);

    // 11. Test stringified JSON payload with PHI
    const stringifiedFixture = JSON.stringify(fixture);
    const sanitizedFromString = sanitizeQuarantineDraftPayload(stringifiedFixture, rec);
    const jsonStr2 = JSON.stringify(sanitizedFromString);
    if (jsonStr2.includes('SYNTHETIC_RAW_NARRATIVE_MUST_NOT_APPEAR')) process.exit(40);
    if (jsonStr2.includes('SYNTHETIC_PATIENT_NAME')) process.exit(41);

    // 12. Non-JSON string payload rejected safely
    const nonJson = sanitizeQuarantineDraftPayload("Patient narrative raw notes...", rec);
    if (JSON.stringify(nonJson).includes("Patient narrative")) process.exit(50);

    console.log("PHI_PROTECTION_PASS");
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node PHI sanitizer test failed: {proc.stderr}"
    assert "PHI_PROTECTION_PASS" in proc.stdout


def test_batch1_g_data_03_quarantine_detail_actual_render_path():
    """G-DATA-03: Exercise the actual Quarantine Detail render path (selectQuarantineRecord).

    Verifies:
    1. Invokes the actual selectQuarantineRecord render function used by Quarantine Detail.
    2. Supplies synthetic data containing raw narrative, patient identifiers, nested objects,
       arrays, and XSS markup strings.
    3. Inspects the final #q-detail-payload textContent.
    4. Confirms zero synthetic sensitive markers appear.
    5. Confirms safe metadata remains visible.
    6. Confirms XSS payload is inert plain text, never interpreted as markup.
    7. Confirms no sensitive payload is logged or written to browser storage.
    """
    repo_root = Path(__file__).resolve().parents[2]

    node_script = """
    function createEl(id) {
      return {
        id,
        value: "",
        textContent: "",
        innerHTML: "",
        style: {},
        classList: { add() {}, remove() {}, contains() { return false; } }
      };
    }

    const elements = {};
    function getEl(id) {
      if (!elements[id]) elements[id] = createEl(id);
      return elements[id];
    }

    const storageLog = [];
    global.window = {
      localStorage: {
        setItem(k, v) { storageLog.push({ storage: 'local', key: k, val: v }); }
      },
      sessionStorage: {
        setItem(k, v) { storageLog.push({ storage: 'session', key: k, val: v }); }
      }
    };

    global.document = {
      getElementById: getEl,
      querySelector: getEl,
      querySelectorAll: () => []
    };

    const app = require('./tests/fixtures/legacy_frontend/js/app.js');

    const syntheticSensitiveRecord = {
      record_id: 'QR-SYNTH-RENDER-001',
      document_id: 'DOC-SYNTH-RENDER-001',
      status: 'PENDING',
      confidence_score: 0.72,
      quarantine_reason: 'Confidence safety rule triggered',
      draft_payload: {
        clinical_narrative: 'CRITICAL_RAW_CLINICAL_NARRATIVE_MUST_BE_BLOCKED',
        patient_name: 'PATIENT_FULL_NAME_MUST_BE_BLOCKED',
        phone: '123-456-7890',
        email: 'patient@hospital.invalid',
        xss_string: '<img src=x onerror=alert(1)>',
        nested: {
          raw_text: 'NESTED_RAW_CLINICAL_TEXT_MUST_BE_BLOCKED'
        },
        items: [
          { narrative: 'ARRAY_NARRATIVE_MUST_BE_BLOCKED' }
        ],
        metadata: {
          source: 'synthetic_pipeline',
          entity_count: 4,
          pipeline_version: 'v4.0.0'
        },
        entities: [
          {
            id: 'ent_1',
            label: 'Condition',
            canonical_id: 'SNOMED:195967001',
            confidence_score: 0.95,
            provenance_offsets: [10, 25]
          },
          {
            id: 'ent_smuggle',
            label: 'Smuggled patient note narrative sentence here',
            canonical_id: 'SNOMED:999'
          }
        ]
      }
    };

    // Execute actual render path
    app.selectQuarantineRecord(syntheticSensitiveRecord);

    const payloadEl = getEl('q-detail-payload');
    const renderedText = payloadEl.textContent;

    // 1. Safe metadata remains visible
    if (!renderedText.includes('DOC-SYNTH-RENDER-001')) process.exit(1);
    if (!renderedText.includes('QR-SYNTH-RENDER-001')) process.exit(2);
    if (!renderedText.includes('PENDING')) process.exit(3);
    if (!renderedText.includes('synthetic_pipeline')) process.exit(4);
    if (!renderedText.includes('SNOMED:195967001')) process.exit(5);

    // 2. Sensitive markers must NOT appear
    if (renderedText.includes('CRITICAL_RAW_CLINICAL_NARRATIVE_MUST_BE_BLOCKED')) process.exit(10);
    if (renderedText.includes('PATIENT_FULL_NAME_MUST_BE_BLOCKED')) process.exit(11);
    if (renderedText.includes('123-456-7890')) process.exit(12);
    if (renderedText.includes('patient@hospital.invalid')) process.exit(13);
    if (renderedText.includes('NESTED_RAW_CLINICAL_TEXT_MUST_BE_BLOCKED')) process.exit(14);
    if (renderedText.includes('ARRAY_NARRATIVE_MUST_BE_BLOCKED')) process.exit(15);
    if (renderedText.includes('Smuggled patient note narrative')) process.exit(16);

    // 3. XSS payload is never interpreted as HTML markup
    if (payloadEl.innerHTML !== '') process.exit(20);

    // 4. No storage writes occurred
    if (storageLog.length > 0) process.exit(30);

    console.log('RENDER_PATH_PASS');
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node render-path test failed: {proc.stderr}"
    assert "RENDER_PATH_PASS" in proc.stdout


def test_batch1_quarantine_backend_contract_compatibility(
    client: TestClient,
    auth_physician: dict[str, str],
):
    """Verify backend quarantine contract adheres to QuarantineListResponse without leaking PHI.

    Tests both:
    1. Live endpoint invocation (recording live database record count).
    2. Controlled synthetic backend fixture to strictly exercise record-level type assertions.
    """
    # 1. Live endpoint inspection
    live_response = client.get("/api/v1/quarantine/", headers=auth_physician)
    assert live_response.status_code == status.HTTP_200_OK
    live_data = live_response.json()

    assert "records" in live_data
    assert "total_records" in live_data
    assert isinstance(live_data["records"], list)
    assert isinstance(live_data["total_records"], int)

    # 2. Controlled synthetic backend fixture test to strictly exercise record-level assertions
    synthetic_sink_record = {
        "record_id": "QR-SYNTH-RECORD-001",
        "document_id": "DOC-SYNTH-RECORD-001",
        "quarantined_at": "2026-11-05T01:00:00Z",
        "status": "PENDING",
        "confidence_score": 0.45,
        "entity_count": 1,
        "relationship_count": 0,
        "reason": "Confidence threshold violation (< 0.70)",
    }

    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_get_sink:
        mock_sink = MagicMock()
        mock_sink.get_quarantine_records.return_value = [synthetic_sink_record]
        mock_get_sink.return_value = mock_sink

        response = client.get("/api/v1/quarantine/", headers=auth_physician)
        assert response.status_code == status.HTTP_200_OK
        data = response.json()

        assert data["total_records"] == 1
        assert len(data["records"]) == 1

        rec = data["records"][0]
        # Strict type and shape assertions
        assert isinstance(rec["record_id"], str) and rec["record_id"] == "QR-SYNTH-RECORD-001"
        assert isinstance(rec["document_id"], str) and rec["document_id"] == "DOC-SYNTH-RECORD-001"
        assert isinstance(rec["status"], str) and rec["status"] == "PENDING"
        assert isinstance(rec["confidence_score"], float) and rec["confidence_score"] == 0.45
        assert isinstance(rec["entity_count"], int) and rec["entity_count"] == 1
        assert isinstance(rec["relationship_count"], int) and rec["relationship_count"] == 0
        assert (
            isinstance(rec["quarantine_reason"], str)
            and rec["quarantine_reason"] == "Confidence threshold violation (< 0.70)"
        )
        assert isinstance(rec["created_at"], str)

        # Assert no sensitive/raw keys
        assert "clinical_narrative" not in rec
        assert "raw_narrative" not in rec
        assert "patient_name" not in rec
        assert "ssn" not in rec
        assert "phone" not in rec
        assert "email" not in rec
        assert "draft_payload" not in rec


def test_batch2_responsive_header_legend_toast_css():
    """G-RESP-01, G-RESP-02, G-RESP-03: Verify responsive layout rules in style.css."""
    repo_root = Path(__file__).resolve().parents[2]
    css_path = FRONTEND_ASSET_DIR / "css" / "style.css"
    css_content = css_path.read_text(encoding="utf-8")

    # G-RESP-01: Header responsive wrapping rules at 768px
    assert "@media (max-width: 768px)" in css_content
    assert ".app-header" in css_content
    assert "flex-direction: column;" in css_content
    assert ".header-controls" in css_content
    assert "flex-wrap: wrap;" in css_content

    # G-RESP-01: Header mobile rules at 480px
    assert "@media (max-width: 480px)" in css_content
    assert ".brand" in css_content
    assert ".health-status-bar" in css_content
    assert ".auth-selector-wrapper" in css_content

    # G-RESP-02: Graph legend wrap
    assert "flex-wrap: wrap;" in css_content
    assert "max-width: calc(100% - 24px);" in css_content
    assert "max-width: calc(100% - 16px);" in css_content

    # G-RESP-03: Toast container mobile constraints
    assert ".toast-container" in css_content
    assert "left: 12px;" in css_content
    assert "right: 12px;" in css_content
    assert "word-break: break-word;" in css_content

    # Focus visible on tabs
    assert ".tab-btn:focus-visible" in css_content


def test_batch2_wai_aria_tabs_dom_structure():
    """G-A11Y-01: Verify WAI-ARIA tab semantics and linkage in index.html."""
    repo_root = Path(__file__).resolve().parents[2]
    html_path = FRONTEND_ASSET_DIR / "index.html"
    html_content = html_path.read_text(encoding="utf-8")

    # Tablist semantics on nav
    assert 'role="tablist"' in html_content
    assert 'aria-label="Clinical Workstation Workspaces"' in html_content

    # Tab buttons semantics and linkage
    expected_tabs = [
        ("tab-btn-workbench", "workbench", "tab-workbench", True),
        ("tab-btn-quarantine", "quarantine", "tab-quarantine", False),
        ("tab-btn-batch", "batch", "tab-batch", False),
        ("tab-btn-graph", "graph", "tab-graph", False),
        ("tab-btn-profiling", "profiling", "tab-profiling", False),
    ]

    for btn_id, data_tab, panel_id, is_active in expected_tabs:
        assert f'id="{btn_id}"' in html_content
        assert f'data-tab="{data_tab}"' in html_content
        assert f'aria-controls="{panel_id}"' in html_content
        assert 'role="tab"' in html_content

        if is_active:
            expected_tab_btn = (
                f'id="{btn_id}" data-tab="{data_tab}" role="tab" aria-selected="true"'
            )
            assert expected_tab_btn in html_content
            assert f'aria-controls="{panel_id}" tabindex="0"' in html_content
        else:
            expected_tab_btn = (
                f'id="{btn_id}" data-tab="{data_tab}" role="tab" aria-selected="false"'
            )
            assert expected_tab_btn in html_content
            assert f'aria-controls="{panel_id}" tabindex="-1"' in html_content

        # Panel semantics
        expected_panel = (
            f'id="{panel_id}" role="tabpanel" aria-labelledby="{btn_id}" tabindex="0"'
        )
        assert expected_panel in html_content


def test_batch2_tab_navigation_and_hash_lifecycle_behavioral():
    """G-UX-01: Behavioral test for URL hash navigation, restoration, and back/forward."""
    repo_root = Path(__file__).resolve().parents[2]

    node_script = """
    function createMockElement(id, dataTab) {
      const listeners = {};
      const attrs = {};
      const classList = new Set();
      return {
        id,
        listeners,
        classList: {
          add(c) { classList.add(c); },
          remove(c) { classList.delete(c); },
          contains(c) { return classList.has(c); }
        },
        getAttribute(k) { return k === 'data-tab' ? dataTab : attrs[k]; },
        setAttribute(k, v) { attrs[k] = String(v); },
        addEventListener(event, fn) {
          if (!listeners[event]) listeners[event] = [];
          listeners[event].push(fn);
        },
        async click() {
          if (listeners['click']) {
            for (const fn of listeners['click']) {
              await fn({ target: this, preventDefault() {} });
            }
          }
        },
        focus() { this.hasFocus = true; }
      };
    }

    const tabNames = ['workbench', 'quarantine', 'batch', 'graph', 'profiling'];
    const tabButtons = tabNames.map(name => createMockElement(`tab-btn-${name}`, name));
    const tabPanels = tabNames.map(name => createMockElement(`tab-${name}`, name));

    // Initially activate workbench
    tabButtons[0].classList.add('active');
    tabButtons[0].setAttribute('aria-selected', 'true');
    tabButtons[0].setAttribute('tabindex', '0');
    tabPanels[0].classList.add('active');

    for (let i = 1; i < tabButtons.length; i++) {
      tabButtons[i].setAttribute('aria-selected', 'false');
      tabButtons[i].setAttribute('tabindex', '-1');
    }

    const elementsById = {};
    tabButtons.forEach(b => elementsById[b.id] = b);
    tabPanels.forEach(p => elementsById[p.id] = p);

    const windowListeners = {};
    global.window = {
      location: { hash: '' },
      history: { replaceState(s, t, url) { global.window.location.hash = url; } },
      addEventListener(event, fn) {
        if (!windowListeners[event]) windowListeners[event] = [];
        windowListeners[event].push(fn);
      },
      async dispatchWindowEvent(event) {
        if (windowListeners[event]) {
          for (const fn of windowListeners[event]) {
            await fn();
          }
        }
      }
    };

    global.fetch = async () => ({
      ok: true,
      status: 200,
      async json() { return { status: 'ready', records: [], total_records: 0 }; }
    });

    global.document = {
      querySelectorAll(selector) {
        if (selector === '.tab-btn') return tabButtons;
        if (selector === '.tab-panel') return tabPanels;
        return [];
      },
      querySelector(selector) {
        for (const btn of tabButtons) {
          if (selector === `.tab-btn[data-tab="${btn.getAttribute('data-tab')}"]`) return btn;
        }
        return null;
      },
      getElementById(id) { return elementsById[id] || null; }
    };

    const app = require('./tests/fixtures/legacy_frontend/js/app.js');

    async function runTest() {
      // 1. Verify Hash maps exist and match canonical specifications
      if (app.TAB_HASH_MAP.workbench !== '#workbench') process.exit(1);
      if (app.TAB_HASH_MAP.quarantine !== '#quarantine') process.exit(2);
      if (app.TAB_HASH_MAP.batch !== '#batch-monitor') process.exit(3);
      if (app.TAB_HASH_MAP.graph !== '#graph-explorer') process.exit(4);
      if (app.TAB_HASH_MAP.profiling !== '#system-dashboard') process.exit(5);

      // 2. Initialize navigation
      app.initTabNavigation();

      // 3. Click tab button (Quarantine)
      await tabButtons[1].click();
      if (!tabButtons[1].classList.contains('active')) process.exit(10);
      if (tabButtons[1].getAttribute('aria-selected') !== 'true') process.exit(11);
      if (tabButtons[0].classList.contains('active')) process.exit(12);
      if (!tabPanels[1].classList.contains('active')) process.exit(13);
      if (global.window.location.hash !== '#quarantine') process.exit(14);

      // 4. Click Batch Monitor tab
      await tabButtons[2].click();
      if (global.window.location.hash !== '#batch-monitor') process.exit(15);
      if (!tabPanels[2].classList.contains('active')) process.exit(16);

      // 5. Browser Back/Forward navigation simulation via hashchange
      global.window.location.hash = '#graph-explorer';
      await global.window.dispatchWindowEvent('hashchange');
      if (app.state.activeTab !== 'graph') process.exit(20);
      if (!tabButtons[3].classList.contains('active')) process.exit(21);
      if (!tabPanels[3].classList.contains('active')) process.exit(22);

      // 6. Invalid hash fallback to workbench
      global.window.location.hash = '#nonexistent-unknown-hash';
      await global.window.dispatchWindowEvent('hashchange');
      if (app.state.activeTab !== 'workbench') process.exit(23);
      if (!tabButtons[0].classList.contains('active')) process.exit(24);
      if (!tabPanels[0].classList.contains('active')) process.exit(25);

      // 7. Initial Page load restore test without unsolicited side-effects
      global.window.location.hash = '#quarantine';
      app.initTabNavigation();
      if (app.state.activeTab !== 'quarantine') process.exit(30);
      if (!tabPanels[1].classList.contains('active')) process.exit(31);

      console.log('TAB_HASH_LIFECYCLE_PASS');
      process.exit(0);
    }

    runTest().catch(() => process.exit(99));
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node tab navigation behavioral test failed: {proc.stderr}"
    assert "TAB_HASH_LIFECYCLE_PASS" in proc.stdout


def test_batch2_keyboard_navigation_wai_aria_behavioral():
    """G-A11Y-01: Behavioral test for arrow key, home, and end keyboard navigation."""
    repo_root = Path(__file__).resolve().parents[2]

    node_script = """
    function createMockElement(id, dataTab) {
      const listeners = {};
      const attrs = {};
      const classList = new Set();
      return {
        id,
        listeners,
        hasFocus: false,
        classList: {
          add(c) { classList.add(c); },
          remove(c) { classList.delete(c); },
          contains(c) { return classList.has(c); }
        },
        getAttribute(k) { return k === 'data-tab' ? dataTab : attrs[k]; },
        setAttribute(k, v) { attrs[k] = String(v); },
        addEventListener(event, fn) {
          if (!listeners[event]) listeners[event] = [];
          listeners[event].push(fn);
        },
        async dispatchKeyEvent(key) {
          if (listeners['keydown']) {
            for (const fn of listeners['keydown']) {
              await fn({ key, preventDefault() {} });
            }
          }
        },
        focus() { this.hasFocus = true; }
      };
    }

    const tabNames = ['workbench', 'quarantine', 'batch', 'graph', 'profiling'];
    const tabButtons = tabNames.map(name => createMockElement(`tab-btn-${name}`, name));
    const tabPanels = tabNames.map(name => createMockElement(`tab-${name}`, name));

    const elementsById = {};
    tabButtons.forEach(b => elementsById[b.id] = b);
    tabPanels.forEach(p => elementsById[p.id] = p);

    global.window = {
      location: { hash: '' },
      addEventListener() {}
    };

    global.fetch = async () => ({
      ok: true,
      status: 200,
      async json() { return { status: 'ready', records: [], total_records: 0 }; }
    });

    global.document = {
      querySelectorAll(selector) {
        if (selector === '.tab-btn') return tabButtons;
        if (selector === '.tab-panel') return tabPanels;
        return [];
      },
      querySelector(selector) {
        for (const btn of tabButtons) {
          if (selector === `.tab-btn[data-tab="${btn.getAttribute('data-tab')}"]`) return btn;
        }
        return null;
      },
      getElementById(id) { return elementsById[id] || null; }
    };

    const app = require('./tests/fixtures/legacy_frontend/js/app.js');
    app.initTabNavigation();

    async function runTest() {
      // Initially, index 0 (workbench) is active
      if (app.state.activeTab !== 'workbench') process.exit(1);

      // 1. ArrowRight from index 0 -> index 1 (quarantine)
      await tabButtons[0].dispatchKeyEvent('ArrowRight');
      if (app.state.activeTab !== 'quarantine') process.exit(10);
      if (!tabButtons[1].hasFocus) process.exit(11);
      if (tabButtons[1].getAttribute('aria-selected') !== 'true') process.exit(12);
      if (tabButtons[1].getAttribute('tabindex') !== '0') process.exit(13);
      if (tabButtons[0].getAttribute('tabindex') !== '-1') process.exit(14);
      if (global.window.location.hash !== '#quarantine') process.exit(15);

      // 2. ArrowRight sequentially to the end: batch (2), graph (3), profiling (4)
      await tabButtons[1].dispatchKeyEvent('ArrowRight');
      if (app.state.activeTab !== 'batch') process.exit(20);

      await tabButtons[2].dispatchKeyEvent('ArrowRight');
      if (app.state.activeTab !== 'graph') process.exit(21);

      await tabButtons[3].dispatchKeyEvent('ArrowRight');
      if (app.state.activeTab !== 'profiling') process.exit(22);

      // 3. ArrowRight from index 4 wraps back to index 0 (workbench)
      await tabButtons[4].dispatchKeyEvent('ArrowRight');
      if (app.state.activeTab !== 'workbench') process.exit(23);

      // 4. ArrowLeft from index 0 wraps backward to index 4 (profiling)
      await tabButtons[0].dispatchKeyEvent('ArrowLeft');
      if (app.state.activeTab !== 'profiling') process.exit(30);

      // 5. Home key jumps directly to index 0 (workbench)
      await tabButtons[4].dispatchKeyEvent('Home');
      if (app.state.activeTab !== 'workbench') process.exit(40);

      // 6. End key jumps directly to index 4 (profiling)
      await tabButtons[0].dispatchKeyEvent('End');
      if (app.state.activeTab !== 'profiling') process.exit(50);

      console.log('KEYBOARD_NAV_PASS');
      process.exit(0);
    }

    runTest().catch(() => process.exit(99));
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node keyboard navigation behavioral test failed: {proc.stderr}"
    assert "KEYBOARD_NAV_PASS" in proc.stdout


def test_batch2_workbench_clear_preset_reset_behavioral():
    """G-UX-02: Verify clicking Clear resets the preset selector and maintains state."""
    repo_root = Path(__file__).resolve().parents[2]

    node_script = """
    function createMockElement(id) {
      const listeners = {};
      const classList = new Set();
      return {
        id,
        value: '',
        textContent: '',
        innerHTML: '',
        disabled: false,
        dataset: {},
        classList: {
          add(c) { classList.add(c); },
          remove(c) { classList.delete(c); },
          contains(c) { return classList.has(c); }
        },
        addEventListener(event, fn) {
          if (!listeners[event]) listeners[event] = [];
          listeners[event].push(fn);
        },
        async click() {
          if (listeners['click']) {
            for (const fn of listeners['click']) {
              await fn({ target: this, preventDefault() {} });
            }
          }
        },
        async change(val) {
          this.value = val;
          if (listeners['change']) {
            for (const fn of listeners['change']) {
              await fn({ target: this, preventDefault() {} });
            }
          }
        }
      };
    }

    const elements = {};
    function getEl(id) {
      if (!elements[id]) elements[id] = createMockElement(id);
      return elements[id];
    }

    global.document = {
      getElementById: getEl,
      querySelector: getEl,
      querySelectorAll: () => []
    };

    const app = require('./tests/fixtures/legacy_frontend/js/app.js');
    app.initWorkbench();

    async function runTest() {
      const presetsSelect = getEl('narrative-presets');
      const narrativeInput = getEl('narrative-input');
      const docIdInput = getEl('doc-id-input');
      const btnClear = getEl('btn-clear-narrative');
      const btnViewInGraph = getEl('btn-view-in-graph');

      // 1. Select a preset (bronchitis)
      await presetsSelect.change('bronchitis');
      if (presetsSelect.value !== 'bronchitis') process.exit(1);
      if (!narrativeInput.value.includes('acute bronchitis')) process.exit(2);
      if (docIdInput.value !== 'DOC-BRONCHITIS-001') process.exit(3);

      // 2. Set lastProcessedDocId and enable graph button
      app.state.lastProcessedDocId = 'DOC-CANONICAL-TEST';
      btnViewInGraph.disabled = false;

      // 3. Click btnClear
      await btnClear.click();

      // 4. Verify G-UX-02: preset dropdown is reset to empty default
      if (presetsSelect.value !== '') process.exit(10);
      if (narrativeInput.value !== '') process.exit(11);

      // 5. Verify Batch 1 G-DATA-02 regression: document target is invalidated and button disabled
      if (app.state.lastProcessedDocId !== null) process.exit(20);
      if (!btnViewInGraph.disabled) process.exit(21);

      // 6. User can re-select the same preset immediately without getting blocked
      await presetsSelect.change('bronchitis');
      if (presetsSelect.value !== 'bronchitis') process.exit(30);
      if (docIdInput.value !== 'DOC-BRONCHITIS-001') process.exit(31);

      console.log('WORKBENCH_CLEAR_PRESET_PASS');
      process.exit(0);
    }

    runTest().catch(() => process.exit(99));
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node preset reset behavioral test failed: {proc.stderr}"
    assert "WORKBENCH_CLEAR_PRESET_PASS" in proc.stdout


def test_batch2_health_polling_visibility_lifecycle_behavioral():
    """G-UX-03: Verify health checker pauses polling when tab is hidden and resumes on visible."""
    repo_root = Path(__file__).resolve().parents[2]

    node_script = """
    function createMockElement(id) {
      return {
        id,
        textContent: '',
        className: ''
      };
    }

    const elements = {};
    function getEl(id) {
      if (!elements[id]) elements[id] = createMockElement(id);
      return elements[id];
    }

    let docListeners = {};
    let isDocHidden = false;

    global.document = {
      getElementById: getEl,
      querySelector: getEl,
      querySelectorAll: () => [],
      get hidden() { return isDocHidden; },
      set hidden(v) { isDocHidden = v; },
      addEventListener(event, fn) {
        if (!docListeners[event]) docListeners[event] = [];
        docListeners[event].push(fn);
      },
      async dispatchDocEvent(event) {
        if (docListeners[event]) {
          for (const fn of docListeners[event]) {
            await fn();
          }
        }
      }
    };

    let fetchCount = 0;
    let pendingFetchResolver = null;
    let simulateDelay = false;

    global.fetch = async (url) => {
      fetchCount++;
      if (simulateDelay) {
        await new Promise(resolve => { pendingFetchResolver = resolve; });
      }
      return {
        ok: true,
        status: 200,
        async json() {
          return {
            status: 'ready',
            components: {
              neo4j: { status: 'ok', latency_ms: 12 },
              redis: { status: 'ok', latency_ms: 3 }
            }
          };
        }
      };
    };

    const app = require('./tests/fixtures/legacy_frontend/js/app.js');

    async function runTest() {
      // 1. Initial health check when hidden: NO request, NO interval
      global.document.hidden = true;
      const hiddenChecker = app.initHealthChecker();
      if (fetchCount !== 0) process.exit(1);
      if (hiddenChecker.getIntervalId() !== null) process.exit(2);
      if (app.state.healthPollingIntervalId !== null) process.exit(3);

      // Reset for visible test
      docListeners = {};
      global.document.hidden = false;
      const checker = app.initHealthChecker();

      // 2. Initial health check when visible: exactly 1 request and 1 interval
      await new Promise(r => setTimeout(r, 20));
      if (fetchCount !== 1) process.exit(10);
      if (checker.getIntervalId() === null) process.exit(11);
      if (app.state.healthPollingIntervalId === null) process.exit(12);

      const valApi = getEl('val-api');
      if (valApi.textContent !== 'ONLINE') process.exit(13);

      // 3. Visible -> hidden: interval is stopped and becomes null
      global.document.hidden = true;
      await global.document.dispatchDocEvent('visibilitychange');
      if (checker.getIntervalId() !== null) process.exit(20);
      if (app.state.healthPollingIntervalId !== null) process.exit(21);

      // While hidden: checkHealth() must NOT increment fetchCount
      await checker.checkHealth();
      if (fetchCount !== 1) process.exit(22);

      // 4. Hidden -> visible: immediate probe and exactly 1 interval
      global.document.hidden = false;
      await global.document.dispatchDocEvent('visibilitychange');
      await new Promise(r => setTimeout(r, 20));
      if (fetchCount !== 2) process.exit(30);
      if (checker.getIntervalId() === null) process.exit(31);

      // 5. Multiple hidden/visible transitions: no duplicate intervals or listeners
      for (let i = 0; i < 5; i++) {
        global.document.hidden = true;
        await global.document.dispatchDocEvent('visibilitychange');
        if (checker.getIntervalId() !== null) process.exit(40);

        global.document.hidden = false;
        await global.document.dispatchDocEvent('visibilitychange');
        if (checker.getIntervalId() === null) process.exit(41);
      }
      if (docListeners['visibilitychange'].length !== 1) process.exit(42);

      // 6. Request pending while tab transitions hidden -> visible:
      // Concurrency guard prevents overlap
      simulateDelay = true;
      const pendingCheck = checker.checkHealth();
      if (!checker.getIsHealthChecking()) process.exit(50);

      global.document.hidden = true;
      await global.document.dispatchDocEvent('visibilitychange');
      global.document.hidden = false;
      await global.document.dispatchDocEvent('visibilitychange');

      const preCount = fetchCount;
      if (pendingFetchResolver) {
        pendingFetchResolver();
        pendingFetchResolver = null;
      }
      await pendingCheck;
      simulateDelay = false;

      if (fetchCount !== preCount) process.exit(51);
      if (checker.getIsHealthChecking()) process.exit(52);

      // 7. Calling startHealthPolling multiple times: still only 1 interval
      const activeId = checker.getIntervalId();
      checker.startHealthPolling();
      checker.startHealthPolling();
      if (checker.getIntervalId() !== activeId) process.exit(60);

      // 8. Calling stopHealthPolling multiple times: safe, no errors, interval remains null
      checker.stopHealthPolling();
      checker.stopHealthPolling();
      checker.stopHealthPolling();
      if (checker.getIntervalId() !== null) process.exit(70);

      // 9. Independent lifecycle: Batch Monitor & System Dashboard remain untouched
      if (app.state.batchPollingIntervalId !== null) process.exit(80);
      if (app.state.dashboardPollingIntervalId !== null) process.exit(81);

      console.log('HEALTH_VISIBILITY_PASS');
      process.exit(0);
    }

    runTest().catch(() => process.exit(99));
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node health visibility behavioral test failed: {proc.stderr}"
    assert "HEALTH_VISIBILITY_PASS" in proc.stdout


# =============================================================================
# R4-07G Batch 3: Accessibility, UI Consistency & Final UX Polish Tests
# =============================================================================


def test_batch3_semantic_structure():
    """G-A11Y-02 & G-A11Y-03: Verify single H1, landmark regions and heading hierarchy."""
    repo_root = Path(__file__).resolve().parents[2]
    html_content = (FRONTEND_ASSET_DIR / "index.html").read_text(encoding="utf-8")
    css_content = (FRONTEND_ASSET_DIR / "css" / "style.css").read_text(encoding="utf-8")

    # Exactly one H1 in the document
    h1_matches = re.findall(r"<h1[^>]*>(.*?)</h1>", html_content, re.IGNORECASE | re.DOTALL)
    assert len(h1_matches) == 1, f"Expected exactly 1 H1, found {len(h1_matches)}: {h1_matches}"
    assert "MedText2KG" in h1_matches[0]
    assert '<h1 class="brand-title">MedText2KG</h1>' in html_content

    # CSS preserves exact visual styling of brand-title without layout shift
    assert ".brand-title {" in css_content
    assert "font-size: 1.15rem;" in css_content
    assert "margin: 0;" in css_content

    # Main landmark region exists with id and tabindex for accessible focus management
    assert '<main class="main-container" id="main-content" tabindex="-1">' in html_content

    # Heading hierarchy: Card titles use h2, subheadings inside use h3 or p
    h2_matches = re.findall(r"<h2[^>]*>(.*?)</h2>", html_content, re.IGNORECASE)
    assert len(h2_matches) >= 5, "All tab panels must have semantic H2 card headers"


def test_batch3_skip_navigation_link():
    """G-A11Y-03: Verify keyboard skip navigation link targeting main content."""
    repo_root = Path(__file__).resolve().parents[2]
    html_content = (FRONTEND_ASSET_DIR / "index.html").read_text(encoding="utf-8")
    css_content = (FRONTEND_ASSET_DIR / "css" / "style.css").read_text(encoding="utf-8")

    # Skip link exists as early child of body targeting #main-content
    assert '<a href="#main-content" class="skip-link">Skip to main content</a>' in html_content

    # CSS places skip-link off-screen by default and visible on focus
    assert ".skip-link {" in css_content
    assert "top: -60px;" in css_content
    assert ".skip-link:focus," in css_content or ".skip-link:focus-visible" in css_content
    assert "top: 12px;" in css_content


def test_batch3_form_labels_and_contextual_buttons():
    """G-A11Y-04: Verify form labels and non-PHI contextual button names."""
    repo_root = Path(__file__).resolve().parents[2]
    html_content = (FRONTEND_ASSET_DIR / "index.html").read_text(encoding="utf-8")
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # Associated labels for select and inputs
    assert (
        '<label for="narrative-presets" class="sr-only">Clinical Case Presets</label>'
        in html_content
    )
    assert '<label class="form-label" for="batch-input">' in html_content
    assert (
        '<label class="form-label" for="inspect-job-id">Job Status Inspector</label>'
        in html_content
    )
    assert '<label for="audit-filter-action" class="sr-only">' in html_content
    assert '<label for="audit-filter-doc" class="sr-only">' in html_content

    # Primary and secondary buttons have explicit accessible names
    assert 'id="btn-process-narrative"' in html_content
    assert 'aria-label="Execute Clinical Pipeline"' in html_content
    assert 'id="btn-clear-narrative"' in html_content
    assert 'aria-label="Clear narrative input and results"' in html_content
    assert 'aria-label="Review quarantined record"' in html_content
    assert 'aria-label="Open extracted document in Knowledge Graph Explorer"' in html_content
    assert 'aria-label="Refresh quarantine queue"' in html_content
    assert 'aria-label="Approve record and ingest to Knowledge Graph"' in html_content
    assert 'aria-label="Reject quarantined record"' in html_content
    assert 'aria-label="Refresh batch queue status"' in html_content
    assert 'aria-label="Refresh batch jobs history"' in html_content
    assert 'aria-label="Load Knowledge Subgraph"' in html_content
    assert 'aria-label="Clear concept inspector"' in html_content
    assert 'aria-label="Refresh graph statistics"' in html_content
    assert 'aria-label="Refresh audit trail"' in html_content
    assert 'aria-label="Refresh system health"' in html_content

    # Dynamic row buttons contain record/job identifiers without leaking raw text or PHI
    assert 'aria-label="Review quarantine record ${escapeHtml(r.record_id)}"' in app_js_content
    assert 'aria-label="Inspect batch job ${escapeHtml(job.job_id)}"' in app_js_content
    # Confirm no clinical narrative or PHI is interpolated into aria-labels
    assert (
        "aria-label=\"Review quarantine record ${escapeHtml(r.raw_text)}"
        not in app_js_content
    )
    assert (
        "aria-label=\"Review quarantine record ${escapeHtml(r.patient_name)}"
        not in app_js_content
    )


def test_batch3_text_contrast_wcag_aa():
    """G-A11Y-05: Verify text contrast ratio exceeds WCAG 2.2 AA threshold (>= 4.5:1)."""
    repo_root = Path(__file__).resolve().parents[2]
    css_content = (FRONTEND_ASSET_DIR / "css" / "style.css").read_text(encoding="utf-8")

    # Mathematical WCAG 2.2 Relative Luminance and Contrast Ratio calculation
    def srgb_to_linear(c_byte: int) -> float:
        c = c_byte / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    def relative_luminance(hex_str: str) -> float:
        h = hex_str.lstrip("#")
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        return 0.2126 * srgb_to_linear(r) + 0.7152 * srgb_to_linear(g) + 0.0722 * srgb_to_linear(b)

    def calc_contrast(hex1: str, hex2: str) -> float:
        l1, l2 = relative_luminance(hex1), relative_luminance(hex2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    # Verify CSS token update
    assert "--text-muted: #8b9cb5;" in css_content
    assert "--text-muted: #64748b;" not in css_content

    # Muted text on dark surface background (#111827)
    ratio_muted_surface = calc_contrast("8b9cb5", "111827")
    assert ratio_muted_surface >= 4.5, f"Contrast {ratio_muted_surface:.2f} is below 4.5:1"

    # Muted text on elevated card background (#1e293b)
    ratio_muted_elevated = calc_contrast("8b9cb5", "1e293b")
    assert ratio_muted_elevated >= 4.5, f"Contrast {ratio_muted_elevated:.2f} is below 4.5:1"

    # Primary text on surface background (#111827)
    ratio_primary_surface = calc_contrast("f8fafc", "111827")
    assert (
        ratio_primary_surface >= 7.0
    ), f"Contrast {ratio_primary_surface:.2f} is below 7.0:1 (AAA)"


def test_batch3_focus_visible_indicators():
    """G-A11Y-06: Verify :focus-visible outlines for buttons, inputs, selects, and links."""
    repo_root = Path(__file__).resolve().parents[2]
    css_content = (FRONTEND_ASSET_DIR / "css" / "style.css").read_text(encoding="utf-8")

    # Focus-visible selectors
    assert ".btn:focus-visible" in css_content
    assert ".form-input:focus-visible" in css_content
    assert ".form-textarea:focus-visible" in css_content
    assert ".form-select:focus-visible" in css_content
    assert ".role-select:focus-visible" in css_content
    assert ".skip-link:focus-visible" in css_content
    assert ".tab-btn:focus-visible" in css_content

    # Clear 2px outline with high visibility
    assert "outline: 2px solid var(--accent-cyan);" in css_content
    assert "outline-offset: 2px;" in css_content


def test_batch3_live_regions_and_toasts():
    """G-A11Y-07: Verify live region announcements and toast accessible roles."""
    repo_root = Path(__file__).resolve().parents[2]
    html_content = (FRONTEND_ASSET_DIR / "index.html").read_text(encoding="utf-8")
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # Toast container has live region semantics
    toast_attrs = (
        'id="toast-container" aria-live="polite" aria-atomic="true" '
        'role="region" aria-label="Notifications"'
    )
    assert toast_attrs in html_content

    # Error banners have assertive live regions and alert roles
    assert (
        'id="quarantine-error" class="hidden" role="alert" aria-live="assertive"'
        in html_content
    )
    assert (
        'id="system-health-error" class="hidden" role="alert" aria-live="assertive"'
        in html_content
    )
    assert (
        'id="narrative-validation-msg" class="hidden" role="alert" aria-live="assertive"'
        in html_content
    )

    # Dynamic showToast sets alert/assertive for errors and status/polite for others
    assert "if (type === 'error') {" in app_js_content
    assert "toast.setAttribute('role', 'alert');" in app_js_content
    assert "toast.setAttribute('aria-live', 'assertive');" in app_js_content
    assert "toast.setAttribute('role', 'status');" in app_js_content
    assert "toast.setAttribute('aria-live', 'polite');" in app_js_content


def test_batch3_button_sizing_and_target_sizes():
    """G-A11Y-08 & G-CONSISTENCY-01: Verify .btn-sm standardization and WCAG target sizes."""
    repo_root = Path(__file__).resolve().parents[2]
    html_content = (FRONTEND_ASSET_DIR / "index.html").read_text(encoding="utf-8")
    css_content = (FRONTEND_ASSET_DIR / "css" / "style.css").read_text(encoding="utf-8")

    # .btn-sm class defined with >= 28px min-height (exceeds WCAG 2.5.8 24px requirement)
    assert ".btn-sm {" in css_content
    assert "min-height: 28px;" in css_content
    assert "padding: 4px 10px;" in css_content

    # Ad-hoc inline button padding eliminated from HTML
    assert 'style="font-size: 0.75rem; padding: 4px 10px;"' not in html_content
    assert 'style="font-size: 0.72rem; padding: 3px 10px;"' not in html_content

    # Verify .btn-sm usage across all tabs in HTML
    assert 'id="btn-goto-quarantine" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-view-in-graph" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-refresh-quarantine" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-quarantine-prev" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-quarantine-next" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-poll-jobs" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-inspect-job" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-refresh-batch-table" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-clear-inspector" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-refresh-graph-stats" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-refresh-audit" class="btn btn-secondary btn-sm"' in html_content
    assert 'id="btn-refresh-system-health" class="btn btn-secondary btn-sm"' in html_content


def test_batch3_empty_state_consistency():
    """G-CONSISTENCY-02: Verify standardized .empty-state and .table-empty-cell classes."""
    repo_root = Path(__file__).resolve().parents[2]
    html_content = (FRONTEND_ASSET_DIR / "index.html").read_text(encoding="utf-8")
    css_content = (FRONTEND_ASSET_DIR / "css" / "style.css").read_text(encoding="utf-8")
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # CSS definitions
    assert ".empty-state {" in css_content
    assert ".empty-state-title {" in css_content
    assert ".empty-state-description {" in css_content
    assert ".table-empty-cell {" in css_content

    # HTML table and container empty states
    assert (
        '<td colspan="5" class="table-empty-cell">No entities extracted yet.</td>'
        in html_content
    )
    assert (
        '<td colspan="5" class="table-empty-cell">No relationships extracted yet.</td>'
        in html_content
    )
    assert (
        '<td colspan="6" class="table-empty-cell">No quarantined records found.</td>'
        in html_content
    )
    assert '<td colspan="7" class="table-empty-cell">' in html_content
    assert 'id="quarantine-detail-empty" class="empty-state"' in html_content
    assert 'id="graph-inspector-empty" class="empty-state"' in html_content
    assert 'id="audit-empty" class="hidden empty-state"' in html_content

    # JS dynamically uses table-empty-cell and empty-state
    assert 'class="table-empty-cell"' in app_js_content
    assert '<div id="graph-inspector-empty" class="empty-state">' in app_js_content


def test_batch3_dynamic_document_title_behavioral():
    """G-UX-04: Behavioral verification that document.title updates correctly with active tab."""
    repo_root = Path(__file__).resolve().parents[2]
    app_js_content = (FRONTEND_ASSET_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # Verify static mapping in app.js
    assert "const TAB_TITLE_MAP = {" in app_js_content
    assert "workbench: 'MedText2KG — Clinical Narrative Workbench'" in app_js_content
    assert "quarantine: 'MedText2KG — Quarantine & Safety Review'" in app_js_content
    assert "batch: 'MedText2KG — Batch & Task Queue Monitor'" in app_js_content
    assert "graph: 'MedText2KG — Knowledge Graph Explorer'" in app_js_content
    assert "profiling: 'MedText2KG — System Profiling & Benchmark'" in app_js_content

    # Behavioral test via Node.js
    node_script = """
    const app = require('./tests/fixtures/legacy_frontend/js/app.js');

    global.document = {
      title: 'Initial MedText2KG Title',
      querySelectorAll: () => [],
      querySelector: (sel) => ({
        classList: { add() {}, remove() {} },
        setAttribute() {},
        focus() {}
      })
    };
    global.window = {
      location: { hash: '' },
      history: { replaceState() {} }
    };

    // 1. switchTab updates document.title for each valid tab
    const tabs = ['workbench', 'quarantine', 'batch', 'graph', 'profiling'];
    for (const tab of tabs) {
      app.switchTab(tab, { updateHash: false, triggerSideEffects: false });
      if (global.document.title !== app.TAB_TITLE_MAP[tab]) {
        console.error(`Mismatch for tab ${tab}: got "${global.document.title}"`);
        process.exit(1);
      }
    }

    // 2. Fallback for invalid tab updates title to workbench
    app.switchTab('unknown_tab_name', { updateHash: false, triggerSideEffects: false });
    if (global.document.title !== app.TAB_TITLE_MAP.workbench) {
      console.error(`Fallback failed: got "${global.document.title}"`);
      process.exit(2);
    }

    // 3. Initial page restore updates title without creating extra history entry
    global.document.title = 'Initial Clean Title';
    app.switchTab('graph', {
      updateHash: false,
      triggerSideEffects: false,
      isInitialRestore: true
    });
    if (global.document.title !== app.TAB_TITLE_MAP.graph) {
      console.error(`Initial restore failed: got "${global.document.title}"`);
      process.exit(3);
    }

    console.log('TITLE_BEHAVIORAL_PASS');
    process.exit(0);
    """
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node title behavioral test failed: {proc.stderr}"
    assert "TITLE_BEHAVIORAL_PASS" in proc.stdout
