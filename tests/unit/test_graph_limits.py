"""Unit tests for Graph query resource bounds, boundary values, and traversal limits (R4-06)."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_graph_subgraph_rejects_depth_greater_than_2(client: TestClient):
    """Depth must be constrained to at most 2 hops to prevent Cartesian explosion."""
    response = client.get("/api/v1/graph/subgraph?depth=3")
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    data = response.json()
    assert any(err["loc"][-1] == "depth" for err in data["detail"])


def test_graph_subgraph_rejects_nodes_greater_than_100_cap(client: TestClient):
    """Nodes must be capped at 100 maximum hard cap (audit contract)."""
    res1 = client.get("/api/v1/graph/subgraph?limit_nodes=101")
    assert res1.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    res2 = client.get("/api/v1/graph/subgraph?max_nodes=101")
    assert res2.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_graph_subgraph_rejects_edges_greater_than_100_cap(client: TestClient):
    """Edges must be capped at 100 maximum hard cap (audit contract)."""
    response = client.get("/api/v1/graph/subgraph?limit_edges=101")
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    data = response.json()
    assert any(err["loc"][-1] == "limit_edges" for err in data["detail"])


def test_graph_subgraph_rejects_negative_or_zero_bounds(client: TestClient):
    """Ensure depth and node limits reject negative or zero values."""
    res_depth_zero = client.get("/api/v1/graph/subgraph?depth=0")
    assert res_depth_zero.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    res_nodes_zero = client.get("/api/v1/graph/subgraph?limit_nodes=0")
    assert res_nodes_zero.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    res_edges_zero = client.get("/api/v1/graph/subgraph?limit_edges=0")
    assert res_edges_zero.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT


def test_graph_subgraph_boundary_accepted(client: TestClient):
    """Accepts valid boundary parameters (depth=2, limit_nodes=100, limit_edges=100)."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        mock_session.run.return_value.data.return_value = []
        mock_sink_fn.return_value = mock_sink

        response = client.get(
            "/api/v1/graph/subgraph?depth=2&limit_nodes=100&limit_edges=100"
        )
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["node_count"] == 0
        assert data["edge_count"] == 0
        assert data["truncated"] is False


def test_graph_subgraph_by_document_id_not_found(client: TestClient):
    """Returns 404 when requested document_id does not exist."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        # Document does not exist in graph
        mock_session.run.return_value.single.return_value = None
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/subgraph/nonexistent-doc-999")
        assert response.status_code == status.HTTP_404_NOT_FOUND
        data = response.json()
        assert data["detail"]["code"] == "DOCUMENT_NOT_FOUND"


def test_graph_subgraph_by_document_id_success(client: TestClient):
    """Returns 200 and document subgraph when document exists."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        # Document exists
        mock_session.run.return_value.single.return_value = {"id": "doc-patient-42"}
        mock_session.run.return_value.data.return_value = [
            {
                "d": {"id": "doc-patient-42", "created_at": "2026-11-04"},
                "e": {
                    "id": "Entity_Bronchitis",
                    "name": "Bronchitis",
                    "label": "Disease",
                    "canonical_id": "SNOMED:32398004",
                    "confidence_score": 0.98,
                    "provenance_span": "33, 43",
                },
                "target": None,
                "r": None,
            }
        ]
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/subgraph/doc-patient-42?depth=1&limit_nodes=50")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["document_id"] == "doc-patient-42"
        assert data["node_count"] == 2
        assert data["edge_count"] == 1
        assert data["truncated"] is False


def test_graph_subgraph_ownership_allowed_for_document_owner(client: TestClient):
    """Situation 1: Document exists and belongs to authenticated user -> 200 OK."""
    headers = {"Authorization": "Bearer test_token_researcher"}  # usr-researcher-02
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        # Document belongs to usr-researcher-02
        mock_session.run.return_value.single.return_value = {
            "id": "doc-user-owned",
            "owner_id": "usr-researcher-02",
        }
        mock_session.run.return_value.data.return_value = [
            {
                "d": {"id": "doc-user-owned", "owner_id": "usr-researcher-02"},
                "e": {"id": "Entity_Flu", "name": "Flu", "label": "Disease"},
                "target": None,
                "r": None,
            }
        ]
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/subgraph/doc-user-owned", headers=headers)
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["document_id"] == "doc-user-owned"
        assert data["node_count"] == 2


def test_graph_subgraph_ownership_forbidden_for_different_user(client: TestClient):
    """Situation 2: Document belongs to a different user -> 403 Forbidden (no leakage)."""
    headers = {"Authorization": "Bearer test_token_researcher"}  # usr-researcher-02
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        # Document belongs to usr-other-user
        mock_session.run.return_value.single.return_value = {
            "id": "doc-other-user",
            "owner_id": "usr-other-user",
        }
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/subgraph/doc-other-user", headers=headers)
        assert response.status_code == status.HTTP_403_FORBIDDEN
        data = response.json()
        assert data["detail"]["code"] == "DOCUMENT_ACCESS_DENIED"
        # Zero leakage: no graph data payload returned
        assert "nodes" not in data
        assert "edges" not in data


def test_graph_subgraph_ownership_admin_override(client: TestClient):
    """Admin role can access any document regardless of owner_id -> 200 OK."""
    headers = {"Authorization": "Bearer test_token_admin"}  # SYSTEM_ADMIN
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        mock_session.run.return_value.single.return_value = {
            "id": "doc-other-user",
            "owner_id": "usr-other-user",
        }
        mock_session.run.return_value.data.return_value = []
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/subgraph/doc-other-user", headers=headers)
        assert response.status_code == status.HTTP_200_OK


def test_graph_subgraph_query_param_contract_enforces_ownership_isolation(
    client: TestClient,
):
    """Legacy query param contract (?document_id=...) must also enforce ownership isolation."""
    headers = {"Authorization": "Bearer test_token_researcher"}  # usr-researcher-02
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        # Document belongs to usr-other-user
        mock_session.run.return_value.single.return_value = {
            "id": "doc-other-user",
            "owner_id": "usr-other-user",
        }
        mock_sink_fn.return_value = mock_sink

        # Invoking via query parameter contract rather than path parameter
        response = client.get(
            "/api/v1/graph/subgraph?document_id=doc-other-user", headers=headers
        )
        assert response.status_code == status.HTTP_403_FORBIDDEN
        data = response.json()
        assert data["detail"]["code"] == "DOCUMENT_ACCESS_DENIED"
        assert "nodes" not in data
        assert "edges" not in data


def test_graph_subgraph_query_param_contract_enforces_404_not_found(
    client: TestClient,
):
    """Legacy query param contract (?document_id=...) must also return 404 DOCUMENT_NOT_FOUND."""
    headers = {"Authorization": "Bearer test_token_researcher"}
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        # Document does not exist
        mock_session.run.return_value.single.return_value = None
        mock_sink_fn.return_value = mock_sink

        response = client.get(
            "/api/v1/graph/subgraph?document_id=nonexistent-doc-999", headers=headers
        )
        assert response.status_code == status.HTTP_404_NOT_FOUND
        data = response.json()
        assert data["detail"]["code"] == "DOCUMENT_NOT_FOUND"


def test_graph_subgraph_shared_clinical_kg_document_without_owner_id(client: TestClient):
    """Situation 4: Document without owner_id follows Shared Clinical KG policy.

    It is accessible without exposing raw text or private identifiers.
    """
    headers = {"Authorization": "Bearer test_token_researcher"}
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        # Document exists in shared KG without owner_id
        mock_session.run.return_value.single.return_value = {
            "id": "doc-shared-01",
            "owner_id": None,
        }
        mock_session.run.return_value.data.return_value = [
            {
                "d": {"id": "doc-shared-01", "created_at": "2026-11-04"},
                "e": {"id": "Entity_Flu", "name": "Flu", "label": "Disease"},
                "target": None,
                "r": None,
            }
        ]
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/subgraph/doc-shared-01", headers=headers)
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["document_id"] == "doc-shared-01"
        for node in data["nodes"]:
            # Ensure raw text is never leaked in properties
            assert "raw_text" not in (node.get("properties") or {})


def test_graph_overview_contains_no_document_nodes_or_raw_text(client: TestClient):
    """General graph overview must only return Entity nodes, never Document nodes or raw text."""
    with patch("medtext2kg.api.routes_v4.get_neo4j_sink") as mock_sink_fn:
        mock_sink = MagicMock()
        mock_session = MagicMock()
        mock_sink.driver.session.return_value.__enter__.return_value = mock_session
        mock_session.run.return_value.data.return_value = [
            {
                "e": {
                    "id": "Entity_Bronchitis",
                    "name": "Bronchitis",
                    "label": "Disease",
                    "canonical_id": "SNOMED:32398004",
                },
                "r": {"type": "CAUSES"},
                "target": {
                    "id": "Entity_Cough",
                    "name": "Cough",
                    "label": "Symptom",
                    "canonical_id": "SNOMED:49727002",
                },
            }
        ]
        mock_sink_fn.return_value = mock_sink

        response = client.get("/api/v1/graph/subgraph?depth=2&limit_nodes=50")
        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["document_id"] == "ALL"
        # Verify no Document nodes returned in overview
        for node in data["nodes"]:
            assert node["label"] != "Document"
            assert "raw_text" not in (node.get("properties") or {})
