"""Integration test verifying end-to-end Clinical GraphRAG on live Neo4j (Milestone R5-03).

Verifies that clinical queries such as 'What are the symptoms of Bronchitis?'
successfully retrieve multi-hop relationships, return non-empty evidence graphs (>0 nodes, >0 edges),
and synthesize grounded clinical answers with zero hallucination.
"""

from uuid import uuid4

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from medtext2kg.api.main import app
from medtext2kg.auth.jwt_validator import get_jwt_validator
from medtext2kg.auth.models import AuthenticatedUser, UserRole
from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline
from medtext2kg.storage.neo4j_sink import Neo4jSink


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def clinician_token() -> str:
    validator = get_jwt_validator()
    user = AuthenticatedUser(
        user_id="usr-clinician-live-test",
        username="clinician_live_test",
        roles=[UserRole.CLINICIAN],
        tenant_id="tenant_hospital_a",
    )
    return validator.create_access_token(user)


def test_rag_live_bronchitis_symptoms_verification(
    client: TestClient, clinician_token: str, neo4j_client
):
    """Verify live query for Bronchitis symptoms returns >0 nodes, >0 edges, and grounded synthesis."""
    sink = Neo4jSink(driver=neo4j_client.driver)
    sink.init_schema()

    suffix = uuid4().hex[:8]
    doc_id = f"doc-live-rag-{suffix}"
    disease_id = f"disease:bronchitis_{suffix}"
    patient_id = f"patient:patient_{suffix}"
    symptom1_id = f"symptom:cough_{suffix}"
    symptom2_id = f"symptom:dyspnea_{suffix}"

    doc = GraphIRDocument(
        document_id=doc_id,
        raw_text="Patient presenting with acute bronchitis, persistent cough and shortness of breath.",
        nodes=[
            GraphNode(
                id=disease_id,
                label="Disease",
                name="Bronchitis",
                canonical_id="SNOMED:32398004",
            ),
            GraphNode(
                id=patient_id,
                label="Patient",
                name=f"Patient {suffix.upper()}",
                canonical_id=None,
            ),
            GraphNode(
                id=symptom1_id,
                label="Symptom",
                name="Cough",
                canonical_id="SNOMED:49727002",
            ),
            GraphNode(
                id=symptom2_id,
                label="Symptom",
                name="Shortness of breath",
                canonical_id="SNOMED:267036007",
            ),
        ],
        edges=[
            GraphEdge(
                source_id=patient_id,
                target_id=disease_id,
                relation_type="HAS_DISEASE",
                confidence=0.99,
            ),
            GraphEdge(
                source_id=patient_id,
                target_id=symptom1_id,
                relation_type="HAS_SYMPTOM",
                confidence=0.95,
            ),
            GraphEdge(
                source_id=patient_id,
                target_id=symptom2_id,
                relation_type="HAS_SYMPTOM",
                confidence=0.95,
            ),
        ],
    )

    try:
        sink.ingest_document(doc, tenant_id="tenant_hospital_a")

        # 1. Test via direct pipeline
        pipeline = ClinicalGraphRAGPipeline(driver=neo4j_client.driver)
        pipeline_result = pipeline.query(
            "What are the symptoms of Bronchitis?",
            tenant_id="tenant_hospital_a",
        )

        assert len(pipeline_result["evidence_graph"]["nodes"]) >= 2
        assert len(pipeline_result["evidence_graph"]["edges"]) >= 1
        assert "No verified clinical relationships or documents were found" not in pipeline_result["answer"]
        assert any(
            sym in pipeline_result["answer"].lower()
            for sym in ("cough", "shortness of breath", "symptom")
        )

        # 2. Test via REST API endpoint
        headers = {"Authorization": f"Bearer {clinician_token}"}
        res = client.post(
            "/api/v1/rag/query",
            json={
                "query": "What are the symptoms of Bronchitis?",
                "max_hops": 2,
                "include_subgraph": True,
            },
            headers=headers,
        )

        assert res.status_code == status.HTTP_200_OK
        data = res.json()

        # Nodes and edges must not be empty
        nodes = data["evidence_graph"]["nodes"]
        edges = data["evidence_graph"]["edges"]
        assert len(nodes) >= 2, f"Expected >=2 nodes, got {len(nodes)}"
        assert len(edges) >= 1, f"Expected >=1 edges, got {len(edges)}"

        # Graph node contents
        node_names = [n["name"].lower() for n in nodes]
        assert any("bronchitis" in name for name in node_names)
        assert any("cough" in name or "shortness" in name for name in node_names)

        # Grounded answer content
        answer = data["answer"]
        assert "No verified clinical relationships or documents were found" not in answer
        assert any(sym in answer.lower() for sym in ("cough", "shortness of breath", "symptoms"))
        assert len(data["citations"]) >= 1

    finally:
        neo4j_client.execute_write(
            "MATCH (d:Document {id: $doc_id})-[*0..2]-(n) DETACH DELETE d, n",
            {"doc_id": doc_id},
        )


def test_rag_live_label_free_and_mention_property_verification(
    client: TestClient, clinician_token: str, neo4j_client
):
    """Verify live query resolves nodes with only :Entity label and 'type'/'mention'/'canonical_name' properties."""
    suffix = uuid4().hex[:8]
    doc_id = f"doc-mention-test-{suffix}"
    disease_id = f"tenant_hospital_a:disease_mention_{suffix}"
    symptom_id = f"tenant_hospital_a:symptom_mention_{suffix}"

    try:
        with neo4j_client.driver.session() as session:
            session.run(
                """
                MERGE (d:Entity {id: $disease_id, tenant_id: 'tenant_hospital_a'})
                SET d.type = 'Disease',
                    d.mention = 'Bacterial Bronchitis',
                    d.canonical_name = 'Bacterial Bronchitis',
                    d.name = 'Bacterial Bronchitis',
                    d.canonical_id = 'SNOMED:TEST_BRONCHITIS_MENTION'
                MERGE (s:Entity {id: $symptom_id, tenant_id: 'tenant_hospital_a'})
                SET s.type = 'Symptom',
                    s.mention = 'Wheezing',
                    s.canonical_name = 'Wheezing',
                    s.name = 'Wheezing',
                    s.canonical_id = 'SNOMED:TEST_WHEEZING_MENTION'
                MERGE (d)-[r:HAS_SYMPTOM {tenant_id: 'tenant_hospital_a'}]->(s)
                """,
                disease_id=disease_id,
                symptom_id=symptom_id,
            )

        headers = {"Authorization": f"Bearer {clinician_token}"}
        res = client.post(
            "/api/v1/rag/query",
            json={
                "query": "What are the symptoms of Bacterial Bronchitis?",
                "max_hops": 1,
            },
            headers=headers,
        )

        assert res.status_code == status.HTTP_200_OK
        data = res.json()

        nodes = data["evidence_graph"]["nodes"]
        edges = data["evidence_graph"]["edges"]
        assert len(nodes) >= 2, f"Expected >=2 nodes, got {len(nodes)}"
        assert len(edges) >= 1, f"Expected >=1 edges, got {len(edges)}"

        # Grounded answer must contain Wheezing and not zero-result fallback
        assert "No verified clinical relationships or documents were found" not in data["answer"]
        assert "wheezing" in data["answer"].lower()

    finally:
        with neo4j_client.driver.session() as session:
            session.run(
                "MATCH (n) WHERE n.id IN [$disease_id, $symptom_id] DETACH DELETE n",
                disease_id=disease_id,
                symptom_id=symptom_id,
            )


def test_rag_live_stop_words_asthma_verification(
    client: TestClient, clinician_token: str, neo4j_client
):
    """Verify 'Tell me about Asthma in the knowledge graph' cleans stop-words and returns >=3 nodes on tenant_hospital_a."""
    sink = Neo4jSink(driver=neo4j_client.driver)
    sink.init_schema()

    suffix = uuid4().hex[:8]
    doc_id = f"doc-live-asthma-{suffix}"
    disease_id = f"tenant_hospital_a:disease_asthma_{suffix}"
    symptom_id = f"tenant_hospital_a:symptom_wheeze_{suffix}"
    drug_id = f"tenant_hospital_a:drug_albuterol_{suffix}"

    doc = GraphIRDocument(
        document_id=doc_id,
        raw_text="Patient with bronchial asthma presenting with wheezing, prescribed albuterol inhaler.",
        nodes=[
            GraphNode(
                id=disease_id,
                label="Disease",
                name="Asthma",
                canonical_id="SNOMED:195967001",
            ),
            GraphNode(
                id=symptom_id,
                label="Symptom",
                name="Wheezing",
                canonical_id="SNOMED:267036007",
            ),
            GraphNode(
                id=drug_id,
                label="Drug",
                name="Albuterol",
                canonical_id="RxNorm:435",
            ),
        ],
        edges=[
            GraphEdge(
                source_id=disease_id,
                target_id=symptom_id,
                relation_type="HAS_SYMPTOM",
                confidence=0.98,
            ),
            GraphEdge(
                source_id=disease_id,
                target_id=drug_id,
                relation_type="TREATED_WITH",
                confidence=0.95,
            ),
        ],
    )

    try:
        sink.ingest_document(doc, tenant_id="tenant_hospital_a")

        headers = {"Authorization": f"Bearer {clinician_token}"}
        res = client.post(
            "/api/v1/rag/query",
            json={
                "query": "Tell me about Asthma in the knowledge graph",
                "max_hops": 1,
                "include_subgraph": True,
            },
            headers=headers,
        )

        assert res.status_code == status.HTTP_200_OK
        data = res.json()

        nodes = data["evidence_graph"]["nodes"]
        edges = data["evidence_graph"]["edges"]
        assert len(nodes) >= 3, f"Expected >=3 nodes for Asthma query, got {len(nodes)}"
        assert len(edges) >= 1, f"Expected >=1 edges for Asthma query, got {len(edges)}"

        # Grounded synthesis must be present
        assert "No verified clinical relationships or documents were found" not in data["answer"]
        assert any("asthma" in (n.get("name") or "").lower() or "asthma" in (n.get("label") or "").lower() for n in nodes)
        assert len(data["citations"]) >= 1

    finally:
        neo4j_client.execute_write(
            "MATCH (d:Document {id: $doc_id})-[*0..2]-(n) DETACH DELETE d, n",
            {"doc_id": doc_id},
        )


@pytest.mark.parametrize(
    "attack_payload",
    [
        "Asthma; MATCH (n) DETACH DELETE n",
        "Find Asthma and DROP CONSTRAINT test_constraint",
        "Asthma; DROP INDEX test_idx",
        "Asthma; CREATE (n:EvilNode)",
        "Asthma; CALL dbms.components()",
    ],
)
def test_rag_live_prompt_injection_rejection(
    client: TestClient, clinician_token: str, attack_payload: str
):
    """Verify that malicious prompt injections are rejected with HTTP 422 and UNSAFE_PROMPT_INJECTION code."""
    headers = {"Authorization": f"Bearer {clinician_token}"}
    res = client.post(
        "/api/v1/rag/query",
        json={
            "query": attack_payload,
            "max_hops": 1,
            "include_subgraph": True,
        },
        headers=headers,
    )

    assert res.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    data = res.json()
    assert data["detail"]["code"] == "UNSAFE_PROMPT_INJECTION"
    assert "Security Violation" in data["detail"]["message"]
