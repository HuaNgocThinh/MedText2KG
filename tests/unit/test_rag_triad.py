"""Known-score and adversarial evaluation checks."""

import pytest

from medtext2kg.eval.rag_triad import ClinicalRAGTriadEvaluator

EVIDENCE = [{"subject": "Bronchitis", "predicate": "HAS_SYMPTOM", "object": "Cough"}]


@pytest.mark.parametrize(
    "answer,score",
    [
        ("Bronchitis presents with Cough.", 1.0),
        ("", 0.0),
        ("Bronchitis does not have Cough.", 0.0),
        ("Bronchitis causes Cough.", 0.0),
        ("Bronchitis requires 500 mg chemotherapy.", 0.0),
        ("Asthma presents with Cough.", 0.0),
        ("Bronchitis presents with Cough and requires chemotherapy.", 0.0),
        ("Bronchitis presents with severe Cough.", 0.0),
    ],
)
def test_claim_grounding(answer, score):
    actual, grounded, hallucinated = ClinicalRAGTriadEvaluator().evaluate_faithfulness(
        answer, EVIDENCE
    )
    assert actual == score
    assert bool(grounded) == bool(score)
    if answer and not score:
        assert hallucinated


def test_context_precision_denominator_and_predicate():
    evaluator = ClinicalRAGTriadEvaluator()
    irrelevant = {"subject": "Asthma", "predicate": "TREATS", "object": "Albuterol"}
    assert (
        evaluator.evaluate_context_precision(
            "Bronchitis", EVIDENCE + [irrelevant], [["Bronchitis", "HAS_SYMPTOM", "Cough"]]
        )
        == 0.5
    )
    assert (
        evaluator.evaluate_context_precision(
            "Bronchitis", EVIDENCE, [["Bronchitis", "CAUSES", "Cough"]]
        )
        == 0.0
    )
    assert evaluator.evaluate_context_precision("Bronchitis", EVIDENCE, []) == 0.0
    assert evaluator.evaluate_context_precision("Sepsis", EVIDENCE) == 0.0


def test_empty_and_isolated_nodes_have_no_evidence():
    evaluator = ClinicalRAGTriadEvaluator()
    result = evaluator.evaluate("Bronchitis", [{"id": "1", "name": "Bronchitis"}], [], "")
    assert (
        result.context_precision
        == result.faithfulness
        == result.answer_relevance
        == result.triad_score
        == 0
    )
    assert result.evidence_triplets == []


def test_raw_and_composite_known_score():
    result = ClinicalRAGTriadEvaluator().evaluate(
        "Bronchitis",
        [{"id": "1", "name": "Bronchitis"}, {"id": "2", "name": "Cough"}],
        [{"source": "1", "target": "2", "type": "HAS_SYMPTOM"}],
        "Bronchitis presents with Cough. Unrelated cancer requires chemotherapy.",
    )
    assert result.context_precision == 1
    assert result.faithfulness == 0.5
    assert result.answer_relevance == 1
    assert result.triad_score == 0.75
    assert result.details["method"] == "conservative_lexical"


@pytest.mark.parametrize(
    "query,answer,score",
    [
        (
            "Which patients are diagnosed with Flu?",
            "- (Patient [doc:6])-[HAS_DISEASE]->(Flu)",
            1.0,
        ),
        (
            "Which patients are diagnosed with Flu?",
            "- (Patient [doc:7])-[HAS_DISEASE]->(Cold)",
            0.5,
        ),
        ("Find documents mentioning Fever", "- (Document doc:6)-[MENTIONS]->(Fever)", 1.0),
        ("Find documents mentioning Fever", "- (Document doc:6)-[MENTIONS]->(Cough)", 0.6667),
        ("Tell me about Cough", "- (Patient [doc:6])-[HAS_SYMPTOM]->(Fever)", 0.0),
    ],
)
def test_answer_relevance_ignores_request_verbs_but_not_content(query, answer, score):
    assert ClinicalRAGTriadEvaluator().evaluate_answer_relevance(query, answer) == score


def test_actual_edge_contract_and_missing_endpoints():
    evaluator = ClinicalRAGTriadEvaluator()
    nodes = [{"id": "1", "name": "Bronchitis"}, {"id": "2", "name": "Cough"}]
    edges = [
        {"source": "1", "target": "2", "relation_type": "HAS_SYMPTOM"},
        {"source": "1", "target": "missing", "relation_type": "HAS_SYMPTOM"},
        {"source": "1", "target": "2"},
    ]
    result = evaluator.evaluate("Bronchitis", nodes, edges, "Bronchitis presents with Cough.")
    assert result.evidence_triplets == EVIDENCE
    assert result.faithfulness == 1.0


def test_live_graph_preserves_zero_confidence_and_does_not_invent_edges(r5_live):
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    tenant, sink, _, _ = r5_live
    pipeline = ClinicalGraphRAGPipeline(driver=sink.driver)
    with sink.session() as session:
        session.run(
            "CREATE (d:Entity:Disease {id: 'd', name: 'Bronchitis', tenant_id: $tenant, "
            "confidence_score: 0.0}), "
            "(s:Entity:Symptom {id: 's', name: 'Cough', tenant_id: $tenant, "
            "confidence_score: 0.0}), "
            "(q:QuarantineEntity {id: 'q', name: 'Private pending item', tenant_id: $tenant, "
            "quarantined: true}), "
            "(doc:Document {id: 'doc', tenant_id: $tenant, raw_text: 'PRIVATE FULL NOTE'})",
            tenant=tenant,
        ).consume()
        nodes, edges, triplets, citations = {}, [], [], set()
        pipeline._parse_records(
            session.run(
                "MATCH (d:Disease {tenant_id: $tenant}), (s:Symptom {tenant_id: $tenant}) "
                "RETURN d, s",
                tenant=tenant,
            ),
            nodes,
            edges,
            triplets,
            citations,
        )
        assert len(nodes) == 2
        assert edges == triplets == []
        assert all(node["confidence_score"] == 0.0 for node in nodes.values())
        pipeline._parse_records(
            session.run("MATCH (n {tenant_id: $tenant}) RETURN n", tenant=tenant),
            nodes,
            edges,
            triplets,
            citations,
        )
        assert "q" not in nodes
        assert "PRIVATE FULL NOTE" not in str(nodes)
        session.run(
            "MATCH (d:Disease {tenant_id: $tenant}), (s:Symptom {tenant_id: $tenant}) "
            "CREATE (d)-[:HAS_SYMPTOM {confidence_score: 0.0}]->(s)",
            tenant=tenant,
        ).consume()
    result = pipeline.query("What are the symptoms of Bronchitis?", tenant_id=tenant)
    assert len(result["evidence_graph"]["edges"]) == 1
    assert result["evidence_graph"]["edges"][0]["confidence"] == 0.0
    metrics = ClinicalRAGTriadEvaluator().evaluate(
        "Bronchitis",
        result["evidence_graph"]["nodes"],
        result["evidence_graph"]["edges"],
        result["answer"],
    )
    assert metrics.faithfulness == 1.0
    assert "Verified" not in result["answer"]
    assert "Zero PHI" not in result["answer"]


@pytest.mark.parametrize(
    "status", ["PENDING", "PENDING_REVIEW", "NEEDS_REVIEW", "REJECTED", "REMAPPED"]
)
def test_live_graph_excludes_pending_nodes_and_incident_evidence(r5_live, status):
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (d:Entity:Disease {id: 'd', tenant_id: $tenant, name: 'Bronchitis'}), "
            "(s:Entity:Symptom {id: 's', tenant_id: $tenant, name: 'Private pending symptom', "
            "canonical_id: 'SNOMED:pending', review_status: $status}), "
            "(d)-[:HAS_SYMPTOM {tenant_id: $tenant}]->(s)",
            tenant=tenant,
            status=status,
        ).consume()
    pipeline = ClinicalGraphRAGPipeline(driver=sink.driver)
    result = pipeline.query("What are the symptoms of Bronchitis?", tenant_id=tenant, max_hops=2)
    assert result["evidence_graph"]["edges"] == []
    assert "Private pending symptom" not in str(result)
    assert "SNOMED:pending" not in result["citations"]
    assert result["answer"] == "No clinical relationships were retrieved for this query."


def test_live_graph_does_not_expose_pending_document_text_or_citation(r5_live):
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    tenant, sink, _, _ = r5_live
    document_id = "pending-document-text"
    pending_id = "pending-hypertension"
    with sink.session() as session:
        session.run(
            "CREATE (d:Document {id: $document_id, tenant_id: $tenant, "
            "raw_text: 'PRIVATE PENDING HYPERTENSION NOTE'}), "
            "(q:QuarantineEntity {id: $pending_id, tenant_id: $tenant, name: 'Hypertension', "
            "review_status: 'PENDING_REVIEW', quarantined: true}), "
            "(d)-[:QUARANTINED_MENTIONS {tenant_id: $tenant, "
            "review_status: 'PENDING_REVIEW'}]->(q)",
            document_id=document_id,
            pending_id=pending_id,
            tenant=tenant,
        ).consume()

    result = ClinicalGraphRAGPipeline(driver=sink.driver).query(
        "Find documents mentioning Hypertension", tenant_id=tenant
    )
    assert f"Document:{document_id}" not in result["citations"]
    assert "PRIVATE PENDING HYPERTENSION NOTE" not in str(result)
    assert document_id not in str(result["evidence_graph"])
    assert result["answer"] == "No clinical relationships were retrieved for this query."


def test_mixed_status_document_withholds_pending_assertion_text(r5_live):
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    tenant, sink, _, _ = r5_live
    document_id = "mixed-status-document"
    with sink.session() as session:
        session.run(
            "CREATE (d:Document {id: $document_id, tenant_id: $tenant, "
            "raw_text: 'APPROVED ASSERTION A. PRIVATE PENDING ASSERTION B.'}), "
            "(a:Entity:Disease {id: 'approved-a', tenant_id: $tenant, name: 'Approved A', "
            "review_status: 'AUTO_APPROVED'}), "
            "(b:QuarantineEntity:Disease {id: 'pending-b', tenant_id: $tenant, "
            "name: 'Pending B', review_status: 'PENDING_REVIEW', quarantined: true}), "
            "(d)-[:MENTIONS {tenant_id: $tenant, review_status: 'AUTO_APPROVED'}]->(a), "
            "(d)-[:QUARANTINED_MENTIONS {tenant_id: $tenant, "
            "review_status: 'PENDING_REVIEW'}]->(b)",
            document_id=document_id,
            tenant=tenant,
        ).consume()

    pipeline = ClinicalGraphRAGPipeline(driver=sink.driver)
    approved_result = pipeline.query("Find documents mentioning Approved A", tenant_id=tenant)
    assert "PRIVATE PENDING ASSERTION B" not in str(approved_result)
    assert "Pending B" not in str(approved_result)
    assert f"Document:{document_id}" in approved_result["citations"]

    pending_result = pipeline.query("Find documents mentioning Pending B", tenant_id=tenant)
    assert "PRIVATE PENDING ASSERTION B" not in str(pending_result)
    assert "Pending B" not in str(pending_result)
    assert f"Document:{document_id}" not in pending_result["citations"]
    assert pending_result["evidence_graph"]["edges"] == []


@pytest.mark.parametrize(
    "relation, status",
    [
        ("QUARANTINED_RELATION", "MANUAL_APPROVED"),
        ("HAS_SYMPTOM", "PENDING_REVIEW"),
        ("HAS_SYMPTOM", "ADJUDICATED_REJECTED"),
    ],
)
def test_live_graph_excludes_quarantine_or_pending_relations_between_main_nodes(
    r5_live, relation, status
):
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (d:Entity:Disease {id: 'd', tenant_id: $tenant, name: 'Bronchitis'}), "
            "(s:Entity:Symptom {id: 's', tenant_id: $tenant, name: 'Cough'}) "
            f"CREATE (d)-[:{relation} {{tenant_id: $tenant, review_status: $status}}]->(s)",
            tenant=tenant,
            status=status,
        ).consume()
    result = ClinicalGraphRAGPipeline(driver=sink.driver).query(
        "What are the symptoms of Bronchitis?",
        tenant_id=tenant,
        max_hops=2,
    )
    assert result["evidence_graph"]["edges"] == []
    assert result["answer"] == "No clinical relationships were retrieved for this query."
    assert all(node["label"] != "Entity" for node in result["evidence_graph"]["nodes"])


def test_live_graph_map_edge_before_nodes_preserves_explicit_relationship(r5_live):
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    tenant, sink, _, _ = r5_live
    nodes, edges, triplets, citations = {}, [], [], set()
    with sink.session() as session:
        rows = session.run(
            "RETURN {source: 'd', target: 's', relation_type: 'HAS_SYMPTOM', "
            "confidence: 0.0} AS r, "
            "{id: 'd', name: 'Bronchitis', label: 'Disease'} AS d, "
            "{id: 's', name: 'Cough', label: 'Symptom'} AS s",
        )
        ClinicalGraphRAGPipeline(driver=sink.driver)._parse_records(
            rows, nodes, edges, triplets, citations
        )
    assert len(edges) == 1
    assert edges[0]["confidence"] == 0.0
    assert triplets == ["(Bronchitis)-[HAS_SYMPTOM]->(Cough)"]


def test_missing_graph_driver_fails_closed():
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    with pytest.raises(RuntimeError, match="Graph retrieval is unavailable"):
        ClinicalGraphRAGPipeline().query("Tell me about Asthma", tenant_id="isolated")


def test_document_mentions_fallback_requires_approved_entity_and_relation_statuses():
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    class EmptySession:
        def __init__(self):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def run(self, query, **params):
            self.calls.append((query, params))
            return EmptyResult()

    class EmptyResult:
        def __iter__(self):
            return iter(())

        def data(self):
            return []

    class Driver:
        def __init__(self):
            self.session_instance = EmptySession()

        def session(self):
            return self.session_instance

    driver = Driver()
    result = ClinicalGraphRAGPipeline(driver=driver).query(
        "Find documents mentioning Hypertension", tenant_id="tenant"
    )
    assert result["evidence_graph"]["edges"] == []
    fallback = next(
        (query, params)
        for query, params in driver.session_instance.calls
        if "MATCH (d:Document)-[r:MENTIONS]-(e)" in query
    )
    assert "e.review_status" in fallback[0]
    assert "r.review_status" in fallback[0]
    assert set(fallback[1]["approved_statuses"]) == {
        "AUTO_APPROVED",
        "VERIFIED_WITH_WARNING",
        "MANUAL_APPROVED",
    }


def test_two_hop_expansion_requires_approved_relationship_evidence():
    from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def __iter__(self):
            return iter(self.rows)

        def data(self):
            return list(self.rows)

    class Session:
        def __init__(self):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def run(self, query, **params):
            self.calls.append((query, params))
            if len(self.calls) == 1:
                return Result([{"e": {"id": "e1", "name": "Hypertension", "label": "Disease"}}])
            return Result([])

    class Driver:
        def __init__(self):
            self.session_instance = Session()

        def session(self):
            return self.session_instance

    class Engine:
        def translate_to_cypher(self, _query, *, tenant_id):
            return "RETURN $entity_name", {
                "tenant_id": tenant_id,
                "entity_name": "Hypertension",
            }

        def generate_fallback_query(self, *, entity_name, tenant_id):
            return "RETURN $entity_name", {
                "tenant_id": tenant_id,
                "entity_name": entity_name,
            }

    driver = Driver()
    result = ClinicalGraphRAGPipeline(driver=driver, text2cypher_engine=Engine()).query(
        "Find Hypertension", tenant_id="tenant", max_hops=2
    )
    assert result["evidence_graph"]["nodes"]
    hop2_query, hop2_params = next(
        (query, params)
        for query, params in driver.session_instance.calls
        if "MATCH (e)-[r]-(target)" in query
    )
    assert "coalesce(e.review_status, 'AUTO_APPROVED')" in hop2_query
    assert "coalesce(target.review_status, 'AUTO_APPROVED')" in hop2_query
    assert "coalesce(r.review_status, 'AUTO_APPROVED')" in hop2_query
    assert set(hop2_params["approved_statuses"]) == {
        "AUTO_APPROVED",
        "VERIFIED_WITH_WARNING",
        "MANUAL_APPROVED",
    }
