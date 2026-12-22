"""Unit tests for ClinicalText2CypherEngine (R5-03 Clinical Text2Cypher Engine)."""

import pytest

from medtext2kg.cypher.sandbox import UnsafeCypherException
from medtext2kg.rag.text2cypher import ClinicalText2CypherEngine


def test_text2cypher_contraindication_query():
    engine = ClinicalText2CypherEngine()
    question = "What medications are contraindicated with Acute Bronchitis?"
    cypher, params = engine.translate_to_cypher(question, tenant_id="tenant_hospital_a")

    assert "CONTRAINDICATED_WITH" in cypher
    assert "d.tenant_id = $tenant_id" in cypher
    assert "dr.tenant_id = $tenant_id" in cypher
    assert "LIMIT 50" in cypher
    assert params["tenant_id"] == "tenant_hospital_a"
    assert "acute bronchitis" in params["entity_name"].lower()


def test_text2cypher_symptoms_query():
    engine = ClinicalText2CypherEngine()
    question = "What symptoms are associated with Pneumonia?"
    cypher, params = engine.translate_to_cypher(question, tenant_id="tenant_hospital_a")

    assert "HAS_SYMPTOM" in cypher
    assert "d.tenant_id = $tenant_id" in cypher
    assert "s.tenant_id = $tenant_id" in cypher
    assert params["tenant_id"] == "tenant_hospital_a"
    assert "pneumonia" in params["entity_name"].lower()


def test_text2cypher_treatments_query():
    engine = ClinicalText2CypherEngine()
    question = "Which treatments are used for Type 2 Diabetes?"
    cypher, params = engine.translate_to_cypher(question, tenant_id="tenant_hospital_b")

    assert "TREATED_WITH" in cypher
    assert "d.tenant_id = $tenant_id" in cypher
    assert "dr.tenant_id = $tenant_id" in cypher
    assert params["tenant_id"] == "tenant_hospital_b"


def test_text2cypher_patient_diagnosis_query():
    engine = ClinicalText2CypherEngine()
    question = "Find patients diagnosed with Pneumonia"
    cypher, params = engine.translate_to_cypher(question, tenant_id="tenant_hospital_a")

    assert "Patient" in cypher
    assert "DIAGNOSED_WITH" in cypher
    assert "p.tenant_id = $tenant_id" in cypher


def test_text2cypher_document_query():
    engine = ClinicalText2CypherEngine()
    question = "Find documents mentioning Asthma"
    cypher, params = engine.translate_to_cypher(question, tenant_id="tenant_hospital_a")

    assert "Document" in cypher
    assert "MENTIONS" in cypher
    assert "doc.tenant_id = $tenant_id" in cypher


def test_text2cypher_fallback_excludes_unapproved_relationships():
    cypher, params = ClinicalText2CypherEngine().generate_fallback_query(
        "Hypertension", tenant_id="tenant_hospital_a"
    )

    assert "coalesce(r.review_status, 'AUTO_APPROVED') IN $approved_statuses" in cypher
    assert set(params["approved_statuses"]) == {
        "AUTO_APPROVED",
        "VERIFIED_WITH_WARNING",
        "MANUAL_APPROVED",
    }


def test_text2cypher_prompt_builder():
    engine = ClinicalText2CypherEngine()
    prompt = engine.build_prompt("What drugs treat Asthma?")
    assert "Disease" in prompt
    assert "HAS_SYMPTOM" in prompt
    assert "TREATED_WITH" in prompt
    assert "What drugs treat Asthma?" in prompt


def test_text2cypher_self_correction_recovers_from_unsafe_query():
    calls = 0

    def mock_flaky_llm(prompt: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            # First attempt emits mutating query
            return "MATCH (d:Disease) DETACH DELETE d"
        # Second attempt emits valid read-only query
        return "MATCH (d:Disease)-[r:HAS_SYMPTOM]->(s:Symptom) RETURN d, r, s"

    engine = ClinicalText2CypherEngine(llm_generator=mock_flaky_llm)
    cypher, params = engine.translate_to_cypher(
        "Show symptoms of Disease",
        tenant_id="tenant_hospital_a",
        max_retries=2,
    )

    assert calls == 2
    assert "d.tenant_id = $tenant_id" in cypher
    assert "DETACH DELETE" not in cypher
    assert "HAS_SYMPTOM" in cypher


def test_text2cypher_self_correction_exceeds_retries():
    def mock_malicious_llm(prompt: str) -> str:
        return "MATCH (n) SET n.hacked = true"

    engine = ClinicalText2CypherEngine(llm_generator=mock_malicious_llm)
    with pytest.raises(UnsafeCypherException) as excinfo:
        engine.translate_to_cypher("hack database", tenant_id="tenant_hospital_a", max_retries=2)

    assert "MUTATING_KEYWORD_FORBIDDEN" in excinfo.value.code or "MUTATING" in str(excinfo.value)


@pytest.mark.parametrize(
    "question",
    [
        "What is a contraindication for beta blockers in respiratory patients?",
        "What symptoms might require investigation?",
        "What medications provide relief?",
        "Find patients requiring evaluation",
        "List documents requiring review",
    ],
)
def test_unparsed_entities_do_not_default_to_an_unrelated_disease(question):
    _, params = ClinicalText2CypherEngine().translate_to_cypher(question, tenant_id="isolated")
    assert params["entity_name"] == question
