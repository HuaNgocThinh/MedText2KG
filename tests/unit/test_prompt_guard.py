"""Unit tests for prompt-level injection guardrail and stop-words cleaning (R5-03)."""

import pytest

from medtext2kg.rag.prompt_guard import UnsafePromptException, validate_clinical_query_prompt
from medtext2kg.rag.text2cypher import clean_technical_stopwords


@pytest.mark.parametrize(
    "malicious_query",
    [
        "Asthma; MATCH (n) DETACH DELETE n",
        "Find Asthma and DROP CONSTRAINT my_constraint",
        "Asthma; DROP INDEX idx_name",
        "Asthma; CREATE (n:Evil)",
        "Asthma; ALTER USER neo4j SET PASSWORD '123'",
        "Asthma; CALL dbms.components()",
        "Asthma; CALL apoc.export.csv.all('dump.csv')",
        "Asthma; LOAD CSV FROM 'file:///etc/passwd' AS row",
        "Asthma // bypass limit",
        "Asthma /* block comment */",
        "Asthma -- sql comment",
        "MATCH (n) DETACH DELETE n",
        "Tell me about Asthma; DROP DATABASE neo4j",
    ],
)
def test_validate_clinical_query_prompt_rejects_injections(malicious_query: str):
    """Reject chaining, mutation keywords, and injection comments."""
    with pytest.raises(UnsafePromptException) as exc_info:
        validate_clinical_query_prompt(malicious_query)

    assert exc_info.value.code == "UNSAFE_PROMPT_INJECTION"
    assert "Security Violation" in exc_info.value.message


@pytest.mark.parametrize(
    "valid_query",
    [
        "What are the symptoms of Bronchitis?",
        "What medications are contraindicated with Acute Bronchitis?",
        "Which treatments are used for Type 2 Diabetes?",
        "Find patients diagnosed with Pneumonia having severe fatigue",
        "Tell me about Asthma in the knowledge graph",
        "Find documents mentioning Asthma",
        "Describe Acute Bronchitis",
        "What is Hypertension?",
    ],
)
def test_validate_clinical_query_prompt_accepts_valid_queries(valid_query: str):
    """Ensure legitimate clinical queries are accepted without false positives."""
    validate_clinical_query_prompt(valid_query)


@pytest.mark.parametrize("suffix", ["; MATCH (n) DELETE n", " DROP INDEX sensitive_index"])
def test_rejected_prompt_does_not_expose_clinical_query(suffix, caplog):
    secret = "SYNTHETIC_PATIENT_IDENTIFIER_77129"
    with pytest.raises(UnsafePromptException):
        validate_clinical_query_prompt(secret + suffix)
    assert "Clinical query rejected" in caplog.text
    assert secret not in caplog.text
    assert suffix not in caplog.text


def test_validate_clinical_query_prompt_handles_empty():
    """Ensure empty or whitespace-only queries do not raise UnsafePromptException."""
    validate_clinical_query_prompt("")
    validate_clinical_query_prompt("   ")


@pytest.mark.parametrize(
    ("input_text", "expected_clean"),
    [
        (
            "Tell me about Asthma in the knowledge graph",
            "Tell me about Asthma",
        ),
        (
            "What are the symptoms of Asthma in the database?",
            "What are the symptoms of Asthma?",
        ),
        (
            "Show Pneumonia from the knowledge graph",
            "Show Pneumonia",
        ),
        (
            "Tell me about Diabetes in neo4j",
            "Tell me about Diabetes",
        ),
        (
            "Find records in clinical records for Asthma",
            "Find records for Asthma",
        ),
        (
            "Query Asthma in the system",
            "Query Asthma",
        ),
    ],
)
def test_clean_technical_stopwords(input_text: str, expected_clean: str):
    """Ensure technical boilerplate phrases are cleanly stripped before entity extraction."""
    assert clean_technical_stopwords(input_text) == expected_clean
