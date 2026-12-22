"""Unit tests for SafeCypherValidator (R5-03 Safe Cypher Sandbox & AST Validator)."""

import pytest

from medtext2kg.cypher.sandbox import SafeCypherValidator, UnsafeCypherException


def test_safe_cypher_accepts_valid_read_query():
    query = "MATCH (d:Disease {name: 'Pneumonia'}) RETURN d"
    sanitized, params = SafeCypherValidator.validate_and_sanitize(
        query, tenant_id="tenant_hospital_a"
    )

    assert "d.tenant_id = $tenant_id" in sanitized
    assert "LIMIT 50" in sanitized
    assert params["tenant_id"] == "tenant_hospital_a"


@pytest.mark.parametrize(
    "mutating_keyword",
    [
        "CREATE (n:Test)",
        "MATCH (n) DELETE n",
        "MATCH (n) DETACH DELETE n",
        "MATCH (n) SET n.name = 'hacked'",
        "MATCH (n) REMOVE n.prop",
        "MERGE (n:Test {id: '123'})",
        "DROP CONSTRAINT test",
        "ALTER CURRENT USER SET PASSWORD",
    ],
)
def test_safe_cypher_rejects_mutating_keywords(mutating_keyword):
    with pytest.raises(UnsafeCypherException) as excinfo:
        SafeCypherValidator.validate_and_sanitize(mutating_keyword, tenant_id="tenant_hospital_a")
    assert "Forbidden mutating keyword" in str(excinfo.value)
    assert excinfo.value.code == "MUTATING_KEYWORD_FORBIDDEN"


@pytest.mark.parametrize(
    "forbidden_call",
    [
        "CALL dbms.components()",
        "CALL apoc.export.csv.all('test.csv')",
        "CALL db.labels()",
        "LOAD CSV FROM 'file:///etc/passwd' AS line RETURN line",
    ],
)
def test_safe_cypher_rejects_system_procedures(forbidden_call):
    with pytest.raises(UnsafeCypherException) as excinfo:
        SafeCypherValidator.validate_and_sanitize(forbidden_call, tenant_id="tenant_hospital_a")
    assert excinfo.value.code == "SYSTEM_OPERATION_FORBIDDEN"


@pytest.mark.parametrize(
    "injection_query",
    [
        "MATCH (n:Disease) RETURN n // bypass limit",
        "MATCH (n:Disease) /* comment */ RETURN n",
        "MATCH (n:Disease) RETURN n -- comment",
        "MATCH (n:Disease) RETURN n; MATCH (m) DETACH DELETE m",
    ],
)
def test_safe_cypher_rejects_injection_vectors(injection_query):
    with pytest.raises(UnsafeCypherException) as excinfo:
        SafeCypherValidator.validate_and_sanitize(injection_query, tenant_id="tenant_hospital_a")
    assert excinfo.value.code == "INJECTION_DETECTED"


def test_safe_cypher_enforces_limit_upper_bound():
    query = "MATCH (d:Disease) RETURN d LIMIT 500"
    sanitized, _ = SafeCypherValidator.validate_and_sanitize(query, tenant_id="tenant_hospital_a")
    assert "LIMIT 100" in sanitized
    assert "LIMIT 500" not in sanitized


def test_safe_cypher_adds_default_limit_when_missing():
    query = "MATCH (d:Disease) RETURN d"
    sanitized, _ = SafeCypherValidator.validate_and_sanitize(query, tenant_id="tenant_hospital_a")
    assert "LIMIT 50" in sanitized


def test_safe_cypher_preserves_valid_limit():
    query = "MATCH (d:Disease) RETURN d LIMIT 25"
    sanitized, _ = SafeCypherValidator.validate_and_sanitize(query, tenant_id="tenant_hospital_a")
    assert "LIMIT 25" in sanitized


def test_safe_cypher_injects_tenant_for_multi_node_patterns():
    query = "MATCH (d:Disease)-[r:HAS_SYMPTOM]->(s:Symptom) RETURN d, r, s"
    sanitized, params = SafeCypherValidator.validate_and_sanitize(
        query, tenant_id="tenant_hospital_b"
    )

    assert "d.tenant_id = $tenant_id" in sanitized
    assert "s.tenant_id = $tenant_id" in sanitized
    assert params["tenant_id"] == "tenant_hospital_b"


def test_safe_cypher_injects_tenant_with_existing_where_clause():
    query = "MATCH (d:Disease) WHERE d.name = 'Bronchitis' RETURN d"
    sanitized, params = SafeCypherValidator.validate_and_sanitize(
        query, tenant_id="tenant_hospital_a"
    )

    assert "d.tenant_id = $tenant_id" in sanitized
    assert "d.name = 'Bronchitis'" in sanitized
    assert params["tenant_id"] == "tenant_hospital_a"


def test_safe_cypher_rejects_missing_tenant():
    with pytest.raises(UnsafeCypherException) as excinfo:
        SafeCypherValidator.validate_and_sanitize("MATCH (d:Disease) RETURN d", tenant_id="")
    assert excinfo.value.code == "MISSING_TENANT_ID"


def test_safe_cypher_rejects_empty_query():
    with pytest.raises(UnsafeCypherException) as excinfo:
        SafeCypherValidator.validate_and_sanitize("", tenant_id="tenant_hospital_a")
    assert excinfo.value.code == "EMPTY_QUERY"


def test_existing_tenant_expression_cannot_disable_scope(r5_live):
    tenant, sink, _, _ = r5_live
    with sink.session() as session:
        session.run(
            "CREATE (:Disease {id: 'isolated', tenant_id: $tenant})", tenant=tenant
        ).consume()
        query, parameters = SafeCypherValidator.validate_and_sanitize(
            "MATCH (d:Disease) WHERE d.tenant_id IS NOT NULL RETURN d.tenant_id AS tenant",
            tenant_id=tenant,
        )
        assert session.run(query, parameters).data() == [{"tenant": tenant}]
        query, parameters = SafeCypherValidator.validate_and_sanitize(
            "MATCH (d:Disease) WHERE d.tenant_id = $requested RETURN d",
            tenant_id=tenant,
            parameters={"requested": "default_tenant"},
        )
        assert session.run(query, parameters).data() == []
