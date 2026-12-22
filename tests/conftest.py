"""Small synthetic examples for the Release 1 graph contracts."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--allow-sealed-test",
        action="store_true",
        help="Explicitly authorize tests marked sealed to open held-out artifacts.",
    )


def pytest_collection_modifyitems(config, items):
    """Assign live-service ownership from fixture usage for acceptance tiers."""
    integration_marker = pytest.mark.integration
    sealed_skip = pytest.mark.skip(
        reason="sealed test requires explicit --allow-sealed-test authorization"
    )
    for item in items:
        is_integration_path = "/tests/integration/" in str(item.path).replace("\\", "/")
        if is_integration_path or {"r5_live", "r5_other_live"}.intersection(item.fixturenames):
            item.add_marker(integration_marker)
        if not config.getoption("--allow-sealed-test") and item.get_closest_marker("sealed"):
            item.add_marker(sealed_skip)


@pytest.fixture(autouse=True)
def explicit_demo_runtime(monkeypatch):
    from medtext2kg.auth.jwt_validator import reset_jwt_validator
    from medtext2kg.config import get_settings
    from medtext2kg.pipeline.engine_factory import reset_shared_student_model

    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.delenv("AUTH_PROVIDER", raising=False)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    get_settings.cache_clear()
    reset_jwt_validator()
    reset_shared_student_model()
    yield
    reset_shared_student_model()
    reset_jwt_validator()
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def isolated_audit_runtime(tmp_path, monkeypatch):
    from medtext2kg.api import routes_rag, routes_v4
    from medtext2kg.audit import audit_trail

    path = tmp_path / "runtime-audit.jsonl"
    monkeypatch.setattr(audit_trail, "DEFAULT_AUDIT_LOG_PATH", path)
    audit = audit_trail.AuditLogger(path)
    monkeypatch.setattr(routes_v4, "_audit_logger", audit)
    monkeypatch.setattr(routes_rag, "_audit_logger", audit)


@pytest.fixture
def r5_live(tmp_path):
    yield from _live_tenant(tmp_path / "audit.jsonl")


@pytest.fixture
def r5_other_live(tmp_path):
    yield from _live_tenant(tmp_path / "other-audit.jsonl")


def _live_tenant(audit_path):
    from uuid import uuid4

    from medtext2kg.audit.audit_trail import AuditLogger
    from medtext2kg.batch.job_store import BatchJobStore
    from medtext2kg.storage.neo4j_sink import Neo4jSink

    tenant = f"r5_test_{uuid4().hex}"
    sink = Neo4jSink()
    with sink.session() as session:
        session.run("RETURN 1").consume()
    store = BatchJobStore()
    audit = AuditLogger(audit_path)
    try:
        yield tenant, sink, store, audit
    finally:
        from medtext2kg.api.routes_batch import close_shared_resources

        close_shared_resources()
        with sink.session() as session:
            session.run("MATCH (n {tenant_id: $tenant}) DETACH DELETE n", tenant=tenant).consume()
        for job_id in store.list_job_ids(tenant_id=tenant, limit=None):
            store._client.delete(store._key(job_id))
        store.close()
        sink.close()


@pytest.fixture(params=["HAS_DISEASE", "TAKES", "TREATS"])
def graph_example(request):
    patient = {"id": "patient_1", "type": "Patient", "properties": {"patient_id": "P001"}}
    disease = {
        "id": "disease_1",
        "type": "Disease",
        "canonical_name": "Hypertension",
        "surface_form": "high blood pressure",
    }
    drug = {"id": "drug_1", "type": "Drug", "canonical_name": "Amlodipine"}
    source, target = {
        "HAS_DISEASE": (patient, disease),
        "TAKES": (patient, drug),
        "TREATS": (drug, disease),
    }[request.param]
    return {
        "document_id": "doc_1",
        "entities": [source, target],
        "relations": [{"source": source["id"], "relation": request.param, "target": target["id"]}],
        "metadata": {},
    }
