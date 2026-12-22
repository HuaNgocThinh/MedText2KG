"""Synthetic hermetic regression and adversarial tests (P01-P14) for R5-05-06."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from medtext2kg.evaluation import (
    ErrorAnalyzer,
    EvaluationHarness,
    EvaluationManifest,
    EvaluationRunConfig,
    ManifestArtifactReference,
    MockPredictionProvider,
    ModelProvenance,
    OfflinePredictionProvider,
    RunLifecycleMetadata,
    ScoringError,
    aggregate_error_analyses,
    build_failed_evaluation_manifest,
    build_retrospective_evaluation_manifest,
    capture_pre_run_provenance,
    collect_configuration_provenance,
    collect_dataset_provenance,
    collect_environment_provenance,
    collect_ontology_provenance,
    collect_prediction_input_provenance,
    collect_source_provenance,
    export_error_analysis_bundle,
    export_evaluation_manifest_json,
    finalize_evaluation_manifest,
    load_authorized_gold_dataset_with_provenance,
    load_evaluation_manifest_json,
    load_offline_predictions_with_provenance,
    register_authorized_dataset,
    register_authorized_prediction,
    unregister_authorized_dataset,
    unregister_authorized_prediction,
    validate_evaluation_manifest,
    validate_lifecycle_transition,
    verify_manifest_artifacts,
)
from medtext2kg.evaluation.error_analysis import ErrorAnalyzer as ErrorAnalyzerDirect
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.ontology.models import (
    EntityTypeDefinition,
    Ontology,
    PropertyDefinition,
    RelationDefinition,
)
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator
from scripts import score_r5_evaluation
from tests.test_r5_05_05_error_analysis import (
    _dataset,
    _entity,
    _pred_entity,
    _record,
    _relation,
)

pytestmark = pytest.mark.hermetic


def _cfg(
    ds,
    *,
    run_id: str = "run_p_default",
    model_name: str = "student_test",
    model_revision: str | None = "rev-1",
    prompt_version: str | None = "v1",
    inference_config: dict | None = None,
    scenario: str | None = None,
    stratum: str | None = None,
    sample_ids: list[str] | None = None,
) -> EvaluationRunConfig:
    return EvaluationRunConfig(
        run_id=run_id,
        model_name=model_name,
        model_revision=model_revision,
        prompt_version=prompt_version,
        dataset_id=ds.dataset_id,
        dataset_version=ds.dataset_version,
        split=ds.split,
        eligibility=ds.eligibility,
        inference_config=inference_config or {"temperature": 0.0},
        scenario=scenario,
        stratum=stratum,
        sample_ids=sample_ids,
    )


def test_p01_run_id_reuse_and_conflict_rejection():
    """P01: Manifest reuses RunRecord.run_id and fails closed on cross-object identity conflicts."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_p01_auth")
    provider = MockPredictionProvider(
        {"s1": GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])}
    )
    pre_run = capture_pre_run_provenance(cfg, ds, provider=provider)
    rr = EvaluationHarness().run_evaluation(ds, provider, cfg)
    err_rep = ErrorAnalyzer().analyze(ds, rr)

    manifest = finalize_evaluation_manifest(pre_run, rr, error_analysis=err_rep)
    assert manifest.run_id == rr.run_id == cfg.run_id == "run_p01_auth"
    validate_evaluation_manifest(manifest, run_record=rr, error_analysis=err_rep)

    # Conflicting run_id between PreRunProvenanceContext and RunRecord fails closed
    bad_rr = rr.model_copy(update={"run_id": "run_other"})
    with pytest.raises(ScoringError, match="run_id"):
        finalize_evaluation_manifest(pre_run, bad_rr)

    # Conflicting ErrorAnalysisReport run_id fails closed
    bad_ea = err_rep.model_copy(update={"run_id": "run_other"})
    with pytest.raises(ScoringError, match="run_id"):
        finalize_evaluation_manifest(pre_run, rr, error_analysis=bad_ea)

    with pytest.raises(ScoringError, match="run_id"):
        validate_evaluation_manifest(manifest, error_analysis=bad_ea)


def test_p02_source_provenance_and_temporal_binding(monkeypatch: pytest.MonkeyPatch):
    """P02 & M01: Capture git/dirty/detached/unavailable states and freeze against later edits."""

    class FakeProc:
        def __init__(self, stdout: str):
            self.stdout = stdout

    state = {"commit": "a" * 40, "branch": "feat/r5-05-eval-provenance", "dirty": ""}

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["git", "rev-parse"] and cmd[2] == "HEAD":
            return FakeProc(state["commit"] + "\n")
        if cmd[:3] == ["git", "rev-parse", "--abbrev-ref"]:
            return FakeProc(state["branch"] + "\n")
        if cmd[:2] == ["git", "status"]:
            return FakeProc(state["dirty"])
        raise OSError("unexpected cmd")

    monkeypatch.setattr(subprocess, "run", fake_run)

    clean_src = collect_source_provenance()
    assert clean_src.availability_status == "available"
    assert clean_src.git_commit == "a" * 40
    assert clean_src.git_branch == "feat/r5-05-eval-provenance"
    assert clean_src.is_detached_head is False
    assert clean_src.is_dirty is False

    # Dirty + detached HEAD detection
    state["branch"] = "HEAD"
    state["dirty"] = " M src/medtext2kg/foo.py\n"
    dirty_detached = collect_source_provenance()
    assert dirty_detached.is_detached_head is True
    assert dirty_detached.is_dirty is True
    assert dirty_detached.git_branch == "HEAD"

    # Unavailable .git
    def fail_git(*args, **kwargs):
        raise OSError("git missing")

    monkeypatch.setattr(subprocess, "run", fail_git)
    unavail = collect_source_provenance()
    assert unavail.availability_status == "unavailable"
    assert unavail.git_commit is None
    assert unavail.limitation_note is not None

    # M01: Pre-run captured commit stays bound even if repo changes before finalization
    monkeypatch.setattr(subprocess, "run", fake_run)
    state["commit"] = "b" * 40
    state["branch"] = "feat/r5-05-eval-provenance"
    state["dirty"] = ""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_m01")
    provider = MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    pre_run = capture_pre_run_provenance(cfg, ds, provider=provider)
    rr = EvaluationHarness().run_evaluation(ds, provider, cfg)

    # Simulate repo commit mutation between run and manifest finalization
    state["commit"] = "c" * 40
    state["dirty"] = " M changed_later.py\n"
    manifest = finalize_evaluation_manifest(pre_run, rr)
    assert manifest.source.git_commit == "b" * 40
    assert manifest.source.is_dirty is False


def test_p03_dataset_binding_sealed_guard_and_actual_subset_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P03 & M02 & M03: File binding, zero-read sealed guard, and filtered subset digest."""
    r1 = _record(
        "s1",
        entities=[_entity("g1", "Disease", "flu", (0, 3))],
        parent_id=None,
    )
    r2 = _record("s2", entities=[_entity("g2", "Disease", "asthma", (0, 6))])
    r3 = _record("s3", entities=[_entity("g3", "Symptom", "cough", (0, 5))])
    ds = _dataset([r1, r2, r3])
    gold_path = tmp_path / "valid_gold.json"
    gold_bytes = ds.model_dump_json(indent=2).encode("utf-8")
    gold_path.write_bytes(gold_bytes)

    register_authorized_dataset(
        gold_path,
        dataset_id=ds.dataset_id,
        dataset_version=ds.dataset_version,
        eligibility=ds.eligibility,
    )
    try:
        loaded_ds, binding = load_authorized_gold_dataset_with_provenance(gold_path)
        assert binding.binding_mode == "authorized_file_bytes"
        assert binding.checksum_status == "verified_file"
        assert binding.dataset_sha256 == hashlib.sha256(gold_bytes).hexdigest()

        # M02: Separate GoldDataset with same IDs but altered bytes fails binding
        tampered_rec = _record("s9", entities=[_entity("g9", "Disease", "malaria", (0, 7))])
        tampered_ds = _dataset([tampered_rec, r2, r3])
        with pytest.raises(ScoringError, match="content mismatch"):
            collect_dataset_provenance(tampered_ds, dataset_path=gold_path)
    finally:
        unregister_authorized_dataset(gold_path)

    # Zero payload reads on sealed or unregistered dataset/prediction files
    sealed_path = tmp_path / "sealed_eval_gold.json"
    sealed_path.write_text('{"should_never_open": true}', encoding="utf-8")
    unreg_pred = tmp_path / "unregistered_preds.jsonl"
    unreg_pred.write_text('{"should_never_open": true}\n', encoding="utf-8")

    read_calls: list[Path] = []
    orig_read_bytes = Path.read_bytes
    orig_read_text = Path.read_text

    def spy_read_bytes(self: Path):
        read_calls.append(self)
        return orig_read_bytes(self)

    def spy_read_text(self: Path, *args, **kwargs):
        read_calls.append(self)
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)
    monkeypatch.setattr(Path, "read_text", spy_read_text)

    with pytest.raises(ScoringError):
        load_authorized_gold_dataset_with_provenance(sealed_path, allow_sealed=True)
    with pytest.raises(ScoringError):
        load_offline_predictions_with_provenance(unreg_pred)
    assert sealed_path not in read_calls
    assert unreg_pred not in read_calls

    # M03: Scenario/stratum/predicate subsets change canonical_selected_sample_set_sha256 even when
    # config.sample_ids is None!
    cfg_sc = _cfg(ds, run_id="run_sub_sc", scenario="clean_sc")
    provider_all = MockPredictionProvider(
        {
            "s1": GraphIR(document_id="s1"),
            "s2": GraphIR(document_id="s2"),
            "s3": GraphIR(document_id="s3"),
        }
    )
    pre_sc = capture_pre_run_provenance(cfg_sc, ds, provider=provider_all)
    rr_sc = EvaluationHarness().run_evaluation(
        ds,
        provider_all,
        cfg_sc,
        scenario="clean_sc",
        record_metadata={"s1": {"scenario": "clean_sc"}, "s2": {"scenario": "other"}},
    )
    m_sc = finalize_evaluation_manifest(
        pre_sc, rr_sc, effective_sample_ids=[s.sample_id for s in rr_sc.report.samples]
    )
    assert m_sc.dataset.original_sample_count == 3
    assert m_sc.dataset.expected_selected_sample_count == 1
    assert m_sc.dataset.is_subset is True
    assert m_sc.dataset.filter_criteria["has_scenario_filter"] is True
    assert m_sc.dataset.canonical_selected_sample_set_sha256 != m_sc.dataset.config_subset_ref

    # Order-insensitive canonical sample-set digest invariance across [s2, s1] vs [s1, s2]
    cfg_ord1 = _cfg(ds, run_id="ord1", sample_ids=["s2", "s1"])
    cfg_ord2 = _cfg(ds, run_id="ord2", sample_ids=["s1", "s2"])
    pre1 = capture_pre_run_provenance(cfg_ord1, ds, provider=provider_all)
    pre2 = capture_pre_run_provenance(cfg_ord2, ds, provider=provider_all)
    rr1 = EvaluationHarness().run_evaluation(ds, provider_all, cfg_ord1, sample_ids=["s2", "s1"])
    rr2 = EvaluationHarness().run_evaluation(ds, provider_all, cfg_ord2, sample_ids=["s1", "s2"])
    m1 = finalize_evaluation_manifest(pre1, rr1)
    m2 = finalize_evaluation_manifest(pre2, rr2)
    assert (
        m1.dataset.canonical_selected_sample_set_sha256
        == m2.dataset.canonical_selected_sample_set_sha256
    )
    assert m1.dataset.sample_set_ordering_semantics == "sorted_canonical_set_sha256"


def test_p04_model_and_prompt_provenance_missing_revision_explicit():
    """P04: Unresolved model/prompt revisions are marked unavailable without fabrication."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_p04", model_revision=None, prompt_version=None)
    provider = MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    pre = capture_pre_run_provenance(
        cfg,
        ds,
        provider=provider,
        adapter_id="adapter_v1",
        adapter_sha256="1" * 64,
        tokenizer_revision=None,
        index_identity="idx-v2",
    )
    rr = EvaluationHarness().run_evaluation(ds, provider, cfg)
    manifest = finalize_evaluation_manifest(pre, rr)
    assert manifest.model.model_revision is None
    assert manifest.model.model_revision_status == "unavailable"
    assert manifest.model.prompt_version is None
    assert manifest.model.prompt_status == "unavailable"
    assert manifest.model.adapter_id == "adapter_v1"
    assert manifest.model.adapter_sha256 == "1" * 64
    assert manifest.model.index_identity == "idx-v2"
    assert any("Model revision unavailable" in note for note in manifest.provenance_limitations)


def test_p05_ontology_provenance_runtime_vs_default_file(tmp_path: Path):
    """P05 & M04: Collect ontology from actual runtime instance without assuming default file."""
    default_ont = load_ontology()
    # Custom modified runtime ontology differing in version/entity type
    custom_ont = Ontology(
        version="9.9.9-synthetic",
        description="Synthetic custom runtime ontology",
        entity_types=[
            EntityTypeDefinition(
                name="Patient",
                properties=[PropertyDefinition(name="patient_id", type="string", required=True)],
            ),
            *default_ont.entity_types[1:],
        ],
        relation_types=default_ont.relation_types,
    )
    ont_prov = collect_ontology_provenance(ontology=custom_ont)
    assert ont_prov.ontology_version == "9.9.9-synthetic"
    assert ont_prov.provenance_source == "runtime_ontology_object"
    assert ont_prov.file_binding_status == "runtime_differs_from_default_file"
    assert ont_prov.ontology_file_sha256 is None
    assert ont_prov.limitation_note is not None

    # Default validator runtime matches default ontology file
    default_prov = collect_ontology_provenance()
    assert default_prov.ontology_version == default_ont.version
    assert default_prov.file_binding_status == "verified_file_match"
    assert default_prov.ontology_file_sha256 is not None

    # Conflicting ontology_path vs runtime fails closed
    bad_yaml = tmp_path / "wrong_ont.yaml"
    bad_yaml.write_text(Path("configs/ontology.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ScoringError, match="differs"):
        collect_ontology_provenance(ontology=custom_ont, ontology_path=bad_yaml)


def test_p06_configuration_identity_r50505_parity_and_credential_filtering():
    """P06 & M07: Exact R5-05-05 _config_reference parity plus full 64-hex scientific SHA-256."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg1 = _cfg(
        ds,
        run_id="cfg1",
        scenario="custom_allowed_sc",
        stratum="custom_allowed_st",
        inference_config={
            "max_tokens": 256,
            "temperature": 0.2,
            "api_key": "secret-a",
            "nested": {"bearer_token": "tok-a"},
        },
    )
    cfg2 = _cfg(
        ds,
        run_id="cfg2",
        scenario="custom_allowed_sc",
        stratum="custom_allowed_st",
        inference_config={
            "nested": {"bearer_token": "tok-b"},
            "temperature": 0.2,
            "max_tokens": 256,
            "api_key": "secret-b",
        },
    )
    prov1 = collect_configuration_provenance(
        cfg1, allowed_scenarios={"custom_allowed_sc"}, allowed_strata={"custom_allowed_st"}
    )
    prov2 = collect_configuration_provenance(
        cfg2, allowed_scenarios={"custom_allowed_sc"}, allowed_strata={"custom_allowed_st"}
    )
    assert prov1.configuration_reference == prov2.configuration_reference
    assert prov1.scientific_config_sha256 == prov2.scientific_config_sha256

    # Verify byte-for-byte parity with R5-05-05 ErrorAnalyzer
    provider = MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    rr = EvaluationHarness().run_evaluation(ds, provider, cfg1)
    ea = ErrorAnalyzerDirect(
        allowed_scenarios={"custom_allowed_sc"}, allowed_strata={"custom_allowed_st"}
    ).analyze(ds, rr)
    assert prov1.configuration_reference == ea.configuration_reference
    assert f"inf={prov1.scientific_config_sha256[:12]}" in prov1.configuration_reference

    # Unsafe config value raises ScoringError
    bad_cfg = cfg1.model_copy(update={"inference_config": {"temperature": float("nan")}})
    with pytest.raises(ScoringError):
        collect_configuration_provenance(bad_cfg)


def test_p07_environment_and_offline_prediction_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P07 & M05: Sanitized environment metadata and scoring-vs-inference prediction distinction."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-secret-do-not-leak")
    monkeypatch.setenv("PATIENT_PHI_ENV", "JOHN_DOE_DOB_1970")
    env = collect_environment_provenance()
    assert env.environment_scope == "evaluation_scoring_runtime"
    assert env.uv_lock_status == "available"
    assert env.uv_lock_sha256 is not None
    env_json = env.model_dump_json()
    assert "sk-live-secret-do-not-leak" not in env_json
    assert "JOHN_DOE_DOB_1970" not in env_json

    # M05: Authorized offline prediction file bound cleanly without claiming inference env
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    mock_prov = collect_prediction_input_provenance(
        MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    )
    assert mock_prov.provider_kind == "mock"
    assert mock_prov.provenance_scope == "mock_synthetic"
    assert mock_prov.checksum_status == "not_applicable_in_memory"

    pred_file = tmp_path / "preds.jsonl"
    g_valid = GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])
    sp = StudentPrediction(
        sample_id="s1",
        status=StudentPredictionStatus.VALID,
        graph=g_valid,
        validation=OntologyValidator().validate(g_valid),
        latency_ms=5.0,
    )
    pred_bytes = (sp.model_dump_json() + "\n").encode("utf-8")
    pred_file.write_bytes(pred_bytes)
    register_authorized_prediction(pred_file, dataset_id=ds.dataset_id)
    try:
        provider, pred_prov = load_offline_predictions_with_provenance(
            pred_file, expected_dataset_id=ds.dataset_id
        )
        assert pred_prov.provider_kind == "offline_file"
        assert pred_prov.provenance_scope == "scoring_input_only"
        assert pred_prov.prediction_sha256 == hashlib.sha256(pred_bytes).hexdigest()
        assert pred_prov.inference_provenance_available is False
        assert pred_prov.input_ref == "external_authorized:preds.jsonl"
    finally:
        unregister_authorized_prediction(pred_file)


def test_p08_p10_lifecycle_states_incomplete_failed_and_retrospective():
    """P08 & P10 & M06: Lifecycle transitions, timestamps, partial failures vs incomplete/failed."""
    validate_lifecycle_transition("pending", "running")
    validate_lifecycle_transition("running", "completed")
    with pytest.raises(ScoringError, match="Illegal lifecycle transition"):
        validate_lifecycle_transition("completed", "running")

    ds = _dataset(
        [
            _record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))]),
            _record("s2", entities=[_entity("g2", "Disease", "cold", (0, 4))]),
        ]
    )
    # 1. Completed run EVEN WITH individual prediction generation failure (no missing rows)
    cfg_ok = _cfg(ds, run_id="run_partial_pred_fails")
    prov_fails = MockPredictionProvider(
        {
            "s1": GraphIR(
                document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))]
            ),
            "s2": StudentPrediction(
                sample_id="s2",
                status=StudentPredictionStatus.GENERATION_ERROR,
                error="timeout",
                latency_ms=1.0,
            ),
        }
    )
    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=3)
    pre = capture_pre_run_provenance(cfg_ok, ds, provider=prov_fails, started_at=t0)
    rr_ok = EvaluationHarness().run_evaluation(ds, prov_fails, cfg_ok)
    man_ok = finalize_evaluation_manifest(pre, rr_ok, completed_at=t1)
    assert man_ok.lifecycle.status == "completed"
    assert man_ok.lifecycle.prediction_health == "partial_prediction_failures"
    assert man_ok.lifecycle.expected_sample_count == 2
    assert man_ok.lifecycle.scored_sample_count == 2
    assert man_ok.lifecycle.missing_prediction_count == 0
    assert man_ok.lifecycle.failed_inference_count == 1
    assert man_ok.lifecycle.duration_seconds == 3.0

    # 2. Missing prediction (present in report.samples as MISSING_PREDICTION) -> incomplete!
    cfg_inc = _cfg(ds, run_id="run_incomplete")
    prov_missing = MockPredictionProvider(
        {
            "s1": GraphIR(
                document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))]
            ),
        }
    )
    pre_inc = capture_pre_run_provenance(cfg_inc, ds, provider=prov_missing, started_at=t0)
    rr_inc = EvaluationHarness().run_evaluation(ds, prov_missing, cfg_inc)
    man_inc = finalize_evaluation_manifest(pre_inc, rr_inc, completed_at=t1)
    assert man_inc.lifecycle.status == "incomplete"
    assert man_inc.lifecycle.incomplete_report_flag is True
    assert man_inc.lifecycle.missing_prediction_count == 1
    assert man_inc.lifecycle.scored_sample_count == 2
    assert man_inc.lifecycle.prediction_covered_count == 1

    # Contradictory lifecycle: cannot mark missing-prediction or subset run as "completed"
    with pytest.raises(ValidationError):
        RunLifecycleMetadata(
            status="completed",
            prediction_health="all_succeeded",
            expected_sample_count=2,
            scored_sample_count=2,
            prediction_covered_count=1,
            missing_prediction_count=1,
            generation_success_count=1,
            parse_success_count=1,
            ontology_valid_count=1,
            failed_inference_count=1,
            generation_failure_count=0,
            malformed_json_count=0,
            schema_failure_count=0,
            ontology_invalid_count=0,
            incomplete_report_flag=True,
        )

    # Naive or inverted timestamps rejected
    with pytest.raises(ScoringError, match="precede"):
        finalize_evaluation_manifest(pre, rr_ok, completed_at=t0 - timedelta(seconds=1))
    with pytest.raises(ScoringError, match="timezone-aware"):
        capture_pre_run_provenance(
            cfg_ok, ds, provider=prov_fails, started_at=datetime(2026, 12, 1, 10, 0, 0)
        )

    # 3. Failed run manifest
    man_fail = build_failed_evaluation_manifest(
        cfg_ok,
        failure_stage="authorization",
        failure_reason_code="Sealed Payload Rejected!!",
        started_at=t0,
        completed_at=t1,
    )
    assert man_fail.lifecycle.status == "failed"
    assert man_fail.lifecycle.prediction_health == "not_evaluated"
    assert man_fail.lifecycle.failure_reason_code == "sealed_payload_rejected"
    assert man_fail.metrics is None

    # 4. Retrospective manifest never fabricates started_at from config.created_at
    retro = build_retrospective_evaluation_manifest(rr_ok)
    assert retro.retrospective is True
    assert retro.lifecycle.started_at is None
    assert retro.lifecycle.completed_at == rr_ok.executed_at.astimezone(timezone.utc)
    assert retro.lifecycle.timestamp_status == "retrospective_executed_at_only"
    assert retro.ontology.file_binding_status == "unavailable"


def test_p09_p11_p12_artifact_integrity_cross_run_tamper_and_security(tmp_path: Path):
    """P09/P11/P12 & M08/M09: 3-layer verifier, cross-run spoof, traversal/symlinks/PHI."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg_a = _cfg(ds, run_id="run_alpha")
    cfg_b = _cfg(ds, run_id="run_beta")
    provider_a = MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    provider_b = MockPredictionProvider({"s1": GraphIR(document_id="s1")})

    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    pre_a = capture_pre_run_provenance(cfg_a, ds, provider=provider_a)
    rr_a = EvaluationHarness().run_evaluation(ds, provider_a, cfg_a)
    ea_a = ErrorAnalyzer().analyze(ds, rr_a)
    agg_a = aggregate_error_analyses(ea_a)
    bundle = export_error_analysis_bundle(ea_a, out_dir / "errors", aggregation=agg_a)
    rr_path = out_dir / "run_record.json"
    rr_path.write_text(rr_a.model_dump_json(indent=2) + "\n", encoding="utf-8")

    art_map = {"run_record_json": rr_path, **bundle}
    manifest = finalize_evaluation_manifest(
        pre_a,
        rr_a,
        error_analysis=ea_a,
        error_aggregation=agg_a,
        artifact_paths=art_map,
        artifact_base_dir=out_dir,
        required_artifact_roles=tuple(art_map.keys()),
    )
    vr_ok = verify_manifest_artifacts(manifest, base_dir=out_dir)
    assert vr_ok.passed is True
    assert vr_ok.artifacts_checked == 7

    # M08 Layer 2: Byte tamper fails checksum_mismatch
    orig_bytes = bundle["detailed_errors_json"].read_bytes()
    bundle["detailed_errors_json"].write_bytes(orig_bytes + b" ")
    vr_tamper = verify_manifest_artifacts(manifest, base_dir=out_dir)
    assert vr_tamper.passed is False
    assert any(r.status == "checksum_mismatch" for r in vr_tamper.results)
    bundle["detailed_errors_json"].write_bytes(orig_bytes)

    # M08 Layer 3: Cross-run substitution with VALID updated checksum fails semantic_mismatch
    rr_b = EvaluationHarness().run_evaluation(ds, provider_b, cfg_b)
    rr_b_bytes = (rr_b.model_dump_json(indent=2) + "\n").encode("utf-8")
    rr_path.write_bytes(rr_b_bytes)
    spoof_arts = [
        ManifestArtifactReference(
            artifact_role="run_record_json",
            artifact_path="run_record.json",
            format="json",
            required_for_mode=True,
            sha256=hashlib.sha256(rr_b_bytes).hexdigest(),
            size_bytes=len(rr_b_bytes),
            integrity_status="recorded_present",
        ),
        *[a for a in manifest.artifacts if a.artifact_role != "run_record_json"],
    ]
    spoof_manifest = manifest.model_copy(update={"artifacts": spoof_arts})
    vr_sem = verify_manifest_artifacts(spoof_manifest, base_dir=out_dir)
    assert vr_sem.passed is False
    assert any(r.status == "semantic_mismatch" for r in vr_sem.results)

    # Restore valid run_record.json, then test missing required artifact
    rr_path.unlink()
    vr_missing = verify_manifest_artifacts(manifest, base_dir=out_dir)
    assert vr_missing.passed is False
    assert any(r.status == "missing" for r in vr_missing.results)

    # Cannot mark manifest completed when required artifact was not_written
    not_written_art = ManifestArtifactReference(
        artifact_role="run_record_json",
        artifact_path="run_record.json",
        format="json",
        required_for_mode=True,
        integrity_status="not_written",
    )
    with pytest.raises(ValidationError):
        validate_evaluation_manifest(manifest.model_copy(update={"artifacts": [not_written_art]}))

    # M08 / M09: Path traversal, absolute path, symlink escape, and sealed paths rejected
    with pytest.raises((ScoringError, ValidationError), match="Path traversal"):
        ManifestArtifactReference(
            artifact_role="run_record_json",
            artifact_path="../secret.json",
            format="json",
            required_for_mode=True,
            sha256="0" * 64,
            size_bytes=1,
            integrity_status="recorded_present",
        )
    outside_target = tmp_path / "outside.json"
    outside_target.write_text("{}", encoding="utf-8")
    symlink_in_dir = out_dir / "link.json"
    os.symlink(outside_target, symlink_in_dir)
    with pytest.raises(ScoringError, match="escapes"):
        finalize_evaluation_manifest(
            pre_a,
            rr_a,
            artifact_paths={"run_record_json": symlink_in_dir},
            artifact_base_dir=out_dir,
        )

    # M09: Sentinels injected into branch, adapter_id, failure_reason never leak verbatim
    phi_sentinel = "JOHN_DOE_MRN_998877"
    secret_sentinel = "sk-secret-token-leak"
    bad_cfg = _cfg(
        ds,
        run_id="run_sec",
        model_name=secret_sentinel,
        model_revision="/Users/alice/private_model",
    )
    pre_sec = capture_pre_run_provenance(bad_cfg, ds, provider=provider_a, adapter_id=phi_sentinel)
    assert secret_sentinel not in pre_sec.model.model_name
    assert "/Users/" not in (pre_sec.model.model_revision or "")
    assert phi_sentinel not in (pre_sec.model.adapter_id or "")


def test_p13_p14_cli_manifest_legacy_compat_and_e2e_roundtrip(tmp_path: Path):
    """P13/P14: Atomic JSON round-trip, CLI --manifest-output, legacy parity, & collision guard."""
    ds = _dataset(
        [
            _record(
                "s1",
                entities=[
                    _entity("p", "Patient", "patient", (0, 7)),
                    _entity("d", "Disease", "flu", (12, 15), concept_id="C1"),
                ],
                relations=[_relation("r1", "p", "HAS_DISEASE", "d")],
            )
        ]
    )
    gold_path = tmp_path / "gold.json"
    pred_path = tmp_path / "preds.jsonl"
    out_legacy = tmp_path / "run_legacy.json"
    out_new = tmp_path / "run_new.json"
    err_new = tmp_path / "errors.json"
    manifest_path = tmp_path / "eval_manifest.json"

    gold_path.write_text(ds.model_dump_json(indent=2), encoding="utf-8")
    g_cli = GraphIR(
        document_id="s1",
        entities=[
            _pred_entity("p", "Patient", "patient", (0, 7)),
            _pred_entity("d", "Disease", "flu", (12, 15), concept_id="C1"),
        ],
    )
    sp = StudentPrediction(
        sample_id="s1",
        status=StudentPredictionStatus.VALID,
        graph=g_cli,
        validation=OntologyValidator().validate(g_cli),
        latency_ms=4.0,
    )
    pred_path.write_text(sp.model_dump_json() + "\n", encoding="utf-8")

    register_authorized_dataset(
        gold_path,
        dataset_id=ds.dataset_id,
        dataset_version=ds.dataset_version,
        eligibility=ds.eligibility,
    )
    register_authorized_prediction(pred_path, dataset_id=ds.dataset_id)
    try:
        # 1. Legacy CLI execution without --manifest-output preserved identically
        rc_legacy = score_r5_evaluation.main(
            [
                "--gold",
                str(gold_path),
                "--predictions",
                str(pred_path),
                "--output",
                str(out_legacy),
                "--run-id",
                "cli_run_01",
            ]
        )
        assert rc_legacy == 0
        assert out_legacy.is_file()
        assert not manifest_path.exists()

        # 2. Collision guard prevents overwriting --output / --gold / --predictions
        rc_collide = score_r5_evaluation.main(
            [
                "--gold",
                str(gold_path),
                "--predictions",
                str(pred_path),
                "--output",
                str(out_new),
                "--manifest-output",
                str(out_new),
            ]
        )
        assert rc_collide == 1
        assert not out_new.exists()

        # 3. Full CLI run with --manifest-output + --errors-output
        rc_ok = score_r5_evaluation.main(
            [
                "--gold",
                str(gold_path),
                "--predictions",
                str(pred_path),
                "--output",
                str(out_new),
                "--errors-output",
                str(err_new),
                "--manifest-output",
                str(manifest_path),
                "--run-id",
                "cli_run_02",
                "--model-name",
                "student_cli_v1",
                "--model-revision",
                "abc1234",
            ]
        )
        assert rc_ok == 0
        loaded_manifest = load_evaluation_manifest_json(manifest_path)
        assert isinstance(loaded_manifest, EvaluationManifest)
        assert loaded_manifest.run_id == "cli_run_02"
        assert loaded_manifest.lifecycle.status == "completed"
        assert loaded_manifest.dataset.checksum_status == "verified_file"
        assert loaded_manifest.prediction_input.checksum_status == "verified_file"
        vr = verify_manifest_artifacts(loaded_manifest, base_dir=tmp_path)
        assert vr.passed is True
        assert vr.artifacts_checked == 2

        # Round-trip JSON equivalence
        manifest_copy_path = tmp_path / "roundtrip_manifest.json"
        export_evaluation_manifest_json(loaded_manifest, manifest_copy_path)
        reloaded = load_evaluation_manifest_json(manifest_copy_path)
        assert reloaded == loaded_manifest
        assert "not guarantee" in reloaded.reproducibility_note
    finally:
        unregister_authorized_dataset(gold_path)
        unregister_authorized_prediction(pred_path)


def test_c01_finalize_rejects_same_run_id_execution_config_mismatches():
    """V01.4 / C01: Same run_id cannot mask mismatched execution configuration."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    provider = MockPredictionProvider(
        {"s1": GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])}
    )
    base_cfg = _cfg(
        ds,
        run_id="run_c01_shared",
        model_name="student_test",
        model_revision="rev-1",
        prompt_version="v1",
        scenario="clean",
        stratum="clean",
        inference_config={"temperature": 0.0, "max_tokens": 256, "api_key": "sk-key-one"},
    )
    pre_run = capture_pre_run_provenance(base_cfg, ds, provider=provider)

    # Credential-only rotation MUST still match pre_run when finalizing without ErrorAnalysisReport
    rotated_cred_cfg = base_cfg.model_copy(
        update={
            "inference_config": {"temperature": 0.0, "max_tokens": 256, "api_key": "sk-key-two"}
        }
    )
    rr_cred = EvaluationHarness().run_evaluation(ds, provider, rotated_cred_cfg)
    man_ok = finalize_evaluation_manifest(pre_run, rr_cred)
    assert man_ok.lifecycle.status == "completed"

    mismatches = [
        {"model_name": "COMPLETELY_DIFFERENT_MODEL"},
        {"model_revision": "rev-999"},
        {"prompt_version": "v999"},
        {"inference_config": {"temperature": 0.9, "max_tokens": 256}},
        {"scenario": "acute_care"},
        {"stratum": "hard"},
        {
            "model_name": "other_model",
            "model_revision": "rev-2",
            "inference_config": {"temperature": 0.5},
        },
    ]
    for patch in mismatches:
        bad_cfg = base_cfg.model_copy(update=patch)
        rr_bad = EvaluationHarness().run_evaluation(ds, provider, bad_cfg)
        assert rr_bad.run_id == pre_run.run_id
        with pytest.raises(ScoringError, match="config"):
            finalize_evaluation_manifest(pre_run, rr_bad)


def test_c02_configuration_reference_and_full_serialization_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """V08.1 / C02: Serialized manifests and diagnostics redact secrets while keeping R5-05-05."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    provider = MockPredictionProvider(
        {"s1": GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])}
    )

    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-sentinel-xyz")
    monkeypatch.setenv("PATIENT_NAME_ENV", "JANE_DOE_PHI_ENV")

    sentinels = [
        "sk-secret-model-key-123456",
        "/Users/alice/private_weights/ckpt",
        "/etc/passwd",
        "/home/bob/prompts/p1.txt",
        "JOHN_DOE_MRN_998877",
        "secret_clinic_ward_7",
        "sk-proj-secret123",
        "Bearer secret999",
        "tok_secret_abc",
        "/var/private/index_db",
        "sk-env-sentinel-xyz",
        "JANE_DOE_PHI_ENV",
    ]

    bad_cfg = _cfg(
        ds,
        run_id="run_c02_sec",
        model_name="sk-secret-model-key-123456",
        model_revision="/Users/alice/private_weights/ckpt",
        prompt_version="/home/bob/prompts/p1.txt",
        scenario="Bearer secret999",
        stratum="secret_clinic_ward_7",
        inference_config={
            "temperature": 0.1,
            "api_key": "sk-proj-secret123",
            "nested": {"headers": {"Authorization": "Bearer secret999"}, "cookie": "c=1"},
        },
    )
    pre_sec = capture_pre_run_provenance(
        bad_cfg,
        ds,
        provider=provider,
        adapter_id="JOHN_DOE_MRN_998877",
        tokenizer_revision="tok_secret_abc",
        index_identity="/var/private/index_db",
    )
    rr_sec = EvaluationHarness().run_evaluation(ds, provider, bad_cfg)
    man_sec = finalize_evaluation_manifest(pre_sec, rr_sec)
    retro_sec = build_retrospective_evaluation_manifest(rr_sec)
    failed_sec = build_failed_evaluation_manifest(
        bad_cfg,
        failure_stage="scoring",
        failure_reason_code="sk-secret-model-key-123456 /Users/alice failed",
        pre_run=pre_sec,
    )
    man_path = tmp_path / "sec_manifest.json"
    export_evaluation_manifest_json(man_sec, man_path)
    exported_text = man_path.read_text(encoding="utf-8")

    # Non-regex / structural path traversal/host path check on model_name/revision too
    etc_cfg = bad_cfg.model_copy(update={"model_name": "/etc/passwd"})
    pre_etc = capture_pre_run_provenance(etc_cfg, ds, provider=provider)

    for serialized in (
        pre_sec.model_dump_json(),
        man_sec.model_dump_json(),
        retro_sec.model_dump_json(),
        failed_sec.model_dump_json(),
        exported_text,
        pre_etc.model_dump_json(),
    ):
        for s in sentinels:
            assert s not in serialized, f"Sentinel {s!r} leaked into serialized payload"

    # Distinct redacted unsafe configs must stay distinguishable in consistency check!
    alt_bad_cfg = bad_cfg.model_copy(update={"model_name": "sk-secret-model-key-DIFFERENT"})
    rr_alt = EvaluationHarness().run_evaluation(ds, provider, alt_bad_cfg)
    with pytest.raises(ScoringError, match="config"):
        finalize_evaluation_manifest(pre_sec, rr_alt)

    # Legitimate R5-05-05 trusted identifiers preserve byte-for-byte parity
    legit_cfg = _cfg(
        ds,
        run_id="run_c02_legit",
        model_name="Qwen/Qwen3-1.7B",
        model_revision="rev-1",
        prompt_version="teacher_distillation_v2",
        scenario="clean",
        stratum="hard",
        inference_config={"temperature": 0.0},
    )
    pre_legit = capture_pre_run_provenance(legit_cfg, ds, provider=provider)
    rr_legit = EvaluationHarness().run_evaluation(ds, provider, legit_cfg)
    ea_legit = ErrorAnalyzerDirect().analyze(ds, rr_legit)
    assert pre_legit.configuration.configuration_reference == ea_legit.configuration_reference
    assert "model=Qwen/Qwen3-1.7B;rev=rev-1;prompt=teacher_distillation_v2" in (
        pre_legit.configuration.configuration_reference
    )


def test_c03a_required_run_record_artifact_role_and_execution_mode(tmp_path: Path):
    """V07.8a-b / C03a: Archived completed manifests require run_record_json."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_c03a")
    provider = MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    pre = capture_pre_run_provenance(cfg, ds, provider=provider)
    rr = EvaluationHarness().run_evaluation(ds, provider, cfg)

    # 1. In-memory run without artifacts does not require run_record_json or error analysis
    man_inmem = finalize_evaluation_manifest(pre, rr)
    assert man_inmem.lifecycle.status == "completed"
    assert man_inmem.execution_mode == "in_memory_no_artifacts"
    validate_evaluation_manifest(man_inmem)

    # 2. Archived run with run_record_json only does not require optional error analysis outputs
    out_dir = tmp_path / "arch"
    out_dir.mkdir()
    rr_path = out_dir / "run_record.json"
    rr_path.write_text(rr.model_dump_json(indent=2), encoding="utf-8")
    man_arch = finalize_evaluation_manifest(
        pre,
        rr,
        artifact_paths={"run_record_json": rr_path},
        artifact_base_dir=out_dir,
        required_artifact_roles=("run_record_json",),
    )
    assert man_arch.execution_mode == "archived_artifacts"
    assert verify_manifest_artifacts(man_arch, base_dir=out_dir).passed is True

    # 3. Deleting run_record_json entry from completed archived manifest MUST fail L1 & verification
    ea = ErrorAnalyzer().analyze(ds, rr)
    agg = aggregate_error_analyses(ea)
    bundle = export_error_analysis_bundle(ea, out_dir / "errors", aggregation=agg)
    man_full = finalize_evaluation_manifest(
        pre,
        rr,
        error_analysis=ea,
        error_aggregation=agg,
        artifact_paths={"run_record_json": rr_path, **bundle},
        artifact_base_dir=out_dir,
        required_artifact_roles=("run_record_json", "detailed_errors_json"),
    )
    man_missing_rr = man_full.model_copy(
        update={
            "artifacts": [a for a in man_full.artifacts if a.artifact_role != "run_record_json"]
        }
    )
    with pytest.raises((ScoringError, ValidationError), match="run_record_json"):
        validate_evaluation_manifest(man_missing_rr)
    vr = verify_manifest_artifacts(man_missing_rr, base_dir=out_dir)
    assert vr.passed is False
    assert vr.structural_valid is False


def test_c03b_layer3_detects_same_run_contradictory_metrics_and_counts(tmp_path: Path):
    """V07.5 / C03b: Contradictory metrics in RunRecord with updated hash fail Layer 3 check."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_c03b")
    provider = MockPredictionProvider(
        {"s1": GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])}
    )
    out_dir = tmp_path / "sem_out"
    out_dir.mkdir()
    pre = capture_pre_run_provenance(cfg, ds, provider=provider)
    rr = EvaluationHarness().run_evaluation(ds, provider, cfg)
    ea = ErrorAnalyzer().analyze(ds, rr)
    agg = aggregate_error_analyses(ea)
    bundle = export_error_analysis_bundle(ea, out_dir / "errors", aggregation=agg)
    rr_path = out_dir / "run_record.json"
    rr_path.write_text(rr.model_dump_json(indent=2), encoding="utf-8")

    art_map = {"run_record_json": rr_path, **bundle}
    man = finalize_evaluation_manifest(
        pre,
        rr,
        error_analysis=ea,
        error_aggregation=agg,
        artifact_paths=art_map,
        artifact_base_dir=out_dir,
        required_artifact_roles=tuple(art_map.keys()),
    )

    # Tamper same-run RunRecord count & metric with recomputed matching SHA-256 + size
    raw_rr = json.loads(rr_path.read_text(encoding="utf-8"))
    raw_rr["report"]["ontology_valid_count"] = 0
    raw_rr["report"]["macro_f1_strict_v1"]["f1"] = 0.0
    tampered_bytes = json.dumps(raw_rr, indent=2).encode("utf-8")
    rr_path.write_bytes(tampered_bytes)
    new_arts = [
        ManifestArtifactReference(
            artifact_role="run_record_json",
            artifact_path="run_record.json",
            format="json",
            required_for_mode=True,
            sha256=hashlib.sha256(tampered_bytes).hexdigest(),
            size_bytes=len(tampered_bytes),
            integrity_status="recorded_present",
        ),
        *[a for a in man.artifacts if a.artifact_role != "run_record_json"],
    ]
    vr_contra = verify_manifest_artifacts(
        man.model_copy(update={"artifacts": new_arts}), base_dir=out_dir
    )
    assert vr_contra.passed is False
    assert any(r.status == "semantic_mismatch" for r in vr_contra.results)

    # Aggregation identity is part of the artifact contract, not just a run-id
    # membership check.  Rehashing a wrong taxonomy must still fail Layer 3.
    agg_path = bundle["aggregated_errors_json"]
    agg_raw = json.loads(agg_path.read_text(encoding="utf-8"))
    agg_raw["taxonomy_version"] = "tampered"
    agg_bytes = (json.dumps(agg_raw, sort_keys=True) + "\n").encode("utf-8")
    agg_path.write_bytes(agg_bytes)
    agg_arts = [
        a.model_copy(
            update={
                "sha256": hashlib.sha256(agg_bytes).hexdigest(),
                "size_bytes": len(agg_bytes),
            }
        )
        if a.artifact_role == "aggregated_errors_json"
        else a
        for a in man.artifacts
    ]
    vr_taxonomy = verify_manifest_artifacts(
        man.model_copy(update={"artifacts": agg_arts}), base_dir=out_dir
    )
    assert vr_taxonomy.passed is False
    assert any(r.detail == "semantic_taxonomy_mismatch" for r in vr_taxonomy.results)


def test_c03c_verify_manifest_artifacts_handles_validation_error_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """V07.9 / C03c: Structurally invalid manifests return structural_valid=False before reading."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_c03c", model_name="sk-secret-diag-canary")
    provider = MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    out_dir = tmp_path / "brk_out"
    out_dir.mkdir()
    rr_path = out_dir / "run_record.json"
    pre = capture_pre_run_provenance(cfg, ds, provider=provider)
    rr = EvaluationHarness().run_evaluation(ds, provider, cfg)
    rr_path.write_text(rr.model_dump_json(indent=2), encoding="utf-8")
    man = finalize_evaluation_manifest(
        pre, rr, artifact_paths={"run_record_json": rr_path}, artifact_base_dir=out_dir
    )

    broken = man.model_copy(update={"metrics": None})

    def fail_on_read(*args, **kwargs):
        raise AssertionError("Must not read artifact bytes on structurally invalid manifest")

    monkeypatch.setattr(Path, "read_bytes", fail_on_read)
    vr = verify_manifest_artifacts(broken, base_dir=out_dir)
    assert vr.passed is False
    assert vr.structural_valid is False
    assert vr.artifacts_checked == 0
    assert vr.errors
    assert "sk-secret-diag-canary" not in " ".join(vr.errors)


def test_c03d_duplicate_artifact_paths_and_symlink_aliases_rejected(tmp_path: Path):
    """V08.5 / C03d: Distinct roles mapping to the same file or symlink alias are rejected."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_c03d")
    provider = MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    pre = capture_pre_run_provenance(cfg, ds, provider=provider)
    rr = EvaluationHarness().run_evaluation(ds, provider, cfg)

    out_dir = tmp_path / "dup_out"
    sub = out_dir / "sub"
    sub.mkdir(parents=True)
    rr_file = sub / "run_record.json"
    rr_bytes = rr.model_dump_json(indent=2).encode("utf-8")
    rr_file.write_bytes(rr_bytes)

    # 1. Identical path across roles (equivalent relative spellings)
    with pytest.raises(ScoringError, match=r"(?i)duplicate|alias"):
        finalize_evaluation_manifest(
            pre,
            rr,
            artifact_paths={
                "run_record_json": rr_file,
                "error_cases_json": out_dir / "sub" / "." / "run_record.json",
            },
            artifact_base_dir=out_dir,
        )

    # 2. Distinct relative symlink inside out_dir aliasing the same target
    alias_link = out_dir / "alias.json"
    os.symlink(rr_file, alias_link)
    with pytest.raises(ScoringError, match=r"(?i)duplicate|alias"):
        finalize_evaluation_manifest(
            pre,
            rr,
            artifact_paths={"run_record_json": rr_file, "error_cases_json": alias_link},
            artifact_base_dir=out_dir,
        )

    # 3. Hand-constructed manifest with symlink alias roles fails verify_manifest_artifacts
    man = finalize_evaluation_manifest(
        pre, rr, artifact_paths={"run_record_json": rr_file}, artifact_base_dir=out_dir
    )
    alias_ref = ManifestArtifactReference(
        artifact_role="error_cases_json",
        artifact_path="alias.json",
        format="json",
        required_for_mode=False,
        sha256=hashlib.sha256(rr_bytes).hexdigest(),
        size_bytes=len(rr_bytes),
        integrity_status="recorded_present",
    )
    vr_alias = verify_manifest_artifacts(
        man.model_copy(update={"artifacts": [*man.artifacts, alias_ref]}),
        base_dir=out_dir,
    )
    assert vr_alias.passed is False
    assert any(r.status == "unsafe_path" for r in vr_alias.results)


def test_c04_eager_snapshot_binds_consumed_bytes_and_lazy_provider_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """V02.3b / C04: Eager snapshot blocks TOCTOU/ABA; lazy provider never claims verified_file."""
    ds = _dataset(
        [_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3), concept_id="C001")])]
    )
    g_c001 = GraphIR(
        document_id="s1",
        entities=[_pred_entity("p1", "Disease", "flu", (0, 3), concept_id="C001")],
    )
    g_c999 = GraphIR(
        document_id="s1",
        entities=[_pred_entity("p1", "Disease", "flu", (0, 3), concept_id="C999")],
    )
    sp_good = StudentPrediction(
        sample_id="s1",
        status=StudentPredictionStatus.VALID,
        graph=g_c001,
        validation=OntologyValidator().validate(g_c001),
        latency_ms=1.0,
    )
    sp_bad = StudentPrediction(
        sample_id="s1",
        status=StudentPredictionStatus.VALID,
        graph=g_c999,
        validation=OntologyValidator().validate(g_c999),
        latency_ms=1.0,
    )

    pred_path = tmp_path / "c04_preds.jsonl"
    good_bytes = (sp_good.model_dump_json() + "\n").encode("utf-8")
    bad_bytes = (sp_bad.model_dump_json() + "\n").encode("utf-8")
    pred_path.write_bytes(good_bytes)

    cfg = _cfg(ds, run_id="run_c04")

    # 1. Unauthorized / sealed path rejected with zero payload reads
    sealed_pred = tmp_path / "sealed_preds.jsonl"
    sealed_pred.write_bytes(good_bytes)
    read_calls: list[Path] = []
    orig_read_bytes = Path.read_bytes

    def spy_read_bytes(self: Path):
        read_calls.append(self)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)
    with pytest.raises(ScoringError):
        load_offline_predictions_with_provenance(sealed_pred, expected_dataset_id=ds.dataset_id)
    assert sealed_pred not in read_calls

    register_authorized_prediction(pred_path, dataset_id=ds.dataset_id)
    try:
        # 2. Lazy provider passed directly CANNOT claim verified_file & still reads changed disk
        lazy_provider = OfflinePredictionProvider(pred_path)
        pre_lazy = capture_pre_run_provenance(
            cfg, ds, provider=lazy_provider, prediction_path=pred_path
        )
        assert pre_lazy.prediction_input.checksum_status == "unavailable_unverified"
        assert pre_lazy.prediction_input.prediction_sha256 is None

        # Mutate disk after pre_lazy capture: lazy provider consumes changed bytes
        pred_path.write_bytes(bad_bytes)
        rr_lazy = EvaluationHarness().run_evaluation(ds, lazy_provider, cfg)
        assert rr_lazy.report.micro_metrics["concept_id_exact_accuracy_v1"].accuracy == 0.0

        # 3. Eager loader binds exact byte snapshot -> later mutation AND ABA mutation leave
        #    EvaluationHarness strictly bound to hashed snapshot without reopening pred_path
        pred_path.write_bytes(good_bytes)
        provider_eager, pred_prov = load_offline_predictions_with_provenance(
            pred_path, expected_dataset_id=ds.dataset_id
        )
        assert pred_prov.checksum_status == "verified_file"
        assert pred_prov.prediction_sha256 == hashlib.sha256(good_bytes).hexdigest()

        # Pairing verified provenance with lazy provider fails closed
        with pytest.raises(ScoringError, match="lazy OfflinePredictionProvider"):
            capture_pre_run_provenance(
                cfg,
                ds,
                provider=OfflinePredictionProvider(pred_path),
                prediction_provenance=pred_prov,
            )

        # Simulate B then A (ABA) mutation on disk after eager capture & block reopening pred_path
        pred_path.write_bytes(bad_bytes)
        pred_path.write_bytes(good_bytes + b"\n")
        orig_read_text = Path.read_text

        def guarded_read_bytes(self: Path):
            if self.resolve() == pred_path.resolve():
                raise AssertionError("Must not reopen prediction file")
            return orig_read_bytes(self)

        def guarded_read_text(self: Path, *a, **k):
            if self.resolve() == pred_path.resolve():
                raise AssertionError("Must not reopen prediction file")
            return orig_read_text(self, *a, **k)

        monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
        monkeypatch.setattr(Path, "read_text", guarded_read_text)
        pre_eager = capture_pre_run_provenance(
            cfg, ds, provider=provider_eager, prediction_provenance=pred_prov
        )
        rr_eager = EvaluationHarness().run_evaluation(ds, provider_eager, cfg)
        man_eager = finalize_evaluation_manifest(pre_eager, rr_eager)
        assert man_eager.metrics is not None
        assert man_eager.metrics.micro_metrics_summary["concept_id_exact_accuracy_v1"] == 1.0
        assert (
            man_eager.prediction_input.prediction_sha256 == hashlib.sha256(good_bytes).hexdigest()
        )
    finally:
        unregister_authorized_prediction(pred_path)


def test_c05_ontology_digest_preserves_credential_named_property_defaults():
    """V04.3 / C05: Ontology digest retains 'token'/'secret' property defaults & canonical order."""
    rel_defs = [RelationDefinition(name="RELATES", domain="Disease", range="Disease")]
    ont_a = Ontology(
        version="1.0.0",
        entity_types=[
            EntityTypeDefinition(
                name="Disease",
                properties=[
                    PropertyDefinition(name="p", type="object", default={"token": "val_a", "k": 1})
                ],
            )
        ],
        relation_types=rel_defs,
    )
    ont_b = Ontology(
        version="1.0.0",
        entity_types=[
            EntityTypeDefinition(
                name="Disease",
                properties=[
                    PropertyDefinition(name="p", type="object", default={"token": "val_b", "k": 1})
                ],
            )
        ],
        relation_types=rel_defs,
    )
    ont_reordered = Ontology(
        version="1.0.0",
        entity_types=[
            EntityTypeDefinition(
                name="Disease",
                properties=[
                    PropertyDefinition(name="p", type="object", default={"k": 1, "token": "val_a"})
                ],
            )
        ],
        relation_types=rel_defs,
    )

    h_a = collect_ontology_provenance(ontology=ont_a).ontology_content_sha256
    h_b = collect_ontology_provenance(ontology=ont_b).ontology_content_sha256
    h_reord = collect_ontology_provenance(ontology=ont_reordered).ontology_content_sha256

    assert h_a != h_b
    assert h_a == h_reord
    # Confirm raw ontology default is never emitted in serialized OntologyProvenance
    assert "val_a" not in collect_ontology_provenance(ontology=ont_a).model_dump_json()


def test_c01_allow_sealed_is_bound_to_execution_identity():
    """C01: safety posture cannot change under a reused run ID."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_c01_allow_sealed")
    provider = MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    pre = capture_pre_run_provenance(cfg, ds, provider=provider)
    changed = cfg.model_copy(update={"allow_sealed": True})
    rr = EvaluationHarness().run_evaluation(ds, provider, changed)
    with pytest.raises(ScoringError, match="configuration"):
        finalize_evaluation_manifest(pre, rr)


def test_c02_public_manifest_models_reject_unsanitized_identifiers():
    """C02: direct Pydantic construction cannot bypass collector sanitization."""
    with pytest.raises(ValidationError):
        ModelProvenance(
            model_name="sk-live-secret",
            model_revision="rev-1",
            model_revision_status="provided",
            prompt_version="prompt-1",
            prompt_status="provided",
        )

    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_c02_failure_secret")
    failed = build_failed_evaluation_manifest(
        cfg,
        failure_stage="scoring",
        failure_reason_code="sk-live-secret /Users/alice/private-model",
    )
    serialized = failed.model_dump_json()
    assert "sk-live-secret" not in serialized
    assert "/Users/alice" not in serialized


def test_c03_relative_artifact_paths_and_invalid_manifest_are_safe(tmp_path: Path):
    """C03: relative paths resolve under the declared root and malformed input fails closed."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_c03_relative")
    provider = MockPredictionProvider({"s1": GraphIR(document_id="s1")})
    pre = capture_pre_run_provenance(cfg, ds, provider=provider)
    rr = EvaluationHarness().run_evaluation(ds, provider, cfg)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "run_record.json").write_text(rr.model_dump_json(), encoding="utf-8")
    manifest = finalize_evaluation_manifest(
        pre,
        rr,
        artifact_paths={"run_record_json": Path("run_record.json")},
        artifact_base_dir=out_dir,
    )
    assert verify_manifest_artifacts(manifest, base_dir=out_dir).passed

    malformed = verify_manifest_artifacts({"run_id": "secret", "artifacts": []}, base_dir=out_dir)
    assert malformed.passed is False
    assert malformed.structural_valid is False
    assert "secret" not in " ".join(malformed.errors)


def test_c04_verified_provenance_cannot_be_paired_with_another_snapshot(tmp_path: Path):
    """C04: a verified digest is bound to the eager provider returned by the loader."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    cfg = _cfg(ds, run_id="run_c04_pairing")
    pred_path = tmp_path / "predictions.jsonl"
    graph = GraphIR(document_id="s1")
    pred_path.write_text(graph.model_dump_json() + "\n", encoding="utf-8")
    register_authorized_prediction(pred_path, dataset_id=ds.dataset_id)
    try:
        eager, provenance = load_offline_predictions_with_provenance(
            pred_path, expected_dataset_id=ds.dataset_id
        )
        assert eager._predictions is not None
        unrelated = OfflinePredictionProvider([graph])
        with pytest.raises(ScoringError, match="bound to this provider"):
            capture_pre_run_provenance(
                cfg,
                ds,
                provider=unrelated,
                prediction_provenance=provenance,
            )
        # The actual loader/provider pair remains valid.
        pre = capture_pre_run_provenance(
            cfg,
            ds,
            provider=eager,
            prediction_provenance=provenance,
        )
        assert pre.prediction_input.checksum_status == "verified_file"
    finally:
        unregister_authorized_prediction(pred_path)


def test_c04_registered_symlink_prediction_is_rejected_before_payload_read(tmp_path: Path):
    """C04: registry authorization never turns a symlink into a trusted snapshot."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    target = tmp_path / "real_predictions.jsonl"
    target.write_text(GraphIR(document_id="s1").model_dump_json() + "\n", encoding="utf-8")
    alias = tmp_path / "predictions.jsonl"
    os.symlink(target, alias)
    register_authorized_prediction(alias, dataset_id=ds.dataset_id)
    try:
        with pytest.raises(ScoringError, match="regular non-symlink"):
            load_offline_predictions_with_provenance(alias, expected_dataset_id=ds.dataset_id)
    finally:
        unregister_authorized_prediction(alias)
