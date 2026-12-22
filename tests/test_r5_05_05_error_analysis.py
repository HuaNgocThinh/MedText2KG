"""Synthetic hermetic regression tests (E01-E24) for R5-05-05 Error Taxonomy & Analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from medtext2kg.distillation.semantic import compare_graphs
from medtext2kg.evaluation.error_aggregation import (
    AGGREGATED_ERROR_CSV_COLUMNS,
    DETAILED_ERROR_CSV_COLUMNS,
    UNAVAILABLE_DIMENSION_CSV_COLUMNS,
    aggregate_error_analyses,
    export_error_analysis_bundle,
)
from medtext2kg.evaluation.error_analysis import ErrorAnalyzer
from medtext2kg.evaluation.error_taxonomy import (
    ERROR_TAXONOMY_REGISTRY,
    R5_ERROR_TAXONOMY_ID,
    R5_ERROR_TAXONOMY_VERSION,
    ApplicabilityState,
    ClassificationOrigin,
    ClassificationSupportStatus,
    ErrorCategory,
    UncertaintyState,
    VerificationStatus,
)
from medtext2kg.evaluation.gold_contract import (
    AnnotationProvenance,
    ClinicalContext,
    EvidenceAnnotation,
    GoldDataset,
    GoldEntity,
    GoldRecord,
    GoldRelation,
    SentenceBoundary,
    SourceDocument,
    TextSpan,
)
from medtext2kg.evaluation.harness import EvaluationHarness, MockPredictionProvider
from medtext2kg.evaluation.models import EvaluationRunConfig, NormalizedPredictionRecord, RunRecord
from medtext2kg.evaluation.scoring import PredictionOutcome, ScoringError
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus

pytestmark = pytest.mark.hermetic


def _prov(ident: str, *, unreviewed: bool = False) -> AnnotationProvenance:
    if unreviewed:
        return AnnotationProvenance(
            annotation_id=f"prov-{ident}",
            source_type="human",
            independence="independent",
            review_status="unreviewed",
        )
    return AnnotationProvenance(
        annotation_id=f"prov-{ident}",
        source_type="independently_adjudicated",
        independence="independent",
        review_status="approved",
        reviewer_id="synthetic-reviewer",
        adjudication_decision="accept",
    )


def _entity(
    ann_id: str,
    etype: str,
    mention: str,
    span: tuple[int, int],
    *,
    concept_id: str | None = None,
    concept_status: str = "mapped",
    annotation_status: str = "complete",
    canonical_name: str | None = None,
) -> GoldEntity:
    unrev = annotation_status in {"unavailable", "not_applicable", "pending", "disputed"}
    prov = _prov(ann_id, unreviewed=unrev)
    cmap = (
        {
            "status": concept_status,
            "concept_id": concept_id,
            "ontology_id": "SNOMEDCT",
            "ontology_version": "2024-03-01",
            "provenance": prov,
        }
        if concept_id
        else {"status": "no_mapping", "provenance": prov}
    )
    return GoldEntity(
        annotation_id=ann_id,
        source_document_id="doc-1",
        entity_type=etype,
        mention=mention,
        span=TextSpan(start=span[0], end=span[1]),
        canonical_name=canonical_name,
        annotation_status=annotation_status,
        review_status="unreviewed" if unrev else "approved",
        provenance=prov,
        concept_mapping=cmap,
    )


def _relation(
    ann_id: str,
    src: str,
    rtype: str,
    tgt: str,
    *,
    context: ClinicalContext | None = None,
) -> GoldRelation:
    return GoldRelation(
        annotation_id=ann_id,
        source_document_id="doc-1",
        source_entity_id=src,
        target_entity_id=tgt,
        relation_type=rtype,
        annotation_status="complete",
        review_status="approved",
        provenance=_prov(ann_id),
        context=context,
    )


def _evidence(
    ev_id: str,
    span: tuple[int, int],
    *,
    entity_id: str | None = None,
    relation_id: str | None = None,
    sentence_id: str | None = None,
) -> EvidenceAnnotation:
    return EvidenceAnnotation(
        evidence_id=ev_id,
        source_document_id="doc-1",
        sentence_id=sentence_id,
        span=TextSpan(start=span[0], end=span[1]),
        entity_annotation_id=entity_id,
        relation_annotation_id=relation_id,
        review_status="approved",
        provenance=_prov(ev_id),
    )


def _pred_entity(
    pid: str,
    etype: str,
    mention: str,
    span: tuple[int, int] | None = None,
    *,
    concept_id: str | None = None,
    canonical_name: str | None = None,
    doc_id: str | None = "doc-1",
    sentence_id: str | None = None,
) -> dict:
    prov = (
        {"document_id": doc_id, "sentence_id": sentence_id, "text_span": span}
        if span is not None
        else None
    )
    return {
        "id": pid,
        "type": etype,
        "surface_form": mention,
        "canonical_name": canonical_name,
        "concept_id": concept_id,
        "provenance": prov,
    }


def _record(
    sample_id: str = "s1",
    *,
    doc_id: str = "doc-1",
    entities: list[GoldEntity] | None = None,
    relations: list[GoldRelation] | None = None,
    evidence: list[EvidenceAnnotation] | None = None,
    annotation_status: str = "complete",
    parent_id: str | None = None,
    source_text: str | None = None,
) -> GoldRecord:
    doc = (
        SourceDocument(document_id=doc_id, source_text=source_text)
        if source_text is not None
        else SourceDocument(document_id=doc_id, source_text_reference=f"ref://{doc_id}")
    )
    return GoldRecord(
        sample_id=sample_id,
        source_document_id=doc_id,
        source_document=doc,
        lineage_parent_id=parent_id,
        annotation_status=annotation_status,
        gold_provenance=_prov(sample_id, unreviewed=annotation_status == "unavailable"),
        entities=entities or [],
        relations=relations or [],
        evidence=evidence or [],
    )


def _dataset(
    records: list[GoldRecord],
    *,
    dataset_id: str = "synthetic-r5-05-05",
    dataset_version: str = "1.0.0",
    eligibility: str = "ELIGIBLE_VALIDATION",
    split: str = "validation",
) -> GoldDataset:
    return GoldDataset(
        contract_id="r5_05_gold_validation_contract_v1",
        contract_version="1.0.0",
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        split=split,
        eligibility=eligibility,
        gold_provenance=_prov("ds"),
        records=records,
    )


def _run_and_analyze(
    ds: GoldDataset,
    preds: dict[str, StudentPrediction | GraphIR | None],
    *,
    run_id: str | None = None,
    model_name: str = "student_test",
    model_revision: str | None = "rev-1",
    prompt_version: str | None = "v1",
    inference_config: dict | None = None,
    scenario: str | None = None,
    record_metadata: dict | None = None,
):
    harness = EvaluationHarness()
    cfg_kwargs: dict = {
        "model_name": model_name,
        "model_revision": model_revision,
        "prompt_version": prompt_version,
        "inference_config": inference_config or {},
        "dataset_id": ds.dataset_id,
        "dataset_version": ds.dataset_version,
        "split": ds.split,
        "eligibility": ds.eligibility,
        "scenario": scenario,
    }
    if run_id is not None:
        cfg_kwargs["run_id"] = run_id
    cfg = EvaluationRunConfig(**cfg_kwargs)
    run_record = harness.run_evaluation(
        ds,
        MockPredictionProvider(preds),
        cfg,
        record_metadata=record_metadata,
    )
    analysis = ErrorAnalyzer().analyze(ds, run_record, record_metadata=record_metadata)
    return run_record, analysis


def test_taxonomy_completeness_and_versioning():
    """Verify taxonomy ID, version, and specifications for all categories."""
    assert R5_ERROR_TAXONOMY_ID == "r5_05_error_taxonomy_v1"
    assert R5_ERROR_TAXONOMY_VERSION == "1.0.0"

    required_15 = {
        ErrorCategory.ENTITY_OMISSION,
        ErrorCategory.ENTITY_HALLUCINATION,
        ErrorCategory.ENTITY_BOUNDARY_ERROR,
        ErrorCategory.ENTITY_TYPE_ERROR,
        ErrorCategory.RELATION_OMISSION,
        ErrorCategory.RELATION_HALLUCINATION,
        ErrorCategory.RELATION_TYPE_ERROR,
        ErrorCategory.ONTOLOGY_MAPPING_ERROR,
        ErrorCategory.NEGATION_ERROR,
        ErrorCategory.UNCERTAINTY_ERROR,
        ErrorCategory.TEMPORALITY_ERROR,
        ErrorCategory.EXPERIENCER_ERROR,
        ErrorCategory.EVIDENCE_ERROR,
        ErrorCategory.UNSUPPORTED_INFERENCE,
        ErrorCategory.FORMAT_SCHEMA_ERROR,
    }
    assert required_15.issubset(set(ErrorCategory))
    assert set(ERROR_TAXONOMY_REGISTRY) == set(ErrorCategory)
    assert (
        ERROR_TAXONOMY_REGISTRY[ErrorCategory.UNCERTAINTY_ERROR].classification_support
        is ClassificationSupportStatus.NOT_EVALUABLE_CURRENT_SCHEMA
    )
    assert (
        ERROR_TAXONOMY_REGISTRY[ErrorCategory.EXPERIENCER_ERROR].classification_support
        is ClassificationSupportStatus.NOT_EVALUABLE_CURRENT_SCHEMA
    )
    assert (
        ERROR_TAXONOMY_REGISTRY[ErrorCategory.UNSUPPORTED_INFERENCE].classification_support
        is ClassificationSupportStatus.MANUAL_VERIFICATION_REQUIRED
    )


def test_e01_perfect_prediction():
    """E01: Exactly matching graph produces zero semantic errors."""
    ds = _dataset([_record("e01", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    _, analysis = _run_and_analyze(
        ds,
        {
            "e01": GraphIR(
                document_id="e01", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))]
            )
        },
    )
    assert analysis.total_analyzed_samples == 1
    assert analysis.applicable_samples == 1
    assert analysis.unique_incident_count == 0
    assert analysis.errors == []


def test_e02_entity_omission():
    """E02: Two Gold entities, one predicted -> exactly one ENTITY_OMISSION incident."""
    ds = _dataset(
        [
            _record(
                "e02",
                entities=[
                    _entity("g1", "Disease", "flu", (0, 3)),
                    _entity("g2", "Symptom", "fever", (5, 10)),
                ],
            )
        ]
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "e02": GraphIR(
                document_id="e02", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))]
            )
        },
    )
    assert analysis.unique_incident_count == 1
    err = analysis.errors[0]
    assert err.primary_category is ErrorCategory.ENTITY_OMISSION
    assert err.gold_annotation_id == "g2"
    assert err.gold_item_type == "Symptom"


def test_e03_unsupported_predicted_entity():
    """E03: Unmatched prediction on complete Gold yields provisional unverified hallucination."""
    ds = _dataset([_record("e03", entities=[])])
    _, analysis = _run_and_analyze(
        ds,
        {
            "e03": GraphIR(
                document_id="e03",
                entities=[_pred_entity("p1", "Disease", "flu", (0, 3))],
            )
        },
    )
    assert analysis.unique_incident_count == 1
    err = analysis.errors[0]
    assert err.primary_category is ErrorCategory.ENTITY_HALLUCINATION
    assert err.classification_origin is ClassificationOrigin.AUTOMATIC_DETERMINISTIC
    assert err.verification_status is VerificationStatus.UNVERIFIED
    assert err.uncertainty_state is UncertaintyState.PROVISIONAL_UNVERIFIED


def test_e04_partial_gold_scope():
    """E04: Unmatched prediction under partial Gold scope is UNVERIFIABLE, not confirmed."""
    ds = _dataset(
        [
            _record(
                "e04",
                annotation_status="partial",
                entities=[_entity("g1", "Disease", "flu", (0, 3))],
            )
        ],
        eligibility="ELIGIBLE_DEVELOPMENT_ONLY",
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "e04": GraphIR(
                document_id="e04",
                entities=[
                    _pred_entity("p1", "Disease", "flu", (0, 3)),
                    _pred_entity("p2", "Symptom", "cough", (5, 10)),
                ],
            )
        },
    )
    assert analysis.unique_incident_count == 1
    err = analysis.errors[0]
    assert err.applicability_status is ApplicabilityState.UNVERIFIABLE
    assert err.is_confirmed_error is False
    assert err.verification_status is VerificationStatus.UNVERIFIABLE


def test_e05_entity_boundary_mismatch():
    """E05: Overlapping partial mention span mismatch yields single ENTITY_BOUNDARY_ERROR."""
    ds = _dataset(
        [
            _record(
                "e05",
                entities=[_entity("g1", "Disease", "bronchitis", (6, 16))],
            )
        ]
    )
    run_rec, analysis = _run_and_analyze(
        ds,
        {
            "e05": GraphIR(
                document_id="e05",
                entities=[_pred_entity("p1", "Disease", "acute bronchitis", (0, 16))],
            )
        },
    )
    assert analysis.unique_incident_count == 1
    err = analysis.errors[0]
    assert err.primary_category is ErrorCategory.ENTITY_BOUNDARY_ERROR
    assert err.alignment_reference == "diagnostic_boundary_overlap_v1"
    # Accepted R5-05-04 scorer results remain untouched
    assert run_rec.report.micro_metrics["entity_full_f1_v1"].f1 == 0.0


def test_e06_entity_type_mismatch():
    """E06: Aligned mention with wrong type yields ONE ENTITY_TYPE_ERROR incident."""
    ds = _dataset([_record("e06", entities=[_entity("g1", "Disease", "cough", (0, 5))])])
    run_rec, analysis = _run_and_analyze(
        ds,
        {
            "e06": GraphIR(
                document_id="e06",
                entities=[_pred_entity("p1", "Symptom", "cough", (0, 5))],
            )
        },
    )
    assert analysis.unique_incident_count == 1
    err = analysis.errors[0]
    assert err.primary_category is ErrorCategory.ENTITY_TYPE_ERROR
    assert err.gold_item_type == "Disease"
    assert err.prediction_item_type == "Symptom"
    assert err.discrepancy_evidence["scorer_entity_full_fp"] == 1
    assert err.discrepancy_evidence["scorer_entity_full_fn"] == 1
    assert run_rec.report.micro_metrics["entity_type_accuracy_v1"].accuracy == 0.0


def test_e07_relation_omission():
    """E07: Missing Gold relation produces one RELATION_OMISSION."""
    ds = _dataset(
        [
            _record(
                "e07",
                entities=[
                    _entity("p", "Patient", "patient", (0, 7)),
                    _entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[_relation("r1", "p", "HAS_DISEASE", "d")],
            )
        ]
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "e07": GraphIR(
                document_id="e07",
                entities=[
                    _pred_entity("p", "Patient", "patient", (0, 7)),
                    _pred_entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[],
            )
        },
    )
    assert analysis.unique_incident_count == 1
    assert analysis.errors[0].primary_category is ErrorCategory.RELATION_OMISSION
    assert analysis.errors[0].gold_annotation_id == "r1"


def test_e08_relation_type_mismatch():
    """E08: Aligned directed endpoints with wrong relation label -> RELATION_TYPE_ERROR."""
    ds = _dataset(
        [
            _record(
                "e08",
                entities=[
                    _entity("p", "Patient", "patient", (0, 7)),
                    _entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[_relation("r1", "p", "HAS_DISEASE", "d")],
            )
        ]
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "e08": GraphIR(
                document_id="e08",
                entities=[
                    _pred_entity("p", "Patient", "patient", (0, 7)),
                    _pred_entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[MedicalRelation(id="pr1", source="p", relation="TAKES", target="d")],
            )
        },
    )
    semantic_errors = [e for e in analysis.errors if e.granularity.value != "operational"]
    assert len(semantic_errors) == 1
    err = semantic_errors[0]
    assert err.primary_category is ErrorCategory.RELATION_TYPE_ERROR
    assert err.gold_annotation_id == "r1"
    assert err.prediction_item_id == "pr1"
    assert any(
        e.primary_category is ErrorCategory.ONTOLOGY_CONSTRAINT_VIOLATION for e in analysis.errors
    )


def test_e09_reversed_relation():
    """E09: Reversed directed relation yields RELATION_DIRECTION_ERROR."""
    ds = _dataset(
        [
            _record(
                "e09",
                entities=[
                    _entity("p", "Patient", "patient", (0, 7)),
                    _entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[_relation("r1", "p", "HAS_DISEASE", "d")],
            )
        ]
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "e09": GraphIR(
                document_id="e09",
                entities=[
                    _pred_entity("p", "Patient", "patient", (0, 7)),
                    _pred_entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[
                    MedicalRelation(id="pr1", source="d", relation="HAS_DISEASE", target="p")
                ],
            )
        },
    )
    semantic_errors = [e for e in analysis.errors if e.granularity.value != "operational"]
    assert len(semantic_errors) == 1
    assert semantic_errors[0].primary_category is ErrorCategory.RELATION_DIRECTION_ERROR
    assert semantic_errors[0].reason_code == "reversed_direction"


def test_e10_concept_mapping_mismatch():
    """E10: Aligned mention with Gold concept C1 vs predicted C2 -> ONTOLOGY_MAPPING_ERROR."""
    ds = _dataset(
        [_record("e10", entities=[_entity("g1", "Disease", "flu", (0, 3), concept_id="C1")])]
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "e10": GraphIR(
                document_id="e10",
                entities=[_pred_entity("p1", "Disease", "flu", (0, 3), concept_id="C2")],
            )
        },
    )
    assert analysis.unique_incident_count == 1
    err = analysis.errors[0]
    assert err.primary_category is ErrorCategory.ONTOLOGY_MAPPING_ERROR
    assert err.discrepancy_evidence == {"gold_concept_id": "C1", "prediction_concept_id": "C2"}


def test_e11_uncertain_disputed_gold_concept():
    """E11: Uncertain/disputed Gold concept produces NO confirmed ONTOLOGY_MAPPING_ERROR."""
    ds = _dataset(
        [
            _record(
                "e11",
                entities=[
                    _entity(
                        "g1",
                        "Disease",
                        "flu",
                        (0, 3),
                        concept_id="C99",
                        concept_status="uncertain",
                    )
                ],
            )
        ]
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "e11": GraphIR(
                document_id="e11",
                entities=[_pred_entity("p1", "Disease", "flu", (0, 3), concept_id="C1")],
            )
        },
    )
    assert analysis.unique_incident_count == 0
    unavail_cats = {d.category: d for d in analysis.unavailable_dimensions}
    assert ErrorCategory.ONTOLOGY_MAPPING_ERROR in unavail_cats
    assert unavail_cats[ErrorCategory.ONTOLOGY_MAPPING_ERROR].unavailable_item_count == 1


def test_e12_and_e13_negation_and_unsupported_context_dimensions():
    """E12 & E13: Negation disagreement detected; certainty/experiencer explicitly NOT_EVALUABLE."""
    ds = _dataset(
        [
            _record(
                "e12",
                entities=[
                    _entity("p", "Patient", "patient", (0, 7)),
                    _entity("s", "Symptom", "fever", (10, 15)),
                ],
                relations=[
                    _relation(
                        "r1",
                        "p",
                        "HAS_SYMPTOM",
                        "s",
                        context=ClinicalContext(
                            negation="negated",
                            certainty="uncertain",
                            experiencer="family",
                        ),
                    )
                ],
            )
        ]
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "e12": GraphIR(
                document_id="e12",
                entities=[
                    _pred_entity("p", "Patient", "patient", (0, 7)),
                    _pred_entity("s", "Symptom", "fever", (10, 15)),
                ],
                relations=[
                    MedicalRelation(id="pr1", source="p", relation="HAS_SYMPTOM", target="s")
                ],
            )
        },
    )
    assert analysis.unique_incident_count == 1
    assert analysis.errors[0].primary_category is ErrorCategory.NEGATION_ERROR
    unavail = {d.category: d for d in analysis.unavailable_dimensions}
    assert unavail[ErrorCategory.UNCERTAINTY_ERROR].schema_limitation is True
    assert (
        unavail[ErrorCategory.EXPERIENCER_ERROR].applicability_status
        is ApplicabilityState.NOT_EVALUABLE
    )


def test_e14_and_e15_evidence_mismatch_and_missing_applicability():
    """E14 & E15: Incorrect span yields EVIDENCE_ERROR; absent evidence yields NOT_EVALUABLE."""
    ds_e14 = _dataset(
        [
            _record(
                "e14",
                entities=[_entity("g1", "Disease", "flu", (0, 3))],
                evidence=[_evidence("ev1", (0, 3), entity_id="g1")],
            )
        ]
    )
    _, analysis_14 = _run_and_analyze(
        ds_e14,
        {
            "e14": GraphIR(
                document_id="e14",
                entities=[_pred_entity("p1", "Disease", "flu", (5, 8))],
            )
        },
    )
    cats_14 = {e.primary_category for e in analysis_14.errors}
    assert ErrorCategory.EVIDENCE_ERROR in cats_14

    ds_e15 = _dataset(
        [_record("e15", entities=[_entity("g1", "Disease", "flu", (0, 3))], evidence=[])]
    )
    _, analysis_15 = _run_and_analyze(
        ds_e15,
        {
            "e15": GraphIR(
                document_id="e15",
                entities=[_pred_entity("p1", "Disease", "flu", (0, 3))],
            )
        },
    )
    assert analysis_15.unique_incident_count == 0
    unavail_15 = {d.category for d in analysis_15.unavailable_dimensions}
    assert ErrorCategory.EVIDENCE_ERROR in unavail_15


def test_e16_e17_e18_operational_and_empty_graph_cases():
    """E16, E17, E18: Distinct generation/format/missing failures vs successful empty graph."""
    ds = _dataset(
        [
            _record("op_gen", entities=[_entity("g1", "Disease", "flu", (0, 3))]),
            _record("op_json", entities=[_entity("g2", "Disease", "flu", (0, 3))]),
            _record("op_miss", entities=[_entity("g3", "Disease", "flu", (0, 3))]),
            _record("empty_ok", entities=[]),
        ]
    )
    preds = {
        "op_gen": StudentPrediction(
            sample_id="op_gen",
            status=StudentPredictionStatus.GENERATION_ERROR,
            latency_ms=10.0,
            error="timeout",
        ),
        "op_json": StudentPrediction(
            sample_id="op_json",
            status=StudentPredictionStatus.PARSE_ERROR,
            latency_ms=2.0,
            error="JSONDecodeError",
        ),
        # op_miss omitted
        "empty_ok": GraphIR(document_id="empty_ok", entities=[], relations=[]),
    }
    _, analysis = _run_and_analyze(ds, preds)
    by_sample = {e.sample_id: e for e in analysis.errors}
    assert len(by_sample) == 3  # NO semantic omissions fabricated, and empty_ok has 0 errors!
    assert by_sample["op_gen"].primary_category is ErrorCategory.GENERATION_FAILURE
    assert by_sample["op_json"].primary_category is ErrorCategory.FORMAT_SCHEMA_ERROR
    assert by_sample["op_json"].reason_code == "malformed_json"
    assert by_sample["op_miss"].primary_category is ErrorCategory.MISSING_PREDICTION


def test_e19_e20_e21_aggregation_dedup_and_json_csv_exports(tmp_path: Path):
    """E19, E20, E21: Multi-dimensional aggregation, deduplication counts, and PHI-safe exports."""
    secret_clinical_text = "SECRET_PATIENT_NARRATIVE_MUST_NOT_LEAK_IN_ERROR_EXPORTS"
    r1 = _record(
        "s1",
        doc_id="doc-1",
        source_text="flu " + secret_clinical_text,
        entities=[_entity("g1", "Disease", "flu", (0, 3), concept_id="C1")],
    )
    r2 = GoldRecord(
        sample_id="s2",
        source_document_id="doc-2",
        source_document=SourceDocument(document_id="doc-2", source_text_reference="ref://doc-2"),
        annotation_status="complete",
        gold_provenance=_prov("s2"),
        entities=[
            GoldEntity(
                annotation_id="p",
                source_document_id="doc-2",
                entity_type="Patient",
                mention="patient",
                span=TextSpan(start=0, end=7),
                annotation_status="complete",
                review_status="approved",
                provenance=_prov("p"),
                concept_mapping={"status": "no_mapping", "provenance": _prov("p")},
            ),
            GoldEntity(
                annotation_id="d",
                source_document_id="doc-2",
                entity_type="Disease",
                mention="cold",
                span=TextSpan(start=10, end=14),
                annotation_status="complete",
                review_status="approved",
                provenance=_prov("d"),
                concept_mapping={"status": "no_mapping", "provenance": _prov("d")},
            ),
        ],
        relations=[
            GoldRelation(
                annotation_id="rel1",
                source_document_id="doc-2",
                source_entity_id="p",
                target_entity_id="d",
                relation_type="HAS_DISEASE",
                annotation_status="complete",
                review_status="approved",
                provenance=_prov("rel1"),
            )
        ],
    )
    ds = _dataset([r1, r2])
    meta = {
        "s1": {"scenario": "acute_care", "stratum": "clean"},
        "s2": {"scenario": "chronic_care", "stratum": "hard"},
    }

    # Model A: Type mismatch on s1 (1 unique incident, entity FP+FN), missing relation on s2
    _, analysis_a = _run_and_analyze(
        ds,
        {
            "s1": GraphIR(
                document_id="s1",
                entities=[_pred_entity("p1", "Symptom", "flu", (0, 3), concept_id="C1")],
            ),
            "s2": GraphIR(
                document_id="s2",
                entities=[
                    _pred_entity("p", "Patient", "patient", (0, 7), doc_id="doc-2"),
                    _pred_entity("d", "Disease", "cold", (10, 14), doc_id="doc-2"),
                ],
                relations=[],
            ),
        },
        model_name="model_a",
        model_revision="rA",
        prompt_version="pA",
        record_metadata=meta,
    )
    # Model B: Omitted entity on s1 (with confirmed concept -> secondary category assignment!)
    _, analysis_b = _run_and_analyze(
        ds,
        {
            "s1": GraphIR(document_id="s1", entities=[]),
            "s2": GraphIR(
                document_id="s2",
                entities=[
                    _pred_entity("p", "Patient", "patient", (0, 7), doc_id="doc-2"),
                    _pred_entity("d", "Disease", "cold", (10, 14), doc_id="doc-2"),
                ],
                relations=[
                    MedicalRelation(id="pr1", source="p", relation="HAS_DISEASE", target="d")
                ],
            ),
        },
        model_name="model_b",
        model_revision="rB",
        prompt_version="pB",
        record_metadata=meta,
    )

    # E20 deduplication: Model B s1 has 1 unique incident (ENTITY_OMISSION) + 1 secondary (ONTOLOGY)
    assert analysis_b.unique_incident_count == 1
    assert analysis_b.category_assignment_count == 2

    # E19 multi-dimensional aggregation
    agg = aggregate_error_analyses([analysis_a, analysis_b])
    assert agg.overall.total_samples_denominator == 4
    assert agg.overall.unique_incident_count == 3
    assert agg.overall.category_assignment_count == 4
    assert {g.group_key for g in agg.by_model} == {"model_a@rA", "model_b@rB"}
    assert {g.group_key for g in agg.by_scenario} == {"acute_care", "chronic_care"}
    assert {g.group_key for g in agg.by_entity_type} >= {"Disease", "Symptom"}
    assert {g.group_key for g in agg.by_relation_type} == {"HAS_DISEASE"}
    assert len(agg.by_configuration) == 2

    # E21 JSON/CSV exports consistency & zero raw text leakage
    bundle = export_error_analysis_bundle(analysis_b, tmp_path / "exports", aggregation=agg)
    assert all(p.is_file() for p in bundle.values())

    detailed_json = bundle["detailed_errors_json"].read_text(encoding="utf-8")
    assert secret_clinical_text not in detailed_json
    parsed_agg = json.loads(bundle["aggregated_errors_json"].read_text(encoding="utf-8"))
    assert parsed_agg["overall"]["unique_incident_count"] == 3

    with bundle["detailed_errors_csv"].open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == DETAILED_ERROR_CSV_COLUMNS
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["primary_category"] == "ENTITY_OMISSION"
        assert rows[0]["model_revision"] == "rB"

    with bundle["aggregated_errors_csv"].open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == AGGREGATED_ERROR_CSV_COLUMNS
        agg_rows = list(reader)
        assert len(agg_rows) > 0


def test_e22_determinism_under_reordered_inputs():
    """E22: Reordered input records produce identical sorted error records & incident IDs."""
    r1 = _record("s_a", entities=[_entity("g1", "Disease", "flu", (0, 3))])
    r2 = _record("s_b", entities=[_entity("g2", "Symptom", "cough", (0, 5))])
    ds1 = _dataset([r1, r2])
    ds2 = _dataset([r2, r1])

    _, a1 = _run_and_analyze(
        ds1,
        {
            "s_a": GraphIR(document_id="s_a", entities=[]),
            "s_b": GraphIR(document_id="s_b", entities=[]),
        },
        run_id="fixed-det-run",
    )
    _, a2 = _run_and_analyze(
        ds2,
        {
            "s_b": GraphIR(document_id="s_b", entities=[]),
            "s_a": GraphIR(document_id="s_a", entities=[]),
        },
        run_id="fixed-det-run",
    )
    assert [e.model_dump() for e in a1.errors] == [e.model_dump() for e in a2.errors]


def test_e23_identity_and_eligibility_rejection():
    """E23: Analyzer rejects incompatible run identities, prohibited Gold, and unparsed refs."""
    ds = _dataset([_record("s1")])
    run_rec, _ = _run_and_analyze(ds, {"s1": GraphIR(document_id="s1")})

    # 1. Version mismatch
    ds_v2 = ds.model_copy(update={"dataset_version": "2.0.0"})
    with pytest.raises(ScoringError, match="dataset_version"):
        ErrorAnalyzer().analyze(ds_v2, run_rec)

    # 2. Prohibited eligibility
    ds_sealed = ds.model_copy(update={"eligibility": "SEALED_RESTRICTED"})
    with pytest.raises(ScoringError, match="Sealed"):
        ErrorAnalyzer().analyze(ds_sealed, run_rec)

    # 3. Reference-only parsed sample is NOT dereferenced automatically
    ref_run = RunRecord(
        run_id=run_rec.run_id,
        config=run_rec.config,
        report=run_rec.report,
        predictions=[
            NormalizedPredictionRecord(
                sample_id="s1",
                outcome=PredictionOutcome.SUCCESSFUL_EMPTY_GRAPH,
                normalized_graph=None,
                normalized_reference="/nonexistent/arbitrary/path.json",
                generation_success=True,
                parse_success=True,
                ontology_valid=True,
            )
        ],
    )
    ref_analysis = ErrorAnalyzer().analyze(ds, ref_run)
    assert any("not automatically dereferenced" in n for n in ref_analysis.provenance_notes)


def test_e24_historical_compatibility():
    """E24: Error analysis never mutates RunRecord or historical R2 compare_graphs semantics."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    run_rec, _ = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])},
    )
    g = GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])
    cmp = compare_graphs(g, g)
    assert cmp.semantic_exact_match is True
    assert run_rec.report.micro_metrics["entity_full_f1_v1"].f1 == 1.0


def test_t01_incident_density_versus_affected_sample_rate():
    """T01: Two ENTITY_OMISSION incidents in 1 sample yield density 2.0 and sample rate 1.0."""
    ds = _dataset(
        [
            _record(
                "s1",
                entities=[
                    _entity("g1", "Disease", "flu", (0, 3)),
                    _entity("g2", "Symptom", "cough", (5, 10)),
                ],
            )
        ]
    )
    _, analysis = _run_and_analyze(ds, {"s1": GraphIR(document_id="s1", entities=[])})
    agg = aggregate_error_analyses(analysis)

    assert agg.overall.unique_incident_count == 2
    assert agg.overall.confirmed_incident_count == 2
    assert agg.overall.samples_with_errors_count == 1
    assert agg.overall.error_rate_over_expected == 1.0
    assert agg.overall.incidents_per_expected_sample == 2.0
    assert agg.overall.category_incidents_per_expected_sample["ENTITY_OMISSION"] == 2.0
    assert agg.overall.category_affected_sample_rates_over_expected["ENTITY_OMISSION"] == 1.0


def test_t02_unverifiable_only_prediction_does_not_inflate_confirmed_rates():
    """T02: Unverifiable-only partial-Gold prediction produces 0 confirmed error rate."""
    ds = _dataset(
        [
            _record(
                "s1",
                annotation_status="partial",
                entities=[_entity("g1", "Disease", "flu", (0, 3))],
            )
        ],
        eligibility="ELIGIBLE_DEVELOPMENT_ONLY",
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "s1": GraphIR(
                document_id="s1",
                entities=[
                    _pred_entity("p1", "Disease", "flu", (0, 3)),
                    _pred_entity("p2", "Symptom", "cough", (5, 10)),
                ],
            )
        },
    )
    agg = aggregate_error_analyses(analysis)
    assert agg.overall.unique_incident_count == 1
    assert agg.overall.confirmed_incident_count == 0
    assert agg.overall.unverifiable_incident_count == 1
    assert agg.overall.samples_with_errors_count == 0
    assert agg.overall.samples_with_unverifiable_candidates_count == 1
    assert agg.overall.error_rate_over_expected == 0.0
    assert agg.overall.category_counts == {}
    assert agg.overall.category_affected_sample_rates_over_expected == {}
    assert agg.overall.category_incidents_per_expected_sample == {}
    assert agg.overall.unverifiable_category_counts == {"ENTITY_HALLUCINATION": 1}


def test_t03_reference_only_parsed_prediction_has_zero_semantic_denom_and_none_rate():
    """T03: Reference-only parsed sample yields semantic denominator 0 and semantic rate None."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    run_rec, _ = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])},
    )
    ref_run = RunRecord(
        run_id=run_rec.run_id,
        config=run_rec.config,
        report=run_rec.report,
        predictions=[
            NormalizedPredictionRecord(
                sample_id="s1",
                outcome=PredictionOutcome.SUCCESS,
                normalized_graph=None,
                normalized_reference="ref://uninspected_graph.json",
                generation_success=True,
                parse_success=True,
                ontology_valid=True,
            )
        ],
    )
    analysis = ErrorAnalyzer().analyze(ds, ref_run)
    agg = aggregate_error_analyses(analysis)

    assert analysis.parsed_applicable_samples == 0
    assert analysis.sample_summaries[0].graph_inspected is False
    assert analysis.sample_summaries[0].semantic_analysis_applicable is False
    assert agg.overall.parsed_applicable_samples_denominator == 0
    assert agg.overall.semantic_error_rate_over_parsed_applicable is None
    by_cat = {g.group_key: g for g in agg.by_category}
    assert by_cat["ENTITY_OMISSION"].evaluation_availability == "unavailable"
    assert by_cat["ENTITY_OMISSION"].semantic_error_rate_over_parsed_applicable is None


def test_t04_conditional_entity_relation_populations_and_zero_error_categories():
    """T04: Conditional type populations include correct samples and track zero-error vs NA."""
    r1 = _record(
        "s1",
        entities=[
            _entity("p1", "Patient", "patient", (0, 7)),
            _entity("d1", "Disease", "flu", (10, 13)),
        ],
        relations=[_relation("r1", "p1", "HAS_DISEASE", "d1")],
    )
    r2 = _record(
        "s2",
        entities=[
            _entity("p2", "Patient", "patient", (0, 7)),
            _entity("d2", "Disease", "asthma", (10, 16)),
        ],
        relations=[_relation("r2", "p2", "HAS_DISEASE", "d2")],
    )
    r3 = _record(
        "s3",
        entities=[
            _entity("p3", "Patient", "patient", (0, 7)),
            _entity("sy3", "Symptom", "pain", (10, 14)),
        ],
        relations=[_relation("r3", "p3", "HAS_SYMPTOM", "sy3")],
    )
    ds = _dataset([r1, r2, r3])
    _, analysis = _run_and_analyze(
        ds,
        {
            "s1": GraphIR(
                document_id="s1",
                entities=[
                    _pred_entity("p1", "Patient", "patient", (0, 7)),
                    _pred_entity("d1", "Disease", "flu", (10, 13)),
                ],
                relations=[
                    MedicalRelation(id="pr1", source="p1", relation="HAS_DISEASE", target="d1")
                ],
            ),
            # s2 omits Disease d2 AND therefore HAS_DISEASE r2
            "s2": GraphIR(
                document_id="s2",
                entities=[_pred_entity("p2", "Patient", "patient", (0, 7))],
                relations=[],
            ),
            "s3": GraphIR(
                document_id="s3",
                entities=[
                    _pred_entity("p3", "Patient", "patient", (0, 7)),
                    _pred_entity("sy3", "Symptom", "pain", (10, 14)),
                ],
                relations=[
                    MedicalRelation(id="pr3", source="p3", relation="HAS_SYMPTOM", target="sy3")
                ],
            ),
        },
    )
    agg = aggregate_error_analyses(analysis)
    by_etype = {g.group_key: g for g in agg.by_entity_type}
    assert by_etype["Disease"].total_samples_denominator == 3
    assert by_etype["Disease"].support_samples_denominator == 2
    assert by_etype["Disease"].support_items_denominator == 2
    assert by_etype["Disease"].parsed_applicable_samples_denominator == 2
    assert by_etype["Disease"].confirmed_incident_count == 1
    assert by_etype["Disease"].conditional_affected_sample_rate == pytest.approx(0.5)
    assert by_etype["Disease"].error_rate_over_expected == pytest.approx(1.0 / 3.0)

    assert by_etype["Symptom"].support_samples_denominator == 1
    assert by_etype["Symptom"].confirmed_incident_count == 0
    assert by_etype["Symptom"].conditional_affected_sample_rate == 0.0

    by_rtype = {g.group_key: g for g in agg.by_relation_type}
    assert by_rtype["HAS_DISEASE"].support_samples_denominator == 2
    assert by_rtype["HAS_DISEASE"].conditional_affected_sample_rate == pytest.approx(0.5)
    assert by_rtype["HAS_SYMPTOM"].support_samples_denominator == 1
    assert by_rtype["HAS_SYMPTOM"].confirmed_incident_count == 0
    assert by_rtype["HAS_SYMPTOM"].conditional_affected_sample_rate == 0.0

    by_cat = {g.group_key: g for g in agg.by_category}
    # Zero-error supported category vs unavailable category are never conflated
    assert by_cat["ENTITY_TYPE_ERROR"].evaluation_availability == "available"
    assert by_cat["ENTITY_TYPE_ERROR"].confirmed_incident_count == 0
    assert by_cat["ENTITY_TYPE_ERROR"].conditional_affected_sample_rate == 0.0
    assert by_cat["UNCERTAINTY_ERROR"].evaluation_availability == "unavailable"
    assert by_cat["UNCERTAINTY_ERROR"].support_samples_denominator is None
    assert by_cat["UNCERTAINTY_ERROR"].error_rate_over_expected is None
    assert by_cat["UNCERTAINTY_ERROR"].limitation_note


def test_t05_secondary_only_category_appears_without_double_counting_unique_incidents():
    """T05: Secondary-only ONTOLOGY_MAPPING_ERROR surfaces in by_category cleanly."""
    ds = _dataset(
        [_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3), concept_id="C1")])]
    )
    _, analysis = _run_and_analyze(ds, {"s1": GraphIR(document_id="s1", entities=[])})
    agg = aggregate_error_analyses(analysis)

    assert agg.overall.unique_incident_count == 1
    assert agg.overall.primary_incident_count == 1
    assert agg.overall.secondary_assignment_count == 1
    assert agg.overall.category_assignment_count == 2

    by_cat = {g.group_key: g for g in agg.by_category}
    omission = by_cat["ENTITY_OMISSION"]
    ontology = by_cat["ONTOLOGY_MAPPING_ERROR"]
    assert omission.primary_incident_count == 1
    assert omission.secondary_assignment_count == 0
    assert omission.category_assignment_count == 1
    assert ontology.unique_incident_count == 1
    assert ontology.primary_incident_count == 0
    assert ontology.secondary_assignment_count == 1
    assert ontology.category_assignment_count == 1
    assert ontology.primary_category_counts == {}
    assert ontology.secondary_category_counts == {"ONTOLOGY_MAPPING_ERROR": 1}


def test_t06_configuration_identity_distinguishes_inference_parameters_without_secret_leak():
    """T06: Different inference_config params yield distinct configuration IDs safely."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    secret_cfg_val = "TOP_SECRET_API_CREDENTIAL_VALUE_NEVER_EXPORT"
    _, a_low = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1", entities=[])},
        run_id="run-temp-01",
        inference_config={"temperature": 0.1, "api_key": secret_cfg_val},
    )
    _, a_high = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1", entities=[])},
        run_id="run-temp-09",
        inference_config={"temperature": 0.9, "api_key": secret_cfg_val},
    )
    assert a_low.configuration_reference != a_high.configuration_reference
    assert secret_cfg_val not in (a_low.configuration_reference or "")
    assert secret_cfg_val not in (a_high.configuration_reference or "")

    agg = aggregate_error_analyses([a_low, a_high])
    assert len(agg.by_configuration) == 2


def test_t07_input_consistency_rejections():
    """T07: Reject inconsistent run_id, total_expected, prediction IDs, outcomes, and alignments."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    run_rec, _ = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])},
    )
    analyzer = ErrorAnalyzer()

    # 1. RunRecord.run_id != config.run_id
    with pytest.raises(ScoringError, match="config.run_id"):
        analyzer.analyze(ds, run_rec.model_copy(update={"run_id": "mismatched-run"}))

    # 2. total_expected != len(report.samples)
    bad_report = run_rec.report.model_copy(update={"total_expected": 99})
    with pytest.raises(ScoringError, match="total_expected"):
        analyzer.analyze(ds, run_rec.model_copy(update={"report": bad_report}))

    # 3. Unknown extra prediction ID in RunRecord.predictions
    extra_pred = NormalizedPredictionRecord(
        sample_id="unknown_sample",
        outcome=PredictionOutcome.SUCCESS,
        normalized_graph=GraphIR(document_id="unknown_sample"),
    )
    with pytest.raises(ScoringError, match="unexpected sample_id"):
        analyzer.analyze(
            ds,
            run_rec.model_copy(update={"predictions": [*run_rec.predictions, extra_pred]}),
        )

    # 4. Prediction outcome disagreement with SampleEvaluation
    bad_outcome_pred = run_rec.predictions[0].model_copy(
        update={"outcome": PredictionOutcome.ONTOLOGY_INVALID}
    )
    with pytest.raises(ScoringError, match="disagrees with SampleEvaluation.outcome"):
        analyzer.analyze(ds, run_rec.model_copy(update={"predictions": [bad_outcome_pred]}))

    # 5. GraphPairScore.sample_id disagreement
    bad_pair = run_rec.report.samples[0].score.model_copy(update={"sample_id": "wrong_id"})
    bad_se = run_rec.report.samples[0].model_copy(update={"score": bad_pair})
    with pytest.raises(ScoringError, match="GraphPairScore.sample_id"):
        analyzer.analyze(
            ds,
            run_rec.model_copy(
                update={"report": run_rec.report.model_copy(update={"samples": [bad_se]})}
            ),
        )

    # 6. Unresolvable entity alignment reference
    broken_align = run_rec.report.samples[0].score.entity_alignment.model_copy(
        update={"unmatched_prediction_ids": ["nonexistent_pred_entity"]}
    )
    broken_score = run_rec.report.samples[0].score.model_copy(
        update={"entity_alignment": broken_align}
    )
    broken_se = run_rec.report.samples[0].model_copy(update={"score": broken_score})
    with pytest.raises(ScoringError, match="unknown prediction entity"):
        analyzer.analyze(
            ds,
            run_rec.model_copy(
                update={"report": run_rec.report.model_copy(update={"samples": [broken_se]})}
            ),
        )


def test_t08_invalid_provenance_establishes_grounding_error_not_confirmed_hallucination():
    """T08: Out-of-bounds or mismatched doc provenance yields EVIDENCE_ERROR only."""
    ds = _dataset(
        [
            _record(
                "s1",
                source_text="Patient has flu.",
                entities=[_entity("g1", "Disease", "flu", (12, 15))],
            )
        ]
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "s1": GraphIR(
                document_id="s1",
                entities=[
                    _pred_entity("p1", "Disease", "flu", (12, 15)),
                    _pred_entity("p2", "Drug", "aspirin", (90, 97), doc_id="doc-other"),
                ],
            )
        },
    )
    assert analysis.unique_incident_count == 1
    err = analysis.errors[0]
    assert err.primary_category is ErrorCategory.EVIDENCE_ERROR
    assert err.secondary_categories == []
    assert err.is_confirmed_error is True
    assert err.verification_status is VerificationStatus.UNVERIFIED
    assert not any(
        e.primary_category
        in {ErrorCategory.ENTITY_HALLUCINATION, ErrorCategory.UNSUPPORTED_INFERENCE}
        for e in analysis.errors
    )


def test_t09_and_t10_json_csv_parity_and_sentinel_safety(tmp_path: Path):
    """T09 & T10: JSON/CSV preserve rates/run IDs; unrestricted sensitive tokens stay out."""
    sentinel_doc = "SENTINEL_DOC_ID_MUST_NOT_LEAK"
    sentinel_temp = "SENTINEL_TEMPORAL_PHI_2025_PATIENT_JOHN"
    sentinel_concept = "SENTINEL CONCEPT WITH FREE TEXT"
    sentinel_meta = "SENTINEL_ARBITRARY_META_VALUE"
    sentinel_raw = "SENTINEL_RAW_TEXT_NARRATIVE"

    e_pat = _entity("p", "Patient", "patient", (0, 7))
    e_dis = _entity("d", "Disease", "flu", (12, 15), concept_id="C1")
    e_drug = _entity("dr", "Drug", "aspirin", (20, 27), concept_id="C2")
    rel = _relation(
        "r1",
        "p",
        "HAS_DISEASE",
        "d",
        context=ClinicalContext(temporality="current"),
    )
    ds = _dataset(
        [
            _record(
                "s1",
                source_text=f"patient has flu and aspirin {sentinel_raw}",
                entities=[e_pat, e_dis, e_drug],
                relations=[rel],
            )
        ]
    )
    pred = GraphIR(
        document_id="s1",
        entities=[
            _pred_entity("p", "Patient", "patient", (0, 7)),
            _pred_entity(
                "d",
                "Disease",
                "flu",
                (12, 15),
                concept_id=sentinel_concept,
            ),
            _pred_entity("hallu", "Symptom", sentinel_raw, (0, 5), doc_id=sentinel_doc),
        ],
        relations=[
            MedicalRelation(
                id="pr1",
                source="p",
                relation="HAS_DISEASE",
                target="d",
                temporal=sentinel_temp,
            )
        ],
    )
    _, analysis = _run_and_analyze(
        ds,
        {"s1": pred},
        run_id="run-parity-sentinel",
        record_metadata={"s1": {"scenario": "clean_sc", "extra_secret": sentinel_meta}},
    )
    agg = aggregate_error_analyses(analysis)
    bundle = export_error_analysis_bundle(analysis, tmp_path / "bundle", aggregation=agg)

    # T09: Aggregated JSON & CSV preserve rates, denominators, availability, and run identity
    agg_json = json.loads(bundle["aggregated_errors_json"].read_text(encoding="utf-8"))
    with bundle["aggregated_errors_csv"].open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == AGGREGATED_ERROR_CSV_COLUMNS
        agg_rows = list(reader)
    overall_csv = next(r for r in agg_rows if r["group_dimension"] == "overall")
    assert overall_csv["run_ids"] == json.dumps(["run-parity-sentinel"])
    assert (
        json.loads(overall_csv["category_affected_sample_rates_over_expected"])
        == (agg_json["overall"]["category_affected_sample_rates_over_expected"])
    )
    assert (
        json.loads(overall_csv["category_incidents_per_expected_sample"])
        == (agg_json["overall"]["category_incidents_per_expected_sample"])
    )
    assert overall_csv["evaluation_availability"] == "available"

    unavail_json = json.loads(bundle["unavailable_dimensions_json"].read_text(encoding="utf-8"))
    assert unavail_json["run_ids"] == ["run-parity-sentinel"]
    with bundle["unavailable_dimensions_csv"].open(encoding="utf-8") as f:
        u_reader = csv.DictReader(f)
        assert tuple(u_reader.fieldnames or ()) == UNAVAILABLE_DIMENSION_CSV_COLUMNS
        u_rows = list(u_reader)
        assert u_rows[0]["run_ids"] == json.dumps(["run-parity-sentinel"])

    # T10: No unrestricted sensitive sentinel appears in ANY default export artifact
    for artifact_path in bundle.values():
        text = artifact_path.read_text(encoding="utf-8")
        for sentinel in (
            sentinel_doc,
            sentinel_temp,
            sentinel_concept,
            sentinel_meta,
            sentinel_raw,
        ):
            assert sentinel not in text


def test_c01_phi_guard_bypass_and_sentinel_leakage(tmp_path: Path):
    """C01: Synthetic PHI underscore/token sentinels must never leak in exports or exceptions."""
    phi_concept = "MRN_998877_John_Doe_DOB_1970-01-01"
    phi_doc = "CHART_JOHN_DOE_998877"
    phi_sent = "SENT_JOHN_DOE_1970"
    phi_type = "PHI_TYPE_John_Doe_MRN123"
    phi_rel = "PHI_REL_John_Doe_MRN123"
    phi_scenario = "PHI_SCENARIO_John_Doe"
    phi_stratum = "PHI_STRATUM_DOB_1970"
    phi_ent_id = "PHI_ENT_ID_JohnDoe"
    phi_rel_id = "PHI_REL_ID_JohnDoe"
    phi_temp = "PHI_TEMPORAL_John_Doe_2025"

    rec = GoldRecord(
        sample_id="s1",
        source_document_id="doc-1",
        source_document=SourceDocument(
            document_id="doc-1",
            source_text="patient has flu and acute fever.",
            sentences=[SentenceBoundary(sentence_id="sent-1", span=TextSpan(start=0, end=32))],
        ),
        annotation_status="complete",
        gold_provenance=_prov("s1"),
        entities=[
            _entity("p", "Patient", "patient", (0, 7)),
            _entity("d", "Disease", "flu", (12, 15), concept_id="C1"),
            _entity("sy", "Symptom", "acute fever", (20, 31), concept_id="C2"),
        ],
        relations=[
            _relation(
                "r1",
                "p",
                "HAS_DISEASE",
                "d",
                context=ClinicalContext(temporality="current", negation="negated"),
            )
        ],
        evidence=[_evidence("ev1", (12, 15), entity_id="d", sentence_id="sent-1")],
    )
    ds = _dataset([rec])
    pred = GraphIR(
        document_id="s1",
        entities=[
            _pred_entity("p", "Patient", "patient", (0, 7)),
            _pred_entity(
                phi_ent_id,
                "Disease",
                "flu",
                (12, 15),
                concept_id=phi_concept,
                doc_id=phi_doc,
                sentence_id=phi_sent,
            ),
            _pred_entity("sy_p", phi_type, "acute fever", (20, 31), concept_id=phi_concept),
            _pred_entity("rel_tgt", "Drug", "aspirin", (0, 7), doc_id=phi_doc),
        ],
        relations=[
            MedicalRelation(
                id=phi_rel_id,
                source="p",
                relation=phi_rel,
                target=phi_ent_id,
                temporal=phi_temp,
                negated=False,
            )
        ],
    )
    rr, analysis = _run_and_analyze(
        ds,
        {"s1": pred},
        record_metadata={"s1": {"scenario": phi_scenario, "stratum": phi_stratum}},
    )
    bundle = export_error_analysis_bundle(analysis, tmp_path / "c01_bundle")
    all_text = "\n".join(p.read_text(encoding="utf-8") for p in bundle.values())
    for sentinel in (
        phi_concept,
        phi_doc,
        phi_sent,
        phi_type,
        phi_rel,
        phi_scenario,
        phi_stratum,
        phi_ent_id,
        phi_rel_id,
        phi_temp,
    ):
        assert sentinel not in all_text

    # Mismatched approved_exact document/sentence IDs must emit explicit placeholder, never echo raw
    ev_errs = [e for e in analysis.errors if e.primary_category is ErrorCategory.EVIDENCE_ERROR]
    assert ev_errs
    aligned_ev = next(e for e in ev_errs if e.gold_annotation_id == "ev1")
    assert aligned_ev.discrepancy_evidence["prediction_document_id"] == "<mismatched_document_id>"
    assert aligned_ev.discrepancy_evidence["prediction_sentence_id"] == "<mismatched_sentence_id>"

    # ScoringError exceptions must also sanitize untrusted prediction IDs
    broken_align = rr.report.samples[0].score.entity_alignment.model_copy(
        update={"unmatched_prediction_ids": ["SENTINEL_PHI_ID John"]}
    )
    broken_se = rr.report.samples[0].model_copy(
        update={
            "score": rr.report.samples[0].score.model_copy(
                update={"entity_alignment": broken_align}
            )
        }
    )
    with pytest.raises(ScoringError) as exc_info:
        ErrorAnalyzer().analyze(
            ds,
            rr.model_copy(update={"report": rr.report.model_copy(update={"samples": [broken_se]})}),
        )
    assert "SENTINEL_PHI_ID" not in str(exc_info.value)


def test_c02_credential_independent_strict_configuration_identity():
    """C02: Configuration fingerprint ignores credentials, keeps nesting, rejects unsafe types."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    _, a_cred1 = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1")},
        run_id="c02-r1",
        inference_config={
            "temperature": 0.1,
            "api_key": "key-alpha",
            "auth": {"bearer_token": "tok-1"},
        },
    )
    _, a_cred2 = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1")},
        run_id="c02-r2",
        inference_config={
            "temperature": 0.1,
            "api_key": "key-beta",
            "auth": {"bearer_token": "tok-2"},
        },
    )
    _, a_nocred = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1")},
        run_id="c02-r3",
        inference_config={"temperature": 0.1},
    )
    _, a_diff_temp = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1")},
        run_id="c02-r4",
        inference_config={"temperature": 0.2},
    )
    assert a_cred1.configuration_reference == a_cred2.configuration_reference
    assert a_cred1.configuration_reference == a_nocred.configuration_reference
    assert a_cred1.configuration_reference != a_diff_temp.configuration_reference

    # Reject non-finite float, custom objects, and non-string keys (never echo secret values)
    secret_val = "SECRET_SHOULD_NOT_APPEAR_IN_EXC"
    rr_base, _ = _run_and_analyze(ds, {"s1": GraphIR(document_id="s1")}, run_id="c02-bad")

    class CustomObj:
        def __repr__(self) -> str:
            return secret_val

    for bad_cfg in (
        {"temperature": float("nan"), "api_key": secret_val},
        {"unsupported": CustomObj(), "api_key": secret_val},
        {1: "non_string_key", "api_key": secret_val},
    ):
        bad_run = rr_base.model_copy(
            update={"config": rr_base.config.model_copy(update={"inference_config": bad_cfg})}
        )
        with pytest.raises(ScoringError) as exc_info:
            ErrorAnalyzer().analyze(ds, bad_run)
        assert secret_val not in str(exc_info.value)


def test_c03_alignment_cardinality_disjointness_and_duplicate_ids():
    """C03: Reject duplicate pairs, overlapping matched/unmatched IDs, and duplicate graph IDs."""
    ds = _dataset([_record("s1", entities=[_entity("g1", "Disease", "flu", (0, 3))])])
    rr, _ = _run_and_analyze(
        ds,
        {"s1": GraphIR(document_id="s1", entities=[_pred_entity("p1", "Disease", "flu", (0, 3))])},
    )
    analyzer = ErrorAnalyzer()
    s0 = rr.report.samples[0]
    p0 = s0.score.entity_alignment.pairs[0]

    # 1. Duplicate 1-to-1 pair (violates cardinality)
    dup_align = s0.score.entity_alignment.model_copy(update={"pairs": [p0, p0]})
    bad_se = s0.model_copy(
        update={"score": s0.score.model_copy(update={"entity_alignment": dup_align})}
    )
    with pytest.raises(ScoringError):
        analyzer.analyze(
            ds, rr.model_copy(update={"report": rr.report.model_copy(update={"samples": [bad_se]})})
        )

    # 2. Matched entity g1 also listed in unmatched_gold_ids (must NOT emit false omission)
    overlap_align = s0.score.entity_alignment.model_copy(update={"unmatched_gold_ids": ["g1"]})
    bad_se2 = s0.model_copy(
        update={"score": s0.score.model_copy(update={"entity_alignment": overlap_align})}
    )
    with pytest.raises(ScoringError):
        analyzer.analyze(
            ds,
            rr.model_copy(update={"report": rr.report.model_copy(update={"samples": [bad_se2]})}),
        )

    # 3. Incomplete coverage (omitting g1 from both pairs and unmatched_gold_ids)
    empty_align = s0.score.entity_alignment.model_copy(
        update={"pairs": [], "unmatched_gold_ids": []}
    )
    bad_se3 = s0.model_copy(
        update={"score": s0.score.model_copy(update={"entity_alignment": empty_align})}
    )
    with pytest.raises(ScoringError):
        analyzer.analyze(
            ds,
            rr.model_copy(update={"report": rr.report.model_copy(update={"samples": [bad_se3]})}),
        )

    # 4. Duplicate explicit MedicalRelation.id on parsed graph
    ds_rel = _dataset(
        [
            _record(
                "s1",
                entities=[
                    _entity("p", "Patient", "patient", (0, 7)),
                    _entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[_relation("r1", "p", "HAS_DISEASE", "d")],
            )
        ]
    )
    rr_rel, _ = _run_and_analyze(
        ds_rel,
        {
            "s1": GraphIR(
                document_id="s1",
                entities=[
                    _pred_entity("p", "Patient", "patient", (0, 7)),
                    _pred_entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[
                    MedicalRelation(id="rel1", source="p", relation="HAS_DISEASE", target="d")
                ],
            )
        },
    )
    dup_rel_graph = rr_rel.predictions[0].normalized_graph.model_copy(
        update={
            "relations": [
                MedicalRelation(id="rel1", source="p", relation="HAS_DISEASE", target="d"),
                MedicalRelation(id="rel1", source="p", relation="HAS_DISEASE", target="d"),
            ]
        }
    )
    bad_preds = [rr_rel.predictions[0].model_copy(update={"normalized_graph": dup_rel_graph})]
    with pytest.raises(ScoringError, match="duplicate"):
        analyzer.analyze(ds_rel, rr_rel.model_copy(update={"predictions": bad_preds}))


def test_c04_and_c05_type_denominators_and_partial_gold_prediction_only_type():
    """C04 & C05: Mixed dataset denominators align rates; partial pred type is NA."""
    r1 = _record(
        "s1",
        entities=[
            _entity("p1", "Patient", "patient", (0, 7)),
            _entity("d1", "Disease", "flu", (10, 13), concept_id="C1"),
        ],
        relations=[_relation("rel1", "p1", "HAS_DISEASE", "d1")],
    )
    r2 = _record(
        "s2", annotation_status="partial", entities=[_entity("p2", "Patient", "patient", (0, 7))]
    )
    r3 = _record(
        "s3",
        entities=[
            _entity("d3a", "Disease", "flu", (0, 3), concept_id="C1"),
            _entity("d3b", "Disease", "cold", (5, 9), concept_id="C2"),
        ],
    )
    r4 = _record("s4", entities=[_entity("d4", "Disease", "asthma", (0, 6), concept_id="C3")])

    ds = _dataset([r1, r2, r3, r4], eligibility="ELIGIBLE_DEVELOPMENT_ONLY")
    preds = {
        "s1": GraphIR(
            document_id="s1",
            entities=[
                _pred_entity("pp1", "Patient", "patient", (0, 7)),
                _pred_entity("pd1", "Disease", "flu", (10, 13), concept_id="C1"),
            ],
            relations=[
                MedicalRelation(id="pr1", source="pp1", relation="HAS_DISEASE", target="pd1")
            ],
        ),
        "s2": GraphIR(
            document_id="s2",
            entities=[
                _pred_entity("pp2", "Patient", "patient", (0, 7)),
                _pred_entity("px", "Symptom", "cough", (10, 15), concept_id="C999"),
            ],
        ),
        "s3": GraphIR(document_id="s3", entities=[]),
        "s4": StudentPrediction(
            sample_id="s4",
            status=StudentPredictionStatus.GENERATION_ERROR,
            latency_ms=10.0,
            error="timeout",
        ),
    }
    _, analysis = _run_and_analyze(ds, preds, run_id="c04-mix")
    agg = aggregate_error_analyses(analysis)
    by_etype = {g.group_key: g for g in agg.by_entity_type}

    # Disease: Gold present on s1, s3, s4 (3 samples, 4 items); semantically inspected on s1, s3 (2)
    dis = by_etype["Disease"]
    assert dis.total_samples_denominator == 4
    assert dis.support_samples_denominator == 3
    assert dis.support_items_denominator == 4
    assert dis.parsed_applicable_samples_denominator == 2
    assert dis.confirmed_incident_count == 2
    # Rate over parsed applicable must match confirmed semantic errors / parsed applicable (1 / 2)
    assert dis.semantic_error_rate_over_parsed_applicable == pytest.approx(0.5)
    assert dis.conditional_affected_sample_rate == pytest.approx(0.5)
    assert dis.incidents_per_applicable_sample == pytest.approx(1.0)
    assert dis.error_rate_over_expected == pytest.approx(0.25)

    # C05: Symptom only predicted under partial Gold s2 (unverifiable) -> NA, not 0.0!
    sym = by_etype["Symptom"]
    assert sym.evaluation_availability == "unavailable"
    assert sym.unverifiable_incident_count == 1
    assert sym.confirmed_incident_count == 0
    assert sym.conditional_affected_sample_rate is None
    assert sym.semantic_error_rate_over_parsed_applicable is None


def test_c06_evidence_subrule_applicability():
    """C06: Provenance violation coexists cleanly with unavailable Gold evidence comparison."""
    ds = _dataset(
        [
            _record(
                "s1",
                source_text="Patient has flu.",
                entities=[_entity("g1", "Disease", "flu", (12, 15))],
                evidence=[],
            )
        ]
    )
    _, analysis = _run_and_analyze(
        ds,
        {
            "s1": GraphIR(
                document_id="s1",
                entities=[
                    _pred_entity("p1", "Disease", "flu", (12, 15)),
                    _pred_entity("p2", "Drug", "aspirin", (0, 7), doc_id="other-doc"),
                ],
            )
        },
    )
    assert any(
        e.primary_category is ErrorCategory.EVIDENCE_ERROR and e.is_confirmed_error
        for e in analysis.errors
    )
    unavail = {d.category: d for d in analysis.unavailable_dimensions}
    assert ErrorCategory.EVIDENCE_ERROR in unavail
    agg = aggregate_error_analyses(analysis)
    ev_grp = next(g for g in agg.by_category if g.group_key == "EVIDENCE_ERROR")
    assert ev_grp.evaluation_availability == "partial"
    assert analysis.sample_summaries[0].provenance_checks_applicable is True
    assert analysis.sample_summaries[0].gold_evidence_comparison_applicable is False


def test_c07_confirmed_versus_unverifiable_assignment_counts():
    """C07: Report and aggregate assignment counts distinguish confirmed vs unverifiable cleanly."""
    ds_partial = _dataset(
        [
            _record(
                "s1",
                annotation_status="partial",
                entities=[_entity("g1", "Disease", "flu", (0, 3))],
            )
        ],
        eligibility="ELIGIBLE_DEVELOPMENT_ONLY",
    )
    _, an_unv = _run_and_analyze(
        ds_partial,
        {
            "s1": GraphIR(
                document_id="s1",
                entities=[
                    _pred_entity("p1", "Disease", "flu", (0, 3)),
                    _pred_entity("p2", "Symptom", "cough", (5, 10)),
                ],
            )
        },
    )
    agg_unv = aggregate_error_analyses(an_unv)
    assert an_unv.unique_incident_count == 1
    assert an_unv.confirmed_incident_count == 0
    assert an_unv.unverifiable_incident_count == 1
    assert an_unv.category_assignment_count == 1
    assert an_unv.confirmed_assignment_count == 0
    assert an_unv.unverifiable_assignment_count == 1
    assert agg_unv.overall.category_assignment_count == an_unv.category_assignment_count
    assert agg_unv.overall.confirmed_assignment_count == 0
    assert agg_unv.overall.unverifiable_assignment_count == 1
    assert agg_unv.overall.category_assignment_counts == {}
    assert agg_unv.overall.unverifiable_category_counts == {"ENTITY_HALLUCINATION": 1}


def test_c08_export_metadata_parity_and_context_zero_support(tmp_path: Path):
    """C08: CSV preserves comparability_warnings and context zero-support is explicitly tracked."""
    r1 = _record(
        "s1",
        entities=[
            _entity("p", "Patient", "patient", (0, 7)),
            _entity("d", "Disease", "flu", (10, 13)),
        ],
        relations=[_relation("rel1", "p", "HAS_DISEASE", "d", context=None)],
    )
    ds1 = _dataset([r1], dataset_id="ds-one")
    ds2 = _dataset([r1], dataset_id="ds-two")
    _, a1 = _run_and_analyze(
        ds1,
        {
            "s1": GraphIR(
                document_id="s1",
                entities=[
                    _pred_entity("p", "Patient", "patient", (0, 7)),
                    _pred_entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[
                    MedicalRelation(id="pr1", source="p", relation="HAS_DISEASE", target="d")
                ],
            )
        },
        run_id="c08-r1",
    )
    _, a2 = _run_and_analyze(
        ds2,
        {
            "s1": GraphIR(
                document_id="s1",
                entities=[
                    _pred_entity("p", "Patient", "patient", (0, 7)),
                    _pred_entity("d", "Disease", "flu", (10, 13)),
                ],
                relations=[
                    MedicalRelation(id="pr1", source="p", relation="HAS_DISEASE", target="d")
                ],
            )
        },
        run_id="c08-r2",
    )
    agg = aggregate_error_analyses([a1, a2])
    assert len(agg.comparability_warnings) >= 1

    # Zero-support negation/temporality must appear explicitly as not_applicable, not disappear
    by_cat = {g.group_key: g for g in agg.by_category}
    assert by_cat["NEGATION_ERROR"].evaluation_availability == "not_applicable"
    assert by_cat["NEGATION_ERROR"].error_rate_over_expected is None
    assert by_cat["TEMPORALITY_ERROR"].evaluation_availability == "not_applicable"
    assert by_cat["TEMPORALITY_ERROR"].error_rate_over_expected is None

    bundle = export_error_analysis_bundle(a1, tmp_path / "c08_bundle", aggregation=agg)
    agg_json = json.loads(bundle["aggregated_errors_json"].read_text(encoding="utf-8"))
    with bundle["aggregated_errors_csv"].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert "comparability_warnings" in (rows[0].keys())
    assert json.loads(rows[0]["comparability_warnings"]) == agg_json["comparability_warnings"]
