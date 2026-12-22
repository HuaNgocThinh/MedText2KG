"""Synthetic, offline tests for the R5-05-04 scoring harness and protocol S01-S23."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from medtext2kg.evaluation.comparison import SampleMetricOutcome
from medtext2kg.evaluation.gold_contract import (
    AnnotationProvenance,
    ClinicalContext,
    EvidenceAnnotation,
    GoldDataset,
    GoldEntity,
    GoldRecord,
    GoldRelation,
    SourceDocument,
    TextSpan,
)
from medtext2kg.evaluation.harness import (
    EvaluationHarness,
    MockPredictionProvider,
    SafeExtractionProvider,
    export_error_cases,
    filter_dataset,
)
from medtext2kg.evaluation.models import EvaluationRunConfig
from medtext2kg.evaluation.scoring import (
    MetricStatus,
    PredictionOutcome,
    ScoringError,
    paired_inference,
    score_dataset,
    score_entity_metrics,
    score_graph_pair,
)
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.models import ValidationError, ValidationResult

pytestmark = pytest.mark.hermetic


def _synthetic_provenance(identifier: str) -> AnnotationProvenance:
    return AnnotationProvenance(
        annotation_id=f"prov-{identifier}",
        source_type="independently_adjudicated",
        independence="independent",
        review_status="approved",
        reviewer_id="synthetic-reviewer",
        adjudication_decision="accept",
    )


def entity(
    annotation_id: str,
    entity_type: str,
    mention: str,
    span: tuple[int, int],
    *,
    canonical_name: str | None = None,
    concept_id: str | None = None,
    concept_status: str = "mapped",
    annotation_status: str = "complete",
) -> GoldEntity:
    if annotation_status in {"unavailable", "not_applicable", "pending", "disputed"}:
        prov = AnnotationProvenance(
            annotation_id=f"prov-{annotation_id}",
            source_type="human",
            independence="independent",
            review_status="unreviewed",
        )
        ent_review = "unreviewed"
    else:
        prov = _synthetic_provenance(annotation_id)
        ent_review = "approved"
    concept_map = (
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
        annotation_id=annotation_id,
        source_document_id="doc-1",
        entity_type=entity_type,
        mention=mention,
        span=TextSpan(start=span[0], end=span[1]),
        canonical_name=canonical_name,
        annotation_status=annotation_status,
        review_status=ent_review,
        provenance=prov,
        concept_mapping=concept_map,
    )


def relation(
    annotation_id: str,
    source_entity_id: str,
    relation_type: str,
    target_entity_id: str,
    *,
    context: ClinicalContext | None = None,
) -> GoldRelation:
    prov = _synthetic_provenance(annotation_id)
    return GoldRelation(
        annotation_id=annotation_id,
        source_document_id="doc-1",
        source_entity_id=source_entity_id,
        target_entity_id=target_entity_id,
        relation_type=relation_type,
        annotation_status="complete",
        review_status="approved",
        provenance=prov,
        context=context,
    )


def evidence(
    evidence_id: str,
    span: tuple[int, int],
    *,
    entity_annotation_id: str | None = None,
    relation_annotation_id: str | None = None,
    sentence_id: str | None = None,
) -> EvidenceAnnotation:
    prov = _synthetic_provenance(evidence_id)
    return EvidenceAnnotation(
        evidence_id=evidence_id,
        source_document_id="doc-1",
        sentence_id=sentence_id,
        span=TextSpan(start=span[0], end=span[1]),
        entity_annotation_id=entity_annotation_id,
        relation_annotation_id=relation_annotation_id,
        review_status="approved",
        provenance=prov,
    )


def graph_entity(
    identifier: str,
    entity_type: str,
    mention: str,
    span: tuple[int, int] | None = None,
    *,
    canonical_name: str | None = None,
    concept_id: str | None = None,
    document_id: str | None = "doc-1",
    sentence_id: str | None = None,
) -> dict:
    provenance = None
    if span is not None:
        provenance = {
            "document_id": document_id,
            "sentence_id": sentence_id,
            "text_span": span,
        }
    return {
        "id": identifier,
        "type": entity_type,
        "surface_form": mention,
        "canonical_name": canonical_name,
        "concept_id": concept_id,
        "provenance": provenance,
    }


def record(
    *,
    sample_id: str = "sample-1",
    entities: list[GoldEntity] | None = None,
    relations: list[GoldRelation] | None = None,
    annotation_status: str = "complete",
    parent_id: str | None = None,
    evidence_items: list[EvidenceAnnotation] | None = None,
    evidence: list[EvidenceAnnotation] | None = None,
) -> GoldRecord:
    rec_prov = _synthetic_provenance(sample_id)
    return GoldRecord(
        sample_id=sample_id,
        source_document_id="doc-1",
        source_document=SourceDocument(
            document_id="doc-1",
            source_text_reference="ref://synthetic",
        ),
        lineage_parent_id=parent_id,
        annotation_status=annotation_status,
        gold_provenance=rec_prov,
        entities=entities or [],
        relations=relations or [],
        evidence=evidence or evidence_items or [],
    )


def dataset(
    records: list[GoldRecord],
    *,
    eligibility: str = "ELIGIBLE_VALIDATION",
    split: str = "validation",
) -> GoldDataset:
    prov = _synthetic_provenance("dataset")
    return GoldDataset(
        contract_id="r5_05_gold_validation_contract_v1",
        contract_version="1.0.0",
        dataset_id="synthetic-r5-05-04",
        dataset_version="1.0.0",
        split=split,
        eligibility=eligibility,
        gold_provenance=prov,
        records=records,
    )


# -----------------------------------------------------------------------------
# S01–S23 Worked Examples from Protocol §11
# -----------------------------------------------------------------------------


def test_s01_exact_entity_match():
    """S01: Exact entity match yields full entity TP=1, FP=0, FN=0, F1=1.0."""
    gold = [entity("g1", "Disease", "flu", (0, 3), canonical_name="Flu", concept_id="C1")]
    pred = [graph_entity("p1", "Disease", "flu", (0, 3), canonical_name="Flu", concept_id="C1")]
    graph = GraphIR(document_id="s1", entities=pred)
    score = score_graph_pair(record(sample_id="s1", entities=gold), graph)

    full = score.entity_metrics["entity_full_f1_v1"]
    assert full.counts.model_dump() == {"tp": 1, "fp": 0, "fn": 0}
    assert full.f1 == 1.0


def test_s02_pooled_disease_macro_and_micro():
    """S02: One TP on sample 1 and 1 failed sample with 1 Gold Disease yields Disease F1=2/3."""
    rec1 = record(
        sample_id="s1",
        entities=[entity("g1", "Disease", "flu", (0, 3), canonical_name="Flu")],
    )
    rec2 = record(
        sample_id="s2",
        entities=[entity("g2", "Disease", "asthma", (5, 11), canonical_name="Asthma")],
    )
    ds = dataset([rec1, rec2])

    pred1 = GraphIR(
        document_id="s1",
        entities=[graph_entity("p1", "Disease", "flu", (0, 3), canonical_name="Flu")],
    )
    pred2 = StudentPrediction(
        sample_id="s2",
        status=StudentPredictionStatus.GENERATION_ERROR,
        latency_ms=10.0,
        error="timeout",
    )

    report = score_dataset(ds, [pred1, pred2])
    disease_metric = report.category_metrics["entity_disease_f1_v1"]

    assert disease_metric.counts.model_dump() == {"tp": 1, "fp": 0, "fn": 1}
    assert disease_metric.precision == 1.0
    assert disease_metric.recall == 0.5
    assert disease_metric.f1 == pytest.approx(2 / 3)


def test_s03_unmatched_gold_omission():
    """S03: Gold entity present but prediction empty yields FN=1, recall=0.0."""
    gold = [entity("g1", "Disease", "flu", (0, 3), canonical_name="Flu")]
    graph = GraphIR(document_id="s3", entities=[])
    score = score_graph_pair(record(sample_id="s3", entities=gold), graph)

    full = score.entity_metrics["entity_full_f1_v1"]
    assert full.counts.model_dump() == {"tp": 0, "fp": 0, "fn": 1}
    assert full.f1 == 0.0


def test_s04_type_independent_alignment_and_type_accuracy():
    """S04: Gold Disease, prediction Symptom same span: type_accuracy=0, full entity FP=1/FN=1."""
    gold = [entity("g1", "Disease", "cough", (0, 5), canonical_name="Cough")]
    pred = [graph_entity("p1", "Symptom", "cough", (0, 5), canonical_name="Cough")]
    graph = GraphIR(document_id="s4", entities=pred)
    score = score_graph_pair(record(sample_id="s4", entities=gold), graph)

    assert score.entity_alignment.pairs == []
    assert len(score.type_alignment.pairs) == 1
    assert score.entity_metrics["entity_type_accuracy_v1"].accuracy == 0.0
    assert score.entity_metrics["entity_full_f1_v1"].counts.model_dump() == {
        "tp": 0,
        "fp": 1,
        "fn": 1,
    }


def test_s05_reversed_relation_direction_is_strictly_penalized():
    """S05: Patient -HAS_DISEASE-> Disease reversed yields relation FP=1, FN=1."""
    gold_entities = [
        entity("p", "Patient", "patient", (0, 7)),
        entity("d", "Disease", "flu", (12, 15)),
    ]
    gold_rel = relation("r1", "p", "HAS_DISEASE", "d")
    graph = GraphIR(
        document_id="s5",
        entities=[
            graph_entity("p", "Patient", "patient", (0, 7)),
            graph_entity("d", "Disease", "flu", (12, 15)),
        ],
        relations=[MedicalRelation(source="d", relation="HAS_DISEASE", target="p")],
    )
    score = score_graph_pair(
        record(sample_id="s5", entities=gold_entities, relations=[gold_rel]),
        graph,
    )

    rel_score = score.relation_metrics["relation_full_f1_v1"]
    assert rel_score.counts.model_dump() == {"tp": 0, "fp": 1, "fn": 1}
    assert score.relation_metrics["relation_direction_error_rate_v1"].accuracy == 1.0


def test_s06_wrong_relation_type_with_same_endpoints():
    """S06: TAKES instead of HAS_DISEASE yields relation FP=1, FN=1."""
    gold_entities = [
        entity("p", "Patient", "patient", (0, 7)),
        entity("d", "Disease", "flu", (12, 15)),
    ]
    gold_rel = relation("r1", "p", "HAS_DISEASE", "d")
    graph = GraphIR(
        document_id="s6",
        entities=[
            graph_entity("p", "Patient", "patient", (0, 7)),
            graph_entity("d", "Disease", "flu", (12, 15)),
        ],
        relations=[MedicalRelation(source="p", relation="TAKES", target="d")],
    )
    score = score_graph_pair(
        record(sample_id="s6", entities=gold_entities, relations=[gold_rel]),
        graph,
    )

    assert score.relation_metrics["relation_full_f1_v1"].counts.model_dump() == {
        "tp": 0,
        "fp": 1,
        "fn": 1,
    }
    assert score.relation_metrics["relation_endpoint_f1_v1"].counts.model_dump() == {
        "tp": 1,
        "fp": 0,
        "fn": 0,
    }


def test_s07_duplicate_predictions_cannot_inflate_tp():
    """S07: One Gold Disease, two identical predicted Diseases: TP=1, FP=1."""
    gold = [entity("g1", "Disease", "flu", (0, 3))]
    preds = [
        graph_entity("p1", "Disease", "flu", (0, 3)),
        graph_entity("p2", "Disease", "flu", (0, 3)),
    ]
    graph = GraphIR(document_id="s7", entities=preds)
    score = score_graph_pair(record(sample_id="s7", entities=gold), graph)

    assert score.entity_metrics["entity_full_f1_v1"].counts.model_dump() == {
        "tp": 1,
        "fp": 1,
        "fn": 0,
    }
    assert score.entity_metrics["entity_duplicate_rate_v1"].accuracy == 0.5


def test_s08_duplicate_predicted_relations():
    """S08: One Gold relation, two identical predicted relations: TP=1, FP=1."""
    gold_entities = [
        entity("p", "Patient", "patient", (0, 7)),
        entity("d", "Disease", "flu", (12, 15)),
    ]
    gold_rel = relation("r1", "p", "HAS_DISEASE", "d")
    graph = GraphIR(
        document_id="s8",
        entities=[
            graph_entity("p", "Patient", "patient", (0, 7)),
            graph_entity("d", "Disease", "flu", (12, 15)),
        ],
        relations=[
            MedicalRelation(id="r1", source="p", relation="HAS_DISEASE", target="d"),
            MedicalRelation(id="r2", source="p", relation="HAS_DISEASE", target="d"),
        ],
    )
    score = score_graph_pair(
        record(sample_id="s8", entities=gold_entities, relations=[gold_rel]),
        graph,
    )

    assert score.relation_metrics["relation_full_f1_v1"].counts.model_dump() == {
        "tp": 1,
        "fp": 1,
        "fn": 0,
    }
    assert score.relation_metrics["relation_duplicate_rate_v1"].accuracy == 0.5


def test_s09_two_id_gate_disagreeing_concept_ids_prevent_fallback():
    """S09: Same surface form but Gold concept C1, pred C2: full entity is FP+FN."""
    gold = [entity("g1", "Disease", "flu", (0, 3), canonical_name="Flu", concept_id="C1")]
    pred = [graph_entity("p1", "Disease", "flu", (0, 3), canonical_name="Flu", concept_id="C2")]
    score = score_graph_pair(
        record(sample_id="s9", entities=gold),
        GraphIR(document_id="s9", entities=pred),
    )

    assert score.entity_metrics["entity_full_f1_v1"].counts.model_dump() == {
        "tp": 0,
        "fp": 1,
        "fn": 1,
    }


def test_s10_concept_unannotated_gold_is_not_evaluable():
    """S10: Gold entity has no concept_id -> concept metric is NOT_EVALUABLE."""
    gold = [entity("g1", "Disease", "flu", (0, 3), canonical_name="Flu", concept_id=None)]
    pred = [graph_entity("p1", "Disease", "flu", (0, 3), canonical_name="Flu", concept_id="C1")]
    score = score_graph_pair(
        record(sample_id="s10", entities=gold),
        GraphIR(document_id="s10", entities=pred),
    )

    assert score.entity_metrics["concept_id_exact_accuracy_v1"].status is MetricStatus.NOT_EVALUABLE
    assert score.entity_metrics["concept_id_exact_accuracy_v1"].accuracy is None


def test_s11_negation_context_disagreement():
    """S11: Gold HAS_SYMPTOM negated=True, prediction false: negation context is FP+FN."""
    gold_entities = [
        entity("p", "Patient", "patient", (0, 7)),
        entity("s", "Symptom", "fever", (10, 15)),
    ]
    gold_rel = relation(
        "r1",
        "p",
        "HAS_SYMPTOM",
        "s",
        context=ClinicalContext(negation="negated"),
    )
    graph = GraphIR(
        document_id="s11",
        entities=[
            graph_entity("p", "Patient", "patient", (0, 7)),
            graph_entity("s", "Symptom", "fever", (10, 15)),
        ],
        relations=[MedicalRelation(source="p", relation="HAS_SYMPTOM", target="s", negated=False)],
    )
    score = score_graph_pair(
        record(sample_id="s11", entities=gold_entities, relations=[gold_rel]),
        graph,
    )

    neg_metric = score.context_metrics["negation_exact_accuracy_v1"]
    assert neg_metric.status is MetricStatus.APPLICABLE
    assert neg_metric.counts.model_dump() == {"tp": 0, "fp": 1, "fn": 1}
    assert neg_metric.accuracy == 0.0


def test_s12_temporal_context_disagreement():
    """S12: Gold temporal past, prediction current: temporality context is FP+FN."""
    gold_entities = [
        entity("p", "Patient", "patient", (0, 7)),
        entity("d", "Disease", "flu", (10, 13)),
    ]
    gold_rel = relation(
        "r1",
        "p",
        "HAS_DISEASE",
        "d",
        context=ClinicalContext(temporality="past"),
    )
    graph = GraphIR(
        document_id="s12",
        entities=[
            graph_entity("p", "Patient", "patient", (0, 7)),
            graph_entity("d", "Disease", "flu", (10, 13)),
        ],
        relations=[
            MedicalRelation(source="p", relation="HAS_DISEASE", target="d", temporal="current")
        ],
    )
    score = score_graph_pair(
        record(sample_id="s12", entities=gold_entities, relations=[gold_rel]),
        graph,
    )

    temp_metric = score.context_metrics["temporality_exact_accuracy_v1"]
    assert temp_metric.status is MetricStatus.APPLICABLE
    assert temp_metric.counts.model_dump() == {"tp": 0, "fp": 1, "fn": 1}
    assert temp_metric.accuracy == 0.0


def test_s13_missing_predicted_grounding_span():
    """S13: Gold evidence span exists, prediction has no span: Grounding FN."""
    ev = evidence("ev1", (10, 20), entity_annotation_id="g1")
    gold = record(
        sample_id="s13",
        entities=[entity("g1", "Disease", "flu", (10, 20))],
        evidence_items=[ev],
    )
    graph = GraphIR(
        document_id="s13",
        entities=[graph_entity("p1", "Disease", "flu", span=None)],
    )
    score = score_graph_pair(gold, graph)

    grounding = score.grounding_metrics["evidence_span_exact_f1_v1"]
    assert grounding.counts.model_dump() == {"tp": 0, "fp": 1, "fn": 1}
    assert grounding.f1 == 0.0


def test_s14_wrong_sentence_or_document_attribution():
    """S14: Span points to wrong document/sentence: attribution FP+FN."""
    ev = evidence("ev1", (0, 3), entity_annotation_id="g1", sentence_id="s-1")
    gold = record(
        sample_id="s14",
        entities=[entity("g1", "Disease", "flu", (0, 3))],
        evidence_items=[ev],
    )
    graph = GraphIR(
        document_id="s14",
        entities=[
            graph_entity(
                "p1",
                "Disease",
                "flu",
                span=(0, 3),
                document_id="wrong-doc",
                sentence_id="wrong-s",
            )
        ],
    )
    score = score_graph_pair(gold, graph)

    attr = score.grounding_metrics["evidence_attribution_accuracy_v1"]
    assert attr.accuracy == 0.0
    assert attr.counts.model_dump() == {"tp": 0, "fp": 1, "fn": 1}


def test_s15_successful_empty_graph():
    """S15: Gold and prediction empty: successful empty graph; full set score=1.0."""
    rec = record(sample_id="s15", entities=[], relations=[])
    ds = dataset([rec])
    report = score_dataset(ds, [GraphIR(document_id="s15", entities=[], relations=[])])

    assert report.failed_inference_count == 0
    assert report.samples[0].outcome is PredictionOutcome.SUCCESSFUL_EMPTY_GRAPH
    assert report.macro_f1_strict_v1.f1 == 1.0


def test_s16_false_positive_only_category():
    """S16: Gold empty, prediction has 1 Disease: Disease precision=0, recall=None, F1=0, FP=1."""
    rec = record(sample_id="s16", entities=[], relations=[])
    graph = GraphIR(
        document_id="s16",
        entities=[graph_entity("p1", "Disease", "flu", (0, 3))],
    )
    score = score_graph_pair(rec, graph)
    disease = score.entity_category_metrics["Disease"]

    assert disease.status is MetricStatus.APPLICABLE
    assert disease.precision == 0.0
    assert disease.recall is None
    assert disease.f1 == 0.0
    assert disease.counts.fp == 1


def test_s17_malformed_json_parse_failure():
    """S17: Malformed JSON prediction counts as parse failure and strict macro 0."""
    rec = record(sample_id="s17", entities=[entity("g1", "Disease", "flu", (0, 3))])
    pred = StudentPrediction(
        sample_id="s17",
        status=StudentPredictionStatus.PARSE_ERROR,
        latency_ms=1.0,
        error="JSONDecodeError",
    )
    report = score_dataset(dataset([rec]), [pred])

    assert report.parse_success_count == 0
    assert report.failed_inference_count == 1
    assert report.macro_f1_strict_v1.f1 == 0.0
    assert report.macro_f1_conditional_success_v1.status is MetricStatus.NOT_APPLICABLE


def test_s18_generation_timeout_failure():
    """S18: Provider timeout: generation failure, strict=0, conditional excludes."""
    rec = record(sample_id="s18", entities=[entity("g1", "Disease", "flu", (0, 3))])
    pred = StudentPrediction(
        sample_id="s18",
        status=StudentPredictionStatus.GENERATION_ERROR,
        latency_ms=30000.0,
        error="TimeoutError",
    )
    report = score_dataset(dataset([rec]), [pred])

    assert report.generation_success_count == 0
    assert report.failed_inference_count == 1
    assert report.macro_f1_strict_v1.f1 == 0.0
    assert report.macro_f1_conditional_success_v1.coverage == 0.0


def test_s19_missing_prediction_row():
    """S19: Expected sample has no prediction row: incomplete run, missing_prediction outcome."""
    rec = record(sample_id="s19", entities=[entity("g1", "Disease", "flu", (0, 3))])
    report = score_dataset(dataset([rec]), [])

    assert report.incomplete_run is True
    assert report.samples[0].outcome is PredictionOutcome.MISSING_PREDICTION
    assert report.failed_inference_count == 1


def test_s20_shared_parent_clusters_resample_cluster():
    """S20: hard_001 and ood_001 share parent base_001: paired inference uses cluster bootstrap."""
    left = [
        SampleMetricOutcome(
            sample_id="hard_001",
            generation_success=True,
            parse_success=True,
            ontology_valid=True,
            entity_exact_match=True,
            relation_exact_match=True,
            semantic_exact_match=True,
        ),
        SampleMetricOutcome(
            sample_id="ood_001",
            generation_success=True,
            parse_success=True,
            ontology_valid=True,
            entity_exact_match=False,
            relation_exact_match=False,
            semantic_exact_match=False,
        ),
        SampleMetricOutcome(
            sample_id="base_002",
            generation_success=True,
            parse_success=True,
            ontology_valid=True,
            entity_exact_match=True,
            relation_exact_match=True,
            semantic_exact_match=True,
        ),
    ]
    right = [
        SampleMetricOutcome(
            sample_id="hard_001",
            generation_success=True,
            parse_success=True,
            ontology_valid=True,
            entity_exact_match=False,
            relation_exact_match=False,
            semantic_exact_match=False,
        ),
        SampleMetricOutcome(
            sample_id="ood_001",
            generation_success=True,
            parse_success=True,
            ontology_valid=True,
            entity_exact_match=True,
            relation_exact_match=True,
            semantic_exact_match=True,
        ),
        SampleMetricOutcome(
            sample_id="base_002",
            generation_success=True,
            parse_success=True,
            ontology_valid=True,
            entity_exact_match=True,
            relation_exact_match=True,
            semantic_exact_match=True,
        ),
    ]
    parent_map = {"hard_001": "base_001", "ood_001": "base_001", "base_002": "base_002"}
    res = paired_inference(
        left,
        right,
        left_model="M1",
        right_model="M2",
        parent_ids=parent_map,
        resamples=200,
    )

    assert res.method == "cluster_bootstrap"
    assert res.cluster_count == 2


def test_s21_concept_recall_denominator_and_mismatch():
    """S21: Gold concept C1, pred C2: concept-independent alignment pairs them."""
    gold = [entity("g1", "Disease", "flu", (0, 3), canonical_name="Flu", concept_id="C1")]
    pred = [graph_entity("p1", "Disease", "flu", (0, 3), canonical_name="Flu", concept_id="C2")]
    prediction_entity = GraphIR(document_id="s", entities=pred).entities[0]
    _, _, metrics = score_entity_metrics(gold, [prediction_entity])

    assert metrics["concept_mapping_recall_v1"].counts.fn == 1
    assert metrics["concept_mapping_precision_v1"].counts.fp == 1
    assert metrics["concept_id_exact_accuracy_v1"].accuracy == 0.0


def test_s22_unmatched_gold_and_unmatched_prediction_concepts():
    """S22: Unmatched Gold ID is FN; unmatched predicted ID is FP; both in denominators."""
    gold = [
        entity("g1", "Disease", "flu", (0, 3), concept_id="C1"),
    ]
    pred = [
        graph_entity("p1", "Symptom", "cough", (10, 15), concept_id="C2"),
    ]
    prediction_entity = GraphIR(document_id="s", entities=pred).entities[0]
    _, _, metrics = score_entity_metrics(gold, [prediction_entity])

    assert metrics["concept_mapping_recall_v1"].counts.fn == 1
    assert metrics["concept_mapping_precision_v1"].counts.fp == 1


def test_s23_strict_macro_penalizes_failure_conditional_macro_excludes():
    """S23: Sample 1 scores 0; Sample 2 times out: strict includes 0, conditional excludes."""
    rec1 = record(sample_id="s1", entities=[entity("g1", "Disease", "cough", (0, 5))])
    rec2 = record(sample_id="s2", entities=[entity("g2", "Disease", "fever", (0, 5))])
    ds = dataset([rec1, rec2])

    pred1 = GraphIR(document_id="s1", entities=[graph_entity("p1", "Symptom", "cough", (0, 5))])
    pred2 = StudentPrediction(
        sample_id="s2",
        status=StudentPredictionStatus.GENERATION_ERROR,
        latency_ms=10.0,
        error="timeout",
    )
    report = score_dataset(ds, [pred1, pred2])

    assert report.macro_f1_strict_v1.f1 == 0.0
    assert report.macro_f1_conditional_success_v1.f1 == 0.0
    assert report.macro_f1_conditional_success_v1.denominator == 1
    assert report.macro_f1_conditional_success_v1.coverage == 0.5


# -----------------------------------------------------------------------------
# Additional Mandatory Regression Tests
# -----------------------------------------------------------------------------


def test_exact_concept_id_case_sensitivity():
    """Exact concept ID check: C1 != c1 without case-folding."""
    gold = [entity("g1", "Disease", "flu", (0, 3), concept_id="C1")]
    pred = [graph_entity("p1", "Disease", "flu", (0, 3), concept_id="c1")]
    score = score_graph_pair(
        record(sample_id="s_case", entities=gold),
        GraphIR(document_id="s_case", entities=pred),
    )

    assert score.entity_metrics["concept_id_exact_accuracy_v1"].accuracy == 0.0
    assert score.entity_metrics["entity_full_f1_v1"].counts.model_dump() == {
        "tp": 0,
        "fp": 1,
        "fn": 1,
    }


def test_ontology_invalid_graph_scores_extraction_but_ontology_valid_false():
    """Parsed but ontology-invalid graph counts as parse_success=True, ontology_valid=False."""
    rec = record(
        sample_id="s_ont",
        entities=[entity("g1", "Disease", "flu", (0, 3), canonical_name="Flu")],
    )
    pred = StudentPrediction(
        sample_id="s_ont",
        status=StudentPredictionStatus.ONTOLOGY_INVALID,
        graph=GraphIR(
            document_id="s_ont",
            entities=[graph_entity("p1", "Disease", "flu", (0, 3), canonical_name="Flu")],
        ),
        validation=ValidationResult(
            is_valid=False,
            errors=[
                ValidationError(
                    code="INVALID_RELATION_DOMAIN",
                    message="synthetic domain violation",
                )
            ],
        ),
        latency_ms=10.0,
        error="ontology violation",
    )
    report = score_dataset(dataset([rec]), [pred])

    assert report.parse_success_count == 1
    assert report.ontology_valid_count == 0
    assert report.failed_inference_count == 0
    assert report.samples[0].outcome is PredictionOutcome.ONTOLOGY_INVALID
    assert report.samples[0].score is not None
    assert report.samples[0].score.entity_metrics["entity_full_f1_v1"].f1 == 1.0


def test_pre_access_authorization_gate_and_sealed_unconditional_rejection(tmp_path: Path):
    """Pre-access gate: predictions file is never opened on unauthorized or sealed dataset."""
    script_path = str(Path(__file__).resolve().parents[1] / "scripts" / "score_r5_evaluation.py")
    script_mod = runpy.run_path(script_path)
    cli_main = script_mod["main"]

    sealed_gold = dataset([record(sample_id="sealed-1")]).model_copy(
        update={"eligibility": "SEALED_RESTRICTED"}
    )
    gold_file = tmp_path / "sealed_gold.json"
    gold_file.write_text(sealed_gold.model_dump_json(), encoding="utf-8")

    nonexistent_pred = tmp_path / "does_not_exist.json"
    out_file = tmp_path / "out.json"

    # Fails without --allow-sealed
    ret = cli_main(
        [
            "--gold",
            str(gold_file),
            "--predictions",
            str(nonexistent_pred),
            "--output",
            str(out_file),
        ]
    )
    assert ret == 1

    # Fails even WITH --allow-sealed
    ret_sealed = cli_main(
        [
            "--gold",
            str(gold_file),
            "--predictions",
            str(nonexistent_pred),
            "--output",
            str(out_file),
            "--allow-sealed",
        ]
    )
    assert ret_sealed == 1


def test_scoring_error_on_ineligible_dataset():
    """ScoringError is raised on TRAINING_ONLY or HISTORICAL_BENCHMARK_ONLY."""
    for ineligible in ("TRAINING_ONLY", "HISTORICAL_BENCHMARK_ONLY", "INSUFFICIENT_EVIDENCE"):
        gold = dataset([record(sample_id="inel-1")]).model_copy(update={"eligibility": ineligible})
        with pytest.raises(ScoringError, match="not authorized"):
            score_dataset(gold, [])


def test_harness_providers_filtering_and_error_export(tmp_path: Path):
    """Verify MockPredictionProvider, SafeExtractionProvider, and harness orchestration."""
    rec1 = record(sample_id="h1", entities=[entity("g1", "Disease", "flu", (0, 3))])
    rec2 = record(sample_id="h2", entities=[entity("g2", "Symptom", "fever", (0, 5))])
    ds = dataset([rec1, rec2])

    mock_provider = MockPredictionProvider(
        {
            "h1": GraphIR(
                document_id="h1",
                entities=[graph_entity("p1", "Disease", "flu", (0, 3))],
            ),
            "h2": GraphIR(
                document_id="h2",
                entities=[graph_entity("p2", "Disease", "wrong", (0, 5))],
            ),
        }
    )

    harness = EvaluationHarness()
    run_record = harness.run_evaluation(
        ds,
        mock_provider,
        EvaluationRunConfig(model_name="mock_m", dataset_id=ds.dataset_id),
    )

    assert run_record.report.total_expected == 2
    assert len(run_record.error_cases) > 0
    assert run_record.error_cases[0].sample_id == "h2"

    err_file = tmp_path / "errors.json"
    exported = export_error_cases(run_record.report, output_path=err_file)
    assert len(exported) > 0
    assert err_file.exists()

    filtered = filter_dataset(ds, sample_ids=["h1"])
    assert len(filtered.records) == 1
    assert filtered.records[0].sample_id == "h1"

    def extractor(inp):
        return GraphIR(document_id=inp.sample_id)

    safe_prov = SafeExtractionProvider(extractor)
    preds = safe_prov.get_predictions(filtered)
    assert "h1" in preds


def test_file_access_spy_zero_reads_on_rejected_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """File-access spy verifies zero reads on protected payloads upon rejection."""
    sealed_gold = dataset([record(sample_id="sealed-1")]).model_copy(
        update={"eligibility": "SEALED_RESTRICTED"}
    )
    gold_path = tmp_path / "sealed_dataset.json"
    gold_path.write_text(sealed_gold.model_dump_json(), encoding="utf-8")
    pred_path = tmp_path / "sealed_predictions.json"
    pred_path.write_text("{}", encoding="utf-8")

    from medtext2kg.evaluation.authorization import (
        authorize_evaluation_dataset,
        authorize_prediction_path,
    )

    read_calls: list[str] = []
    orig_read_text = Path.read_text

    def spy_read_text(self, *args, **kwargs):
        read_calls.append(str(self))
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy_read_text)

    # 1. Sealed dataset rejection must occur before reading payload bytes
    with pytest.raises(ScoringError, match="Sealed dataset cannot be evaluated"):
        authorize_evaluation_dataset(gold_path, allow_sealed=False)
    assert str(gold_path) not in read_calls

    # 2. Sealed predictions rejection must occur before reading payload bytes
    with pytest.raises(ScoringError, match="Sealed prediction cannot be evaluated"):
        authorize_prediction_path(pred_path)
    assert str(pred_path) not in read_calls


def test_provider_receives_model_input_record_zero_gold_leakage():
    """Provider receives ModelInputRecord with zero access to Gold annotations."""
    gold_ent = entity("g1", "Disease", "flu", (10, 13), concept_id="C123")
    gold_p1 = entity("p1", "Drug", "aspirin", (0, 7))
    gold_rel = relation("r1", "p1", "TREATS", "g1")
    rec = record(
        sample_id="leak_test",
        entities=[gold_p1, gold_ent],
        relations=[gold_rel],
    )
    ds = dataset([rec])

    captured_inputs: list = []

    class SpyProvider(MockPredictionProvider):
        def get_predictions(self, inputs):
            captured_inputs.extend(inputs)
            return {"leak_test": GraphIR(document_id="leak_test")}

    harness = EvaluationHarness()
    harness.run_evaluation(ds, SpyProvider({}))

    assert len(captured_inputs) == 1
    model_input = captured_inputs[0]
    from medtext2kg.evaluation.models import ModelInputRecord

    assert isinstance(model_input, ModelInputRecord)
    assert model_input.sample_id == "leak_test"
    assert model_input.document_id == "doc-1"
    assert not hasattr(model_input, "entities")
    assert not hasattr(model_input, "relations")
    assert not hasattr(model_input, "evidence")
    assert not hasattr(model_input, "concept_mapping")
    assert not hasattr(model_input, "gold_provenance")


def test_large_graph_hungarian_lexicographical_tie_break():
    """Hungarian refinement guarantees lexicographical tie-break on large graphs (>12 entities)."""
    from medtext2kg.schemas.entity import MedicalEntity

    # 1 Gold entity
    gold_ent = entity("g1", "Disease", "flu", (0, 3))
    # 13 predicted entities with two identical-tier candidates: 'z_cand' and 'a_cand'
    raw_preds = [
        graph_entity(f"dummy_{i:02d}", "Disease", f"unmatched_{i}", (100 + i * 10, 105 + i * 10))
        for i in range(11)
    ]
    # Add z_cand first, then a_cand (both match surface and span)
    raw_preds.append(graph_entity("z_cand", "Disease", "flu", (0, 3)))
    raw_preds.append(graph_entity("a_cand", "Disease", "flu", (0, 3)))
    assert len(raw_preds) == 13

    medical_preds = [MedicalEntity.model_validate(e) for e in raw_preds]
    alignment = score_entity_metrics([gold_ent], medical_preds)[0]
    assert len(alignment.pairs) == 1
    # Must deterministically select 'a_cand' over 'z_cand' due to lexicographical tie-break
    assert alignment.pairs[0].prediction_id == "a_cand"


def test_dataset_level_aggregation_all_metrics_and_penalization():
    """Verify micro aggregation across concept, type, context, and exact match."""
    # Sample 1: Perfect extraction
    ev1 = evidence("ev1", (10, 13), entity_annotation_id="g1")
    ent_p1 = entity("p1", "Drug", "aspirin", (0, 7))
    rec1 = record(
        sample_id="s1",
        entities=[ent_p1, entity("g1", "Disease", "flu", (10, 13), concept_id="C1")],
        relations=[
            relation("r1", "p1", "TREATS", "g1", context=ClinicalContext(negation="affirmed"))
        ],
        evidence=[ev1],
    )
    pred1 = GraphIR(
        document_id="s1",
        entities=[
            graph_entity("p1", "Drug", "aspirin", (0, 7), document_id="doc-1"),
            graph_entity(
                "p_ent",
                "Disease",
                "flu",
                (10, 13),
                concept_id="C1",
                document_id="doc-1",
            ),
        ],
        relations=[
            MedicalRelation(
                id="p_rel", source="p1", relation="TREATS", target="p_ent", negated=False
            )
        ],
    )

    # Sample 2: Inference failure (penalized as FN for extraction metrics, 0 for historical exact)
    ev2 = evidence("ev2", (10, 14), entity_annotation_id="g2")
    ent_p2 = entity("p1", "Drug", "aspirin", (0, 7))
    rec2 = record(
        sample_id="s2",
        entities=[ent_p2, entity("g2", "Disease", "cold", (10, 14), concept_id="C2")],
        relations=[
            relation("r2", "p1", "TREATS", "g2", context=ClinicalContext(negation="affirmed"))
        ],
        evidence=[ev2],
    )
    pred2 = StudentPrediction(
        sample_id="s2",
        status=StudentPredictionStatus.GENERATION_ERROR,
        error="Generation failure",
        latency_ms=0.0,
    )

    ds = dataset([rec1, rec2])
    report = score_dataset(ds, [pred1, pred2])

    assert report.total_expected == 2
    assert report.failed_inference_count == 1
    assert report.successful_coverage == 0.5

    # Concept mapping aggregated micro: 1 TP (from s1) and 1 FN (from failed s2)
    assert report.micro_metrics["concept_id_exact_accuracy_v1"].accuracy == 0.5
    assert report.micro_metrics["concept_mapping_recall_v1"].recall == 0.5
    assert report.micro_metrics["concept_mapping_precision_v1"].precision == 1.0

    # Type accuracy: 1 pair aligned in s1, 100% correct
    assert report.micro_metrics["entity_type_accuracy_v1"].accuracy == 1.0

    # Context negation: 1 TP (s1 affirmed), 1 FN (s2 failed)
    assert report.micro_metrics["negation_exact_accuracy_v1"].accuracy == 0.5

    # Grounding: 1 TP (s1 exact span), 1 FN (s2 failed)
    assert report.micro_metrics["evidence_attribution_accuracy_v1"].accuracy == 0.5

    # Historical exact match: denominator is total=2, failed sample scores 0
    assert report.micro_metrics["entity_exact_match"].accuracy == 0.5
    assert report.micro_metrics["relation_exact_match"].accuracy == 0.5
    assert report.micro_metrics["semantic_exact_match"].accuracy == 0.5


def test_evidence_attribution_different_spans_accuracy_zero():
    """Evidence attribution accuracy requires exact span match even if doc and sentence match."""
    ev = evidence("ev1", (0, 10), entity_annotation_id="g1", sentence_id="s1")
    rec = record(
        sample_id="s_attr",
        entities=[entity("g1", "Disease", "bronchitis", (0, 10))],
        evidence=[ev],
    )
    # Prediction has same doc and sentence, but different text span (5, 15)
    pred = GraphIR(
        document_id="s_attr",
        entities=[
            graph_entity(
                "p1",
                "Disease",
                "bronchitis",
                (5, 15),
                document_id="doc-1",
                sentence_id="s1",
            )
        ],
    )
    score = score_graph_pair(rec, pred)
    attr_metric = score.grounding_metrics["evidence_attribution_accuracy_v1"]
    assert attr_metric.accuracy == 0.0


def test_paired_statistics_continuous_metric_and_duplicate_ids_rejected():
    """paired_inference rejects continuous metrics and duplicate sample IDs."""
    from dataclasses import dataclass

    @dataclass
    class SimpleRow:
        sample_id: str
        metric_val: float

    # 1. Continuous metric rejected
    rows_left = [SimpleRow("s1", 0.25)]
    rows_right = [SimpleRow("s1", 0.75)]
    with pytest.raises(ScoringError, match="continuous value"):
        paired_inference(
            rows_left, rows_right, left_model="m1", right_model="m2", metric="metric_val"
        )

    # 2. Duplicate sample IDs rejected
    dup_left = [SimpleRow("s1", 1.0), SimpleRow("s1", 1.0)]
    dup_right = [SimpleRow("s1", 1.0), SimpleRow("s1", 1.0)]
    with pytest.raises(ScoringError, match="duplicate sample ID"):
        paired_inference(
            dup_left, dup_right, left_model="m1", right_model="m2", metric="metric_val"
        )

    # 3. Missing or unknown parent ID returns descriptive_unknown
    valid_left = [SimpleRow("s1", 1.0), SimpleRow("s2", 0.0)]
    valid_right = [SimpleRow("s1", 1.0), SimpleRow("s2", 1.0)]
    result = paired_inference(
        valid_left,
        valid_right,
        left_model="m1",
        right_model="m2",
        metric="metric_val",
        parent_ids={"s1": "p1", "s2": "UNKNOWN"},
    )
    assert result.method == "descriptive_unknown"
    assert "UNKNOWN" in result.interpretation


# -----------------------------------------------------------------------------
# Minimal Acceptance Closure Regressions (Blockers 1, 2, 3)
# -----------------------------------------------------------------------------


def test_authorization_rejects_unbound_companion_metadata_ordinary_filenames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Restricted payload with ordinary filename + eligible companion meta must be rejected."""
    import json

    from medtext2kg.evaluation.authorization import authorize_evaluation_dataset

    restricted_gold = dataset([record(sample_id="res-1")]).model_copy(
        update={"eligibility": "SEALED_RESTRICTED"}
    )
    # Ordinary filename without any sealed indicator
    gold_path = tmp_path / "clinical_eval_set.json"
    gold_path.write_text(restricted_gold.model_dump_json(), encoding="utf-8")

    # Unbound companion metadata claiming eligible status
    meta_path = tmp_path / "clinical_eval_set.json.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "artifact_id": "clinical_eval_set",
                "contract_id": "r5_05_gold_validation_contract_v1",
                "contract_version": "1.0.0",
                "eligibility": "ELIGIBLE_VALIDATION",
                "sealed": False,
            }
        ),
        encoding="utf-8",
    )

    pred_path = tmp_path / "normal_predictions.jsonl"
    pred_path.write_text('{"document_id": "res-1"}\n', encoding="utf-8")
    out_path = tmp_path / "report.json"

    read_calls: list[str] = []
    orig_read_text = Path.read_text

    def spy_read_text(self, *args, **kwargs):
        read_calls.append(str(self.resolve()))
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy_read_text)

    with pytest.raises(ScoringError, match="not registered"):
        authorize_evaluation_dataset(gold_path)

    with pytest.raises(ScoringError, match="not registered"):
        authorize_evaluation_dataset(gold_path, external_metadata_path=meta_path)

    script_path = str(Path(__file__).resolve().parents[1] / "scripts" / "score_r5_evaluation.py")
    cli_main = runpy.run_path(script_path)["main"]
    ret = cli_main(
        [
            "--gold",
            str(gold_path),
            "--predictions",
            str(pred_path),
            "--output",
            str(out_path),
            "--meta",
            str(meta_path),
            "--allow-sealed",
        ]
    )
    assert ret == 1
    assert str(gold_path.resolve()) not in read_calls
    assert str(pred_path.resolve()) not in read_calls
    assert not out_path.exists()


def test_authorization_rejects_unregistered_prediction_ordinary_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unregistered prediction path with ordinary filename must be rejected before read."""
    from medtext2kg.evaluation.authorization import (
        authorize_prediction_path,
        register_authorized_dataset,
        unregister_authorized_dataset,
    )

    valid_gold = dataset([record(sample_id="s1")])
    gold_path = tmp_path / "ordinary_gold.json"
    gold_path.write_text(valid_gold.model_dump_json(), encoding="utf-8")

    # Ordinary prediction filename NOT in authorized prediction registry
    pred_path = tmp_path / "model_outputs.jsonl"
    pred_path.write_text('{"document_id": "s1"}\n', encoding="utf-8")
    out_path = tmp_path / "report.json"

    register_authorized_dataset(
        gold_path,
        eligibility="ELIGIBLE_VALIDATION",
        dataset_id=valid_gold.dataset_id,
    )
    try:
        read_calls: list[str] = []
        orig_read_text = Path.read_text

        def spy_read_text(self, *args, **kwargs):
            read_calls.append(str(self.resolve()))
            return orig_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", spy_read_text)

        with pytest.raises(ScoringError, match="not registered"):
            authorize_prediction_path(pred_path)
        assert str(pred_path.resolve()) not in read_calls

        script_path = str(
            Path(__file__).resolve().parents[1] / "scripts" / "score_r5_evaluation.py"
        )
        cli_main = runpy.run_path(script_path)["main"]
        ret = cli_main(
            [
                "--gold",
                str(gold_path),
                "--predictions",
                str(pred_path),
                "--output",
                str(out_path),
            ]
        )
        assert ret == 1
        assert str(pred_path.resolve()) not in read_calls
    finally:
        unregister_authorized_dataset(gold_path)


def test_authorization_rejects_payload_as_metadata_and_mismatched_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Payload supplied as external meta or mismatched meta fails before payload read."""
    import json

    from medtext2kg.evaluation.authorization import (
        authorize_evaluation_dataset,
        register_authorized_dataset,
        unregister_authorized_dataset,
    )

    valid_gold = dataset([record(sample_id="s1")])
    gold_path = tmp_path / "registered_gold.json"
    gold_path.write_text(valid_gold.model_dump_json(), encoding="utf-8")

    payload_copy = tmp_path / "copied_payload_as_meta.json"
    payload_copy.write_text(valid_gold.model_dump_json(), encoding="utf-8")

    mismatched_meta = tmp_path / "wrong_meta.json"
    mismatched_meta.write_text(
        json.dumps(
            {
                "artifact_id": "different_artifact",
                "contract_id": "r5_05_gold_validation_contract_v1",
                "contract_version": "1.0.0",
                "eligibility": "ELIGIBLE_VALIDATION",
            }
        ),
        encoding="utf-8",
    )

    # Registered restricted dataset with ordinary filename
    restricted_path = tmp_path / "normal_name_restricted.json"
    restricted_path.write_text('{"secret": true}', encoding="utf-8")
    fake_eligible_meta = tmp_path / "override.meta.json"
    fake_eligible_meta.write_text(
        json.dumps({"eligibility": "ELIGIBLE_VALIDATION", "sealed": False}),
        encoding="utf-8",
    )

    register_authorized_dataset(
        gold_path,
        artifact_id="trusted_gold_v1",
        eligibility="ELIGIBLE_VALIDATION",
        dataset_id=valid_gold.dataset_id,
    )
    register_authorized_dataset(
        restricted_path,
        artifact_id="restricted_holdout",
        eligibility="SEALED_RESTRICTED",
        sealed=True,
    )
    try:
        read_calls: list[str] = []
        orig_read_text = Path.read_text

        def spy_read_text(self, *args, **kwargs):
            read_calls.append(str(self.resolve()))
            return orig_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", spy_read_text)

        # 1. Dataset payload path itself passed as external metadata
        with pytest.raises(ScoringError, match="Dataset payload cannot be supplied"):
            authorize_evaluation_dataset(gold_path, external_metadata_path=gold_path)
        assert str(gold_path.resolve()) not in read_calls

        # 2. Separate payload-shaped JSON passed as external metadata
        with pytest.raises(ScoringError, match="Payload-shaped JSON"):
            authorize_evaluation_dataset(gold_path, external_metadata_path=payload_copy)
        assert str(gold_path.resolve()) not in read_calls

        # 3. Mismatched artifact_id in external metadata
        with pytest.raises(ScoringError, match="mismatches registered dataset"):
            authorize_evaluation_dataset(gold_path, external_metadata_path=mismatched_meta)
        assert str(gold_path.resolve()) not in read_calls

        # 4. Restricted registered path with ordinary name cannot be bypassed via meta or flag
        with pytest.raises(ScoringError, match="Sealed dataset cannot be evaluated"):
            authorize_evaluation_dataset(
                restricted_path, allow_sealed=True, external_metadata_path=fake_eligible_meta
            )
        assert str(restricted_path.resolve()) not in read_calls
    finally:
        unregister_authorized_dataset(gold_path)
        unregister_authorized_dataset(restricted_path)


def test_harness_eligibility_gate_before_provider_invocation():
    """Complete eligibility gate runs before any prediction provider is invoked."""
    provider_calls = 0

    class CountingProvider(MockPredictionProvider):
        def get_predictions(self, inputs):
            nonlocal provider_calls
            provider_calls += 1
            return super().get_predictions(inputs)

    harness = EvaluationHarness()
    for blocked in (
        "SEALED_RESTRICTED",
        "TRAINING_ONLY",
        "HISTORICAL_BENCHMARK_ONLY",
        "INSUFFICIENT_EVIDENCE",
    ):
        ds = dataset([record(sample_id="elig-1")]).model_copy(update={"eligibility": blocked})
        with pytest.raises(ScoringError):
            harness.run_evaluation(ds, CountingProvider({}))
    assert provider_calls == 0


def test_uncertain_and_disputed_gold_concept_consistent_across_success_and_failure():
    """Uncertain and disputed Gold mappings never enter denominators under success or failure."""
    uncertain_ent = entity(
        "g1",
        "Disease",
        "flu",
        (0, 3),
        concept_id="C999",
        concept_status="uncertain",
    )
    disputed_ent = entity(
        "g2",
        "Symptom",
        "cough",
        (5, 10),
        concept_id="C888",
        concept_status="disputed",
    )
    ds = dataset([record(sample_id="uc1", entities=[uncertain_ent, disputed_ent])])

    # 1. Successful prediction with those candidate IDs
    pred_success = GraphIR(
        document_id="uc1",
        entities=[
            graph_entity("p1", "Disease", "flu", (0, 3), concept_id="C999"),
            graph_entity("p2", "Symptom", "cough", (5, 10), concept_id="C888"),
        ],
    )
    report_success = score_dataset(ds, [pred_success])

    # 2. Failed prediction (GENERATION_ERROR)
    pred_fail = StudentPrediction(
        sample_id="uc1",
        status=StudentPredictionStatus.GENERATION_ERROR,
        error="timeout",
        latency_ms=10.0,
    )
    report_fail = score_dataset(ds, [pred_fail])

    for report in (report_success, report_fail):
        for metric_name in (
            "entity_concept_id_f1_v1",
            "concept_id_exact_accuracy_v1",
            "concept_mapping_recall_v1",
            "concept_mapping_precision_v1",
        ):
            score = report.micro_metrics[metric_name]
            assert score.status is MetricStatus.NOT_EVALUABLE
            assert score.gold_support == 0
            assert score.counts.model_dump() == {"tp": 0, "fp": 0, "fn": 0}


def test_mixed_available_and_unavailable_gold_records():
    """Unavailable Gold records do not emit FP/FN, perfect scores, or category pollution."""
    avail_rec = record(
        sample_id="av1",
        entities=[entity("g1", "Disease", "flu", (0, 3), canonical_name="Flu")],
    )
    unavail_rec = record(
        sample_id="unav1",
        annotation_status="unavailable",
        entities=[],
    )
    ds = dataset(
        [avail_rec, unavail_rec],
        eligibility="ELIGIBLE_DEVELOPMENT_ONLY",
    )

    preds = [
        GraphIR(
            document_id="av1",
            entities=[graph_entity("p1", "Disease", "flu", (0, 3), canonical_name="Flu")],
        ),
        GraphIR(
            document_id="unav1",
            entities=[
                graph_entity("p2", "Drug", "aspirin", (0, 7)),
                graph_entity("p3", "Disease", "cold", (10, 14)),
            ],
        ),
    ]
    report = score_dataset(ds, preds)

    # Operational metrics cover full population (2/2)
    assert report.total_expected == 2
    assert report.generation_success_rate == 1.0
    assert report.parse_success_rate == 1.0

    # Macro & micro cover only available Gold (denominator = 1)
    assert report.macro_f1_strict_v1.denominator == 1
    assert report.macro_f1_strict_v1.f1 == 1.0
    assert report.macro_f1_conditional_success_v1.f1 == 1.0
    assert report.macro_f1_conditional_success_v1.coverage == 1.0
    assert report.micro_metrics["entity_full_f1_v1"].counts.model_dump() == {
        "tp": 1,
        "fp": 0,
        "fn": 0,
    }
    assert report.micro_metrics["entity_full_f1_v1"].f1 == 1.0
    assert report.micro_metrics["entity_exact_match"].accuracy == 1.0
    assert report.micro_metrics["entity_exact_match"].denominator == 1

    # Unavailable sample is explicitly NOT_EVALUABLE
    unav_sample = report.samples[1]
    assert unav_sample.strict_entity_f1 is None
    assert unav_sample.score is not None
    assert unav_sample.score.graph_exact_match is None
    assert (
        unav_sample.score.entity_metrics["entity_full_f1_v1"].status is MetricStatus.NOT_EVALUABLE
    )

    # Disease is TP=1 (FP=0), Drug was never confirmed in av1 so stays NOT_APPLICABLE
    assert report.category_metrics["entity_disease_f1_v1"].counts.model_dump() == {
        "tp": 1,
        "fp": 0,
        "fn": 0,
    }
    assert report.category_metrics["entity_drug_f1_v1"].status is MetricStatus.NOT_APPLICABLE
    assert report.category_metrics["entity_drug_f1_v1"].counts.fp == 0


def test_all_unavailable_gold_records_operational_independent():
    """All-unavailable dataset reports NOT_EVALUABLE extraction and keeps operational rates."""
    r1 = record(sample_id="u1", annotation_status="unavailable")
    r2 = record(sample_id="u2", annotation_status="unavailable")
    ds = dataset([r1, r2], eligibility="ELIGIBLE_DEVELOPMENT_ONLY")

    p1 = GraphIR(document_id="u1", entities=[], relations=[])
    p2 = StudentPrediction(
        sample_id="u2",
        status=StudentPredictionStatus.GENERATION_ERROR,
        error="timeout",
        latency_ms=5.0,
    )
    report = score_dataset(ds, [p1, p2])

    # Operational denominators are independent of Gold availability
    assert report.total_expected == 2
    assert report.generation_success_count == 1
    assert report.parse_success_count == 1
    assert report.failed_inference_count == 1
    assert report.generation_success_rate == 0.5
    assert report.parse_success_rate == 0.5

    # Extraction / Macro / Category are NOT_EVALUABLE, never 1.0 or 0.0 empty-confirmed Gold
    assert report.macro_f1_strict_v1.status is MetricStatus.NOT_EVALUABLE
    assert report.macro_f1_strict_v1.f1 is None
    assert report.macro_f1_conditional_success_v1.status is MetricStatus.NOT_EVALUABLE
    assert report.macro_f1_conditional_success_v1.f1 is None
    assert report.micro_metrics["entity_full_f1_v1"].status is MetricStatus.NOT_EVALUABLE
    assert report.micro_metrics["graph_exact_match_v1"].status is MetricStatus.NOT_EVALUABLE
    assert report.micro_metrics["entity_exact_match"].status is MetricStatus.NOT_EVALUABLE
    assert report.category_metrics["entity_disease_f1_v1"].status is MetricStatus.NOT_EVALUABLE
    assert report.category_metrics["entity_disease_f1_v1"].counts.model_dump() == {
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }


def test_category_aggregation_excludes_unavailable_annotation_scope():
    """Partial Gold with unavailable Drug scope excludes Drug FP from category aggregation."""
    rec_complete = record(
        sample_id="c1",
        entities=[entity("g1", "Disease", "flu", (0, 3))],
    )
    rec_partial = record(
        sample_id="p1",
        annotation_status="partial",
        entities=[
            entity("g2", "Symptom", "cough", (0, 5)),
            entity("g3", "Drug", "aspirin", (6, 13), annotation_status="unavailable"),
        ],
    )
    ds = dataset([rec_complete, rec_partial], eligibility="ELIGIBLE_DEVELOPMENT_ONLY")
    preds = [
        GraphIR(document_id="c1", entities=[graph_entity("p1", "Disease", "flu", (0, 3))]),
        GraphIR(
            document_id="p1",
            entities=[
                graph_entity("p2", "Symptom", "cough", (0, 5)),
                graph_entity("p3", "Drug", "aspirin", (6, 13)),
            ],
        ),
    ]
    report = score_dataset(ds, preds)

    assert report.category_metrics["entity_disease_f1_v1"].f1 == 1.0
    assert report.category_metrics["entity_symptom_f1_v1"].f1 == 1.0
    assert report.category_metrics["entity_drug_f1_v1"].status is MetricStatus.NOT_EVALUABLE
    assert report.category_metrics["entity_drug_f1_v1"].counts.model_dump() == {
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }


def test_cli_end_to_end_connected_to_harness_and_non_fabricated_raw(tmp_path: Path):
    """CLI executes EvaluationHarness and outputs RunRecord without fabricating raw output."""
    from medtext2kg.evaluation.authorization import (
        register_authorized_dataset,
        register_authorized_prediction,
        unregister_authorized_dataset,
        unregister_authorized_prediction,
    )
    from medtext2kg.evaluation.models import RunRecord

    rec1 = record(sample_id="cli1", entities=[entity("g1", "Disease", "flu", (0, 3))])
    rec2 = record(sample_id="cli2", entities=[entity("g2", "Symptom", "fever", (0, 5))])
    ds = dataset([rec1, rec2])

    gold_path = tmp_path / "eval_gold.json"
    gold_path.write_text(ds.model_dump_json(), encoding="utf-8")

    pred1_graph = GraphIR(
        document_id="cli1",
        entities=[graph_entity("p1", "Disease", "flu", (0, 3))],
    )
    pred2_student = StudentPrediction(
        sample_id="cli2",
        status=StudentPredictionStatus.VALID,
        raw_response='{"entities": []}',
        graph=GraphIR(document_id="cli2", entities=[]),
        validation=ValidationResult(is_valid=True),
        latency_ms=12.0,
    )
    pred_path = tmp_path / "eval_preds.jsonl"
    pred_path.write_text(
        pred1_graph.model_dump_json() + "\n" + pred2_student.model_dump_json() + "\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "run_record.json"
    err_path = tmp_path / "errors.json"

    register_authorized_dataset(
        gold_path,
        artifact_id="cli_gold",
        eligibility="ELIGIBLE_VALIDATION",
        dataset_id=ds.dataset_id,
        dataset_version=ds.dataset_version,
    )
    register_authorized_prediction(
        pred_path,
        artifact_id="cli_preds",
        dataset_id=ds.dataset_id,
        eligibility="ELIGIBLE_VALIDATION",
    )
    try:
        script_path = str(
            Path(__file__).resolve().parents[1] / "scripts" / "score_r5_evaluation.py"
        )
        cli_main = runpy.run_path(script_path)["main"]
        ret = cli_main(
            [
                "--gold",
                str(gold_path),
                "--predictions",
                str(pred_path),
                "--output",
                str(out_path),
                "--errors-output",
                str(err_path),
                "--run-id",
                "run-e2e-001",
                "--model-name",
                "student_model_c",
                "--model-revision",
                "rev-123",
                "--dataset-version",
                "1.0.0",
            ]
        )
        assert ret == 0
        run_record = RunRecord.model_validate_json(out_path.read_text(encoding="utf-8"))
        assert run_record.run_id == "run-e2e-001"
        assert run_record.config.model_name == "student_model_c"
        assert run_record.config.model_revision == "rev-123"
        assert run_record.config.dataset_version == "1.0.0"
        assert run_record.config.eligibility == "ELIGIBLE_VALIDATION"
        assert run_record.report.total_expected == 2
        assert run_record.report.micro_metrics["entity_full_f1_v1"].counts.tp == 1
        assert run_record.report.micro_metrics["entity_full_f1_v1"].counts.fn == 1

        by_sample = {p.sample_id: p for p in run_record.predictions}
        assert by_sample["cli1"].raw_output is None
        assert by_sample["cli1"].raw_output_available is False
        assert by_sample["cli1"].normalized_graph is not None
        assert by_sample["cli1"].normalized_reference == str(pred_path.resolve())

        assert by_sample["cli2"].raw_output == '{"entities": []}'
        assert by_sample["cli2"].raw_output_available is True

        assert len(run_record.error_cases) == 1
        assert run_record.error_cases[0].sample_id == "cli2"
        assert err_path.is_file()
    finally:
        unregister_authorized_dataset(gold_path)
        unregister_authorized_prediction(pred_path)


def test_harness_config_identity_validation_and_subset_lineage():
    """Config version/eligibility mismatches reject; subsets preserve lineage and check IDs."""
    rec_base = record(sample_id="base_001", entities=[entity("g1", "Disease", "flu", (0, 3))])
    rec_ood = record(
        sample_id="ood_001",
        parent_id="base_001",
        entities=[entity("g2", "Disease", "asthma", (0, 6))],
    )
    ds = dataset([rec_base, rec_ood])
    harness = EvaluationHarness()

    # 1. Config dataset_version and eligibility mismatches reject before provider call
    bad_ver_cfg = EvaluationRunConfig(
        model_name="m",
        dataset_id=ds.dataset_id,
        dataset_version="9.9.9",
        eligibility=ds.eligibility,
    )
    with pytest.raises(ScoringError, match="dataset_version"):
        harness.run_evaluation(ds, MockPredictionProvider({}), bad_ver_cfg)

    bad_elig_cfg = EvaluationRunConfig(
        model_name="m",
        dataset_id=ds.dataset_id,
        dataset_version=ds.dataset_version,
        eligibility="ELIGIBLE_DEVELOPMENT_ONLY",
    )
    with pytest.raises(ScoringError, match="eligibility"):
        harness.run_evaluation(ds, MockPredictionProvider({}), bad_elig_cfg)

    # 2. Subset execution preserves lineage_parent_id and selects from validated original pop
    full_preds = [
        GraphIR(document_id="base_001", entities=[graph_entity("p1", "Disease", "flu", (0, 3))]),
        GraphIR(document_id="ood_001", entities=[graph_entity("p2", "Disease", "asthma", (0, 6))]),
    ]
    run_rec = harness.run_evaluation(
        ds,
        MockPredictionProvider(full_preds),
        sample_ids=["ood_001"],
    )
    assert run_rec.report.total_expected == 1
    assert run_rec.report.samples[0].sample_id == "ood_001"
    assert run_rec.report.samples[0].parent_id == "base_001"
    assert run_rec.report.parent_cluster_count == 1
    assert run_rec.report.micro_metrics["entity_full_f1_v1"].f1 == 1.0

    # 3. Subset run still catches duplicate sample ID even outside selected subset
    dup_preds = full_preds + [GraphIR(document_id="base_001", entities=[])]
    with pytest.raises(ScoringError, match="duplicate prediction sample ID"):
        harness.run_evaluation(ds, MockPredictionProvider(dup_preds), sample_ids=["ood_001"])

    # 4. Subset run still catches unknown sample IDs not in original population
    unknown_preds = full_preds + [GraphIR(document_id="rogue_999", entities=[])]
    with pytest.raises(ScoringError, match="not present in Gold"):
        harness.run_evaluation(ds, MockPredictionProvider(unknown_preds), sample_ids=["ood_001"])
