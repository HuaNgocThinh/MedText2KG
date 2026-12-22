"""Synthetic tests for R3-05 retrieval robustness and ontology ablations."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from medtext2kg.ontology.loader import load_ontology
from medtext2kg.retrieval.config import load_ontology_retrieval_config
from medtext2kg.retrieval.r3_ablation import (
    CONDITION_REGISTRY,
    R3RetrievalAblationError,
    retrieve_for_condition,
    verify_index_identity,
)
from medtext2kg.retrieval.r3_ablation_models import (
    BENCHMARK_ID,
    DEFAULT_CONFIG_PATH,
    EVALUATION_ID,
    INDEX_BUNDLE_SHA256,
    ONTOLOGY_ID,
    AblationCondition,
    RetrievedCandidate,
    canonical_json_bytes,
    load_r3_retrieval_config,
)
from medtext2kg.retrieval.r3_retrieval_eval import (
    EvaluationSample,
    R3RetrievalEvaluationError,
    R3RetrievalSealedTestError,
    authorize_evaluation_split,
    evaluate_sample,
    evaluate_samples,
    extract_gold_targets,
    load_validate_results,
    serialize_evaluation_records,
    sha256_file,
)
from medtext2kg.retrieval.r3_retrieval_metrics import (
    aggregate_metrics,
    hit_at_k,
    reciprocal_rank,
)
from medtext2kg.retrieval.retriever import OntologyRetriever
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from scripts.evaluate_r3_retrieval import main as evaluate_cli_main
from tests.retrieval_fakes import FakeEmbeddingProvider, FakeVectorBackend


def fake_retriever(*, entity_top_k=1, relation_top_k=1):
    payload = load_ontology_retrieval_config().model_dump()
    payload.update(
        embedding_model=FakeEmbeddingProvider.model_name,
        entity_top_k=entity_top_k,
        relation_top_k=relation_top_k,
    )
    return OntologyRetriever.build(
        ontology=load_ontology(),
        config=type(load_ontology_retrieval_config()).model_validate(payload),
        embedder=FakeEmbeddingProvider(),
        backend=FakeVectorBackend(),
    )


def sample(*, dataset="r3_hard_dataset_v1", split="train", negated=False):
    return EvaluationSample(
        sample_id="sample-1",
        source_dataset_id=dataset,
        split=split,
        text="The patient reports fever and has hypertension.",
        gold_graph=GraphIR(
            document_id="sample-1",
            entities=[
                MedicalEntity(id="p1", type="Patient", properties={"patient_id": "P1"}),
                MedicalEntity(id="s1", type="Symptom", properties={"name": "Fever"}),
                MedicalEntity(id="d1", type="Disease", properties={"name": "Hypertension"}),
            ],
            relations=[
                MedicalRelation(
                    id="r1",
                    source="p1",
                    relation="HAS_SYMPTOM",
                    target="s1",
                    negated=negated,
                ),
                MedicalRelation(id="r2", source="p1", relation="HAS_DISEASE", target="d1"),
            ],
        ),
        difficulty_tags=("clean",) if dataset == "r3_hard_dataset_v1" else (),
        shift_family="domain_shift" if dataset == "r3_ood_evaluation_v1" else None,
        shift_type="clinical_note" if dataset == "r3_ood_evaluation_v1" else None,
    )


def uncovered_test_entity_sample():
    return EvaluationSample(
        sample_id="test-type-only",
        source_dataset_id="r3_hard_dataset_v1",
        split="train",
        text="The patient underwent a laboratory test.",
        gold_graph=GraphIR(
            document_id="test-type-only",
            entities=[MedicalEntity(id="t1", type="Test", properties={"name": "Laboratory test"})],
        ),
        difficulty_tags=("clean",),
    )


def r3_gap_sample(relation_type):
    if relation_type == "UNDERWENT_TEST":
        entities = [
            MedicalEntity(id="p1", type="Patient", properties={"patient_id": "P1"}),
            MedicalEntity(id="t1", type="Test", properties={"name": "Laboratory test"}),
        ]
        relation = MedicalRelation(id="r1", source="p1", relation=relation_type, target="t1")
    else:
        entities = [
            MedicalEntity(id="t1", type="Test", properties={"name": "Laboratory test"}),
            MedicalEntity(id="d1", type="Disease", properties={"name": "Influenza"}),
        ]
        relation = MedicalRelation(id="r1", source="t1", relation=relation_type, target="d1")
    return EvaluationSample(
        sample_id=f"gap-{relation_type.lower()}",
        source_dataset_id="r3_hard_dataset_v1",
        split="train",
        text="A laboratory test is documented.",
        gold_graph=GraphIR(entities=entities, relations=[relation]),
        difficulty_tags=("clean",),
    )


@pytest.fixture
def config():
    return load_r3_retrieval_config(DEFAULT_CONFIG_PATH)


@pytest.fixture
def retriever():
    return fake_retriever()


@pytest.fixture
def no_retrieval_record(retriever):
    return evaluate_sample(
        sample(),
        condition=AblationCondition.NO_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )


def test_evaluation_identity(config):
    assert config.evaluation_id == EVALUATION_ID == "r3_retrieval_ablation_v1"
    assert config.benchmark_id == BENCHMARK_ID
    assert config.ontology_id == ONTOLOGY_ID
    assert config.schema_version == 1
    assert config.seed == 42


def test_condition_registry_is_complete_and_distinct(config):
    assert config.conditions == tuple(AblationCondition)
    assert set(CONDITION_REGISTRY) == set(AblationCondition)
    assert len({behavior.strategy for behavior in CONDITION_REGISTRY.values()}) == 6


@pytest.mark.parametrize("condition", list(AblationCondition))
def test_each_condition_executes(condition, retriever):
    output = retrieve_for_condition(retriever, sample().text, condition)
    assert output.provenance.strategy == CONDITION_REGISTRY[condition].strategy


def test_full_retrieval_uses_ontology_postprocessing(retriever):
    output = retrieve_for_condition(
        retriever, sample().text, AblationCondition.FULL_ONTOLOGY_RETRIEVAL
    )
    assert output.entities and output.relations
    assert output.provenance.ontology_postprocessing_enabled
    assert any(item.provenance.startswith("ontology_") for item in output.entities)


def test_entity_only_disables_relations(retriever):
    output = retrieve_for_condition(
        retriever, sample().text, AblationCondition.ENTITY_ONLY_RETRIEVAL
    )
    assert output.entities
    assert output.relations == ()


def test_relation_only_disables_entities(retriever):
    output = retrieve_for_condition(
        retriever, sample().text, AblationCondition.RELATION_ONLY_RETRIEVAL
    )
    assert output.entities == ()
    assert output.relations


def test_no_reranking_is_raw_vector_without_postprocessing(retriever):
    output = retrieve_for_condition(retriever, sample().text, AblationCondition.NO_RERANKING)
    assert all(item.provenance == "raw_vector" for item in output.entities + output.relations)
    assert not output.provenance.ontology_postprocessing_enabled


def test_lexical_only_does_not_use_embedding(retriever, monkeypatch):
    monkeypatch.setattr(
        retriever.embedder,
        "encode",
        lambda _texts: (_ for _ in ()).throw(AssertionError("embedding called")),
    )
    output = retrieve_for_condition(
        retriever,
        "Patient HAS SYMPTOM fever",
        AblationCondition.LEXICAL_ONLY,
    )
    assert output.entities and output.relations
    assert output.provenance.embedding_model is None


def test_no_retrieval_is_empty_control(retriever):
    output = retrieve_for_condition(retriever, sample().text, AblationCondition.NO_RETRIEVAL)
    assert output.entities == output.relations == ()


def test_conditions_produce_distinct_outputs(retriever):
    outputs = {
        condition: retrieve_for_condition(retriever, sample().text, condition)
        for condition in AblationCondition
    }
    assert outputs[AblationCondition.ENTITY_ONLY_RETRIEVAL].relations == ()
    assert outputs[AblationCondition.RELATION_ONLY_RETRIEVAL].entities == ()
    assert outputs[AblationCondition.NO_RETRIEVAL].entities == ()
    assert (
        outputs[AblationCondition.FULL_ONTOLOGY_RETRIEVAL].provenance
        != outputs[AblationCondition.NO_RERANKING].provenance
    )


@pytest.mark.parametrize(("k", "expected"), [(1, False), (3, True), (5, True)])
def test_hit_at_k(k, expected):
    assert hit_at_k(("Disease",), ("Patient", "Disease", "Drug"), k) is expected


def test_mrr_and_no_hit_mrr():
    assert reciprocal_rank(("Disease",), ("Patient", "Disease")) == 0.5
    assert reciprocal_rank(("Test",), ("Patient", "Disease")) == 0.0


def test_multi_target_uses_first_relevant_rank():
    assert reciprocal_rank(("Drug", "Disease"), ("Patient", "Disease", "Drug")) == 0.5
    assert hit_at_k(("Drug", "Disease"), ("Patient", "Disease"), 2)


def test_deterministic_ranking_and_tie_breaking(retriever):
    first = retrieve_for_condition(retriever, "unmatched tokens", AblationCondition.LEXICAL_ONLY)
    second = retrieve_for_condition(retriever, "unmatched tokens", AblationCondition.LEXICAL_ONLY)
    assert first == second
    assert [item.name for item in first.entities] == sorted(item.name for item in first.entities)


def test_gold_targets_come_only_from_graph():
    entities, relations = extract_gold_targets(sample().gold_graph)
    assert entities == ("Disease", "Patient", "Symptom")
    assert relations == ("HAS_DISEASE", "HAS_SYMPTOM")


def test_entity_target_semantics_match_type_level_index(retriever):
    vocabulary = {document.name for document in retriever.entity_index.documents}
    assert vocabulary == {"Patient", "Disease", "Drug", "Symptom"}
    assert "Hypertension" not in vocabulary
    assert extract_gold_targets(sample().gold_graph)[0] == (
        "Disease",
        "Patient",
        "Symptom",
    )


def test_covered_entity_and_relation_targets_are_recognized(retriever):
    record = evaluate_sample(
        sample(),
        condition=AblationCondition.FULL_ONTOLOGY_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    assert record.entity_index_covered_target_count == 3
    assert record.relation_index_covered_target_count == 2
    assert record.entity_index_coverage == record.relation_index_coverage == 1.0
    assert not record.has_uncovered_entity_target
    assert not record.has_uncovered_relation_target


def test_test_entity_is_an_explicit_uncovered_index_target(retriever):
    record = evaluate_sample(
        uncovered_test_entity_sample(),
        condition=AblationCondition.FULL_ONTOLOGY_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    assert record.entity_gold_target_count == 1
    assert record.entity_index_covered_target_count == 0
    assert record.uncovered_entity_targets == ("Test",)
    assert record.entity_index_coverage == 0.0
    assert record.has_uncovered_entity_target
    assert not record.retrieval_runtime_failed


@pytest.mark.parametrize("relation_type", ["UNDERWENT_TEST", "INDICATES"])
def test_r3_relation_gap_is_explicitly_uncovered(retriever, relation_type):
    record = evaluate_sample(
        r3_gap_sample(relation_type),
        condition=AblationCondition.FULL_ONTOLOGY_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    assert record.relation_gold_target_count == 1
    assert record.relation_index_covered_target_count == 0
    assert record.uncovered_relation_targets == (relation_type,)
    assert record.relation_index_coverage == 0.0
    assert not record.retrieval_runtime_failed


def test_uncovered_target_raw_metric_is_zero_and_covered_metric_is_null(retriever):
    record = evaluate_sample(
        uncovered_test_entity_sample(),
        condition=AblationCondition.FULL_ONTOLOGY_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    assert record.entity_hit_at_k == {"1": False, "3": False, "5": False}
    assert record.entity_mrr == 0.0
    assert record.entity_covered_target_hit_at_k == {
        "1": None,
        "3": None,
        "5": None,
    }
    assert record.entity_covered_target_mrr is None


def test_negated_relation_remains_gold_target():
    _, relations = extract_gold_targets(sample(negated=True).gold_graph)
    assert "HAS_SYMPTOM" in relations


def test_empty_gold_targets_are_rejected():
    with pytest.raises(R3RetrievalEvaluationError, match="no retrieval targets"):
        extract_gold_targets(GraphIR())


def test_grouped_metrics_cover_difficulty_shift_source_and_condition(retriever):
    hard = evaluate_sample(
        sample(),
        condition=AblationCondition.FULL_ONTOLOGY_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    ood = evaluate_sample(
        sample(dataset="r3_ood_evaluation_v1"),
        condition=AblationCondition.NO_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    ood = ood.model_copy(update={"sample_id": "ood-1"})
    report = aggregate_metrics([hard, ood])
    assert "clean" in report.per_difficulty
    assert "clinical_note" in report.per_shift
    assert set(report.per_source) == {"r3_hard_dataset_v1", "r3_ood_evaluation_v1"}
    assert set(report.per_condition) == {
        "full_ontology_retrieval",
        "no_retrieval",
    }
    assert report.overall.sample_count == 2


def test_retrieval_failures_are_tracked(retriever, monkeypatch):
    monkeypatch.setattr(
        retriever.embedder,
        "encode",
        lambda _texts: (_ for _ in ()).throw(RuntimeError("provider failed")),
    )
    record = evaluate_sample(
        sample(),
        condition=AblationCondition.ENTITY_ONLY_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    assert record.retrieval_runtime_failed
    assert record.runtime_failure_reason


def test_covered_and_raw_aggregate_denominators_differ(retriever):
    covered = evaluate_sample(
        sample(),
        condition=AblationCondition.FULL_ONTOLOGY_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    uncovered = evaluate_sample(
        uncovered_test_entity_sample(),
        condition=AblationCondition.FULL_ONTOLOGY_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    report = aggregate_metrics([covered, uncovered]).overall
    assert report.sample_count == 2
    assert report.entity_covered_sample_count == 1
    assert report.entity_target_coverage.total_gold_targets == 4
    assert report.entity_target_coverage.covered_gold_targets == 3
    assert report.entity_target_coverage.uncovered_gold_targets == 1
    assert report.entity_target_coverage.coverage_rate == 0.75
    assert report.entity_covered_target_mrr == covered.entity_covered_target_mrr


def test_aggregate_contains_grouped_index_coverage(retriever):
    record = evaluate_sample(
        r3_gap_sample("UNDERWENT_TEST"),
        condition=AblationCondition.NO_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    report = aggregate_metrics([record])
    assert report.overall.relation_target_coverage.uncovered_gold_targets == 1
    assert report.per_source["r3_hard_dataset_v1"].relation_target_coverage.coverage_rate == 0.0
    assert report.per_split["train"].relation_target_coverage.covered_gold_targets == 0
    assert report.per_condition["no_retrieval"].relation_target_coverage.total_gold_targets == 1
    assert report.per_difficulty["clean"].relation_target_coverage.uncovered_gold_targets == 1


def test_duplicate_results_are_rejected(no_retrieval_record, tmp_path):
    path = tmp_path / "duplicate.jsonl"
    path.write_bytes(serialize_evaluation_records([no_retrieval_record, no_retrieval_record]))
    with pytest.raises(R3RetrievalEvaluationError, match="Duplicate"):
        load_validate_results([path])


def test_malformed_result_is_rejected(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"sample_id": 3}\n', encoding="utf-8")
    with pytest.raises(R3RetrievalEvaluationError, match="Malformed"):
        load_validate_results([path])


def test_metric_ranges_and_k_are_validated(no_retrieval_record):
    payload = no_retrieval_record.model_dump(mode="json")
    payload["entity_mrr"] = 2
    with pytest.raises(ValidationError):
        type(no_retrieval_record).model_validate(payload)
    payload = no_retrieval_record.model_dump(mode="json")
    payload["entity_hit_at_k"] = {"1": False}
    with pytest.raises(ValidationError, match="ordered keys"):
        type(no_retrieval_record).model_validate(payload)


def test_malformed_candidate_ranks_are_rejected(no_retrieval_record):
    candidate = RetrievedCandidate(name="Patient", kind="entity", rank=2, provenance="test")
    record = no_retrieval_record.model_copy(update={"retrieved_entities": (candidate,)})
    path_records = [record]
    from medtext2kg.retrieval.r3_retrieval_eval import validate_evaluation_records

    with pytest.raises(R3RetrievalEvaluationError, match="ranks"):
        validate_evaluation_records(path_records)


def test_unknown_condition_is_rejected(retriever):
    with pytest.raises(R3RetrievalAblationError, match="Unknown"):
        retrieve_for_condition(retriever, sample().text, "unknown")  # type: ignore[arg-type]


@pytest.mark.parametrize("split", ["train", "validation"])
def test_train_and_validation_are_accepted(split):
    authorize_evaluation_split(split)


def test_test_split_is_rejected_without_bypass():
    with pytest.raises(R3RetrievalSealedTestError, match="no test bypass"):
        authorize_evaluation_split("test")


def test_test_rejected_before_config_or_input_access(monkeypatch, tmp_path):
    touched = False

    def forbidden(*_args, **_kwargs):
        nonlocal touched
        touched = True
        raise AssertionError("file access occurred")

    monkeypatch.setattr("scripts.evaluate_r3_retrieval.load_r3_retrieval_config", forbidden)
    result = evaluate_cli_main(
        [
            "--input",
            str(tmp_path / "test.jsonl"),
            "--split",
            "test",
            "--source-dataset",
            "r3_hard_dataset_v1",
            "--condition",
            "no_retrieval",
            "--output",
            str(tmp_path / "out"),
            "--manifest-output",
            str(tmp_path / "manifest"),
        ]
    )
    assert result == 1
    assert not touched


@pytest.mark.artifact
def test_frozen_source_hashes_are_supported(config):
    root = Path(__file__).resolve().parents[1]
    for key, expected in config.source_dataset_policy.frozen_artifact_sha256.items():
        dataset, split = key.split("/")
        assert sha256_file(root / "data" / "processed" / dataset / f"{split}.jsonl") == expected


@pytest.mark.artifact
def test_frozen_index_identity_is_checked(config):
    root = Path(__file__).resolve().parents[1]
    index_dir = root / config.retrieval_index_policy.directory
    before = {
        name: sha256_file(index_dir / name) for name in config.retrieval_index_policy.file_sha256
    }
    assert verify_index_identity(index_dir, config.retrieval_index_policy) == INDEX_BUNDLE_SHA256
    after = {
        name: sha256_file(index_dir / name) for name in config.retrieval_index_policy.file_sha256
    }
    assert after == before


@pytest.mark.artifact
def test_index_identity_fails_closed_on_changed_file(config, tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = root / config.retrieval_index_policy.directory
    for name in config.retrieval_index_policy.file_sha256:
        (tmp_path / name).write_bytes((source / name).read_bytes())
    (tmp_path / "entities.json").write_text("changed", encoding="utf-8")
    with pytest.raises(R3RetrievalAblationError, match="hash mismatch"):
        verify_index_identity(tmp_path, config.retrieval_index_policy)


def test_evaluation_manifest_is_deterministic(config, retriever):
    source_hash = config.source_dataset_policy.frozen_artifact_sha256["r3_hard_dataset_v1/train"]
    kwargs = dict(
        condition=AblationCondition.NO_RETRIEVAL,
        retriever=retriever,
        config=config,
        source_artifact_sha256=source_hash,
        config_sha256="a" * 64,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    first = evaluate_samples([sample()], **kwargs)
    second = evaluate_samples([sample()], **kwargs)
    assert first.output_bytes == second.output_bytes
    assert first.manifest == second.manifest
    assert first.manifest.index_entity_vocabulary == ("Disease", "Drug", "Patient", "Symptom")
    assert first.manifest.index_relation_vocabulary == (
        "HAS_DISEASE",
        "HAS_SYMPTOM",
        "TAKES",
        "TREATS",
    )
    assert first.manifest.index_entity_target_coverage_count == 3
    assert first.manifest.index_relation_target_coverage_count == 2


def test_manifest_records_uncovered_index_targets(config, retriever):
    result = evaluate_samples(
        [uncovered_test_entity_sample(), r3_gap_sample("UNDERWENT_TEST")],
        condition=AblationCondition.FULL_ONTOLOGY_RETRIEVAL,
        retriever=retriever,
        config=config,
        source_artifact_sha256=config.source_dataset_policy.frozen_artifact_sha256[
            "r3_hard_dataset_v1/train"
        ],
        config_sha256="a" * 64,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    assert result.manifest.index_uncovered_entity_target_count == 2
    assert result.manifest.index_uncovered_relation_target_count == 1
    assert result.manifest.retrieval_runtime_failure_count == 0


def test_source_identity_mismatch_fails_closed(config, retriever):
    with pytest.raises(R3RetrievalEvaluationError, match="identity mismatch"):
        evaluate_samples(
            [sample()],
            condition=AblationCondition.NO_RETRIEVAL,
            retriever=retriever,
            config=config,
            source_artifact_sha256="0" * 64,
            config_sha256="a" * 64,
            index_bundle_sha256=INDEX_BUNDLE_SHA256,
        )


def test_aggregate_output_is_deterministic(no_retrieval_record):
    first = aggregate_metrics([no_retrieval_record])
    second = aggregate_metrics([no_retrieval_record])
    assert canonical_json_bytes(first) == canonical_json_bytes(second)


def test_r3_04_and_r3_03_records_share_evaluation_contract(retriever):
    hard = evaluate_sample(
        sample(),
        condition=AblationCondition.NO_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    ood = evaluate_sample(
        sample(dataset="r3_ood_evaluation_v1"),
        condition=AblationCondition.NO_RETRIEVAL,
        retriever=retriever,
        index_bundle_sha256=INDEX_BUNDLE_SHA256,
    )
    assert hard.difficulty_tags == ("clean",)
    assert ood.shift_type == "clinical_note"
    assert hard.gold_relation_types == ood.gold_relation_types
