"""Synthetic-only tests for deterministic R3-03 hard-dataset construction."""

import hashlib
import json

import pytest
from pydantic import ValidationError

import medtext2kg.benchmark.dataset_builder as builder_module
from medtext2kg.benchmark.dataset_builder import (
    R3DatasetBuildError,
    R3SealedTestAccessError,
    authorize_source_split,
    build_r3_hard_dataset,
    deterministic_sample_id,
    sha256_bytes,
    write_r3_build_outputs,
)
from medtext2kg.benchmark.dataset_models import (
    BENCHMARK_ID,
    DEFAULT_R3_DATASET_CONFIG_PATH,
    R3_DATASET_ID,
    R3_DATASET_SCHEMA_VERSION,
    R3_DATASET_SEED,
    R3DatasetRecord,
    R3HardDatasetConfig,
    canonical_json_bytes,
    load_r3_dataset_config,
)
from medtext2kg.benchmark.difficulty import DifficultyTag, SemanticPreservation
from medtext2kg.benchmark.leakage import (
    audit_json_bytes,
    audit_r3_records,
    load_and_audit_r3_dataset,
)
from medtext2kg.benchmark.perturbations import (
    OPERATOR_VERSIONS,
    PerturbationNotApplicable,
    PerturbationResult,
    apply_perturbation,
)
from medtext2kg.benchmark.taxonomy import load_benchmark_specification
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.ontology.r3_schema import R3_ONTOLOGY_ID, load_r3_ontology
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.validation.ontology_validator import OntologyValidator
from scripts.build_r3_hard_dataset import main as build_cli_main


def synthetic_parent(sample_id="parent-1", *, split="train"):
    entities = [
        MedicalEntity(id="p1", type="Patient", properties={"patient_id": "P001"}),
        MedicalEntity(
            id="d1",
            type="Disease",
            surface_form="pneumonia",
            canonical_name="Pneumonia",
            properties={"name": "Pneumonia"},
        ),
        MedicalEntity(
            id="s1",
            type="Symptom",
            surface_form="cough",
            canonical_name="Cough",
            properties={"name": "Cough"},
        ),
        MedicalEntity(
            id="s2",
            type="Symptom",
            surface_form="shortness of breath",
            canonical_name="Shortness of breath",
            properties={"name": "Shortness of breath"},
        ),
        MedicalEntity(
            id="drug1",
            type="Drug",
            surface_form="amlodipine",
            canonical_name="Amlodipine",
            properties={"name": "Amlodipine"},
        ),
        MedicalEntity(
            id="test1",
            type="Test",
            surface_form="chest X-ray",
            canonical_name="Chest X-ray",
            properties={"name": "Chest X-ray"},
        ),
    ]
    relations = [
        MedicalRelation(id="r1", source="p1", relation="HAS_DISEASE", target="d1"),
        MedicalRelation(id="r2", source="p1", relation="HAS_SYMPTOM", target="s1"),
        MedicalRelation(id="r3", source="p1", relation="HAS_SYMPTOM", target="s2"),
        MedicalRelation(id="r4", source="p1", relation="TAKES", target="drug1"),
        MedicalRelation(id="r5", source="drug1", relation="TREATS", target="d1"),
        MedicalRelation(id="r6", source="p1", relation="UNDERWENT_TEST", target="test1"),
        MedicalRelation(id="r7", source="test1", relation="INDICATES", target="d1"),
    ]
    return DatasetSample(
        id=sample_id,
        source="synthetic-r3-fixture-v1",
        text=(
            "The patient has pneumonia and reports cough and shortness of breath. "
            "The patient takes amlodipine. Amlodipine treats pneumonia. "
            "The patient underwent chest X-ray. Chest X-ray indicates pneumonia."
        ),
        source_metadata={"fixture": True},
        gold_graph=GraphIR(
            document_id=sample_id,
            entities=entities,
            relations=relations,
        ),
        split=split,
    )


@pytest.fixture
def config():
    return load_r3_dataset_config(DEFAULT_R3_DATASET_CONFIG_PATH)


@pytest.fixture
def validator():
    return OntologyValidator(load_r3_ontology())


@pytest.fixture
def build_result(config, validator):
    return build_r3_hard_dataset(
        [synthetic_parent()],
        split="train",
        config=config,
        validator=validator,
    )


def record_for_tag(build_result, tag):
    return next(record for record in build_result.records if record.perturbation_type == tag)


def updated_record(record, **updates):
    payload = record.model_dump(mode="json")
    payload.update(updates)
    return R3DatasetRecord.model_validate(payload)


def test_dataset_identity(config):
    assert config.dataset_id == R3_DATASET_ID == "r3_hard_dataset_v1"
    assert config.schema_version == R3_DATASET_SCHEMA_VERSION == 1
    assert config.seed == R3_DATASET_SEED == 42


def test_benchmark_identity(config):
    assert config.benchmark_id == BENCHMARK_ID == "r3_hard_benchmark_v1"


def test_ontology_identity(config):
    assert config.ontology_id == R3_ONTOLOGY_ID == "r3_ontology_v1"


def test_deterministic_sample_id():
    expected = "r3:source-17:typo:000"
    assert deterministic_sample_id("source-17", DifficultyTag.TYPO) == expected
    assert deterministic_sample_id("source-17", DifficultyTag.TYPO) == expected


def test_output_order_is_deterministic(build_result):
    sample_ids = [record.sample_id for record in build_result.records]
    assert sample_ids == sorted(sample_ids)
    assert len(sample_ids) == 13


def test_repeated_generation_is_byte_identical(config, validator):
    first = build_r3_hard_dataset(
        [synthetic_parent()], split="train", config=config, validator=validator
    )
    second = build_r3_hard_dataset(
        [synthetic_parent()], split="train", config=config, validator=validator
    )
    assert first.output_bytes == second.output_bytes
    assert first.manifest == second.manifest
    assert first.audit == second.audit


def test_clean_operator_retains_source(build_result):
    record = record_for_tag(build_result, DifficultyTag.CLEAN)
    parent = synthetic_parent()
    assert record.text == parent.text
    assert record.gold_graph == parent.gold_graph


def test_typo_operator_uses_one_controlled_readable_change(build_result):
    record = record_for_tag(build_result, DifficultyTag.TYPO)
    assert "pnemonia" in record.text
    assert "allowlisted_typo:pneumonia->pnemonia" in record.provenance.transformations


def test_abbreviation_operator_uses_allowlist(build_result):
    record = record_for_tag(build_result, DifficultyTag.ABBREVIATION)
    assert "SOB" in record.text
    assert "shortness of breath" not in record.text.casefold()


def test_paraphrase_operator_is_rule_based(build_result):
    record = record_for_tag(build_result, DifficultyTag.PARAPHRASED)
    assert "the patient's record documents" in record.text.casefold()
    assert record.provenance.operator_version == "r3_paraphrase_rules_v1"


def test_irrelevant_context_does_not_change_gold(build_result):
    record = record_for_tag(build_result, DifficultyTag.IRRELEVANT_CONTEXT)
    assert record.text.startswith("The patient works as a teacher.")
    assert record.gold_graph == synthetic_parent().gold_graph


def test_long_context_does_not_change_gold(build_result):
    record = record_for_tag(build_result, DifficultyTag.LONG_CONTEXT)
    assert "Administrative details" in record.text
    assert record.gold_graph == synthetic_parent().gold_graph


def test_negation_changes_gold_relation(build_result):
    record = record_for_tag(build_result, DifficultyTag.NEGATION)
    assert any(relation.negated for relation in record.gold_graph.relations)
    assert "does not have" in record.text or "denies" in record.text
    assert record.gold_graph != synthetic_parent().gold_graph


def test_uncertainty_removes_confirmed_patient_disease(build_result):
    record = record_for_tag(build_result, DifficultyTag.UNCERTAINTY)
    assert "not confirmed" in record.text
    assert not any(
        relation.relation == "HAS_DISEASE" and not relation.negated
        for relation in record.gold_graph.relations
    )


def test_historical_context_removes_current_patient_disease(build_result):
    record = record_for_tag(build_result, DifficultyTag.HISTORICAL_CONTEXT)
    assert "five years ago" in record.text
    assert not any(
        relation.relation == "HAS_DISEASE" and not relation.negated
        for relation in record.gold_graph.relations
    )


def test_multi_symptom_text_and_gold_agree(build_result):
    record = record_for_tag(build_result, DifficultyTag.MULTI_SYMPTOM)
    parent_count = sum(
        entity.type == "Symptom" for entity in synthetic_parent().gold_graph.entities
    )
    symptoms = [entity for entity in record.gold_graph.entities if entity.type == "Symptom"]
    assert len(symptoms) == parent_count + 1
    assert any(entity.canonical_name in record.text for entity in symptoms)


def test_multi_disease_text_and_gold_agree(build_result):
    record = record_for_tag(build_result, DifficultyTag.MULTI_DISEASE)
    parent_count = sum(
        entity.type == "Disease" for entity in synthetic_parent().gold_graph.entities
    )
    diseases = [entity for entity in record.gold_graph.entities if entity.type == "Disease"]
    assert len(diseases) == parent_count + 1
    assert "Hypertension" in record.text


def test_conflicting_information_uses_final_state_adjudication(build_result):
    record = record_for_tag(build_result, DifficultyTag.CONFLICTING_INFORMATION)
    entity_by_id = {entity.id: entity for entity in record.gold_graph.entities}
    current_diseases = [
        entity_by_id[relation.target].canonical_name
        for relation in record.gold_graph.relations
        if relation.relation == "HAS_DISEASE" and not relation.negated
    ]
    assert "Initially Pneumonia was suspected" in record.text
    assert current_diseases == ["Hypertension"]


def test_implicit_relation_remains_text_supported(build_result):
    record = record_for_tag(build_result, DifficultyTag.IMPLICIT_RELATION)
    assert "chart documents Pneumonia" in record.text
    assert any(relation.relation == "HAS_DISEASE" for relation in record.gold_graph.relations)
    assert record.provenance.gold_strategy == "transformed"


@pytest.mark.parametrize(
    "tag",
    [
        DifficultyTag.CLEAN,
        DifficultyTag.PARAPHRASED,
        DifficultyTag.TYPO,
        DifficultyTag.ABBREVIATION,
        DifficultyTag.IRRELEVANT_CONTEXT,
        DifficultyTag.LONG_CONTEXT,
    ],
)
def test_meaning_preserving_operators_retain_gold(build_result, tag):
    record = record_for_tag(build_result, tag)
    assert record.semantic_preservation == SemanticPreservation.PRESERVED
    assert record.provenance.gold_strategy == "reused"
    assert record.gold_graph == synthetic_parent().gold_graph


def test_meaning_altering_operator_cannot_blindly_inherit_gold(config, validator, monkeypatch):
    parent = synthetic_parent()

    def unsafe_operator(_sample, _tag, *, seed, generated_sample_id):
        return PerturbationResult(
            text="Unsafe unchanged semantics",
            gold_graph=parent.gold_graph.model_copy(deep=True),
            transformations=(f"unsafe:{seed}:{generated_sample_id}",),
        )

    monkeypatch.setattr(builder_module, "apply_perturbation", unsafe_operator)
    with pytest.raises(R3DatasetBuildError, match="blindly inherited Gold"):
        build_r3_hard_dataset([parent], split="train", config=config, validator=validator)


def test_ood_operator_contract_fails_closed():
    with pytest.raises(PerturbationNotApplicable, match="R3-04"):
        apply_perturbation(
            synthetic_parent(),
            DifficultyTag.OOD_TERMINOLOGY,
            seed=42,
            generated_sample_id="r3:parent:ood:000",
        )


def test_unknown_difficulty_tag_is_rejected(config):
    payload = config.model_dump(mode="json")
    payload["difficulty_mix"]["enabled_tags"][0] = "unknown"
    with pytest.raises(ValidationError):
        R3HardDatasetConfig.model_validate(payload)


def test_duplicate_source_sample_id_is_rejected(config, validator):
    with pytest.raises(R3DatasetBuildError, match="source sample IDs"):
        build_r3_hard_dataset(
            [synthetic_parent(), synthetic_parent()],
            split="train",
            config=config,
            validator=validator,
        )


def test_duplicate_generated_sample_id_is_audit_error(build_result, validator):
    records = [build_result.records[0], build_result.records[0]]
    report = audit_r3_records(records, validator)
    assert report.valid is False
    assert report.duplicate_sample_ids == 1


def test_duplicate_normalized_text_across_splits_is_detected(build_result, validator):
    first = build_result.records[0]
    second = updated_record(
        first,
        sample_id="different-id",
        split="validation",
        semantic_group_id="different-group",
        semantic_template_id="different-template",
        parent_sample_id="different-parent",
        source_sample_id="different-source",
    )
    report = audit_r3_records([first, second], validator)
    assert report.duplicate_text_cross_split_count == 1


def test_semantic_group_cross_split_is_detected(build_result, validator):
    first = build_result.records[0]
    second = updated_record(
        build_result.records[1],
        sample_id="validation-record",
        split="validation",
        semantic_template_id="different-template",
        parent_sample_id="different-parent",
        source_sample_id="different-source",
    )
    report = audit_r3_records([first, second], validator)
    assert report.semantic_group_leakage_count == 1


def test_semantic_template_cross_split_is_detected(build_result, validator):
    first = build_result.records[0]
    second = updated_record(
        build_result.records[1],
        sample_id="validation-record",
        split="validation",
        semantic_group_id="different-group",
        parent_sample_id="different-parent",
        source_sample_id="different-source",
    )
    report = audit_r3_records([first, second], validator)
    assert report.semantic_template_leakage_count == 1


def test_parent_lineage_cross_split_is_detected(build_result, validator):
    first = build_result.records[0]
    second = updated_record(
        build_result.records[1],
        sample_id="validation-record",
        split="validation",
        semantic_group_id="different-group",
        semantic_template_id="different-template",
    )
    report = audit_r3_records([first, second], validator)
    assert report.parent_lineage_leakage_count == 1


def test_ontology_invalid_gold_is_rejected_by_audit(build_result, validator):
    record = build_result.records[0]
    graph_payload = record.gold_graph.model_dump(mode="json")
    graph_payload["entities"][0]["type"] = "UnsupportedType"
    invalid = updated_record(record, gold_graph=graph_payload)
    report = audit_r3_records([invalid], validator)
    assert report.valid is False
    assert report.gold_graph_valid_count == 0
    assert any(issue.code == "ONTOLOGY_INVALID_GOLD" for issue in report.issues)


def test_model_visible_input_remains_text_only(build_result):
    record = build_result.records[0]
    assert record.model_input().model_dump() == {"text": record.text}
    assert "gold_graph" not in record.model_input().model_dump()


def test_test_split_is_denied_by_default():
    with pytest.raises(R3SealedTestAccessError, match="sealed"):
        authorize_source_split("test")


def test_test_guard_triggers_before_input_file_read(tmp_path, capsys):
    missing_test = tmp_path / "sealed-test.jsonl"
    exit_code = build_cli_main(
        [
            "--input",
            str(missing_test),
            "--split",
            "test",
            "--output",
            str(tmp_path / "out.jsonl"),
            "--manifest-output",
            str(tmp_path / "manifest.json"),
            "--audit-output",
            str(tmp_path / "audit.json"),
        ]
    )
    assert exit_code == 1
    assert "sealed" in capsys.readouterr().err
    assert not missing_test.exists()


def test_atomic_outputs_and_no_overwrite_default(build_result, tmp_path):
    output = tmp_path / "dataset.jsonl"
    manifest = tmp_path / "manifest.json"
    audit = tmp_path / "audit.json"
    write_r3_build_outputs(
        build_result,
        output_path=output,
        manifest_path=manifest,
        audit_path=audit,
    )
    assert output.read_bytes() == build_result.output_bytes
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_r3_build_outputs(
            build_result,
            output_path=output,
            manifest_path=manifest,
            audit_path=audit,
        )
    assert not list(tmp_path.glob("*.tmp"))


def test_manifest_hashes_are_deterministic_and_correct(build_result):
    manifest = build_result.manifest
    expected_ids = "\n".join(record.sample_id for record in build_result.records).encode()
    assert manifest.output_sha256 == sha256_bytes(build_result.output_bytes)
    assert manifest.ordered_sample_ids_sha256 == hashlib.sha256(expected_ids).hexdigest()
    assert manifest.generation_failure_count == 0


def test_audit_json_is_deterministic(build_result):
    first = audit_json_bytes(build_result.audit)
    second = audit_json_bytes(build_result.audit)
    assert first == second
    assert json.loads(first)["valid"] is True


def test_unknown_tag_and_malformed_record_are_reported(build_result, validator, tmp_path):
    payload = build_result.records[0].model_dump(mode="json")
    payload["difficulty_tags"] = ["unknown_tag"]
    path = tmp_path / "malformed.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    report = load_and_audit_r3_dataset(path, validator)
    assert report.malformed_record_count == 1
    assert report.unknown_difficulty_tag_count == 1
    assert report.valid is False


def test_source_split_is_inherited_and_mismatch_rejected(config, validator):
    result = build_r3_hard_dataset(
        [synthetic_parent(split="validation")],
        split="validation",
        config=config,
        validator=validator,
    )
    assert {record.split for record in result.records} == {"validation"}
    with pytest.raises(R3DatasetBuildError, match="belongs to"):
        build_r3_hard_dataset(
            [synthetic_parent(split="validation")],
            split="train",
            config=config,
            validator=validator,
        )


def test_all_operator_versions_match_config(config):
    assert config.operator_versions == dict(OPERATOR_VERSIONS)
    assert config.difficulty_mix.ood_terminology_generation_enabled is False


def test_r3_01_taxonomy_compatibility(config):
    benchmark = load_benchmark_specification()
    assert config.benchmark_id == benchmark.benchmark_id
    assert set(config.difficulty_mix.enabled_tags) < set(benchmark.required_difficulty_tags)
    assert DifficultyTag.OOD_TERMINOLOGY not in config.difficulty_mix.enabled_tags


def test_r3_02_ontology_compatibility(build_result, validator):
    assert load_r3_ontology().ontology_id == R3_ONTOLOGY_ID
    assert all(validator.validate(record.gold_graph).is_valid for record in build_result.records)


def test_release_2_default_ontology_still_validates_legacy_graph():
    graph = GraphIR(
        entities=[
            MedicalEntity(id="p", type="Patient", properties={"patient_id": "P001"}),
            MedicalEntity(id="d", type="Disease", properties={"name": "Hypertension"}),
        ],
        relations=[MedicalRelation(source="p", relation="HAS_DISEASE", target="d")],
    )
    assert OntologyValidator(load_ontology()).validate(graph).is_valid is True


def test_config_canonical_json_is_stable(config):
    assert canonical_json_bytes(config) == canonical_json_bytes(config)
