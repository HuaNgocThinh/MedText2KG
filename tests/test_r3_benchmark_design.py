"""Synthetic-only tests for the R3-01 hard-benchmark design contracts."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from medtext2kg.benchmark import (
    BENCHMARK_ID,
    BENCHMARK_SCHEMA_VERSION,
    BENCHMARK_SEED,
    CANONICAL_DIFFICULTY_TAGS,
    DIFFICULTY_TAG_DEFINITIONS,
    DIFFICULTY_TAXONOMY_VERSION,
    BenchmarkDifficultyProfile,
    BenchmarkLeakageError,
    BenchmarkModelInput,
    BenchmarkProvenance,
    BenchmarkSampleMetadata,
    BenchmarkSplitAssignment,
    DifficultyGroup,
    DifficultyTag,
    SemanticEffect,
    SemanticPreservation,
    build_benchmark_model_input,
    fingerprint_benchmark_text,
    load_benchmark_specification,
    validate_split_assignments,
)

CONFIG_PATH = Path("configs/benchmarks/r3_hard_benchmark_v1.yaml")


@pytest.fixture
def specification():
    return load_benchmark_specification(CONFIG_PATH)


def profile(tags, semantic_preservation):
    return BenchmarkDifficultyProfile(
        difficulty_tags=tags,
        semantic_preservation=semantic_preservation,
    )


def metadata_payload(**updates):
    payload = {
        "benchmark_id": BENCHMARK_ID,
        "difficulty_tags": ["typo", "abbreviation"],
        "semantic_preservation": "preserved",
        "source_sample_id": "source-1",
        "parent_sample_id": "parent-1",
        "perturbation_type": "typo",
        "perturbation_seed": 42,
        "provenance": {
            "source": "synthetic-fixture",
            "source_version": "v1",
            "generator_version": "r3-01-test",
        },
    }
    payload.update(updates)
    return payload


def assignment(
    sample_id,
    split,
    text,
    *,
    group=None,
    template=None,
    source=None,
    parent=None,
):
    return BenchmarkSplitAssignment(
        sample_id=sample_id,
        split=split,
        exact_text_sha256=fingerprint_benchmark_text(text),
        semantic_group_id=group or f"group-{sample_id}",
        semantic_template_id=template or f"template-{sample_id}",
        source_sample_id=source,
        parent_sample_id=parent,
    )


def test_benchmark_id_is_frozen():
    assert BENCHMARK_ID == "r3_hard_benchmark_v1"


def test_schema_version_is_frozen():
    assert BENCHMARK_SCHEMA_VERSION == 1


def test_taxonomy_version_is_frozen():
    assert DIFFICULTY_TAXONOMY_VERSION == "r3_difficulty_v1"


def test_seed_is_frozen():
    assert BENCHMARK_SEED == 42


def test_all_required_canonical_tags_exist():
    assert tuple(tag.value for tag in CANONICAL_DIFFICULTY_TAGS) == (
        "clean",
        "paraphrased",
        "typo",
        "abbreviation",
        "negation",
        "uncertainty",
        "irrelevant_context",
        "long_context",
        "multi_symptom",
        "multi_disease",
        "historical_context",
        "conflicting_information",
        "implicit_relation",
        "ood_terminology",
    )


def test_taxonomy_ids_are_unique():
    ids = [definition.id for definition in DIFFICULTY_TAG_DEFINITIONS]
    assert len(ids) == len(set(ids))


def test_taxonomy_has_expected_groups():
    assert {definition.group for definition in DIFFICULTY_TAG_DEFINITIONS} == set(DifficultyGroup)


def test_every_taxonomy_definition_is_documented_and_constrained():
    assert all(definition.description for definition in DIFFICULTY_TAG_DEFINITIONS)
    assert all(definition.example_pattern for definition in DIFFICULTY_TAG_DEFINITIONS)
    assert all(definition.validation_constraints for definition in DIFFICULTY_TAG_DEFINITIONS)


def test_unknown_tag_is_rejected():
    with pytest.raises(ValidationError, match="unknown difficulty tag"):
        profile(["not_a_tag"], "preserved")


def test_duplicate_sample_tags_are_rejected():
    with pytest.raises(ValidationError, match="duplicate difficulty tags"):
        profile(["typo", "abbreviation", "typo"], "preserved")


def test_clean_cannot_coexist_with_non_clean_tag():
    with pytest.raises(ValidationError, match="clean cannot coexist"):
        profile(["clean", "typo"], "preserved")


def test_empty_tag_collection_is_rejected():
    with pytest.raises(ValidationError, match="at least one difficulty tag"):
        profile([], "preserved")


def test_tags_are_serialized_in_deterministic_canonical_order():
    value = profile(["abbreviation", "typo", "paraphrased"], "preserved")
    assert value.difficulty_tags == (
        DifficultyTag.PARAPHRASED,
        DifficultyTag.TYPO,
        DifficultyTag.ABBREVIATION,
    )
    assert '"difficulty_tags":["paraphrased","typo","abbreviation"]' in (value.model_dump_json())


def test_meaning_preserving_and_altering_tags_are_distinguishable():
    effects = {
        definition.id: definition.semantic_effect for definition in DIFFICULTY_TAG_DEFINITIONS
    }
    assert effects[DifficultyTag.TYPO] == SemanticEffect.MEANING_PRESERVING
    assert effects[DifficultyTag.NEGATION] == SemanticEffect.MEANING_ALTERING


@pytest.mark.parametrize(
    "tag",
    [
        DifficultyTag.CONFLICTING_INFORMATION,
        DifficultyTag.NEGATION,
        DifficultyTag.UNCERTAINTY,
        DifficultyTag.HISTORICAL_CONTEXT,
    ],
)
def test_clinical_semantic_challenges_are_not_blindly_preserving(tag):
    definition = next(item for item in DIFFICULTY_TAG_DEFINITIONS if item.id == tag)
    assert definition.preserves_core_graph_semantics is False
    assert definition.semantic_effect == SemanticEffect.MEANING_ALTERING


def test_semantic_preservation_mismatch_is_rejected():
    with pytest.raises(ValidationError, match="must be 'altered'"):
        profile(["negation"], "preserved")


def test_benchmark_config_loads_successfully(specification):
    assert specification.benchmark_id == BENCHMARK_ID


def test_config_contains_frozen_schema_taxonomy_and_seed(specification):
    assert specification.schema_version == 1
    assert specification.difficulty_taxonomy_version == DIFFICULTY_TAXONOMY_VERSION
    assert specification.seed == 42


def test_config_requires_every_tag_in_canonical_order(specification):
    assert specification.required_difficulty_tags == CANONICAL_DIFFICULTY_TAGS


def test_semantic_group_isolation_is_enabled(specification):
    assert specification.split_policy.semantic_group_isolation is True


def test_exact_text_cross_split_duplication_is_disabled(specification):
    assert specification.split_policy.duplicate_text_cross_split_allowed is False


def test_parent_sample_cross_split_leakage_is_disabled(specification):
    assert specification.split_policy.parent_sample_cross_split_allowed is False


def test_semantic_template_cross_split_leakage_is_disabled(specification):
    assert specification.leakage_policy.semantic_template_cross_split_allowed is False


def test_trivial_paraphrase_cross_split_leakage_is_disabled(specification):
    assert specification.split_policy.trivial_paraphrase_cross_split_allowed is False


def test_gold_hidden_metadata_and_teacher_targets_are_not_model_visible(specification):
    assert specification.leakage_policy.gold_visible_to_model is False
    assert specification.leakage_policy.hidden_metadata_visible_to_model is False
    assert specification.leakage_policy.teacher_target_visible_to_model is False


def test_test_split_is_sealed(specification):
    assert specification.test_policy.sealed is True
    assert specification.test_policy.inspection_before_final_evaluation_allowed is False


def test_test_derived_model_selection_is_disabled(specification):
    assert specification.test_policy.model_selection_allowed is False


def test_test_derived_hyperparameter_tuning_is_disabled(specification):
    assert specification.test_policy.hyperparameter_tuning_allowed is False


def test_test_derived_prompt_changes_and_output_repair_are_disabled(specification):
    assert specification.test_policy.prompt_modification_allowed is False
    assert specification.test_policy.output_repair_allowed is False


def test_retraining_from_test_observations_is_disabled(specification):
    assert specification.test_policy.retraining_from_test_observations_allowed is False


def test_meaning_altering_gold_regeneration_is_required(specification):
    policy = specification.semantic_preservation_policy
    assert policy.meaning_preserving_may_inherit_gold is True
    assert policy.meaning_altering_requires_gold_regeneration is True


def test_metadata_is_separate_from_model_visible_text():
    metadata = BenchmarkSampleMetadata.model_validate(metadata_payload())
    model_input = build_benchmark_model_input("The patient has hypertension.")

    assert "text" not in BenchmarkSampleMetadata.model_fields
    assert set(BenchmarkModelInput.model_fields) == {"text"}
    assert model_input.model_dump() == {"text": "The patient has hypertension."}
    assert metadata.difficulty_tags


@pytest.mark.parametrize(
    "forbidden_field",
    [
        "gold_graph",
        "hidden_diagnosis",
        "teacher_output",
        "teacher_metadata",
        "semantic_diff",
        "evaluation_label",
        "split",
        "treatment_plan",
        "retrieval_metadata",
    ],
)
def test_sensitive_or_evaluation_fields_cannot_enter_benchmark_metadata(forbidden_field):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        BenchmarkSampleMetadata.model_validate(
            metadata_payload(**{forbidden_field: "synthetic-sentinel"})
        )


def test_benchmark_metadata_cannot_enter_model_input():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        BenchmarkModelInput.model_validate(
            {
                "text": "The patient has hypertension.",
                "difficulty_tags": ["negation"],
                "gold_graph": {"synthetic": "sentinel"},
            }
        )


def test_metadata_json_round_trip_is_deterministic():
    metadata = BenchmarkSampleMetadata.model_validate(metadata_payload())
    encoded = metadata.model_dump_json()
    decoded = BenchmarkSampleMetadata.model_validate_json(encoded)

    assert decoded == metadata
    assert decoded.model_dump_json() == encoded
    assert decoded.difficulty_tags == (DifficultyTag.TYPO, DifficultyTag.ABBREVIATION)


@pytest.mark.parametrize(
    ("tags", "semantic_preservation"),
    [
        (["typo", "abbreviation"], SemanticPreservation.PRESERVED),
        (["long_context", "irrelevant_context"], SemanticPreservation.PRESERVED),
        (["multi_symptom", "negation"], SemanticPreservation.ALTERED),
        (["historical_context", "multi_disease"], SemanticPreservation.ALTERED),
    ],
)
def test_valid_tag_combinations_are_accepted(tags, semantic_preservation):
    value = profile(tags, semantic_preservation)
    assert value.semantic_preservation == semantic_preservation


def test_metadata_perturbation_type_must_be_one_of_its_tags():
    with pytest.raises(ValidationError, match="perturbation_type"):
        BenchmarkSampleMetadata.model_validate(metadata_payload(perturbation_type="negation"))


def test_exact_text_fingerprint_is_deterministic_and_exact():
    text = "The patient has hypertension."
    assert fingerprint_benchmark_text(text) == fingerprint_benchmark_text(text)
    assert fingerprint_benchmark_text(text) != fingerprint_benchmark_text(text + " ")


def test_exact_text_cross_split_leakage_is_rejected(specification):
    records = [
        assignment("a", "train", "same text"),
        assignment("b", "test", "same text"),
    ]
    with pytest.raises(BenchmarkLeakageError, match="exact text"):
        validate_split_assignments(records, specification)


def test_semantic_group_cross_split_leakage_is_rejected(specification):
    records = [
        assignment("a", "train", "first", group="shared-group"),
        assignment("b", "validation", "second", group="shared-group"),
    ]
    with pytest.raises(BenchmarkLeakageError, match="semantic group"):
        validate_split_assignments(records, specification)


def test_semantic_template_cross_split_leakage_is_rejected(specification):
    records = [
        assignment("a", "train", "first", template="shared-template"),
        assignment("b", "test", "second", template="shared-template"),
    ]
    with pytest.raises(BenchmarkLeakageError, match="semantic template"):
        validate_split_assignments(records, specification)


def test_parent_lineage_cross_split_leakage_is_rejected(specification):
    records = [
        assignment("parent-a", "train", "parent"),
        assignment("child-b", "test", "child", parent="parent-a"),
    ]
    with pytest.raises(BenchmarkLeakageError, match="lineage"):
        validate_split_assignments(records, specification)


def test_source_lineage_cross_split_leakage_is_rejected(specification):
    records = [
        assignment("a", "train", "first", source="canonical-1"),
        assignment("b", "validation", "second", source="canonical-1"),
    ]
    with pytest.raises(BenchmarkLeakageError, match="lineage"):
        validate_split_assignments(records, specification)


def test_duplicate_sample_ids_are_rejected(specification):
    records = [
        assignment("duplicate", "train", "first"),
        assignment("duplicate", "train", "second"),
    ]
    with pytest.raises(BenchmarkLeakageError, match="sample IDs"):
        validate_split_assignments(records, specification)


def test_repeated_family_identifiers_are_allowed_within_one_split(specification):
    records = [
        assignment(
            "a",
            "train",
            "same text",
            group="shared-group",
            template="shared-template",
            source="canonical-1",
        ),
        assignment(
            "b",
            "train",
            "same text",
            group="shared-group",
            template="shared-template",
            source="canonical-1",
        ),
    ]
    assert validate_split_assignments(records, specification) == tuple(records)


def test_provenance_is_typed_and_frozen():
    provenance = BenchmarkProvenance(
        source="synthetic-fixture",
        source_version="v1",
        generator_version="r3-01-test",
    )
    with pytest.raises(ValidationError, match="frozen"):
        provenance.source = "changed"
