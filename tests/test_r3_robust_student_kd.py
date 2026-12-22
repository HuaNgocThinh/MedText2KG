"""CPU-only contracts for the R3-06 robust Student mixture and dry-run path."""

import ast
import hashlib
import inspect
import json
import textwrap
from pathlib import Path

import pytest

from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.student import r3_training_data as training_data
from medtext2kg.student.r3_mixture import (
    R3MixtureError,
    _allocate_counts,
    audit_mixture_records,
    load_r3_mixture_config,
)
from medtext2kg.student.r3_training_data import (
    R3TrainingDataError,
    build_frozen_index_context,
    build_model_visible_messages,
    graph_index_coverage,
    sanitize_gold_target,
    target_json,
)
from medtext2kg.student.r3_training_models import (
    R3_FAMILY_NAMES,
    R3_LORA_TARGETS,
    R3_ROBUST_MIXTURE_ID,
    R3RobustMixtureConfig,
    R3ValidationMeasurement,
    R3ValidationPolicy,
    RobustTrainingRecord,
    select_validation_checkpoint,
)
from scripts import train_r3_robust_student
from scripts.train_r3_robust_student import (
    R3TrainingScriptError,
    _check_output_safety,
    load_training_config,
    validate_dry_run,
    validate_parent_identity,
)
from tests.dataset_sample_factory import make_dataset_sample

MIXTURE_CONFIG = Path("configs/student/r3_robust_mixture_v1.yaml")
TEXT_CONFIG = Path("configs/student/r3_robust_text_only_kd_v1.yaml")
ONTOLOGY_CONFIG = Path("configs/student/r3_robust_ontology_aware_kd_v1.yaml")


def test_r3_text_only_training_uses_canonical_preprocessor():
    """Keep the R3 text-only path wired to the canonical R2-08 implementation."""
    from medtext2kg.training.kd_text_only_training import (
        preprocess_student_kd_text_only_records,
    )

    function_tree = ast.parse(
        textwrap.dedent(inspect.getsource(train_r3_robust_student.execute_training))
    )
    imported_modules = {
        node.module for node in ast.walk(function_tree) if isinstance(node, ast.ImportFrom)
    }

    assert (
        preprocess_student_kd_text_only_records.__module__
        == "medtext2kg.training.kd_text_only_training"
    )
    assert "medtext2kg.training.kd_text_only_training" in imported_modules
    assert "medtext2kg.student.kd_text_only_training" not in imported_modules


def graph(sample_id: str = "sample-1") -> GraphIR:
    return make_dataset_sample(sample_id, symptoms=("Cough",), diagnosis="Flu").gold_graph


def record(
    sample_id: str = "sample-1",
    *,
    family: str = "base_clean",
    regime: str = "shared_r3_robust_mixture",
    text: str = "The patient has flu and cough.",
    target: GraphIR | None = None,
) -> RobustTrainingRecord:
    is_ood = family in ("lexical_ood", "domain_shift")
    return RobustTrainingRecord(
        sample_id=sample_id,
        source_sample_id=sample_id,
        source_dataset_id="r3_ood_evaluation_v1" if is_ood else "r3_hard_dataset_v1",
        source_family=family,
        shift_family=family if is_ood else None,
        difficulty_tags=("clean",) if family == "base_clean" else ("typo",),
        text=text,
        gold_graph=target or graph(sample_id),
        training_regime=regime,
        prompt_id="student_kd_text_only_v1"
        if regime != "robust_ontology_aware_kd"
        else "student_kd_v1",
        entity_index_covered_target_count=2,
        relation_index_covered_target_count=2,
    )


def test_identities_and_config_are_explicit():
    config = load_r3_mixture_config(MIXTURE_CONFIG)
    assert config.mixture_id == R3_ROBUST_MIXTURE_ID
    assert config.seed == 42
    assert config.requested_family_ratios.as_dict() == {
        "base_clean": 0.25,
        "hard_noisy": 0.25,
        "lexical_ood": 0.2,
        "domain_shift": 0.3,
    }
    assert set(config.source_hashes) == {
        "r3_hard_dataset_v1/train",
        "r3_ood_evaluation_v1/train",
    }


def test_two_training_configs_share_fair_contract():
    text = load_training_config(TEXT_CONFIG)
    ontology = load_training_config(ONTOLOGY_CONFIG)
    assert text.base_model == ontology.base_model == "Qwen/Qwen3-1.7B"
    assert text.tokenizer == ontology.tokenizer
    assert text.seed == ontology.seed == 42
    assert text.max_sequence_length == ontology.max_sequence_length == 1152
    assert text.lora_r == ontology.lora_r == 16
    assert text.lora_alpha == ontology.lora_alpha == 32
    assert text.lora_dropout == ontology.lora_dropout == 0.05
    assert text.lora_target_modules == ontology.lora_target_modules == R3_LORA_TARGETS
    assert text.learning_rate == ontology.learning_rate == 2e-4
    assert text.per_device_train_batch_size == ontology.per_device_train_batch_size == 2
    assert text.gradient_accumulation_steps == ontology.gradient_accumulation_steps == 8
    assert text.epochs == ontology.epochs == 3
    assert text.mixture_id == ontology.mixture_id == R3_ROBUST_MIXTURE_ID
    assert text.prompt_id != ontology.prompt_id


def test_training_config_rejects_wrong_prompt_or_lora():
    config = load_training_config(TEXT_CONFIG).model_dump()
    config["prompt_id"] = "student_kd_v1"
    with pytest.raises(ValueError, match="prompt_id"):
        load_training_config(TEXT_CONFIG).model_validate(config)
    config = load_training_config(TEXT_CONFIG).model_dump()
    config["lora_target_modules"] = ["q_proj"]
    with pytest.raises(ValueError, match="LoRA"):
        load_training_config(TEXT_CONFIG).model_validate(config)


def test_allocate_counts_is_deterministic_and_matches_requested_smoke_ratio():
    ratios = {"base_clean": 0.25, "hard_noisy": 0.25, "lexical_ood": 0.2, "domain_shift": 0.3}
    capacities = {family: 100 for family in R3_FAMILY_NAMES}
    assert _allocate_counts(20, ratios, capacities) == {
        "base_clean": 5,
        "hard_noisy": 5,
        "lexical_ood": 4,
        "domain_shift": 6,
    }
    assert _allocate_counts(20, ratios, capacities) == _allocate_counts(20, ratios, capacities)


def test_allocate_counts_rejects_capacity_shortfall():
    ratios = {"base_clean": 0.25, "hard_noisy": 0.25, "lexical_ood": 0.2, "domain_shift": 0.3}
    with pytest.raises(R3MixtureError, match="capacities"):
        _allocate_counts(
            20, ratios, {"base_clean": 1, "hard_noisy": 20, "lexical_ood": 20, "domain_shift": 20}
        )


def test_graph_index_coverage_distinguishes_frozen_gaps():
    test_graph = GraphIR(
        entities=[
            MedicalEntity(id="p", type="Patient", properties={"patient_id": "P"}),
            MedicalEntity(id="t", type="Test", properties={"name": "MRI"}),
            MedicalEntity(id="d", type="Disease", properties={"name": "Flu"}),
        ],
        relations=[
            MedicalRelation(source="p", relation="UNDERWENT_TEST", target="t"),
            MedicalRelation(source="t", relation="INDICATES", target="d"),
        ],
    )
    coverage = graph_index_coverage(
        test_graph,
        entity_vocabulary=("Patient", "Disease", "Drug", "Symptom"),
        relation_vocabulary=("HAS_DISEASE", "HAS_SYMPTOM", "TAKES", "TREATS"),
    )
    assert coverage["entity_index_covered_target_count"] == 2
    assert coverage["relation_index_covered_target_count"] == 0
    assert coverage["uncovered_entity_targets"] == ("Test",)
    assert coverage["uncovered_relation_targets"] == ("INDICATES", "UNDERWENT_TEST")


@pytest.mark.artifact
def test_frozen_index_context_reads_actual_vocab():
    context = build_frozen_index_context("data/processed/ontology_index")
    assert [item.name for item in context.entities] == ["Disease", "Drug", "Patient", "Symptom"]
    assert [item.name for item in context.relations] == [
        "HAS_DISEASE",
        "HAS_SYMPTOM",
        "TAKES",
        "TREATS",
    ]


def test_gold_target_is_rebased_and_metadata_removed():
    original = graph("disease_diagnosis:1000")
    sanitized = sanitize_gold_target(original)
    assert sanitized.document_id is None
    assert sanitized.metadata == {}
    assert sanitized.entities[0].id == "patient_1"
    assert all("disease_diagnosis" not in entity.id for entity in sanitized.entities)
    assert all(
        relation.source in {entity.id for entity in sanitized.entities}
        for relation in sanitized.relations
    )
    assert json.loads(target_json(original))["metadata"] == {}


def test_text_only_prompt_excludes_evaluation_metadata():
    item = record(sample_id="secret-sample", text="The patient has flu.")
    rendered = "\n".join(message.content for message in build_model_visible_messages(item))
    assert "secret-sample" not in rendered
    assert "r3_hard_dataset_v1" not in rendered
    assert "base_clean" not in rendered
    assert "difficulty" not in rendered.casefold()
    assert "Ontology schema context" not in rendered


@pytest.mark.artifact
def test_ontology_aware_prompt_contains_schema_but_not_audit_metadata():
    item = record(sample_id="secret-sample", regime="robust_ontology_aware_kd")
    context = build_frozen_index_context("data/processed/ontology_index")
    rendered = "\n".join(
        message.content for message in build_model_visible_messages(item, ontology_context=context)
    )
    assert "Ontology schema context" in rendered
    assert "Patient" in rendered
    assert "secret-sample" not in rendered
    assert "r3_hard_dataset_v1" not in rendered


@pytest.mark.parametrize(
    ("tag", "text"),
    [
        ("negation", "The note discusses negation explicitly."),
        ("uncertainty", "The clinician documents uncertainty about the finding."),
        ("clinical_note", "The clinical note records the current symptom."),
        ("historical_context", "This is historical clinical context from an old note."),
    ],
)
def test_natural_overlap_with_audit_values_is_not_leakage(tag, text):
    item = record(sample_id="natural-overlap", family="hard_noisy", text=text).model_copy(
        update={"difficulty_tags": (tag,)}
    )
    messages = build_model_visible_messages(item)
    assert text in messages[1].content


def test_explicit_serialized_audit_fields_are_still_rejected(monkeypatch):
    item = record(sample_id="secret-sample", text="The patient has flu.")
    original_builder = training_data.build_student_kd_text_only_messages

    def injected_builder(text):
        messages = original_builder(text)
        messages[1] = messages[1].model_copy(
            update={
                "content": (
                    f"{messages[1].content}\n"
                    "sample_id: secret-sample\n"
                    "source_dataset_id: r3_hard_dataset_v1\n"
                    "source_split: train\n"
                    'difficulty_tags: ["negation"]\n'
                    "shift_type: lexical_ood"
                )
            }
        )
        return messages

    monkeypatch.setattr(training_data, "build_student_kd_text_only_messages", injected_builder)
    with pytest.raises(R3TrainingDataError, match="serialized audit metadata"):
        build_model_visible_messages(item)


@pytest.mark.artifact
def test_model_visible_contract_allows_only_text_and_approved_ontology_context():
    item = record(
        sample_id="secret-sample",
        text="The patient reports uncertainty about a historical clinical symptom.",
        family="hard_noisy",
    ).model_copy(update={"difficulty_tags": ("uncertainty",)})
    text_only = build_model_visible_messages(item)
    text_only_rendered = "\n".join(message.content for message in text_only[:2])
    assert item.text in text_only_rendered
    assert "Ontology schema context" not in text_only_rendered
    assert "secret-sample" not in text_only_rendered
    assert "r3_hard_dataset_v1" not in text_only_rendered
    assert "difficulty_tags:" not in text_only_rendered
    context = build_frozen_index_context("data/processed/ontology_index")
    ontology = build_model_visible_messages(
        item.model_copy(
            update={
                "training_regime": "robust_ontology_aware_kd",
                "prompt_id": "student_kd_v1",
            }
        ),
        ontology_context=context,
    )
    ontology_rendered = "\n".join(message.content for message in ontology[:2])
    assert item.text in ontology_rendered
    assert "Ontology schema context" in ontology_rendered
    assert "secret-sample" not in ontology_rendered
    assert "r3_hard_dataset_v1" not in ontology_rendered
    assert "difficulty_tags:" not in ontology_rendered


def test_missing_context_is_required_for_ontology_aware():
    with pytest.raises(ValueError, match="ontology-aware"):
        build_model_visible_messages(record(regime="robust_ontology_aware_kd"))


def test_invalid_graph_is_rejected_by_record_contract():
    payload = record().model_dump(mode="python")
    payload["training_regime"] = "robust_text_only_kd"
    payload["prompt_id"] = "student_kd_v1"
    with pytest.raises(ValueError, match="training_regime"):
        RobustTrainingRecord.model_validate(payload)


def test_audit_detects_duplicate_ids_and_duplicate_exact_lineage():
    duplicate = record("same")
    with pytest.raises(R3MixtureError, match="audit failed"):
        audit_mixture_records(
            [duplicate, duplicate],
            requested_ratios={family: 0.25 for family in R3_FAMILY_NAMES},
        )


def test_audit_allows_distinct_hard_variants_of_same_parent():
    first = record("hard-1", family="hard_noisy", text="Patient has flu.")
    second = record("hard-2", family="hard_noisy", text="Patient has influenza.")
    result = audit_mixture_records(
        [first, second],
        requested_ratios={"base_clean": 0, "hard_noisy": 1, "lexical_ood": 0, "domain_shift": 0},
    )
    assert result["valid"] is True


def test_mixture_config_rejects_validation_hash_identity():
    payload = load_r3_mixture_config(MIXTURE_CONFIG).model_dump()
    payload["source_hashes"]["validation"] = "0" * 64
    with pytest.raises(ValueError, match="exactly"):
        R3RobustMixtureConfig.model_validate(payload)


def test_training_data_record_preserves_gold_graph_and_provenance():
    item = record(family="hard_noisy")
    assert item.gold_graph.entities
    assert item.source_family == "hard_noisy"
    assert item.source_split == "train"
    assert item.training_regime == "shared_r3_robust_mixture"


@pytest.mark.artifact
def test_text_only_and_ontology_aware_share_mixture_hash_in_dry_run(tmp_path):
    text = load_training_config(TEXT_CONFIG)
    ontology = load_training_config(ONTOLOGY_CONFIG)
    smoke_file = tmp_path / "r3_06_smoke.jsonl"
    counts = {"base_clean": 5, "hard_noisy": 5, "lexical_ood": 4, "domain_shift": 6}
    sample_idx = 0
    with smoke_file.open("w", encoding="utf-8") as f:
        for family, count in counts.items():
            for _ in range(count):
                r = record(f"sample-{sample_idx}", family=family)
                f.write(r.model_dump_json() + "\n")
                sample_idx += 1
    text_result = validate_dry_run(
        config=text,
        config_path=TEXT_CONFIG,
        train_data=smoke_file,
        mixture_config_path=MIXTURE_CONFIG,
        output_dir=tmp_path / "text",
        resume=False,
    )
    ontology_result = validate_dry_run(
        config=ontology,
        config_path=ONTOLOGY_CONFIG,
        train_data=smoke_file,
        mixture_config_path=MIXTURE_CONFIG,
        output_dir=tmp_path / "ontology",
        resume=False,
    )
    assert text_result["mixture_sha256"] == ontology_result["mixture_sha256"]
    assert text_result["record_count"] == ontology_result["record_count"] == 20


def test_r3_config_does_not_point_at_r2_checkpoint_paths():
    text = load_training_config(TEXT_CONFIG)
    ontology = load_training_config(ONTOLOGY_CONFIG)
    assert "r2_" not in text.output_dir
    assert "r2_" not in ontology.output_dir


def test_r3_parent_identities_are_the_frozen_r2_final_adapters():
    text = load_training_config(TEXT_CONFIG)
    ontology = load_training_config(ONTOLOGY_CONFIG)
    assert text.parent_model_id == "r2_08_text_only_kd_frozen_adapter"
    assert text.parent_training_id == "r2_08_qwen3_1_7b_text_only_kd_v1"
    assert text.parent_adapter_sha256 == (
        "099041fbd77bc5c42289991f4117483750743e9738f4aacb54b6465159b9117b"
    )
    assert ontology.parent_model_id == "r2_07_ontology_aware_kd_frozen_adapter"
    assert ontology.parent_training_id == "r2_07_qwen3_1_7b_ontology_kd_v1"
    assert ontology.parent_adapter_sha256 == (
        "a0f32bccd240eb1e0ba45087ec19dffaa2ed5e7048bd06d32e4a308d8f136ded"
    )
    assert text.parent_model_id != ontology.parent_model_id


def test_parent_identity_missing_is_allowed_only_for_dry_run(tmp_path):
    config = load_training_config(TEXT_CONFIG)
    missing = tmp_path / "missing-parent"
    dry = validate_parent_identity(
        config.model_copy(
            update={
                "parent": config.parent.model_copy(update={"parent_adapter_path": str(missing)})
            }
        ),
        require_artifact=False,
    )
    assert dry["status"] == "declared_but_not_available_locally"
    with pytest.raises(R3TrainingScriptError, match="required for full training"):
        validate_parent_identity(
            config.model_copy(
                update={
                    "parent": config.parent.model_copy(update={"parent_adapter_path": str(missing)})
                }
            ),
            require_artifact=True,
        )


def test_parent_identity_wrong_sha_fails_closed(tmp_path):
    config = load_training_config(TEXT_CONFIG)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"frozen-parent")
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-1.7B"}), encoding="utf-8"
    )
    wrong = config.model_copy(
        update={
            "parent": config.parent.model_copy(
                update={"parent_adapter_path": str(adapter), "parent_adapter_sha256": "0" * 64}
            )
        }
    )
    with pytest.raises(R3TrainingScriptError, match="SHA-256 mismatch"):
        validate_parent_identity(wrong, require_artifact=False)
    expected = hashlib.sha256(b"frozen-parent").hexdigest()
    verified = wrong.model_copy(
        update={"parent": wrong.parent.model_copy(update={"parent_adapter_sha256": expected})}
    )
    assert validate_parent_identity(verified, require_artifact=True)["status"] == "verified"


def test_parent_identity_cannot_be_relabelled_to_the_other_r2_student():
    config = load_training_config(TEXT_CONFIG)
    payload = config.model_dump(mode="python")
    payload["parent"]["parent_model_id"] = "r2_07_ontology_aware_kd_frozen_adapter"
    with pytest.raises(ValueError, match="frozen parent"):
        type(config).model_validate(payload)


def test_r3_output_cannot_overwrite_r2_artifacts(tmp_path):
    with pytest.raises(R3TrainingScriptError, match="R2 artifact"):
        _check_output_safety(tmp_path / "r2_07", resume=False, identity={})


def test_checkpoint_and_validation_selection_contract_is_explicit():
    text = load_training_config(TEXT_CONFIG)
    ontology = load_training_config(ONTOLOGY_CONFIG)
    assert text.save_steps == ontology.save_steps == 10
    assert text.save_total_limit == ontology.save_total_limit == 3
    assert text.validation_policy == ontology.validation_policy
    assert text.validation_policy.primary_metric == "semantic_exact_match_rate"
    assert text.validation_policy.direction == "maximize"
    assert text.validation_policy.test_split_excluded is True


def test_full_mixture_plan_is_deterministic_and_clean_family_limits_capacity():
    ratios = {"base_clean": 0.25, "hard_noisy": 0.25, "lexical_ood": 0.2, "domain_shift": 0.3}
    capacities = {
        "base_clean": 1588,
        "hard_noisy": 14643,
        "lexical_ood": 5785,
        "domain_shift": 39555,
    }
    planned = _allocate_counts(6352, ratios, capacities)
    assert planned == {
        "base_clean": 1588,
        "hard_noisy": 1588,
        "lexical_ood": 1270,
        "domain_shift": 1906,
    }
    assert planned == _allocate_counts(6352, ratios, capacities)


def test_validation_checkpoint_selection_is_fixed_and_test_excluded():
    policy = R3ValidationPolicy(
        validation_datasets=("validation.jsonl",),
        tie_break_metrics=("ontology_valid_rate", "checkpoint_step"),
    )
    selected = select_validation_checkpoint(
        [
            R3ValidationMeasurement(
                checkpoint_id="checkpoint-20",
                checkpoint_step=20,
                validation_dataset="validation.jsonl",
                semantic_exact_match_rate=0.8,
                ontology_valid_rate=0.99,
            ),
            R3ValidationMeasurement(
                checkpoint_id="checkpoint-10",
                checkpoint_step=10,
                validation_dataset="validation.jsonl",
                semantic_exact_match_rate=0.8,
                ontology_valid_rate=0.99,
            ),
        ],
        policy=policy,
    )
    assert selected.checkpoint_id == "checkpoint-10"
    with pytest.raises(ValueError, match="test data"):
        select_validation_checkpoint(
            [
                R3ValidationMeasurement(
                    checkpoint_id="checkpoint-test",
                    checkpoint_step=1,
                    validation_dataset="test.jsonl",
                    semantic_exact_match_rate=1,
                    ontology_valid_rate=1,
                )
            ],
            policy=R3ValidationPolicy(validation_datasets=("test.jsonl",)),
        )
