"""Synthetic-only tests for R3-04 OOD and domain-shift construction."""

import json

import pytest
from pydantic import ValidationError

from medtext2kg.benchmark.dataset_models import PerturbationProvenance, R3DatasetRecord
from medtext2kg.benchmark.difficulty import DifficultyTag, SemanticPreservation
from medtext2kg.benchmark.domain_shift import render_domain_style
from medtext2kg.benchmark.ood_audit import (
    audit_ood_records,
    load_and_audit_ood_dataset,
    ood_audit_json_bytes,
)
from medtext2kg.benchmark.ood_builder import (
    OODBuildError,
    OODSealedTestError,
    authorize_ood_split,
    build_ood_dataset,
    deterministic_ood_sample_id,
    graphs_are_semantically_equivalent,
    write_ood_build_outputs,
)
from medtext2kg.benchmark.ood_models import (
    BENCHMARK_ID,
    DEFAULT_OOD_CONFIG_PATH,
    DOMAIN_SHIFT_VERSION,
    OOD_DATASET_ID,
    OOD_SCHEMA_VERSION,
    TERMINOLOGY_VERSION,
    DomainStyle,
    OODDatasetRecord,
    ShiftFamily,
    load_ood_config,
)
from medtext2kg.benchmark.ood_terminology import (
    AmbiguousTerminologyError,
    TerminologyNotApplicable,
    UnknownTerminologyMappingError,
    apply_lexical_ood,
    get_mapping,
)
from medtext2kg.ontology.r3_schema import R3_ONTOLOGY_ID, load_r3_ontology
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.validation.ontology_validator import OntologyValidator
from scripts.build_r3_ood_dataset import main as build_cli_main


def source_record(*, split="train", negated=False, text=None):
    graph = GraphIR(
        document_id="source-1",
        entities=[
            MedicalEntity(id="p1", type="Patient", properties={"patient_id": "P1"}),
            MedicalEntity(
                id="s1",
                type="Symptom",
                surface_form="fever",
                canonical_name="Fever",
                properties={"name": "Fever"},
            ),
            MedicalEntity(
                id="s2",
                type="Symptom",
                surface_form="shortness of breath",
                canonical_name="Shortness of breath",
                properties={"name": "Shortness of breath"},
            ),
            MedicalEntity(
                id="d1",
                type="Disease",
                surface_form="high blood pressure",
                canonical_name="Hypertension",
                properties={"name": "Hypertension"},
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
                surface_form="blood pressure test",
                canonical_name="Blood pressure test",
                properties={"name": "Blood pressure test"},
            ),
        ],
        relations=[
            MedicalRelation(id="r1", source="p1", relation="HAS_DISEASE", target="d1"),
            MedicalRelation(
                id="r2", source="p1", relation="HAS_SYMPTOM", target="s1", negated=negated
            ),
            MedicalRelation(id="r3", source="p1", relation="HAS_SYMPTOM", target="s2"),
            MedicalRelation(id="r4", source="p1", relation="TAKES", target="drug1"),
            MedicalRelation(id="r5", source="drug1", relation="TREATS", target="d1"),
            MedicalRelation(id="r6", source="p1", relation="UNDERWENT_TEST", target="test1"),
            MedicalRelation(id="r7", source="test1", relation="INDICATES", target="d1"),
        ],
    )
    clinical_text = text or (
        "The patient has high blood pressure and reports fever and shortness of breath. "
        "The patient takes amlodipine. Amlodipine treats high blood pressure. "
        "The patient underwent blood pressure test, which indicates high blood pressure."
    )
    return R3DatasetRecord(
        sample_id="r3:source-1:clean:000",
        dataset_id="r3_hard_dataset_v1",
        benchmark_id=BENCHMARK_ID,
        ontology_id=R3_ONTOLOGY_ID,
        schema_version=1,
        split=split,
        text=clinical_text,
        gold_graph=graph,
        difficulty_tags=(DifficultyTag.CLEAN,),
        parent_sample_id="source-1",
        source_sample_id="source-1",
        semantic_group_id="group-1",
        semantic_template_id="template-1",
        perturbation_type=DifficultyTag.CLEAN,
        perturbation_seed=42,
        semantic_preservation=SemanticPreservation.PRESERVED,
        provenance=PerturbationProvenance(
            source_sample_id="source-1",
            source_dataset="synthetic",
            operator=DifficultyTag.CLEAN,
            operator_version="r3_clean_v1",
            generator_version="r3_hard_dataset_builder_v1",
            seed=42,
            variant_index=0,
            gold_strategy="reused",
            transformations=("unchanged",),
        ),
    )


@pytest.fixture
def config():
    return load_ood_config(DEFAULT_OOD_CONFIG_PATH)


@pytest.fixture
def validator():
    return OntologyValidator(load_r3_ontology())


@pytest.fixture
def result(config, validator):
    return build_ood_dataset([source_record()], split="train", config=config, validator=validator)


def updated(record, **changes):
    payload = record.model_dump(mode="json")
    payload.update(changes)
    return OODDatasetRecord.model_validate(payload)


def test_dataset_identity(config):
    assert config.dataset_id == OOD_DATASET_ID == "r3_ood_evaluation_v1"
    assert config.schema_version == OOD_SCHEMA_VERSION == 1
    assert config.seed == 42


def test_benchmark_and_ontology_identity(config):
    assert config.benchmark_id == BENCHMARK_ID == "r3_hard_benchmark_v1"
    assert config.ontology_id == R3_ONTOLOGY_ID == "r3_ontology_v1"


def test_operator_identities(config):
    assert config.terminology_version == TERMINOLOGY_VERSION == "r3_ood_terminology_v1"
    assert config.domain_shift_version == DOMAIN_SHIFT_VERSION == "r3_domain_shift_v1"


def test_deterministic_sample_id():
    assert (
        deterministic_ood_sample_id("parent", "clinical_note") == "r3ood:parent:clinical_note:000"
    )


def test_repeated_build_is_byte_identical(config, validator):
    first = build_ood_dataset([source_record()], split="train", config=config, validator=validator)
    second = build_ood_dataset([source_record()], split="train", config=config, validator=validator)
    assert first.output_bytes == second.output_bytes
    assert first.manifest == second.manifest
    assert first.audit == second.audit


def test_lexical_ood_changes_text_and_preserves_gold(result):
    record = next(item for item in result.records if item.shift_family == ShiftFamily.LEXICAL_OOD)
    assert record.text != source_record().text
    assert record.gold_graph == source_record().gold_graph
    assert graphs_are_semantically_equivalent(record.gold_graph, source_record().gold_graph)


@pytest.mark.parametrize(
    ("phrase", "mapping_id", "expected"),
    [
        ("fever", "symptom_fever_to_pyrexia", "pyrexia"),
        ("shortness of breath", "symptom_shortness_of_breath_to_dyspnea", "dyspnea"),
        ("high blood pressure", "disease_high_blood_pressure_to_hypertension", "hypertension"),
    ],
)
def test_safe_synonyms_are_accepted(phrase, mapping_id, expected):
    source = source_record(text=f"The patient reports {phrase}.")
    transformed = apply_lexical_ood(source.text, source.gold_graph, mapping_id=mapping_id)
    assert expected in transformed.text


@pytest.mark.parametrize("term", ["cold", "pressure", "attack", "sugar", "stroke-like"])
def test_ambiguous_synonyms_are_rejected(term):
    source = source_record(text=f"The patient mentions {term}.")
    with pytest.raises(AmbiguousTerminologyError):
        apply_lexical_ood(source.text, source.gold_graph)


def test_unknown_and_unsupported_mappings_are_rejected():
    with pytest.raises(UnknownTerminologyMappingError):
        get_mapping("unknown")
    source = source_record(text="The patient reports cough.")
    with pytest.raises(TerminologyNotApplicable):
        apply_lexical_ood(source.text, source.gold_graph)


def test_ambiguous_term_outside_safe_context_rejects_whole_substitution():
    source = source_record(text="The patient reports fever and mentions pressure.")
    with pytest.raises(AmbiguousTerminologyError):
        apply_lexical_ood(source.text, source.gold_graph)


def test_pressure_inside_allowlisted_high_blood_pressure_is_safe():
    source = source_record(text="The patient has high blood pressure.")
    result = apply_lexical_ood(
        source.text,
        source.gold_graph,
        mapping_id="disease_high_blood_pressure_to_hypertension",
    )
    assert result.text == "The patient has hypertension."


@pytest.mark.parametrize("style", list(DomainStyle))
def test_all_domain_styles_are_supported(style):
    text = render_domain_style(source_record().gold_graph, style)
    assert text
    assert "fever" in text.casefold()


@pytest.mark.parametrize("style", list(DomainStyle))
def test_negation_is_preserved_in_every_style(style):
    text = render_domain_style(source_record(negated=True).gold_graph, style).casefold()
    assert any(marker in text for marker in ("deny", "denies", "absent"))
    assert "fever: present" not in text


def test_positive_relation_remains_positive():
    text = render_domain_style(source_record().gold_graph, DomainStyle.CLINICAL_NOTE)
    assert "Pt reports fever" in text


def test_graph_equivalence_detects_entity_and_relation_changes():
    source = source_record().gold_graph
    changed_entity = source.model_copy(deep=True)
    changed_entity.entities[1] = changed_entity.entities[1].model_copy(update={"type": "Disease"})
    changed_relation = source.model_copy(deep=True)
    changed_relation.relations[0] = changed_relation.relations[0].model_copy(
        update={"negated": True}
    )
    assert not graphs_are_semantically_equivalent(source, changed_entity)
    assert not graphs_are_semantically_equivalent(source, changed_relation)


def test_no_new_facts_or_uncertainty_or_history(result):
    source = source_record()
    for record in result.records:
        assert len(record.gold_graph.entities) == len(source.gold_graph.entities)
        assert len(record.gold_graph.relations) == len(source.gold_graph.relations)
        assert "possible" not in record.text.casefold()
        assert "history of" not in record.text.casefold()


def test_split_group_and_template_are_inherited(result):
    for record in result.records:
        assert record.split == "train"
        assert record.parent_sample_id == source_record().sample_id
        assert record.semantic_group_id == "group-1"
        assert record.semantic_template_id == "template-1"


def test_model_input_is_text_only(result):
    record = result.records[0]
    assert record.model_input().model_dump() == {"text": record.text}


def test_duplicate_ids_and_variants_are_detected(result, validator):
    report = audit_ood_records([result.records[0], result.records[0]], validator)
    assert report.duplicate_sample_ids == 1
    assert report.duplicate_transformed_variant_count == 1
    assert not report.valid


@pytest.mark.parametrize(
    ("field", "count_field"),
    [
        ("text", "exact_text_cross_split_leakage_count"),
        ("parent_sample_id", "parent_lineage_leakage_count"),
        ("semantic_group_id", "semantic_group_leakage_count"),
        ("semantic_template_id", "semantic_template_leakage_count"),
    ],
)
def test_cross_split_leakage_is_detected(result, validator, field, count_field):
    first = result.records[0]
    changes = {"sample_id": "other", "split": "validation"}
    if field != "text":
        changes["text"] = "Different text"
    if field not in {"parent_sample_id", "text"}:
        changes["parent_sample_id"] = "other-parent"
    if field not in {"semantic_group_id", "text"}:
        changes["semantic_group_id"] = "other-group"
    if field not in {"semantic_template_id", "text"}:
        changes["semantic_template_id"] = "other-template"
    second = updated(first, **changes)
    report = audit_ood_records([first, second], validator)
    assert getattr(report, count_field) == 1


def test_malformed_record_is_detected(tmp_path, validator):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"sample_id": 1}\nnot-json\n', encoding="utf-8")
    report = load_and_audit_ood_dataset(path, validator)
    assert report.malformed_count == 2
    assert not report.valid


def test_unknown_mapping_is_detected(result, validator):
    lexical = next(item for item in result.records if item.terminology_mapping_id)
    report = audit_ood_records([updated(lexical, terminology_mapping_id="unknown")], validator)
    assert report.unknown_mapping_count == 1


@pytest.mark.parametrize("split", ["train", "validation"])
def test_non_test_splits_are_accepted(split):
    authorize_ood_split(split)


def test_test_split_is_rejected_without_bypass():
    with pytest.raises(OODSealedTestError, match="no test-access bypass"):
        authorize_ood_split("test")


def test_cli_rejects_test_before_source_read(monkeypatch, tmp_path):
    touched = False

    def forbidden(*_args, **_kwargs):
        nonlocal touched
        touched = True
        raise AssertionError("input/config access occurred")

    monkeypatch.setattr("scripts.build_r3_ood_dataset.load_ood_config", forbidden)
    code = build_cli_main(
        [
            "--input",
            str(tmp_path / "sealed-test.jsonl"),
            "--split",
            "test",
            "--output",
            str(tmp_path / "out"),
            "--manifest-output",
            str(tmp_path / "manifest"),
            "--audit-output",
            str(tmp_path / "audit"),
        ]
    )
    assert code == 1
    assert touched is False


def test_manifest_hashes_coverage_and_failures(config, validator):
    no_mapping = source_record(text="The patient reports cough.")
    result = build_ood_dataset(
        [no_mapping],
        split="train",
        config=config,
        validator=validator,
        source_artifact_sha256="a" * 64,
        config_sha256="b" * 64,
    )
    assert result.manifest.source_artifact_sha256 == "a" * 64
    assert result.manifest.config_sha256 == "b" * 64
    assert result.manifest.generation_failure_count == 1
    assert result.manifest.terminology_coverage.not_applicable_count == 1
    assert set(result.manifest.domain_style_coverage) == {style.value for style in DomainStyle}
    assert all(count == 1 for count in result.manifest.domain_style_coverage.values())


def test_ambiguity_rejection_is_recorded_in_coverage(config, validator):
    result = build_ood_dataset(
        [source_record(text="The patient mentions cold.")],
        split="train",
        config=config,
        validator=validator,
    )
    coverage = result.manifest.terminology_coverage
    assert coverage.ambiguity_rejection_count == 1
    assert coverage.not_applicable_count == 1
    assert any(failure.category == "ambiguity" for failure in result.failures)


def test_manifest_and_audit_are_deterministic(result):
    assert json.loads(result.output_bytes.splitlines()[0])
    assert ood_audit_json_bytes(result.audit) == ood_audit_json_bytes(result.audit)
    assert len(result.manifest.output_sha256) == 64
    assert len(result.manifest.ordered_sample_ids_sha256) == 64


def test_ontology_ood_is_rejected(config, validator):
    source = source_record()
    source.gold_graph.entities[1] = source.gold_graph.entities[1].model_copy(
        update={"type": "UnsupportedType"}
    )
    with pytest.raises(OODBuildError, match="ontology-invalid"):
        build_ood_dataset([source], split="train", config=config, validator=validator)


def test_ontology_validation_is_enforced_by_audit(result, validator):
    record = result.records[0].model_copy(deep=True)
    record.gold_graph.entities[1] = record.gold_graph.entities[1].model_copy(
        update={"type": "UnsupportedType"}
    )
    report = audit_ood_records([record], validator)
    assert report.ontology_invalid_count == 1


def test_meaning_altering_source_is_ineligible(config, validator):
    source = source_record()
    payload = source.model_dump(mode="json")
    payload["difficulty_tags"] = ["negation"]
    payload["perturbation_type"] = "negation"
    payload["semantic_preservation"] = "altered"
    payload["provenance"]["operator"] = "negation"
    payload["provenance"]["operator_version"] = "r3_negation_graph_transform_v1"
    payload["provenance"]["gold_strategy"] = "transformed"
    altered = R3DatasetRecord.model_validate(payload)
    result = build_ood_dataset([altered], split="train", config=config, validator=validator)
    assert result.records == ()
    assert result.failures[0].category == "ineligible"


def test_unrepresented_uncertainty_and_history_are_ineligible(config, validator):
    for marker in ("possible pneumonia", "history of pneumonia"):
        result = build_ood_dataset(
            [source_record(text=f"The patient has {marker}.")],
            split="train",
            config=config,
            validator=validator,
        )
        assert not result.records


def test_atomic_output_and_no_overwrite(result, tmp_path):
    paths = [tmp_path / name for name in ("data.jsonl", "manifest.json", "audit.json")]
    write_ood_build_outputs(
        result, output_path=paths[0], manifest_path=paths[1], audit_path=paths[2]
    )
    assert all(path.exists() for path in paths)
    with pytest.raises(FileExistsError):
        write_ood_build_outputs(
            result, output_path=paths[0], manifest_path=paths[1], audit_path=paths[2]
        )


def test_config_rejects_ontology_expansion(config):
    payload = config.model_dump(mode="json")
    payload["ontology_id"] = "expanded"
    with pytest.raises(ValidationError):
        type(config).model_validate(payload)


def test_config_cannot_redirect_source_policy_to_test(config):
    payload = config.model_dump(mode="json")
    payload["source_policy"]["allowed_artifacts"][1] = "sealed/test.jsonl"
    with pytest.raises(ValidationError, match="frozen R3-03"):
        type(config).model_validate(payload)


def test_r3_01_r3_02_and_frozen_r3_03_identity_supported(config, validator):
    result = build_ood_dataset(
        [source_record()],
        split="train",
        config=config,
        validator=validator,
        source_artifact_sha256="615863cf16cbcb66e3c33a8277f687db975998353737fb478aab620f4885cc6a",
    )
    assert result.manifest.benchmark_id == BENCHMARK_ID
    assert result.manifest.ontology_id == R3_ONTOLOGY_ID
    assert result.manifest.source_artifact_sha256.startswith("615863cf")
