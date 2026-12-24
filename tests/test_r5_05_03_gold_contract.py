"""Synthetic R5-05-03 Gold contract and validator coverage."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_ID,
    GOLD_CONTRACT_V2_ID,
    GOLD_CONTRACT_V2_VERSION,
    GOLD_CONTRACT_VERSION,
    GoldDataset,
    GoldDatasetV2,
    GoldRecord,
    GoldRecordV2,
)
from medtext2kg.evaluation.gold_validator import (
    CONCEPT_ID_SEMANTICALLY_UNVERIFIED,
    CONTRADICTORY_ANNOTATION_STATUS,
    DUPLICATE_ENTITY_ID,
    DUPLICATE_EVIDENCE_ID,
    DUPLICATE_RELATION_ID,
    DUPLICATE_SAMPLE_ID,
    DUPLICATE_SEMANTIC_RELATION,
    EMPTY_SPAN,
    INVALID_ADJUDICATION,
    INVALID_CONCEPT_ID,
    INVALID_CONCEPT_STATUS,
    INVALID_CONTEXT,
    INVALID_ENTITY_TYPE,
    INVALID_LINEAGE,
    INVALID_RELATION_DOMAIN,
    INVALID_RELATION_ENDPOINT,
    INVALID_RELATION_RANGE,
    INVALID_RELATION_TYPE,
    INVALID_SENTENCE_REFERENCE,
    LINEAGE_PARENT_NOT_FOUND,
    MACHINE_GENERATED_NOT_GOLD,
    MISSING_ANNOTATION_PROVENANCE,
    NEGATIVE_OFFSET,
    OFFSET_OUT_OF_RANGE,
    OVERLAPPING_ENTITY_SPAN,
    RECORD_ARGUMENT_MISMATCH,
    RECORD_NOT_IN_DATASET,
    REVERSED_OFFSET,
    SCHEMA_VALIDATION_ERROR,
    SOURCE_CHECKSUM_MISMATCH,
    SOURCE_TEXT_UNAVAILABLE,
    SPAN_TEXT_MISMATCH,
    TRAINING_DATA_NOT_GOLD,
    UNAPPROVED_FINAL_GOLD,
    UNSUPPORTED_CONTRACT_ID,
    UNSUPPORTED_CONTRACT_VERSION,
    GoldDatasetValidator,
)
from medtext2kg.schemas.graph import GraphIR

FIXTURE = Path(__file__).parent / "fixtures" / "r5_05_03_valid_gold.json"
INVALID_CATALOG = Path(__file__).parent / "fixtures" / "r5_05_03_invalid_cases.json"


def valid_payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_invalid_fixture_catalog_is_synthetic_and_complete():
    catalog = json.loads(INVALID_CATALOG.read_text(encoding="utf-8"))

    assert catalog["fixture_kind"] == "synthetic_mutation_catalog"
    assert catalog["base_fixture"] == FIXTURE.name
    assert {
        "invalid_field_type",
        "missing_required_identity",
        "duplicate_sample_id",
        "duplicate_annotation_id",
        "invalid_entity_offset",
        "mismatched_source_text_span",
        "invalid_sentence_reference",
        "invalid_relation_endpoint",
        "invalid_relation_type",
        "invalid_domain_range",
        "invalid_concept_id",
        "invalid_evidence_offset",
        "wrong_source_document",
        "contradictory_annotation_status",
        "unapproved_final_gold",
    } == set(catalog["cases"])


def validate(payload: dict):
    return GoldDatasetValidator().validate(payload)


def _v2_payload_with_not_assessed() -> dict:
    payload = valid_payload()
    payload["contract_id"] = GOLD_CONTRACT_V2_ID
    payload["contract_version"] = GOLD_CONTRACT_V2_VERSION
    for record in payload["records"]:
        for entity in record["entities"]:
            entity["concept_mapping"] = {
                "status": "not_assessed",
                "concept_id": None,
                "ontology_id": None,
                "ontology_version": None,
                "provenance": None,
            }
    return payload


def test_valid_fully_annotated_fixture_parses_and_validates():
    result = validate(valid_payload())

    assert result.valid is True
    assert result.errors == []
    assert {warning.code for warning in result.warnings} == {CONCEPT_ID_SEMANTICALLY_UNVERIFIED}


def test_gold_contract_v1_rejects_not_assessed_without_widening_its_schema():
    payload = _v2_payload_with_not_assessed()
    payload["contract_id"] = GOLD_CONTRACT_ID
    payload["contract_version"] = GOLD_CONTRACT_VERSION

    result = validate(payload)

    assert result.valid is False
    assert any(error.code == SCHEMA_VALIDATION_ERROR for error in result.errors)


def test_gold_contract_v2_accepts_not_assessed_with_all_mapping_fields_null():
    payload = _v2_payload_with_not_assessed()

    result = validate(payload)

    assert result.valid is True
    assert result.errors == []
    dataset = GoldDatasetV2.model_validate(payload)
    assert dataset.records[0].entities[0].concept_mapping.status == "not_assessed"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("concept_id", "SYN:C001"),
        ("ontology_id", "synthetic_ontology"),
        ("ontology_version", "1.0"),
        (
            "provenance",
            {
                "annotation_id": "mapping-provenance",
                "source_type": "human",
                "independence": "unknown",
                "annotator_id": "annotator-synthetic",
                "guideline_version": "v2",
                "review_status": "unreviewed",
            },
        ),
    ],
)
def test_gold_contract_v2_rejects_not_assessed_with_mapping_data(field, value):
    payload = _v2_payload_with_not_assessed()
    payload["records"][0]["entities"][0]["concept_mapping"][field] = value

    result = validate(payload)

    assert result.valid is False
    assert INVALID_CONCEPT_STATUS in {error.code for error in result.errors}


@pytest.mark.parametrize(
    "status", ["mapped", "no_mapping", "unavailable", "uncertain", "disputed", "adjudicated"]
)
def test_gold_contract_v2_preserves_existing_concept_status_validation(status):
    v1_payload = valid_payload()
    mapped = copy.deepcopy(v1_payload["records"][0]["entities"][1]["concept_mapping"])
    if status == "mapped":
        mapping = mapped
    elif status == "adjudicated":
        mapping = {**mapped, "status": "adjudicated"}
    else:
        mapping = {"status": status}
    for entity in v1_payload["records"][0]["entities"]:
        entity["concept_mapping"] = copy.deepcopy(mapping)

    v2_payload = copy.deepcopy(v1_payload)
    v2_payload["contract_id"] = GOLD_CONTRACT_V2_ID
    v2_payload["contract_version"] = GOLD_CONTRACT_V2_VERSION
    v1_result = validate(v1_payload)
    v2_result = validate(v2_payload)

    assert v2_result.valid is v1_result.valid
    assert [error.code for error in v2_result.errors] == [
        error.code for error in v1_result.errors
    ]
    assert [warning.code for warning in v2_result.warnings] == [
        warning.code for warning in v1_result.warnings
    ]


def test_gold_contract_v2_validate_record_dispatches_and_rejects_model_mismatch():
    payload = _v2_payload_with_not_assessed()
    record = GoldRecordV2.model_validate(payload["records"][0])

    assert GoldDatasetValidator().validate_record(record).valid is True

    dataset = GoldDatasetV2.model_validate(payload)
    v1_record = GoldRecord.model_validate(payload["records"][0] | {
        "entities": [
            {
                **payload["records"][0]["entities"][0],
                "concept_mapping": {"status": "no_mapping"},
            }
        ]
    })
    mismatch = GoldDatasetValidator().validate_record(v1_record, dataset=dataset)
    assert mismatch.valid is False
    assert SCHEMA_VALIDATION_ERROR in {error.code for error in mismatch.errors}


@pytest.mark.parametrize(
    ("contract_id", "contract_version", "expected_code"),
    [
        (GOLD_CONTRACT_ID, GOLD_CONTRACT_V2_VERSION, UNSUPPORTED_CONTRACT_VERSION),
        (GOLD_CONTRACT_V2_ID, GOLD_CONTRACT_VERSION, UNSUPPORTED_CONTRACT_VERSION),
        ("unknown", GOLD_CONTRACT_V2_VERSION, UNSUPPORTED_CONTRACT_ID),
    ],
)
def test_gold_contract_dispatch_fails_closed_for_identity_mismatch(
    contract_id, contract_version, expected_code
):
    payload = valid_payload()
    payload["contract_id"] = contract_id
    payload["contract_version"] = contract_version

    result = validate(payload)

    assert result.valid is False
    assert expected_code in {error.code for error in result.errors}


def test_contract_round_trips_json_with_iso_temporal_values():
    payload = valid_payload()
    payload["records"][0]["entities"][1]["context"].update(
        {"temporality": "past", "interval_start": "2020-01-01"}
    )
    dataset = GoldDataset.model_validate(payload)
    round_tripped = json.loads(dataset.model_dump_json())

    assert round_tripped["records"][0]["entities"][1]["context"]["interval_start"] == ("2020-01-01")
    assert validate(round_tripped).valid is True


def test_contract_version_and_unexpected_fields_fail_closed():
    payload = valid_payload()
    payload["contract_version"] = "9.9.9"
    payload["unexpected"] = "not permitted"

    result = validate(payload)

    assert result.valid is False
    assert all(error.code == SCHEMA_VALIDATION_ERROR for error in result.errors)

    payload = valid_payload()
    payload.pop("dataset_id")
    result = validate(payload)
    assert any(error.code == SCHEMA_VALIDATION_ERROR for error in result.errors)

    for required in ("contract_id", "contract_version"):
        payload = valid_payload()
        payload.pop(required)
        result = validate(payload)
        assert any(error.code == SCHEMA_VALIDATION_ERROR for error in result.errors)


def test_invalid_field_type_fails_schema_validation():
    payload = valid_payload()
    payload["records"][0]["sample_id"] = 123

    result = validate(payload)

    assert result.valid is False
    assert any(error.code == SCHEMA_VALIDATION_ERROR for error in result.errors)


def test_unsupported_contract_version_is_reported_after_schema_parse():
    payload = valid_payload()
    payload["contract_version"] = "1.0.1"
    result = validate(payload)

    # 1.0.1 is a well-formed value but not the R5-05-03 contract version.
    assert any(error.code == "UNSUPPORTED_CONTRACT_VERSION" for error in result.errors)


def test_duplicate_sample_and_annotation_ids_are_rejected():
    payload = valid_payload()
    payload["records"].append(copy.deepcopy(payload["records"][0]))
    payload["records"][0]["entities"].append(copy.deepcopy(payload["records"][0]["entities"][0]))

    result = validate(payload)

    codes = {error.code for error in result.errors}
    assert DUPLICATE_SAMPLE_ID in codes
    assert DUPLICATE_ENTITY_ID in codes


def test_unicode_offsets_use_code_points_not_utf8_bytes():
    payload = valid_payload()
    record = payload["records"][0]
    record["source_document"]["source_text"] = "患者有发热。"
    record["source_document"]["sentences"] = [
        {"sentence_id": "s1", "span": {"start": 0, "end": 6}, "text": "患者有发热。"}
    ]
    record["entities"][0].update({"mention": "患者", "span": {"start": 0, "end": 2}})
    record["entities"][1].update({"mention": "发热", "span": {"start": 3, "end": 5}})
    record["evidence"][0].update({"span": {"start": 0, "end": 2}, "evidence_text": "患者"})
    record["evidence"][1].update({"span": {"start": 3, "end": 5}, "evidence_text": "发热"})
    record["evidence"][2].update({"span": {"start": 0, "end": 6}, "evidence_text": "患者有发热。"})

    result = validate(payload)

    assert result.valid is True
    assert not {error.code for error in result.errors} & {
        OFFSET_OUT_OF_RANGE,
        SPAN_TEXT_MISMATCH,
    }

    record["entities"][1]["span"] = {"start": 3, "end": 8}
    result = validate(payload)
    assert any(error.code == OFFSET_OUT_OF_RANGE for error in result.errors)


@pytest.mark.parametrize(
    ("span", "expected_code"),
    [
        ({"start": -1, "end": 2}, NEGATIVE_OFFSET),
        ({"start": 5, "end": 2}, REVERSED_OFFSET),
        ({"start": 2, "end": 2}, EMPTY_SPAN),
    ],
)
def test_malformed_offsets_return_domain_specific_diagnostics(span, expected_code):
    payload = valid_payload()
    payload["records"][0]["entities"][1]["span"] = span
    result = validate(payload)
    assert expected_code in {error.code for error in result.errors}


def test_source_checksum_and_source_document_identity_are_checked():
    payload = valid_payload()
    payload["records"][0]["source_document"]["source_sha256"] = "0" * 64
    result = validate(payload)
    assert SOURCE_CHECKSUM_MISMATCH in {error.code for error in result.errors}

    payload = valid_payload()
    first = payload["records"][0]
    second = payload["records"][1]
    second["source_document_id"] = first["source_document_id"]
    second["source_document"]["document_id"] = first["source_document_id"]
    result = validate(payload)
    assert "CONFLICTING_SOURCE_DOCUMENT" in {error.code for error in result.errors}


def test_source_text_reference_is_explicitly_unavailable():
    payload = valid_payload()
    source = payload["records"][0]["source_document"]
    source.pop("source_text")
    source["source_text_reference"] = "authorized://synthetic/doc-001"

    result = validate(payload)

    assert result.valid is True
    assert SOURCE_TEXT_UNAVAILABLE in {warning.code for warning in result.warnings}


def test_span_text_and_sentence_references_are_exact():
    payload = valid_payload()
    payload["records"][0]["entities"][1]["mention"] = "feverish"
    payload["records"][0]["entities"][0]["sentence_id"] = "missing-sentence"

    result = validate(payload)

    codes = {error.code for error in result.errors}
    assert SPAN_TEXT_MISMATCH in codes
    assert INVALID_SENTENCE_REFERENCE in codes


def test_relation_endpoints_types_and_domain_range_are_checked():
    payload = valid_payload()
    relation = payload["records"][0]["relations"][0]
    relation["target_entity_id"] = "missing"
    result = validate(payload)
    assert INVALID_RELATION_ENDPOINT in {error.code for error in result.errors}

    payload = valid_payload()
    relation = payload["records"][0]["relations"][0]
    relation["relation_type"] = "TREATS"
    result = validate(payload)
    assert INVALID_RELATION_DOMAIN in {error.code for error in result.errors}
    assert INVALID_RELATION_RANGE in {error.code for error in result.errors}

    payload = valid_payload()
    payload["records"][0]["relations"][0]["relation_type"] = "UNKNOWN_RELATION"
    result = validate(payload)
    assert INVALID_RELATION_TYPE in {error.code for error in result.errors}


def test_relation_and_evidence_ids_must_be_unique():
    payload = valid_payload()
    relation = copy.deepcopy(payload["records"][0]["relations"][0])
    payload["records"][0]["relations"].append(relation)
    evidence = copy.deepcopy(payload["records"][0]["evidence"][0])
    payload["records"][0]["evidence"].append(evidence)

    result = validate(payload)

    codes = {error.code for error in result.errors}
    assert DUPLICATE_RELATION_ID in codes
    assert DUPLICATE_EVIDENCE_ID in codes


def test_duplicate_semantic_relation_policy_is_explicit():
    payload = valid_payload()
    relation = copy.deepcopy(payload["records"][0]["relations"][0])
    relation["annotation_id"] = "r-fever-distinct"
    relation["evidence_ids"] = []
    payload["records"][0]["relations"].append(relation)

    result = validate(payload)
    assert DUPLICATE_SEMANTIC_RELATION in {error.code for error in result.errors}

    payload["duplicate_relation_policy"] = "allow_distinct_assertions"
    result = validate(payload)
    assert result.valid is True


def test_lineage_must_reference_another_sample_in_the_same_dataset():
    payload = valid_payload()
    payload["records"][0]["lineage_parent_id"] = payload["records"][0]["sample_id"]
    result = validate(payload)
    assert INVALID_LINEAGE in {error.code for error in result.errors}

    payload = valid_payload()
    payload["records"][0]["lineage_parent_id"] = "missing-parent"
    result = validate(payload)
    assert LINEAGE_PARENT_NOT_FOUND in {error.code for error in result.errors}

    payload = valid_payload()
    payload["records"][0]["lineage_parent_id"] = "historical-parent"
    payload["records"][0]["lineage_parent_dataset_id"] = "historical-dataset"
    result = validate(payload)
    assert result.valid is True


def test_validate_record_uses_the_requested_record_and_dataset_context_without_mutation():
    dataset = GoldDataset.model_validate(valid_payload())
    dataset_before = dataset.model_dump(mode="json")

    invalid_entity = (
        dataset.records[0].entities[1].model_copy(update={"entity_type": "NotInOntology"})
    )
    invalid_record = dataset.records[0].model_copy(
        update={"entities": [dataset.records[0].entities[0], invalid_entity]}
    )
    record_before = invalid_record.model_dump(mode="json")

    result = GoldDatasetValidator().validate_record(invalid_record, dataset=dataset)

    codes = {error.code for error in result.errors}
    assert result.valid is False
    assert INVALID_ENTITY_TYPE in codes
    assert RECORD_ARGUMENT_MISMATCH in codes
    assert dataset.model_dump(mode="json") == dataset_before
    assert invalid_record.model_dump(mode="json") == record_before


def test_validate_record_requires_membership_and_validates_same_dataset_lineage():
    payload = valid_payload()
    payload["records"][0]["lineage_parent_id"] = payload["records"][1]["sample_id"]
    dataset = GoldDataset.model_validate(payload)
    validator = GoldDatasetValidator()

    result = validator.validate_record(dataset.records[0].model_copy(deep=True), dataset=dataset)
    assert result.valid is True

    absent = dataset.records[0].model_copy(update={"sample_id": "missing-from-dataset"})
    result = validator.validate_record(absent, dataset=dataset)
    assert result.valid is False
    assert RECORD_NOT_IN_DATASET in {error.code for error in result.errors}


def test_concept_mapping_syntax_and_semantic_lookup_are_distinct():
    payload = valid_payload()
    mapping = payload["records"][0]["entities"][1]["concept_mapping"]
    mapping["concept_id"] = "not a concept id"
    result = validate(payload)
    assert INVALID_CONCEPT_ID in {error.code for error in result.errors}

    payload = valid_payload()
    result = GoldDatasetValidator(
        concept_id_validator=lambda ontology_id, version, concept_id: concept_id == "SYN:C001"
    ).validate(payload)
    assert any(error.code == INVALID_CONCEPT_ID for error in result.errors)


def test_assertion_context_keeps_negation_and_uncertainty_separate():
    payload = valid_payload()
    context = payload["records"][0]["entities"][1]["context"]
    context.update({"assertion": "negative", "negation": "affirmed"})

    result = validate(payload)

    assert INVALID_CONTEXT in {error.code for error in result.errors}


def test_valid_context_variants_are_preserved_without_inference():
    payload = valid_payload()
    fever = payload["records"][0]["entities"][1]
    fever["context"].update(
        {
            "assertion": "negative",
            "negation": "negated",
            "certainty": "certain",
            "temporality": "past",
            "interval_start": "2020-01-01",
            "interval_end": "2020-01-02",
            "experiencer": "family",
        }
    )
    payload["records"][1]["relations"][0]["context"].update(
        {"assertion": "uncertain", "certainty": "uncertain", "experiencer": "other"}
    )

    result = validate(payload)

    assert result.valid is True


def test_evidence_scope_and_back_references_are_validated():
    payload = valid_payload()
    evidence = payload["records"][0]["evidence"][-1]
    evidence["span"] = {"start": 0, "end": 999}
    evidence["source_document_id"] = "other-document"

    result = validate(payload)

    codes = {error.code for error in result.errors}
    assert OFFSET_OUT_OF_RANGE in codes
    assert "EVIDENCE_WRONG_DOCUMENT" in codes

    payload = valid_payload()
    payload["records"][0]["evidence"][-1]["entity_annotation_id"] = "e-patient-001"
    payload["records"][0]["evidence"][-1].pop("relation_annotation_id")
    result = validate(payload)
    assert "EVIDENCE_TARGET_MISMATCH" in {error.code for error in result.errors}


def test_entity_span_overlap_requires_an_explicit_dataset_policy():
    payload = valid_payload()
    duplicate = copy.deepcopy(payload["records"][0]["entities"][1])
    duplicate["annotation_id"] = "e-fever-overlap"
    duplicate["evidence_ids"] = []
    payload["records"][0]["entities"].append(duplicate)

    result = validate(payload)
    assert OVERLAPPING_ENTITY_SPAN in {error.code for error in result.errors}

    payload["span_overlap_policy"] = "allow_distinct_annotations"
    result = validate(payload)
    assert result.valid is True


def test_missing_provenance_and_unapproved_final_gold_are_rejected():
    payload = valid_payload()
    payload["records"][0]["relations"][0]["provenance"] = None
    result = validate(payload)
    assert MISSING_ANNOTATION_PROVENANCE in {error.code for error in result.errors}

    payload = valid_payload()
    record = payload["records"][0]
    record["annotation_status"] = "pending"
    record["gold_provenance"]["review_status"] = "pending"
    record["gold_provenance"]["reviewer_id"] = None
    record["gold_provenance"]["adjudication_decision"] = None
    result = validate(payload)
    assert UNAPPROVED_FINAL_GOLD in {error.code for error in result.errors}


def test_final_gold_rejects_pending_entity_review():
    payload = valid_payload()
    entity = payload["records"][0]["entities"][1]
    entity["annotation_status"] = "pending"
    entity["review_status"] = "pending"

    result = validate(payload)

    assert UNAPPROVED_FINAL_GOLD in {error.code for error in result.errors}


def test_pending_annotation_cannot_be_marked_approved():
    payload = valid_payload()
    entity = payload["records"][0]["entities"][1]
    entity["annotation_status"] = "pending"
    entity["review_status"] = "approved"

    result = validate(payload)

    assert CONTRADICTORY_ANNOTATION_STATUS in {error.code for error in result.errors}


@pytest.mark.parametrize(
    ("collection", "index"),
    [("entities", 1), ("relations", 0), ("evidence", 0)],
)
@pytest.mark.parametrize("provenance_review_status", ["rejected", "pending", "unreviewed"])
def test_complete_or_adjudicated_annotation_requires_consistent_review_provenance(
    provenance_review_status,
    collection,
    index,
):
    payload = valid_payload()
    annotation = payload["records"][0][collection][index]
    annotation["annotation_status"] = "complete"
    annotation["review_status"] = "adjudicated"
    annotation["provenance"]["review_status"] = provenance_review_status
    annotation["provenance"]["reviewer_id"] = (
        None if provenance_review_status in {"pending", "unreviewed"} else "reviewer-synthetic"
    )
    annotation["provenance"]["adjudication_decision"] = (
        None if provenance_review_status in {"pending", "unreviewed"} else "reject"
    )

    result = validate(payload)

    assert result.valid is False
    assert INVALID_ADJUDICATION in {error.code for error in result.errors}


def test_approved_or_adjudicated_annotation_requires_reviewer_and_accept_modify():
    payload = valid_payload()
    entity = payload["records"][0]["entities"][1]
    entity["provenance"]["review_status"] = "approved"
    entity["provenance"]["reviewer_id"] = None
    entity["provenance"]["adjudication_decision"] = "reject"

    result = validate(payload)

    assert result.valid is False
    assert INVALID_ADJUDICATION in {error.code for error in result.errors}


def test_adjudicated_annotation_with_valid_independent_provenance_is_allowed():
    payload = valid_payload()
    entity = payload["records"][0]["entities"][1]
    entity["annotation_status"] = "adjudicated"
    entity["review_status"] = "adjudicated"
    entity["provenance"]["review_status"] = "approved"
    entity["provenance"]["reviewer_id"] = "reviewer-synthetic"
    entity["provenance"]["adjudication_decision"] = "modify"

    result = validate(payload)

    assert result.valid is True


def test_adjudicated_concept_mapping_requires_supporting_provenance():
    payload = valid_payload()
    mapping = payload["records"][0]["entities"][1]["concept_mapping"]
    mapping["status"] = "adjudicated"
    mapping.pop("provenance")

    result = validate(payload)

    assert result.valid is False
    assert MISSING_ANNOTATION_PROVENANCE in {error.code for error in result.errors}


def test_partial_and_unavailable_annotations_are_representable():
    payload = valid_payload()
    payload["eligibility"] = "ELIGIBLE_DEVELOPMENT_ONLY"
    for record in payload["records"]:
        record["eligibility"] = "ELIGIBLE_DEVELOPMENT_ONLY"
        record["annotation_status"] = "partial"
    payload["records"][0]["entities"][0]["concept_mapping"] = None
    payload["records"][0]["entities"][0]["annotation_status"] = "partial"

    result = validate(payload)

    assert result.valid is True
    assert any(error.code == "MISSING_CONCEPT_MAPPING_STATUS" for error in result.warnings)


def test_pending_adjudication_and_unavailable_mapping_are_valid_development_states():
    payload = valid_payload()
    payload["eligibility"] = "ELIGIBLE_DEVELOPMENT_ONLY"
    for record in payload["records"]:
        record["eligibility"] = "ELIGIBLE_DEVELOPMENT_ONLY"
        record["annotation_status"] = "partial"
    entity = payload["records"][0]["entities"][1]
    entity["annotation_status"] = "pending"
    entity["review_status"] = "pending"
    entity["provenance"]["review_status"] = "pending"
    entity["provenance"]["reviewer_id"] = None
    entity["provenance"]["adjudication_decision"] = None
    mapping = payload["records"][1]["entities"][0]["concept_mapping"]
    mapping["status"] = "unavailable"
    mapping.pop("concept_id")
    mapping.pop("ontology_id")
    mapping.pop("ontology_version")

    result = validate(payload)

    assert result.valid is True


def test_production_graphir_contract_is_not_modified_by_gold_models():
    graph = GraphIR.model_validate(
        {
            "document_id": "doc-1",
            "entities": [],
            "relations": [],
            "metadata": {},
        }
    )

    assert graph.document_id == "doc-1"
    assert graph.entities == []
    assert graph.relations == []


def test_malformed_payload_returns_safe_locations_without_source_text():
    result = validate({"contract_id": "r5_05_gold_validation_contract_v1"})

    assert result.valid is False
    assert result.errors
    assert all(error.location is not None for error in result.errors)
    assert all("Patient has fever" not in error.message for error in result.errors)


@pytest.mark.parametrize(
    ("status", "concept_id", "expected_error"),
    [
        ("no_mapping", "SYN:C001", "INVALID_CONCEPT_STATUS"),
        ("mapped", None, "INVALID_CONCEPT_STATUS"),
    ],
)
def test_concept_mapping_status_is_explicit(status, concept_id, expected_error):
    payload = valid_payload()
    mapping = payload["records"][0]["entities"][1]["concept_mapping"]
    mapping["status"] = status
    mapping["concept_id"] = concept_id
    if concept_id is None:
        mapping.pop("ontology_id", None)
        mapping.pop("ontology_version", None)

    result = validate(payload)

    assert expected_error in {error.code for error in result.errors}


def test_unavailable_concept_mapping_cannot_claim_a_concept_id():
    payload = valid_payload()
    mapping = payload["records"][0]["entities"][1]["concept_mapping"]
    mapping["status"] = "unavailable"

    result = validate(payload)

    assert "INVALID_CONCEPT_STATUS" in {error.code for error in result.errors}


def test_training_or_machine_labels_cannot_be_final_validation_gold():
    payload = valid_payload()
    payload["split"] = "train"
    result = validate(payload)
    assert TRAINING_DATA_NOT_GOLD in {error.code for error in result.errors}

    payload = valid_payload()
    payload["records"][0]["gold_provenance"]["source_type"] = "machine_generated"
    result = validate(payload)
    assert MACHINE_GENERATED_NOT_GOLD in {error.code for error in result.errors}


def test_test_split_contract_is_synthetic_and_does_not_open_sealed_data():
    payload = valid_payload()
    payload["split"] = "test"
    payload["eligibility"] = "SEALED_RESTRICTED"
    for record in payload["records"]:
        record["eligibility"] = "SEALED_RESTRICTED"
        record["annotation_status"] = "partial"
    result = validate(payload)

    assert result.valid is True
    assert all(error.code != "SEALED_DATA_ACCESSED" for error in result.errors)
