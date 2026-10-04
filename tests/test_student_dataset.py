"""R2-06 frozen dataset preparation and leakage audit tests."""

import hashlib
from datetime import datetime, timezone

import pytest
import yaml

from medtext2kg.datasets.loader import write_dataset_jsonl
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.filtering import DistillationQualityGate
from medtext2kg.distillation.semantic import compare_graphs
from medtext2kg.student.dataset import prepare_student_dataset
from medtext2kg.student.formatter import (
    StudentDatasetError,
    audit_student_records,
    build_student_records,
    format_student_record,
)
from medtext2kg.student.io import file_sha256
from medtext2kg.student.parser import (
    StudentGraphValidationError,
    StudentMalformedJSONError,
    parse_student_graph,
)
from medtext2kg.student.prompts import (
    STUDENT_SFT_PROMPT_VERSION,
    STUDENT_SYSTEM_PROMPT,
    build_student_messages,
)
from tests.filtering_fakes import distillation_record, medical_graph

FIXED_TIME = datetime(2026, 10, 2, tzinfo=timezone.utc)


def accepted_fixture(sample_id: str, text: str):
    teacher_graph = medical_graph(document_id=sample_id)
    teacher_graph = teacher_graph.model_copy(
        update={
            "entities": [
                teacher_graph.entities[0].model_copy(update={"properties": {}}),
                teacher_graph.entities[1],
            ],
            "metadata": {"non_inferable": "removed"},
        }
    )
    gold_graph = medical_graph(
        patient_id=f"gold-patient-{sample_id}",
        target_id=f"gold-disease-{sample_id}",
        document_id=sample_id,
    )
    result = DistillationQualityGate().filter(
        [
            distillation_record(
                sample_id=sample_id,
                text=text,
                teacher_graph=teacher_graph,
                gold_graph=gold_graph,
            )
        ]
    )
    return result.accepted[0]


def canonical_sample(sample_id: str, text: str, split: str) -> DatasetSample:
    return DatasetSample(
        id=sample_id,
        source="fixture",
        text=text,
        source_metadata={"diagnosis_label": "SECRET", "original_patient_id": "SECRET"},
        gold_graph=medical_graph(document_id=sample_id),
        split=split,
    )


def write_preparation_inputs(tmp_path):
    train = [
        canonical_sample("train-1", "The patient has flu.", "train"),
        canonical_sample("train-2", "The patient has a cold.", "train"),
    ]
    validation = [canonical_sample("validation-1", "Validation text.", "validation")]
    test = [canonical_sample("test-1", "Sealed test text.", "test")]
    train_path = tmp_path / "train.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    test_path = tmp_path / "test.jsonl"
    write_dataset_jsonl(train, train_path)
    write_dataset_jsonl(validation, validation_path)
    write_dataset_jsonl(test, test_path)
    accepted_path = tmp_path / "accepted.jsonl"
    accepted_path.write_text(
        "".join(
            accepted_fixture(sample.id, sample.text).model_dump_json(exclude_none=False) + "\n"
            for sample in reversed(train)
        ),
        encoding="utf-8",
    )
    frozen_path = tmp_path / "frozen.yaml"
    frozen_path.write_text(
        yaml.safe_dump(
            {
                "split": "train",
                "sample_count": 2,
                "accepted_count": 2,
                "files": {
                    "accepted_records": {
                        "path": str(accepted_path),
                        "sha256": file_sha256(accepted_path),
                    }
                },
                "freeze": {"status": "frozen", "do_not_overwrite": True},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return train, train_path, validation_path, test_path, accepted_path, frozen_path


def test_student_sft_v1_prompt_is_stable_and_text_only():
    messages = build_student_messages("The patient has hypertension.")

    assert STUDENT_SFT_PROMPT_VERSION == "student_sft_v1"
    assert hashlib.sha256(STUDENT_SYSTEM_PROMPT.encode()).hexdigest() == (
        "35b04fdd9b3087f91923d09420791c251648450154d0e2d3ac93c19ebf944883"
    )
    assert messages[1].content == "The patient has hypertension."
    rendered = "\n".join(message.content for message in messages)
    for forbidden in (
        "sample_id",
        "gold_graph",
        "source_metadata",
        "ontology_context",
        "teacher_metadata",
        "teacher_model",
        "teacher_provider",
        "gold_differences",
        "diagnosis_label",
    ):
        assert forbidden not in rendered


def test_formatter_sanitizes_only_non_inferable_target_fields():
    sample = canonical_sample("train-1", "The patient has flu.", "train")
    accepted = accepted_fixture(sample.id, sample.text)

    row = format_student_record(sample, accepted)
    target = parse_student_graph(row.messages[2].content)

    assert row.sample_id not in "\n".join(message.content for message in row.messages)
    assert target.document_id is None
    assert target.metadata == {}
    assert target.entities == accepted.final_teacher_output.entities
    assert target.relations == accepted.final_teacher_output.relations
    assert compare_graphs(target, accepted.final_teacher_output).semantic_exact_match
    assert set(row.model_dump()) == {"sample_id", "prompt_version", "messages"}


def test_preparation_validates_freeze_orders_by_train_and_is_deterministic(tmp_path):
    train, train_path, validation_path, test_path, accepted_path, frozen_path = (
        write_preparation_inputs(tmp_path)
    )
    first_output = tmp_path / "first" / "train.jsonl"
    second_output = tmp_path / "second" / "train.jsonl"

    first = prepare_student_dataset(
        train_path=train_path,
        accepted_path=accepted_path,
        frozen_manifest_path=frozen_path,
        validation_path=validation_path,
        test_path=test_path,
        output_path=first_output,
        manifest_output_path=tmp_path / "first" / "manifest.json",
        enforce_official_counts=False,
        timestamp=lambda: FIXED_TIME,
    )
    second = prepare_student_dataset(
        train_path=train_path,
        accepted_path=accepted_path,
        frozen_manifest_path=frozen_path,
        validation_path=validation_path,
        test_path=test_path,
        output_path=second_output,
        manifest_output_path=tmp_path / "second" / "manifest.json",
        enforce_official_counts=False,
        timestamp=lambda: FIXED_TIME,
    )

    assert [record.sample_id for record in first.records] == [sample.id for sample in train]
    assert first_output.read_bytes() == second_output.read_bytes()
    assert first.manifest.derived_dataset_sha256 == second.manifest.derived_dataset_sha256
    assert first.audit.document_id_null_count == 2
    assert first.audit.metadata_empty_count == 2
    assert first.audit.graph_ir_parse_count == 2
    assert first.audit.ontology_valid_count == 2
    assert first.audit.validation_overlap_count == 0
    assert first.audit.test_overlap_count == 0


def test_preparation_fails_closed_on_frozen_checksum_mismatch(tmp_path):
    _train, train_path, validation_path, test_path, accepted_path, frozen_path = (
        write_preparation_inputs(tmp_path)
    )
    accepted_path.write_text(accepted_path.read_text() + "\n", encoding="utf-8")

    with pytest.raises(StudentDatasetError, match="SHA-256"):
        prepare_student_dataset(
            train_path=train_path,
            accepted_path=accepted_path,
            frozen_manifest_path=frozen_path,
            validation_path=validation_path,
            test_path=test_path,
            output_path=tmp_path / "output.jsonl",
            manifest_output_path=tmp_path / "manifest.json",
            enforce_official_counts=False,
        )


def test_id_equality_duplicate_and_split_leakage_are_rejected():
    sample = canonical_sample("train-1", "The patient has flu.", "train")
    accepted = accepted_fixture(sample.id, sample.text)
    row = format_student_record(sample, accepted)

    with pytest.raises(StudentDatasetError, match="Duplicate"):
        build_student_records([sample, sample], [accepted])
    with pytest.raises(StudentDatasetError, match="ID sets differ"):
        build_student_records([sample], [accepted_fixture("other", sample.text)])
    with pytest.raises(StudentDatasetError, match="Validation IDs leaked"):
        audit_student_records(
            [row],
            train_ids={sample.id},
            validation_ids={sample.id},
            test_ids=set(),
            expected_count=1,
        )
    with pytest.raises(StudentDatasetError, match="Test IDs leaked"):
        audit_student_records(
            [row],
            train_ids={sample.id},
            validation_ids=set(),
            test_ids={sample.id},
            expected_count=1,
        )


def test_strict_student_parser_rejects_invalid_json_fences_and_alias_schema():
    with pytest.raises(StudentMalformedJSONError):
        parse_student_graph("not-json")
    with pytest.raises(StudentMalformedJSONError):
        parse_student_graph("```json\n{}\n```")
    with pytest.raises(StudentGraphValidationError):
        parse_student_graph(
            '{"document_id":null,"entities":[{"id":"x","type":"Disease","name":"Flu"}],"relations":[],"metadata":{}}'
        )
    with pytest.raises(StudentGraphValidationError, match="one JSON object"):
        parse_student_graph('[{"document_id":null,"entities":[],"relations":[],"metadata":{}}]')
