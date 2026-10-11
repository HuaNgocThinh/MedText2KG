"""Build and audit deterministic text-only R2-06 SFT records."""

import json
from collections import Counter
from collections.abc import Iterable

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.filtering_models import AcceptedRecord
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.io import stable_json
from medtext2kg.student.models import (
    DatasetAuditResult,
    StudentMessage,
    StudentSFTRecord,
)
from medtext2kg.student.parser import parse_student_graph
from medtext2kg.student.prompts import (
    STUDENT_SFT_PROMPT_VERSION,
    build_student_messages,
)
from medtext2kg.validation.ontology_validator import OntologyValidator

FORBIDDEN_RECORD_KEYS = {
    "gold_graph",
    "source_metadata",
    "ontology_context",
    "teacher_metadata",
    "semantic_comparison",
    "raw_teacher_response",
}
FORBIDDEN_RENDERED_MARKERS = {
    "gold differences",
    "gold_differences",
    "original_patient_id",
    "source metadata",
    "source row",
    "source_metadata",
    "source_row",
    "gold_graph",
    "ontology_context",
    "teacher metadata",
    "teacher model",
    "teacher provider",
    "teacher_metadata",
    "teacher_model",
    "teacher_provider",
    "semantic comparison",
    "semantic_comparison",
    "source_row_number",
    "patient_id",
    "diagnosis_label",
    "severity",
    "treatment_plan",
    "vitals",
    "heart_rate",
    "body_temperature",
    "blood_pressure",
    "oxygen_saturation",
}


class StudentDatasetError(ValueError):
    """The derived R2-06 dataset violates a frozen-data or leakage invariant."""


def sanitize_teacher_target(record: AcceptedRecord) -> str:
    """Remove non-inferable provenance while preserving semantic graph content."""
    original = record.final_teacher_output
    sanitized = original.model_copy(deep=True, update={"document_id": None, "metadata": {}})
    if sanitized.entities != original.entities or sanitized.relations != original.relations:
        raise StudentDatasetError(f"Target semantic content changed for {record.sample_id!r}")
    return stable_json(sanitized)


def format_student_record(sample: DatasetSample, accepted: AcceptedRecord) -> StudentSFTRecord:
    if sample.id != accepted.sample_id:
        raise StudentDatasetError("train and accepted sample IDs do not match")
    if sample.text != accepted.text:
        raise StudentDatasetError(f"Accepted text differs from train text for {sample.id!r}")
    messages = build_student_messages(sample.text)
    messages.append(StudentMessage(role="assistant", content=sanitize_teacher_target(accepted)))
    return StudentSFTRecord(
        sample_id=sample.id,
        prompt_version=STUDENT_SFT_PROMPT_VERSION,
        messages=messages,
    )


def build_student_records(
    train_samples: Iterable[DatasetSample],
    accepted_records: Iterable[AcceptedRecord],
) -> list[StudentSFTRecord]:
    """Join by ID and preserve authoritative train.jsonl order."""
    train = list(train_samples)
    accepted = list(accepted_records)
    train_ids = [sample.id for sample in train]
    accepted_ids = [record.sample_id for record in accepted]
    _reject_duplicates(train_ids, "train")
    _reject_duplicates(accepted_ids, "accepted")
    if set(train_ids) != set(accepted_ids):
        missing = sorted(set(train_ids) - set(accepted_ids))
        extra = sorted(set(accepted_ids) - set(train_ids))
        raise StudentDatasetError(
            f"Train and accepted ID sets differ; missing={missing[:5]}, extra={extra[:5]}"
        )
    accepted_by_id = {record.sample_id: record for record in accepted}
    return [format_student_record(sample, accepted_by_id[sample.id]) for sample in train]


def audit_student_records(
    records: Iterable[StudentSFTRecord],
    *,
    train_ids: set[str],
    validation_ids: set[str],
    test_ids: set[str],
    expected_count: int,
    validator: OntologyValidator | None = None,
) -> DatasetAuditResult:
    """Fail closed on split leakage, rendered metadata, or invalid targets."""
    rows = list(records)
    ids = [row.sample_id for row in rows]
    _reject_duplicates(ids, "derived Student dataset")
    id_set = set(ids)
    if len(rows) != expected_count:
        raise StudentDatasetError(f"Expected {expected_count} SFT rows, received {len(rows)}")
    if id_set != train_ids:
        raise StudentDatasetError("SFT IDs are not exactly the train split IDs")
    validation_overlap = id_set & validation_ids
    test_overlap = id_set & test_ids
    if validation_overlap:
        raise StudentDatasetError("Validation IDs leaked into the SFT dataset")
    if test_overlap:
        raise StudentDatasetError("Test IDs leaked into the SFT dataset")

    ontology_validator = validator or OntologyValidator(load_ontology())
    document_id_null_count = 0
    metadata_empty_count = 0
    graph_ir_parse_count = 0
    ontology_valid_count = 0
    for row in rows:
        if row.prompt_version != STUDENT_SFT_PROMPT_VERSION:
            raise StudentDatasetError(f"Unexpected prompt version for {row.sample_id!r}")
        dumped_keys = set(row.model_dump(mode="json"))
        if dumped_keys & FORBIDDEN_RECORD_KEYS:
            raise StudentDatasetError(f"Forbidden fields found for {row.sample_id!r}")
        rendered = "\n".join(message.content for message in row.messages)
        if row.sample_id in rendered:
            raise StudentDatasetError(f"sample_id rendered into messages for {row.sample_id!r}")
        rendered_casefold = rendered.casefold()
        found = sorted(
            marker for marker in FORBIDDEN_RENDERED_MARKERS if marker in rendered_casefold
        )
        if found:
            raise StudentDatasetError(
                f"Forbidden rendered field names for {row.sample_id!r}: {found}"
            )
        graph = parse_student_graph(row.messages[2].content)
        graph_ir_parse_count += 1
        if graph.document_id is None:
            document_id_null_count += 1
        else:
            raise StudentDatasetError(f"Target document_id is not null for {row.sample_id!r}")
        if graph.metadata == {}:
            metadata_empty_count += 1
        else:
            raise StudentDatasetError(f"Target metadata is not empty for {row.sample_id!r}")
        validation = ontology_validator.validate(graph)
        if not validation.is_valid:
            raise StudentDatasetError(f"Target violates ontology for {row.sample_id!r}")
        ontology_valid_count += 1

        assistant_payload = json.loads(row.messages[2].content)
        if any(key in assistant_payload for key in FORBIDDEN_RECORD_KEYS):
            raise StudentDatasetError(f"Forbidden target fields found for {row.sample_id!r}")

    return DatasetAuditResult(
        dataset_count=len(rows),
        train_id_count=len(train_ids),
        validation_overlap_count=len(validation_overlap),
        test_overlap_count=len(test_overlap),
        document_id_null_count=document_id_null_count,
        metadata_empty_count=metadata_empty_count,
        graph_ir_parse_count=graph_ir_parse_count,
        ontology_valid_count=ontology_valid_count,
    )


def _reject_duplicates(ids: list[str], label: str) -> None:
    duplicates = sorted(item for item, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise StudentDatasetError(f"Duplicate IDs in {label}: {duplicates[:5]}")
