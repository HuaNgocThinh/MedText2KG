"""Typed contracts for durable R2-04 records and statistics."""

from datetime import datetime, timezone
from typing import get_args

import pytest
from pydantic import ValidationError

from medtext2kg.distillation.models import (
    DistillationError,
    DistillationRecord,
    DistillationStatus,
    GenerationStatistics,
    TeacherGenerationMetadata,
)
from medtext2kg.retrieval.models import OntologyContext
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationResult
from tests.distillation_fakes import fake_ontology_context


def metadata() -> TeacherGenerationMetadata:
    return TeacherGenerationMetadata(
        teacher_provider="fake_teacher",
        teacher_model="fake-model",
        prompt_version="teacher_distillation_v2",
        ontology_version="1.0.0",
        retrieval_embedding_model="fake-embedder",
        generation_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attempt_count=1,
    )


def valid_record() -> DistillationRecord:
    graph = GraphIR(document_id="sample-1")
    return DistillationRecord(
        sample_id="sample-1",
        source="fixture",
        text="Explicit source text.",
        ontology_context=fake_ontology_context(),
        gold_graph=GraphIR(document_id="sample-1"),
        teacher_output=graph,
        validation=ValidationResult(is_valid=True),
        status=DistillationStatus.VALID,
        raw_teacher_response="{}",
        teacher_metadata=metadata(),
    )


def test_record_reuses_existing_graph_context_and_validation_models():
    record = valid_record()

    assert isinstance(record.gold_graph, GraphIR)
    assert isinstance(record.teacher_output, GraphIR)
    assert isinstance(record.ontology_context, OntologyContext)
    assert isinstance(record.validation, ValidationResult)
    assert GraphIR in get_args(DistillationRecord.model_fields["teacher_output"].annotation)
    assert OntologyContext in get_args(
        DistillationRecord.model_fields["ontology_context"].annotation
    )


def test_all_required_status_values_are_stable_strings():
    assert {status.value for status in DistillationStatus} >= {
        "valid",
        "ontology_invalid",
        "parse_error",
        "provider_error",
    }


def test_valid_record_requires_successful_validation():
    values = valid_record().model_dump()
    values["validation"] = {"is_valid": False, "errors": []}

    with pytest.raises(ValidationError, match="successful ontology validation"):
        DistillationRecord.model_validate(values)


def test_parse_error_requires_raw_response_and_error_details():
    values = valid_record().model_dump()
    values.update(
        {
            "status": "parse_error",
            "teacher_output": None,
            "validation": None,
            "raw_teacher_response": None,
            "error": DistillationError(code="PARSE", message="bad output"),
        }
    )

    with pytest.raises(ValidationError, match="raw_teacher_response"):
        DistillationRecord.model_validate(values)


def test_statistics_reject_inconsistent_status_totals():
    with pytest.raises(ValidationError, match="status counts"):
        GenerationStatistics(
            total_input_samples=2,
            processed_samples=2,
            valid_count=1,
            ontology_invalid_count=0,
            parse_error_count=0,
            provider_error_count=0,
            valid_rate=0.5,
            prompt_version="teacher_distillation_v2",
            teacher_provider="fake",
        )


def test_statistics_reject_attempt_counts_that_cannot_describe_provider_calls():
    with pytest.raises(ValidationError, match="retry_attempt_count"):
        GenerationStatistics(
            total_input_samples=0,
            processed_samples=0,
            valid_count=0,
            ontology_invalid_count=0,
            parse_error_count=0,
            provider_error_count=0,
            valid_rate=0,
            prompt_version="teacher_distillation_v2",
            teacher_provider="fake",
            provider_attempt_count=1,
            retry_attempt_count=2,
        )


def test_generation_timestamp_must_be_timezone_aware():
    values = metadata().model_dump()
    values["generation_timestamp"] = datetime(2026, 1, 1)

    with pytest.raises(ValidationError, match="timezone-aware"):
        TeacherGenerationMetadata.model_validate(values)
