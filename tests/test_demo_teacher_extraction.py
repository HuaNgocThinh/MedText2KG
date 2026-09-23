"""Tests for the non-persisting Teacher extraction demo."""

from unittest.mock import MagicMock, patch

from medtext2kg.schemas.graph import GraphIR
from medtext2kg.services.extraction import (
    ExtractionFailure,
    ExtractionFailureCode,
    ExtractionResult,
    ExtractionServiceError,
    TeacherMetadata,
)
from medtext2kg.validation.models import ValidationResult
from scripts.demo_teacher_extraction import main


def successful_result():
    return ExtractionResult(
        graph=GraphIR(
            document_id="demo-doc",
            entities=[
                {
                    "id": "patient_1",
                    "type": "Patient",
                    "properties": {"patient_id": "P001"},
                },
                {
                    "id": "disease_1",
                    "type": "Disease",
                    "canonical_name": "Hypertension",
                },
            ],
            relations=[
                {
                    "source": "patient_1",
                    "relation": "HAS_DISEASE",
                    "target": "disease_1",
                }
            ],
        ),
        validation=ValidationResult(is_valid=True),
        teacher_metadata=TeacherMetadata(
            provider="stub_provider",
            model="stub-model",
            latency_ms=12.5,
            prompt_version="test-prompt-v1",
            finish_reason="stop",
        ),
    )


def service_context(service):
    context = MagicMock()
    context.__enter__.return_value = service
    context.__exit__.return_value = None
    return context


def test_demo_prints_graph_validation_and_teacher_metadata(capsys):
    service = MagicMock()
    service.extract.return_value = successful_result()
    context = service_context(service)

    with patch(
        "scripts.demo_teacher_extraction.create_extraction_service",
        return_value=context,
    ) as factory:
        exit_code = main(["--text", "Patient has hypertension.", "--document-id", "demo-doc"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "GraphIR:" in output
    assert '"canonical_name": "Hypertension"' in output
    assert "Validation result:" in output
    assert '"is_valid": true' in output
    assert "Teacher metadata:" in output
    assert '"provider": "stub_provider"' in output
    assert "No database persistence was performed" in output
    factory.assert_called_once_with()
    service.extract.assert_called_once_with("Patient has hypertension.", document_id="demo-doc")


def test_demo_prints_structured_failure_and_returns_nonzero(capsys):
    failure = ExtractionFailure(
        code=ExtractionFailureCode.MALFORMED_JSON,
        message="Teacher returned malformed JSON.",
        teacher_metadata=TeacherMetadata(
            provider="stub_provider",
            model="stub-model",
            latency_ms=5,
            prompt_version="test-prompt-v1",
        ),
    )
    service = MagicMock()
    service.extract.side_effect = ExtractionServiceError(failure)

    with patch(
        "scripts.demo_teacher_extraction.create_extraction_service",
        return_value=service_context(service),
    ):
        exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "Extraction failed:" in captured.err
    assert '"code": "MALFORMED_JSON"' in captured.err
