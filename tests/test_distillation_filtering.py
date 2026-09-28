"""R2-05 acceptance, rejection, repair, leakage, and statistics tests."""

import json
from unittest.mock import MagicMock

import httpx
import pytest

from medtext2kg.distillation.filtering import DistillationQualityGate
from medtext2kg.distillation.filtering_models import (
    AcceptedRecord,
    RejectedRecord,
    RejectionReason,
    RepairAttemptStatus,
)
from medtext2kg.distillation.models import DistillationStatus
from medtext2kg.llm.base import TeacherProviderError
from medtext2kg.llm.models import CompletionResponse
from medtext2kg.llm.teacher import OpenAICompatibleProvider, TeacherLLM
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.validation.ontology_validator import OntologyValidator
from tests.distillation_fakes import SequencedProvider
from tests.filtering_fakes import (
    distillation_record,
    graph_with_target_identity,
    invalid_ontology_graph,
    medical_graph,
    repair_json,
)


def completion(content: str) -> CompletionResponse:
    return CompletionResponse(
        content=content,
        model="fake-repair-model",
        finish_reason="stop",
        input_tokens=20,
        output_tokens=10,
        total_tokens=30,
    )


def repair_gate(outcomes, *, max_attempts=2):
    provider = SequencedProvider(outcomes)
    teacher = TeacherLLM(provider, ontology=load_ontology())
    clock_values = iter(range(100))
    gate = DistillationQualityGate(
        teacher=teacher,
        enable_repair=True,
        max_repair_attempts=max_attempts,
        clock=lambda: float(next(clock_values)),
    )
    return gate, provider


def test_valid_semantic_match_is_accepted_without_teacher_call():
    provider = SequencedProvider([])
    gate = DistillationQualityGate(
        teacher=TeacherLLM(provider, ontology=load_ontology()),
        enable_repair=False,
    )

    result = gate.filter([distillation_record()])

    assert len(result.accepted) == 1
    assert result.rejected == []
    assert result.accepted[0].final_teacher_output.entities[0].id == "patient_1"
    assert provider.requests == []


def test_text_grounded_surface_match_is_accepted_without_repair_call():
    teacher_graph = graph_with_target_identity(
        surface_form="flu",
        canonical_name="Influenza",
    )
    gold_graph = graph_with_target_identity(
        surface_form="Flu",
        canonical_name="Flu",
        patient_id="patient:244",
        target_id="disease:flu",
    )
    provider = SequencedProvider([])
    gate = DistillationQualityGate(
        teacher=TeacherLLM(provider, ontology=load_ontology()),
        enable_repair=True,
    )

    decision = gate.filter_record(
        distillation_record(
            teacher_graph=teacher_graph,
            gold_graph=gold_graph,
            text="The patient has been diagnosed with flu.",
        )
    )

    assert isinstance(decision, AcceptedRecord)
    assert decision.semantic_comparison.semantic_exact_match
    assert provider.requests == []


def test_valid_semantic_mismatch_is_rejected_and_never_repaired():
    teacher_graph = medical_graph(target_name="Cold")
    provider = SequencedProvider([completion(repair_json())])
    gate = DistillationQualityGate(
        teacher=TeacherLLM(provider, ontology=load_ontology()),
        enable_repair=True,
    )

    decision = gate.filter_record(distillation_record(teacher_graph=teacher_graph))

    assert isinstance(decision, RejectedRecord)
    assert decision.rejection_reason is RejectionReason.SEMANTIC_MISMATCH
    assert decision.semantic_comparison is not None
    assert not decision.semantic_comparison.semantic_exact_match
    assert provider.requests == []


@pytest.mark.parametrize(
    ("status", "teacher_graph", "expected_reason"),
    [
        (
            DistillationStatus.PARSE_ERROR,
            None,
            RejectionReason.PARSE_ERROR_UNREPAIRED,
        ),
        (
            DistillationStatus.ONTOLOGY_INVALID,
            invalid_ontology_graph(),
            RejectionReason.ONTOLOGY_INVALID_UNREPAIRED,
        ),
    ],
)
def test_invalid_records_are_rejected_without_repair_by_default(
    status,
    teacher_graph,
    expected_reason,
):
    record = distillation_record(status=status, teacher_graph=teacher_graph)

    decision = DistillationQualityGate().filter_record(record)

    assert decision.rejection_reason is expected_reason
    assert decision.repair_attempts == []


def test_parse_error_successful_repair_is_accepted_after_schema_and_ontology_validation():
    gate, provider = repair_gate([completion(repair_json())])
    record = distillation_record(status=DistillationStatus.PARSE_ERROR)

    decision = gate.filter_record(record)

    assert isinstance(decision, AcceptedRecord)
    assert decision.original_teacher_status is DistillationStatus.PARSE_ERROR
    assert len(decision.repair_attempts) == 1
    assert decision.repair_attempts[0].status is RepairAttemptStatus.VALID
    assert decision.repair_attempts[0].validation is not None
    assert decision.repair_attempts[0].validation.is_valid
    assert OntologyValidator(load_ontology()).validate(decision.final_teacher_output).is_valid
    assert len(provider.requests) == 1


def test_ontology_invalid_successful_repair_is_accepted():
    gate, _ = repair_gate([completion(repair_json())])
    record = distillation_record(
        status=DistillationStatus.ONTOLOGY_INVALID,
        teacher_graph=invalid_ontology_graph(),
    )

    decision = gate.filter_record(record)

    assert isinstance(decision, AcceptedRecord)
    assert decision.original_teacher_status is DistillationStatus.ONTOLOGY_INVALID
    assert decision.semantic_comparison.semantic_exact_match


def test_repaired_valid_graph_with_semantic_mismatch_is_rejected_without_second_call():
    repaired_mismatch = repair_json(medical_graph(target_name="Cold", document_id=None))
    gate, provider = repair_gate(
        [completion(repaired_mismatch), completion(repair_json())],
        max_attempts=2,
    )

    decision = gate.filter_record(distillation_record(status=DistillationStatus.PARSE_ERROR))

    assert decision.rejection_reason is RejectionReason.REPAIR_SEMANTIC_MISMATCH
    assert len(decision.repair_attempts) == 1
    assert len(provider.requests) == 1


def test_repair_max_attempts_are_respected_without_infinite_loop():
    gate, provider = repair_gate(
        [completion("not-json"), completion('{"still":"not graph"}')],
        max_attempts=2,
    )

    decision = gate.filter_record(distillation_record(status=DistillationStatus.PARSE_ERROR))

    assert decision.rejection_reason is RejectionReason.REPAIR_PARSE_ERROR
    assert len(decision.repair_attempts) == 2
    assert len(provider.requests) == 2


def test_repair_provider_failure_is_bounded_and_explicit():
    gate, provider = repair_gate(
        [TeacherProviderError("temporary"), TeacherProviderError("still unavailable")],
        max_attempts=2,
    )

    decision = gate.filter_record(distillation_record(status=DistillationStatus.PARSE_ERROR))

    assert decision.rejection_reason is RejectionReason.REPAIR_PROVIDER_ERROR
    assert len(decision.repair_attempts) == 2
    assert len(provider.requests) == 2


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (DistillationStatus.PROVIDER_ERROR, RejectionReason.PROVIDER_ERROR),
        (DistillationStatus.RETRIEVAL_ERROR, RejectionReason.RETRIEVAL_ERROR),
    ],
)
def test_provider_and_retrieval_errors_are_rejected_without_regeneration(status, reason):
    provider = SequencedProvider([])
    gate = DistillationQualityGate(
        teacher=TeacherLLM(provider, ontology=load_ontology()),
        enable_repair=False,
    )

    decision = gate.filter_record(distillation_record(status=status))

    assert decision.rejection_reason is reason
    assert provider.requests == []


def test_gold_graph_and_hidden_gold_metadata_never_reach_repair_prompts():
    gold = medical_graph(
        patient_id="GOLD_PATIENT_ID_SECRET",
        target_id="gold_disease",
        target_name="GOLD_ENTITY_SECRET",
    ).model_copy(update={"metadata": {"source_metadata": "HIDDEN_SOURCE_METADATA"}})
    record = distillation_record(
        status=DistillationStatus.PARSE_ERROR,
        gold_graph=gold,
        text="The patient has flu.",
    )
    gate, provider = repair_gate([completion(repair_json())])

    gate.filter_record(record)

    request = provider.requests[0]
    prompt = request.system_prompt + request.user_prompt
    assert "GOLD_PATIENT_ID_SECRET" not in prompt
    assert "GOLD_ENTITY_SECRET" not in prompt
    assert "HIDDEN_SOURCE_METADATA" not in prompt
    assert "gold_graph" not in prompt
    assert "missing_entities" not in prompt
    assert "extra_relations" not in prompt
    assert set(json.loads(request.user_prompt.splitlines()[-1])) == {
        "medical_text",
        "previous_teacher_output",
        "deterministic_validation_errors",
    }


def test_provider_thought_signature_is_not_persisted_in_repair_history():
    response = httpx.Response(
        200,
        json={
            "model": "gemini-compatible-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": repair_json(),
                        "extra_content": {
                            "google": {"thought_signature": "PRIVATE_THOUGHT_SIGNATURE"}
                        },
                    },
                }
            ],
        },
        request=httpx.Request("POST", "https://teacher.example.test/chat/completions"),
    )
    http_client = MagicMock(spec=httpx.Client)
    http_client.post.return_value = response
    teacher = TeacherLLM(
        OpenAICompatibleProvider(
            base_url="https://teacher.example.test",
            api_key="secret",
            model="gemini-compatible-model",
            http_client=http_client,
        ),
        ontology=load_ontology(),
    )
    gate = DistillationQualityGate(teacher=teacher, enable_repair=True)

    decision = gate.filter_record(distillation_record(status=DistillationStatus.PARSE_ERROR))

    serialized = decision.model_dump_json()
    assert "thought_signature" not in serialized
    assert "PRIVATE_THOUGHT_SIGNATURE" not in serialized
    assert decision.repair_attempts[0].status is RepairAttemptStatus.VALID


def test_semantic_gold_diff_is_never_used_as_feedback():
    provider = SequencedProvider([completion(repair_json())])
    gate = DistillationQualityGate(
        teacher=TeacherLLM(provider, ontology=load_ontology()),
        enable_repair=True,
    )
    mismatch = distillation_record(teacher_graph=medical_graph(target_name="Cold"))

    decision = gate.filter_record(mismatch)

    assert decision.rejection_reason is RejectionReason.SEMANTIC_MISMATCH
    assert provider.requests == []


def test_statistics_account_for_every_record_and_every_rejection_reason():
    records = [
        distillation_record(sample_id="accepted"),
        distillation_record(
            sample_id="mismatch",
            teacher_graph=medical_graph(target_name="Cold", document_id="mismatch"),
            gold_graph=medical_graph(
                patient_id="patient:2",
                target_id="disease:flu",
                document_id="mismatch",
            ),
        ),
        distillation_record(status=DistillationStatus.PARSE_ERROR, sample_id="parse"),
        distillation_record(status=DistillationStatus.PROVIDER_ERROR, sample_id="provider"),
        distillation_record(status=DistillationStatus.RETRIEVAL_ERROR, sample_id="retrieval"),
    ]

    result = DistillationQualityGate().filter(records)

    assert result.statistics.total_records == 5
    assert result.statistics.accepted_count == 1
    assert result.statistics.rejected_count == 4
    assert result.statistics.entity_exact_match_count == 1
    assert result.statistics.relation_exact_match_count == 1
    assert result.statistics.semantic_exact_match_count == 1
    assert result.statistics.semantic_mismatch_count == 1
    assert result.statistics.repair_candidates == 1
    assert result.statistics.repair_attempted_count == 0
    assert result.statistics.repair_success_rate is None
    all_ids = {record.sample_id for record in [*result.accepted, *result.rejected]}
    assert all_ids == {record.sample_id for record in records}
    assert not (
        {record.sample_id for record in result.accepted}
        & {record.sample_id for record in result.rejected}
    )


def test_statistics_capture_successful_repair_without_fabricating_provider_metadata():
    gate, _ = repair_gate([completion(repair_json())])

    result = gate.filter([distillation_record(status=DistillationStatus.PARSE_ERROR)])

    stats = result.statistics
    assert stats.repair_candidates == 1
    assert stats.repair_attempted_count == 1
    assert stats.repair_generation_count == 1
    assert stats.repair_success_count == 1
    assert stats.repair_failure_count == 0
    assert stats.repair_success_rate == 1
    assert stats.repair_prompt_version == "teacher_repair_v1"
    assert stats.repair_teacher_provider == "fake_teacher"
    assert stats.repair_teacher_model == "fake-repair-model"
