"""Deterministic full-dataset integrity and leakage audit for R2-07 KD."""

import statistics
from collections.abc import Iterable, Iterator
from typing import Any

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.filtering_models import AcceptedRecord
from medtext2kg.ontology.models import Ontology
from medtext2kg.retrieval.models import OntologyRetrievalConfig
from medtext2kg.student.kd_models import (
    StudentKDCandidateCountSummary,
    StudentKDIntegrityAudit,
    StudentKDLeakageAudit,
)
from medtext2kg.student.kd_prompts import (
    STUDENT_KD_PROMPT_VERSION,
    STUDENT_KD_SYSTEM_PROMPT,
)
from medtext2kg.student.models import StudentSFTRecord
from medtext2kg.student.parser import parse_student_graph
from medtext2kg.validation.ontology_validator import OntologyValidator

_CONTEXT_HEADER = "Ontology schema context (schema guidance only; not factual evidence):"
_EXPECTED_ROLES = ["system", "user", "assistant"]


class StudentKDIntegrityError(ValueError):
    """A generated full KD dataset violates its frozen scientific contract."""


def audit_student_kd_records(
    train_samples: Iterable[DatasetSample],
    accepted_records: Iterable[AcceptedRecord],
    records: Iterable[StudentSFTRecord],
    *,
    retrieval_config: OntologyRetrievalConfig,
    ontology: Ontology,
) -> StudentKDIntegrityAudit:
    """Audit full train records without consulting validation or test data."""
    train = [DatasetSample.model_validate(sample) for sample in train_samples]
    accepted = [AcceptedRecord.model_validate(record) for record in accepted_records]
    output = [StudentSFTRecord.model_validate(record) for record in records]
    train_ids = [sample.id for sample in train]
    accepted_ids = [record.sample_id for record in accepted]
    output_ids = [record.sample_id for record in output]
    duplicate_count = len(output_ids) - len(set(output_ids))
    if len(train_ids) != len(set(train_ids)) or len(accepted_ids) != len(set(accepted_ids)):
        raise StudentKDIntegrityError("Source train and accepted IDs must be unique")
    if any(sample.split != "train" for sample in train):
        raise StudentKDIntegrityError("Integrity audit accepts the train split only")

    train_by_id = {sample.id: sample for sample in train}
    accepted_by_id = {record.sample_id: record for record in accepted}
    unknown_output = sorted(set(output_ids) - set(train_ids))
    if unknown_output:
        raise StudentKDIntegrityError(f"KD output contains unknown train IDs: {unknown_output[:5]}")
    missing_accepted = sorted(set(output_ids) - set(accepted_ids))
    if missing_accepted:
        raise StudentKDIntegrityError(
            f"KD output lacks accepted Teacher sources: {missing_accepted[:5]}"
        )

    allowed_entity_lines = {
        f"- {name}: {definition.description}": name
        for name, definition in retrieval_config.entities.items()
    }
    relations_by_name = {relation.name: relation for relation in ontology.relation_types}
    allowed_relation_lines: dict[str, str] = {}
    for name, definition in retrieval_config.relations.items():
        relation = relations_by_name.get(name)
        if relation is None:
            raise StudentKDIntegrityError(f"Retrieval config relation {name!r} is not in ontology")
        allowed_relation_lines[
            f"- {relation.domain} -[{name}]-> {relation.range}: {definition.description}"
        ] = name

    prompt_version_valid_count = 0
    message_order_valid_count = 0
    input_contract_match_count = 0
    graph_ir_parse_count = 0
    document_id_null_count = 0
    ontology_valid_count = 0
    target_match_count = 0
    empty_medical_text_count = 0
    empty_context_count = 0
    entity_candidate_counts: list[int] = []
    relation_candidate_counts: list[int] = []
    hidden_value_count = 0
    text_supported_overlap_count = 0
    schema_coincidence_count = 0
    unexpected_leak_count = 0
    target_copied_count = 0
    validator = OntologyValidator(ontology)

    for record in output:
        sample = train_by_id[record.sample_id]
        accepted_record = accepted_by_id[record.sample_id]
        if record.prompt_version == STUDENT_KD_PROMPT_VERSION:
            prompt_version_valid_count += 1
        if [message.role for message in record.messages] == _EXPECTED_ROLES:
            message_order_valid_count += 1
        system_content = record.messages[0].content
        user_content = record.messages[1].content
        target_content = record.messages[2].content
        if not sample.text.strip():
            empty_medical_text_count += 1
        context_text = _extract_context(user_content, sample.text)
        entity_names, relation_names = _audit_context(
            context_text,
            allowed_entity_lines=allowed_entity_lines,
            allowed_relation_lines=allowed_relation_lines,
            ontology=ontology,
        )
        if not entity_names and not relation_names:
            empty_context_count += 1
        entity_candidate_counts.append(len(entity_names))
        relation_candidate_counts.append(len(relation_names))
        if system_content != STUDENT_KD_SYSTEM_PROMPT:
            raise StudentKDIntegrityError(
                f"Unexpected system prompt for KD record {record.sample_id!r}"
            )
        expected_user = f"Medical text:\n{sample.text}\n\n{context_text}"
        if user_content != expected_user:
            raise StudentKDIntegrityError(
                f"Rendered input contract mismatch for KD record {record.sample_id!r}"
            )
        input_contract_match_count += 1

        target = parse_student_graph(target_content)
        graph_ir_parse_count += 1
        if target.document_id is None:
            document_id_null_count += 1
        if validator.validate(target).is_valid:
            ontology_valid_count += 1
        expected_target = accepted_record.final_teacher_output.model_copy(
            deep=True,
            update={"document_id": None},
        )
        if target == expected_target:
            target_match_count += 1
        if target_content in user_content:
            target_copied_count += 1

        nonmedical_input = f"{system_content}\n{context_text}"
        rendered_input = f"{system_content}\n{user_content}"
        for hidden_value in _hidden_values(sample):
            hidden_value_count += 1
            normalized_hidden = hidden_value.casefold()
            if normalized_hidden in sample.text.casefold():
                text_supported_overlap_count += 1
            elif normalized_hidden in nonmedical_input.casefold():
                schema_coincidence_count += 1
            elif normalized_hidden in rendered_input.casefold():
                unexpected_leak_count += 1

    audit = StudentKDIntegrityAudit(
        source_train_count=len(train),
        accepted_teacher_count=len(accepted),
        output_record_count=len(output),
        unique_sample_id_count=len(set(output_ids)),
        duplicate_sample_id_count=duplicate_count,
        unmatched_source_count=len(set(train_ids) - set(output_ids)),
        unmatched_accepted_count=len(set(accepted_ids) - set(output_ids)),
        prompt_version_valid_count=prompt_version_valid_count,
        message_order_valid_count=message_order_valid_count,
        input_contract_match_count=input_contract_match_count,
        graph_ir_parse_count=graph_ir_parse_count,
        document_id_null_count=document_id_null_count,
        ontology_valid_count=ontology_valid_count,
        accepted_teacher_target_match_count=target_match_count,
        empty_medical_text_count=empty_medical_text_count,
        empty_ontology_context_count=empty_context_count,
        source_order_matches=output_ids == train_ids,
        entity_candidates=_candidate_summary(entity_candidate_counts),
        relation_candidates=_candidate_summary(relation_candidate_counts),
        leakage=StudentKDLeakageAudit(
            compared_hidden_value_count=hidden_value_count,
            text_supported_overlap_count=text_supported_overlap_count,
            schema_or_instruction_coincidence_count=schema_coincidence_count,
            unexpected_leak_count=unexpected_leak_count,
            assistant_target_copied_to_user_count=target_copied_count,
        ),
    )
    _require_complete_clean_audit(audit)
    return audit


def _extract_context(user_content: str, medical_text: str) -> str:
    prefix = f"Medical text:\n{medical_text}\n\n"
    if not user_content.startswith(prefix):
        raise StudentKDIntegrityError("KD user input does not begin with the exact medical text")
    context = user_content[len(prefix) :]
    if not context:
        raise StudentKDIntegrityError("KD user input has no ontology context")
    return context


def _audit_context(
    context: str,
    *,
    allowed_entity_lines: dict[str, str],
    allowed_relation_lines: dict[str, str],
    ontology: Ontology,
) -> tuple[list[str], list[str]]:
    lines = context.splitlines()
    if len(lines) < 5 or lines[0] != _CONTEXT_HEADER or lines[1] != "Entity types:":
        raise StudentKDIntegrityError("Ontology context has an invalid header")
    try:
        relations_index = lines.index("Relations:", 2)
    except ValueError as exc:
        raise StudentKDIntegrityError("Ontology context has no Relations section") from exc
    entity_lines = lines[2:relations_index]
    relation_lines = lines[relations_index + 1 :]
    entity_names = _resolve_context_lines(
        entity_lines,
        allowed=allowed_entity_lines,
        empty_marker="- None retrieved",
        label="entity",
    )
    relation_names = _resolve_context_lines(
        relation_lines,
        allowed=allowed_relation_lines,
        empty_marker="- None retrieved",
        label="relation",
    )
    if entity_names != sorted(entity_names) or relation_names != sorted(relation_names):
        raise StudentKDIntegrityError(
            "Ontology context candidates are not deterministically sorted"
        )
    relation_definitions = {relation.name: relation for relation in ontology.relation_types}
    for relation_name in relation_names:
        relation = relation_definitions[relation_name]
        if relation.domain not in entity_names or relation.range not in entity_names:
            raise StudentKDIntegrityError(
                f"Ontology context relation {relation_name!r} lacks endpoint completion"
            )
    return entity_names, relation_names


def _resolve_context_lines(
    lines: list[str],
    *,
    allowed: dict[str, str],
    empty_marker: str,
    label: str,
) -> list[str]:
    if lines == [empty_marker]:
        return []
    if not lines or empty_marker in lines:
        raise StudentKDIntegrityError(f"Ontology context has invalid {label} candidates")
    unknown = [line for line in lines if line not in allowed]
    if unknown:
        raise StudentKDIntegrityError(f"Ontology context contains unknown {label} schema lines")
    names = [allowed[line] for line in lines]
    if len(names) != len(set(names)):
        raise StudentKDIntegrityError(f"Ontology context contains duplicate {label} candidates")
    return names


def _hidden_values(sample: DatasetSample) -> Iterator[str]:
    values: set[str] = {sample.id}
    values.update(_scalar_strings(sample.source_metadata))
    for hidden_graph in (sample.gold_graph, sample.teacher_output):
        if hidden_graph is not None:
            values.update(_scalar_strings(hidden_graph.model_dump(mode="json")))
    if sample.ontology_context is not None:
        values.update(_scalar_strings(sample.ontology_context))
    if sample.validation is not None:
        values.update(_scalar_strings(sample.validation.model_dump(mode="json")))
    yield from sorted(value for value in values if value)


def _scalar_strings(value: Any) -> set[str]:
    if isinstance(value, dict):
        result: set[str] = set()
        for child in value.values():
            result.update(_scalar_strings(child))
        return result
    if isinstance(value, (list, tuple, set)):
        result = set()
        for child in value:
            result.update(_scalar_strings(child))
        return result
    if isinstance(value, str):
        stripped = value.strip()
        return {stripped} if stripped else set()
    if type(value) in (int, float):
        return {str(value)}
    return set()


def _candidate_summary(counts: list[int]) -> StudentKDCandidateCountSummary:
    if not counts:
        return StudentKDCandidateCountSummary(minimum=0, mean=0, maximum=0)
    return StudentKDCandidateCountSummary(
        minimum=min(counts),
        mean=statistics.fmean(counts),
        maximum=max(counts),
    )


def _require_complete_clean_audit(audit: StudentKDIntegrityAudit) -> None:
    expected = audit.output_record_count
    failures: list[str] = []
    if audit.source_train_count != expected or audit.accepted_teacher_count != expected:
        failures.append("source, accepted, and output counts differ")
    for field_name in (
        "prompt_version_valid_count",
        "message_order_valid_count",
        "input_contract_match_count",
        "graph_ir_parse_count",
        "document_id_null_count",
        "ontology_valid_count",
        "accepted_teacher_target_match_count",
    ):
        if getattr(audit, field_name) != expected:
            failures.append(f"{field_name} does not cover every output record")
    if audit.unique_sample_id_count != expected or audit.duplicate_sample_id_count:
        failures.append("output sample IDs are not unique")
    if audit.unmatched_source_count or audit.unmatched_accepted_count:
        failures.append("source or accepted records are unmatched")
    if audit.empty_medical_text_count or audit.empty_ontology_context_count:
        failures.append("empty medical text or ontology context exists")
    if not audit.source_order_matches:
        failures.append("output order differs from train source order")
    if audit.leakage.unexpected_leak_count:
        failures.append("forbidden metadata-only values occur in rendered input")
    if audit.leakage.assistant_target_copied_to_user_count:
        failures.append("assistant target was copied into user input")
    if failures:
        raise StudentKDIntegrityError("; ".join(failures))
