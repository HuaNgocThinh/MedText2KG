"""Deterministic leakage and integrity audit for R3 hard-dataset records."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from medtext2kg.benchmark.dataset_models import (
    R3DatasetModel,
    R3DatasetRecord,
    canonical_json_bytes,
)
from medtext2kg.benchmark.difficulty import DifficultyTag
from medtext2kg.validation.ontology_validator import OntologyValidator


class AuditIssue(R3DatasetModel):
    code: str
    message: str
    sample_ids: tuple[str, ...] = ()


class DatasetAuditReport(R3DatasetModel):
    valid: bool
    total_records: int
    unique_sample_ids: int
    duplicate_sample_ids: int
    split_counts: dict[str, int]
    difficulty_distribution: dict[str, int]
    semantic_preservation_distribution: dict[str, int]
    gold_graph_valid_count: int
    duplicate_text_cross_split_count: int
    semantic_group_leakage_count: int
    semantic_template_leakage_count: int
    parent_lineage_leakage_count: int
    duplicate_generated_variant_count: int
    unknown_difficulty_tag_count: int
    malformed_record_count: int
    issues: tuple[AuditIssue, ...]


def normalized_text_sha256(text: str) -> str:
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _cross_split_groups(
    records: tuple[R3DatasetRecord, ...],
    value_getter,
) -> dict[str, tuple[str, ...]]:
    splits_by_value: dict[str, set[str]] = defaultdict(set)
    samples_by_value: dict[str, set[str]] = defaultdict(set)
    for record in records:
        value = value_getter(record)
        splits_by_value[value].add(record.split)
        samples_by_value[value].add(record.sample_id)
    return {
        value: tuple(sorted(samples_by_value[value]))
        for value, splits in sorted(splits_by_value.items())
        if len(splits) > 1
    }


def _issue_groups(
    code: str,
    description: str,
    groups: dict[str, tuple[str, ...]],
) -> list[AuditIssue]:
    return [
        AuditIssue(
            code=code,
            message=f"{description} crosses splits for key {key!r}",
            sample_ids=sample_ids,
        )
        for key, sample_ids in groups.items()
    ]


def audit_r3_records(
    records: Iterable[R3DatasetRecord],
    validator: OntologyValidator,
    *,
    malformed_record_count: int = 0,
    unknown_difficulty_tag_count: int = 0,
    parse_issues: Iterable[AuditIssue] = (),
) -> DatasetAuditReport:
    ordered = tuple(records)
    issues = list(parse_issues)

    id_counts = Counter(record.sample_id for record in ordered)
    duplicate_ids = tuple(sorted(sample_id for sample_id, count in id_counts.items() if count > 1))
    if duplicate_ids:
        issues.append(
            AuditIssue(
                code="DUPLICATE_SAMPLE_ID",
                message="Generated sample IDs must be unique",
                sample_ids=duplicate_ids,
            )
        )

    gold_valid_count = 0
    for record in ordered:
        validation = validator.validate(record.gold_graph)
        if validation.is_valid:
            gold_valid_count += 1
        else:
            issues.append(
                AuditIssue(
                    code="ONTOLOGY_INVALID_GOLD",
                    message=(
                        f"Gold GraphIR failed ontology validation: "
                        f"{[error.code for error in validation.errors]}"
                    ),
                    sample_ids=(record.sample_id,),
                )
            )

    text_leaks = _cross_split_groups(ordered, lambda item: normalized_text_sha256(item.text))
    group_leaks = _cross_split_groups(ordered, lambda item: item.semantic_group_id)
    template_leaks = _cross_split_groups(ordered, lambda item: item.semantic_template_id)

    splits_by_lineage: dict[str, set[str]] = defaultdict(set)
    samples_by_lineage: dict[str, set[str]] = defaultdict(set)
    for record in ordered:
        for lineage_id in {record.parent_sample_id, record.source_sample_id}:
            splits_by_lineage[lineage_id].add(record.split)
            samples_by_lineage[lineage_id].add(record.sample_id)
    lineage_leaks = {
        lineage_id: tuple(sorted(samples_by_lineage[lineage_id]))
        for lineage_id, splits in sorted(splits_by_lineage.items())
        if len(splits) > 1
    }

    issues.extend(_issue_groups("DUPLICATE_TEXT_CROSS_SPLIT", "Normalized text", text_leaks))
    issues.extend(_issue_groups("SEMANTIC_GROUP_LEAKAGE", "Semantic group", group_leaks))
    issues.extend(_issue_groups("SEMANTIC_TEMPLATE_LEAKAGE", "Semantic template", template_leaks))
    issues.extend(_issue_groups("PARENT_LINEAGE_LEAKAGE", "Parent/source lineage", lineage_leaks))

    variant_groups: dict[tuple[str, DifficultyTag, int], list[str]] = defaultdict(list)
    for record in ordered:
        key = (
            record.parent_sample_id,
            record.perturbation_type,
            record.provenance.variant_index,
        )
        variant_groups[key].append(record.sample_id)
    duplicate_variants = {
        key: tuple(sorted(sample_ids))
        for key, sample_ids in sorted(
            variant_groups.items(), key=lambda item: (item[0][0], item[0][1].value, item[0][2])
        )
        if len(sample_ids) > 1
    }
    for key, sample_ids in duplicate_variants.items():
        issues.append(
            AuditIssue(
                code="DUPLICATE_GENERATED_VARIANT",
                message=(
                    "Parent, perturbation, and variant index must identify one record: "
                    f"{key[0]}:{key[1].value}:{key[2]}"
                ),
                sample_ids=sample_ids,
            )
        )

    split_counts = Counter(record.split for record in ordered)
    difficulty_counts = Counter(tag.value for record in ordered for tag in record.difficulty_tags)
    preservation_counts = Counter(record.semantic_preservation.value for record in ordered)
    sorted_issues = tuple(
        sorted(issues, key=lambda item: (item.code, item.sample_ids, item.message))
    )
    return DatasetAuditReport(
        valid=not sorted_issues,
        total_records=len(ordered) + malformed_record_count,
        unique_sample_ids=len(id_counts),
        duplicate_sample_ids=len(duplicate_ids),
        split_counts=dict(sorted(split_counts.items())),
        difficulty_distribution=dict(sorted(difficulty_counts.items())),
        semantic_preservation_distribution=dict(sorted(preservation_counts.items())),
        gold_graph_valid_count=gold_valid_count,
        duplicate_text_cross_split_count=len(text_leaks),
        semantic_group_leakage_count=len(group_leaks),
        semantic_template_leakage_count=len(template_leaks),
        parent_lineage_leakage_count=len(lineage_leaks),
        duplicate_generated_variant_count=len(duplicate_variants),
        unknown_difficulty_tag_count=unknown_difficulty_tag_count,
        malformed_record_count=malformed_record_count,
        issues=sorted_issues,
    )


def load_and_audit_r3_dataset(
    path: str | Path,
    validator: OntologyValidator,
) -> DatasetAuditReport:
    input_path = Path(path)
    records: list[R3DatasetRecord] = []
    parse_issues: list[AuditIssue] = []
    malformed_count = 0
    unknown_tag_count = 0
    with input_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            payload = None
            try:
                payload = json.loads(line)
                records.append(R3DatasetRecord.model_validate(payload))
            except (json.JSONDecodeError, ValidationError, TypeError) as exc:
                malformed_count += 1
                raw_tags = payload.get("difficulty_tags", []) if isinstance(payload, dict) else []
                for raw_tag in raw_tags if isinstance(raw_tags, list) else []:
                    try:
                        DifficultyTag(raw_tag)
                    except (TypeError, ValueError):
                        unknown_tag_count += 1
                parse_issues.append(
                    AuditIssue(
                        code="MALFORMED_RECORD",
                        message=f"Line {line_number} is malformed: {exc}",
                        sample_ids=(f"line:{line_number}",),
                    )
                )
    return audit_r3_records(
        records,
        validator,
        malformed_record_count=malformed_count,
        unknown_difficulty_tag_count=unknown_tag_count,
        parse_issues=parse_issues,
    )


def audit_json_bytes(report: DatasetAuditReport) -> bytes:
    return canonical_json_bytes(report)
