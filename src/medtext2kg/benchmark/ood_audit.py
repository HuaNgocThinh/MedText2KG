"""Deterministic integrity and leakage audit for R3-04 OOD records."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

from pydantic import ValidationError

from medtext2kg.benchmark.ood_models import OODDatasetRecord, OODModel, canonical_json_bytes
from medtext2kg.benchmark.ood_terminology import MAPPING_BY_ID
from medtext2kg.validation.ontology_validator import OntologyValidator


class OODAuditIssue(OODModel):
    code: str
    message: str
    sample_ids: tuple[str, ...] = ()


class OODAuditReport(OODModel):
    valid: bool
    total_records: int
    unique_sample_ids: int
    duplicate_sample_ids: int
    split_counts: dict[str, int]
    shift_family_distribution: dict[str, int]
    shift_type_distribution: dict[str, int]
    terminology_mapping_distribution: dict[str, int]
    domain_style_distribution: dict[str, int]
    gold_graph_valid_count: int
    semantic_preservation_violation_count: int
    ontology_invalid_count: int
    malformed_count: int
    unknown_mapping_count: int
    duplicate_transformed_variant_count: int
    exact_text_cross_split_leakage_count: int
    parent_lineage_leakage_count: int
    semantic_group_leakage_count: int
    semantic_template_leakage_count: int
    issues: tuple[OODAuditIssue, ...]


def _text_hash(text: str) -> str:
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def _cross_split(
    records: tuple[OODDatasetRecord, ...], getter: Callable[[OODDatasetRecord], str]
) -> dict[str, tuple[str, ...]]:
    splits: dict[str, set[str]] = defaultdict(set)
    samples: dict[str, set[str]] = defaultdict(set)
    for record in records:
        key = getter(record)
        splits[key].add(record.split)
        samples[key].add(record.sample_id)
    return {key: tuple(sorted(samples[key])) for key in sorted(splits) if len(splits[key]) > 1}


def _leak_issues(code: str, label: str, groups: dict[str, tuple[str, ...]]) -> list[OODAuditIssue]:
    return [
        OODAuditIssue(
            code=code,
            message=f"{label} crosses splits for key {key!r}",
            sample_ids=sample_ids,
        )
        for key, sample_ids in groups.items()
    ]


def audit_ood_records(
    records: Iterable[OODDatasetRecord],
    validator: OntologyValidator,
    *,
    malformed_count: int = 0,
    semantic_preservation_violation_count: int = 0,
    parse_issues: Iterable[OODAuditIssue] = (),
) -> OODAuditReport:
    ordered = tuple(records)
    issues = list(parse_issues)
    id_counts = Counter(record.sample_id for record in ordered)
    duplicate_ids = tuple(sorted(key for key, count in id_counts.items() if count > 1))
    if duplicate_ids:
        issues.append(
            OODAuditIssue(
                code="DUPLICATE_SAMPLE_ID",
                message="Sample IDs must be unique",
                sample_ids=duplicate_ids,
            )
        )

    gold_valid = 0
    ontology_invalid = 0
    unknown_mappings: list[str] = []
    for record in ordered:
        validation = validator.validate(record.gold_graph)
        if validation.is_valid:
            gold_valid += 1
        else:
            ontology_invalid += 1
            issues.append(
                OODAuditIssue(
                    code="ONTOLOGY_INVALID_GOLD",
                    message=(
                        "Gold failed ontology validation: "
                        f"{[error.code for error in validation.errors]}"
                    ),
                    sample_ids=(record.sample_id,),
                )
            )
        if record.terminology_mapping_id and record.terminology_mapping_id not in MAPPING_BY_ID:
            unknown_mappings.append(record.sample_id)
    if unknown_mappings:
        issues.append(
            OODAuditIssue(
                code="UNKNOWN_TERMINOLOGY_MAPPING",
                message="Lexical record uses an unknown mapping",
                sample_ids=tuple(sorted(unknown_mappings)),
            )
        )

    text_leaks = _cross_split(ordered, lambda item: _text_hash(item.text))
    parent_leaks = _cross_split(ordered, lambda item: item.parent_sample_id)
    group_leaks = _cross_split(ordered, lambda item: item.semantic_group_id)
    template_leaks = _cross_split(ordered, lambda item: item.semantic_template_id)
    issues.extend(_leak_issues("EXACT_TEXT_CROSS_SPLIT", "Normalized text", text_leaks))
    issues.extend(_leak_issues("PARENT_LINEAGE_LEAKAGE", "Parent lineage", parent_leaks))
    issues.extend(_leak_issues("SEMANTIC_GROUP_LEAKAGE", "Semantic group", group_leaks))
    issues.extend(_leak_issues("SEMANTIC_TEMPLATE_LEAKAGE", "Semantic template", template_leaks))

    variants: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    for record in ordered:
        variants[
            (record.parent_sample_id, record.shift_type, record.provenance.variant_index)
        ].append(record.sample_id)
    duplicate_variants = {
        key: tuple(sorted(value)) for key, value in sorted(variants.items()) if len(value) > 1
    }
    for key, sample_ids in duplicate_variants.items():
        issues.append(
            OODAuditIssue(
                code="DUPLICATE_TRANSFORMED_VARIANT",
                message=f"Duplicate parent/shift/variant: {key}",
                sample_ids=sample_ids,
            )
        )

    if semantic_preservation_violation_count:
        issues.append(
            OODAuditIssue(
                code="SEMANTIC_PRESERVATION_VIOLATION",
                message="One or more records do not declare strict semantic preservation",
            )
        )
    sorted_issues = tuple(
        sorted(issues, key=lambda item: (item.code, item.sample_ids, item.message))
    )
    return OODAuditReport(
        valid=not sorted_issues,
        total_records=len(ordered) + malformed_count,
        unique_sample_ids=len(id_counts),
        duplicate_sample_ids=len(duplicate_ids),
        split_counts=dict(sorted(Counter(record.split for record in ordered).items())),
        shift_family_distribution=dict(
            sorted(Counter(record.shift_family.value for record in ordered).items())
        ),
        shift_type_distribution=dict(
            sorted(Counter(record.shift_type for record in ordered).items())
        ),
        terminology_mapping_distribution=dict(
            sorted(
                Counter(
                    record.terminology_mapping_id
                    for record in ordered
                    if record.terminology_mapping_id
                ).items()
            )
        ),
        domain_style_distribution=dict(
            sorted(
                Counter(
                    record.domain_style.value for record in ordered if record.domain_style
                ).items()
            )
        ),
        gold_graph_valid_count=gold_valid,
        semantic_preservation_violation_count=semantic_preservation_violation_count,
        ontology_invalid_count=ontology_invalid,
        malformed_count=malformed_count,
        unknown_mapping_count=len(unknown_mappings),
        duplicate_transformed_variant_count=len(duplicate_variants),
        exact_text_cross_split_leakage_count=len(text_leaks),
        parent_lineage_leakage_count=len(parent_leaks),
        semantic_group_leakage_count=len(group_leaks),
        semantic_template_leakage_count=len(template_leaks),
        issues=sorted_issues,
    )


def load_and_audit_ood_dataset(path: str | Path, validator: OntologyValidator) -> OODAuditReport:
    records: list[OODDatasetRecord] = []
    issues: list[OODAuditIssue] = []
    malformed = 0
    preservation_violations = 0
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if isinstance(payload, dict) and payload.get("semantic_preserving") is not True:
                    preservation_violations += 1
                records.append(OODDatasetRecord.model_validate(payload))
            except (json.JSONDecodeError, ValidationError, TypeError) as exc:
                malformed += 1
                issues.append(
                    OODAuditIssue(
                        code="MALFORMED_RECORD",
                        message=f"Line {line_number} is malformed: {exc}",
                        sample_ids=(f"line:{line_number}",),
                    )
                )
    return audit_ood_records(
        records,
        validator,
        malformed_count=malformed,
        semantic_preservation_violation_count=preservation_violations,
        parse_issues=issues,
    )


def ood_audit_json_bytes(report: OODAuditReport) -> bytes:
    return canonical_json_bytes(report)
