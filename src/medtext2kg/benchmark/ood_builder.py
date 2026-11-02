"""Deterministic construction of R3-04 lexical and domain-shift records."""

import hashlib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from medtext2kg.benchmark.dataset_builder import atomic_write_bytes, sha256_bytes
from medtext2kg.benchmark.dataset_models import R3DatasetRecord
from medtext2kg.benchmark.domain_shift import (
    DOMAIN_OPERATOR_VERSIONS,
    UnsafeDomainRendering,
    render_domain_style,
)
from medtext2kg.benchmark.ood_audit import OODAuditReport, audit_ood_records, ood_audit_json_bytes
from medtext2kg.benchmark.ood_models import (
    DOMAIN_SHIFT_VERSION,
    OOD_DATASET_ID,
    OOD_GENERATOR_VERSION,
    OOD_SCHEMA_VERSION,
    TERMINOLOGY_VERSION,
    DomainStyle,
    OODAuditSummary,
    OODConfig,
    OODDatasetRecord,
    OODGenerationFailure,
    OODManifest,
    OODProvenance,
    ShiftFamily,
    TerminologyCoverage,
    canonical_json_bytes,
    serialize_ood_records,
    source_record_is_eligible,
)
from medtext2kg.benchmark.ood_terminology import (
    AmbiguousTerminologyError,
    TerminologyNotApplicable,
    apply_lexical_ood,
)
from medtext2kg.ontology.r3_schema import load_r3_ontology
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.ontology_validator import OntologyValidator


class OODBuildError(ValueError):
    pass


class OODSealedTestError(PermissionError):
    pass


@dataclass(frozen=True, slots=True)
class OODBuildResult:
    records: tuple[OODDatasetRecord, ...]
    failures: tuple[OODGenerationFailure, ...]
    audit: OODAuditReport
    manifest: OODManifest
    output_bytes: bytes


def authorize_ood_split(split: str) -> None:
    if split == "test":
        raise OODSealedTestError("R3 final test is sealed; R3-04 has no test-access bypass")
    if split not in {"train", "validation"}:
        raise OODBuildError(f"Unsupported R3-04 split: {split!r}")


def deterministic_ood_sample_id(parent_id: str, shift_type: str, variant_index: int = 0) -> str:
    if not parent_id.strip() or not shift_type.strip() or variant_index < 0:
        raise OODBuildError("Sample ID inputs must be nonblank and variant index nonnegative")
    return f"r3ood:{parent_id}:{shift_type}:{variant_index:03d}"


def deterministic_ood_seed(
    parent_id: str, shift_type: str, variant_index: int = 0, *, seed: int = 42
) -> int:
    material = f"{seed}\0{parent_id}\0{shift_type}\0{variant_index}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def canonical_graph_semantics(graph: GraphIR) -> dict[str, list[dict]]:
    """Return order-insensitive semantic graph content for equivalence checks."""
    entities = [entity.model_dump(mode="json", exclude_none=False) for entity in graph.entities]
    relations = [
        relation.model_dump(mode="json", exclude_none=False) for relation in graph.relations
    ]

    def key(item: dict) -> bytes:
        return canonical_json_bytes(item)

    return {"entities": sorted(entities, key=key), "relations": sorted(relations, key=key)}


def graphs_are_semantically_equivalent(source: GraphIR, output: GraphIR) -> bool:
    return canonical_graph_semantics(source) == canonical_graph_semantics(output)


def _source_is_safe(record: R3DatasetRecord) -> bool:
    if not source_record_is_eligible(record):
        return False
    lowered = record.text.casefold()
    unsafe_markers = ("possible ", "possibly ", "suspected ", "history of ", "historical ")
    return not any(marker in lowered for marker in unsafe_markers)


def _record(
    source: R3DatasetRecord,
    *,
    text: str,
    shift_family: ShiftFamily,
    shift_type: str,
    operator_version: str,
    variant_index: int,
    terminology_mapping_id: str | None = None,
    domain_style: DomainStyle | None = None,
    transformation: str,
    seed: int,
) -> OODDatasetRecord:
    output_graph = source.gold_graph.model_copy(deep=True)
    if not graphs_are_semantically_equivalent(source.gold_graph, output_graph):
        raise OODBuildError(f"Shift {shift_type!r} changed Gold graph semantics")
    return OODDatasetRecord(
        sample_id=deterministic_ood_sample_id(source.sample_id, shift_type, variant_index),
        dataset_id=OOD_DATASET_ID,
        benchmark_id=source.benchmark_id,
        ontology_id=source.ontology_id,
        schema_version=OOD_SCHEMA_VERSION,
        split=source.split,
        text=text,
        gold_graph=output_graph,
        parent_sample_id=source.sample_id,
        semantic_group_id=source.semantic_group_id,
        semantic_template_id=source.semantic_template_id,
        shift_family=shift_family,
        shift_type=shift_type,
        terminology_mapping_id=terminology_mapping_id,
        domain_style=domain_style,
        semantic_preserving=True,
        seed=seed,
        operator_version=operator_version,
        provenance=OODProvenance(
            source_dataset_id=source.dataset_id,
            source_sample_id=source.sample_id,
            generator_version=OOD_GENERATOR_VERSION,
            operator_version=operator_version,
            seed=seed,
            variant_index=variant_index,
            transformations=(transformation,),
        ),
    )


def build_ood_dataset(
    source_records: Iterable[R3DatasetRecord],
    *,
    split: str,
    config: OODConfig,
    validator: OntologyValidator | None = None,
    limit: int | None = None,
    source_artifact_sha256: str | None = None,
    config_sha256: str | None = None,
) -> OODBuildResult:
    authorize_ood_split(split)
    if limit is not None and limit <= 0:
        raise OODBuildError("limit must be greater than zero")
    records_source = tuple(sorted(source_records, key=lambda item: item.sample_id))
    if limit is not None:
        records_source = records_source[:limit]
    if not records_source:
        raise OODBuildError("At least one R3-03 source record is required")
    if len({record.sample_id for record in records_source}) != len(records_source):
        raise OODBuildError("R3-03 source sample IDs must be unique")

    ontology_validator = validator or OntologyValidator(load_r3_ontology())
    output: list[OODDatasetRecord] = []
    failures: list[OODGenerationFailure] = []
    mapping_frequency: Counter[str] = Counter()
    style_coverage: Counter[str] = Counter()
    eligible_replacements = successful_replacements = 0
    unsupported_phrases = ambiguity_rejections = not_applicable = 0

    for source in records_source:
        if source.split != split:
            raise OODBuildError(
                f"Source {source.sample_id!r} belongs to {source.split!r}, not {split!r}"
            )
        validation = ontology_validator.validate(source.gold_graph)
        if not validation.is_valid:
            raise OODBuildError(f"Source {source.sample_id!r} has ontology-invalid Gold")
        if not _source_is_safe(source):
            failures.append(
                OODGenerationFailure(
                    parent_sample_id=source.sample_id,
                    shift_type="eligibility",
                    reason=(
                        "Source is not meaning-preserving or contains "
                        "unrepresented uncertainty/history"
                    ),
                    category="ineligible",
                )
            )
            continue

        lexical_seed = deterministic_ood_seed(source.sample_id, "lexical_ood", seed=config.seed)
        try:
            substitution = apply_lexical_ood(source.text, source.gold_graph)
            eligible_replacements += 1
            lexical_record = _record(
                source,
                text=substitution.text,
                shift_family=ShiftFamily.LEXICAL_OOD,
                shift_type="lexical_ood",
                terminology_mapping_id=substitution.mapping.mapping_id,
                domain_style=None,
                operator_version=TERMINOLOGY_VERSION,
                variant_index=0,
                transformation=f"{substitution.mapping.source_phrase}->{substitution.mapping.target_phrase}",
                seed=lexical_seed,
            )
            output.append(lexical_record)
            successful_replacements += 1
            mapping_frequency[substitution.mapping.mapping_id] += 1
        except AmbiguousTerminologyError as exc:
            ambiguity_rejections += 1
            not_applicable += 1
            failures.append(
                OODGenerationFailure(
                    parent_sample_id=source.sample_id,
                    shift_type="lexical_ood",
                    reason=str(exc),
                    category="ambiguity",
                )
            )
        except TerminologyNotApplicable as exc:
            unsupported_phrases += 1
            not_applicable += 1
            failures.append(
                OODGenerationFailure(
                    parent_sample_id=source.sample_id,
                    shift_type="lexical_ood",
                    reason=str(exc),
                    category="not_applicable",
                )
            )

        for variant_index, style in enumerate(config.domain_shift_policy.styles):
            shift_type = style.value
            style_seed = deterministic_ood_seed(
                source.sample_id, shift_type, variant_index, seed=config.seed
            )
            try:
                text = render_domain_style(source.gold_graph, style)
                output.append(
                    _record(
                        source,
                        text=text,
                        shift_family=ShiftFamily.DOMAIN_SHIFT,
                        shift_type=shift_type,
                        terminology_mapping_id=None,
                        domain_style=style,
                        operator_version=DOMAIN_OPERATOR_VERSIONS[style],
                        variant_index=variant_index,
                        transformation=f"rendered_style:{style.value}",
                        seed=style_seed,
                    )
                )
                style_coverage[style.value] += 1
            except UnsafeDomainRendering as exc:
                failures.append(
                    OODGenerationFailure(
                        parent_sample_id=source.sample_id,
                        shift_type=shift_type,
                        reason=str(exc),
                        category="unsafe_rendering",
                    )
                )

    output.sort(key=lambda item: item.sample_id)
    failures.sort(key=lambda item: (item.parent_sample_id, item.shift_type, item.reason))
    output_tuple = tuple(output)
    for record in output_tuple:
        validation = ontology_validator.validate(record.gold_graph)
        if not validation.is_valid:
            raise OODBuildError(f"Generated record {record.sample_id!r} has ontology-invalid Gold")
    audit = audit_ood_records(output_tuple, ontology_validator)
    if not audit.valid:
        raise OODBuildError(
            f"Generated OOD dataset failed audit: {[issue.code for issue in audit.issues]}"
        )

    output_bytes = serialize_ood_records(output_tuple)
    ordered_ids = "\n".join(record.sample_id for record in output_tuple).encode()
    issue_counts = Counter(issue.code for issue in audit.issues)
    source_hash = source_artifact_sha256 or sha256_bytes(
        b"".join(canonical_json_bytes(record) for record in records_source)
    )
    cfg_hash = config_sha256 or sha256_bytes(canonical_json_bytes(config))
    manifest = OODManifest(
        dataset_id=OOD_DATASET_ID,
        benchmark_id=config.benchmark_id,
        ontology_id=config.ontology_id,
        schema_version=OOD_SCHEMA_VERSION,
        seed=config.seed,
        source_artifact_sha256=source_hash,
        config_sha256=cfg_hash,
        terminology_version=TERMINOLOGY_VERSION,
        domain_shift_version=DOMAIN_SHIFT_VERSION,
        operator_versions={
            "lexical_ood": TERMINOLOGY_VERSION,
            **{style.value: DOMAIN_OPERATOR_VERSIONS[style] for style in DomainStyle},
        },
        ordered_sample_ids_sha256=sha256_bytes(ordered_ids),
        output_sha256=sha256_bytes(output_bytes),
        record_count=len(output_tuple),
        counts_by_shift_family=dict(
            sorted(Counter(record.shift_family.value for record in output_tuple).items())
        ),
        counts_by_shift_type=dict(
            sorted(Counter(record.shift_type for record in output_tuple).items())
        ),
        generation_failure_count=len(failures),
        terminology_coverage=TerminologyCoverage(
            eligible_replacement_count=eligible_replacements,
            successful_replacement_count=successful_replacements,
            mapping_frequency=dict(sorted(mapping_frequency.items())),
            unsupported_source_phrase_count=unsupported_phrases,
            ambiguity_rejection_count=ambiguity_rejections,
            not_applicable_count=not_applicable,
        ),
        domain_style_coverage={style.value: style_coverage[style.value] for style in DomainStyle},
        audit_result=OODAuditSummary(
            valid=audit.valid,
            issue_count=len(audit.issues),
            issue_code_counts=dict(sorted(issue_counts.items())),
        ),
    )
    return OODBuildResult(
        records=output_tuple,
        failures=tuple(failures),
        audit=audit,
        manifest=manifest,
        output_bytes=output_bytes,
    )


def write_ood_build_outputs(
    result: OODBuildResult,
    *,
    output_path: str | Path,
    manifest_path: str | Path,
    audit_path: str | Path,
    overwrite: bool = False,
) -> None:
    paths = tuple(Path(path) for path in (output_path, manifest_path, audit_path))
    if len({path.resolve() for path in paths}) != 3:
        raise OODBuildError("Dataset, manifest, and audit paths must differ")
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Refusing to overwrite existing R3-04 output")
    atomic_write_bytes(paths[0], result.output_bytes, overwrite=overwrite)
    atomic_write_bytes(paths[1], canonical_json_bytes(result.manifest), overwrite=overwrite)
    atomic_write_bytes(paths[2], ood_audit_json_bytes(result.audit), overwrite=overwrite)
