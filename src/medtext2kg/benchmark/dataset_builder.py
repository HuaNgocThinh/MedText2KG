"""Deterministic, split-aware construction of the R3 hard dataset."""

import hashlib
import os
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from medtext2kg.benchmark.dataset_models import (
    R3_DATASET_GENERATOR_VERSION,
    R3_DATASET_ID,
    R3_DATASET_SCHEMA_VERSION,
    R3_DATASET_SEED,
    DatasetSplit,
    GenerationFailure,
    ManifestAuditResult,
    PerturbationProvenance,
    R3DatasetManifest,
    R3DatasetRecord,
    R3HardDatasetConfig,
    canonical_json_bytes,
    count_records,
    serialize_r3_records,
)
from medtext2kg.benchmark.difficulty import (
    BENCHMARK_ID,
    DIFFICULTY_DEFINITION_BY_TAG,
    DifficultyTag,
    SemanticPreservation,
)
from medtext2kg.benchmark.leakage import (
    DatasetAuditReport,
    audit_json_bytes,
    audit_r3_records,
)
from medtext2kg.benchmark.perturbations import (
    OPERATOR_VERSIONS,
    PerturbationNotApplicable,
    apply_perturbation,
)
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.ontology.r3_schema import R3_ONTOLOGY_ID, load_r3_ontology
from medtext2kg.validation.ontology_validator import OntologyValidator


class R3DatasetBuildError(ValueError):
    """Dataset construction failed a deterministic or ontology invariant."""


class R3SealedTestAccessError(PermissionError):
    """A test source was requested without explicit authorization."""


@dataclass(frozen=True, slots=True)
class R3DatasetBuildResult:
    records: tuple[R3DatasetRecord, ...]
    failures: tuple[GenerationFailure, ...]
    audit: DatasetAuditReport
    manifest: R3DatasetManifest
    output_bytes: bytes


def authorize_source_split(split: DatasetSplit, *, allow_test: bool = False) -> None:
    """Guard test access before callers stat, hash, or open a source path."""
    if split == "test" and not allow_test:
        raise R3SealedTestAccessError(
            "R3 test generation is sealed; explicit allow_test authorization is required"
        )


def deterministic_perturbation_seed(
    parent_sample_id: str,
    tag: DifficultyTag,
    variant_index: int,
    *,
    seed: int = R3_DATASET_SEED,
) -> int:
    material = f"{seed}\0{parent_sample_id}\0{tag.value}\0{variant_index}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def deterministic_sample_id(
    parent_sample_id: str,
    tag: DifficultyTag,
    variant_index: int = 0,
) -> str:
    if not parent_sample_id.strip():
        raise R3DatasetBuildError("parent sample ID must not be blank")
    if variant_index < 0:
        raise R3DatasetBuildError("variant index must not be negative")
    return f"r3:{parent_sample_id}:{tag.value}:{variant_index:03d}"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_identity(samples: tuple[DatasetSample, ...]) -> str:
    payload = b"".join(canonical_json_bytes(sample) for sample in samples)
    return sha256_bytes(payload)


def _config_identity(config: R3HardDatasetConfig) -> str:
    return sha256_bytes(canonical_json_bytes(config))


def _validate_operator_versions(config: R3HardDatasetConfig) -> None:
    configured = {tag: version for tag, version in config.operator_versions.items()}
    if configured != dict(OPERATOR_VERSIONS):
        raise R3DatasetBuildError(
            "Configured operator versions differ from the implemented deterministic operators"
        )


def build_r3_hard_dataset(
    samples: Iterable[DatasetSample],
    *,
    split: DatasetSplit,
    config: R3HardDatasetConfig,
    validator: OntologyValidator | None = None,
    allow_test: bool = False,
    limit: int | None = None,
    source_input_identity: str | None = None,
    config_sha256: str | None = None,
) -> R3DatasetBuildResult:
    authorize_source_split(split, allow_test=allow_test)
    _validate_operator_versions(config)
    if limit is not None and limit <= 0:
        raise R3DatasetBuildError("limit must be greater than zero")

    source_samples = tuple(sorted(samples, key=lambda item: item.id))
    if limit is not None:
        source_samples = source_samples[:limit]
    if not source_samples:
        raise R3DatasetBuildError("at least one non-test source sample is required")

    parent_ids = [sample.id for sample in source_samples]
    if len(parent_ids) != len(set(parent_ids)):
        raise R3DatasetBuildError("source sample IDs must be unique")

    ontology_validator = validator or OntologyValidator(load_r3_ontology())
    records: list[R3DatasetRecord] = []
    failures: list[GenerationFailure] = []
    for sample in source_samples:
        if sample.split is not None and sample.split != split:
            raise R3DatasetBuildError(
                f"Source sample {sample.id!r} belongs to {sample.split!r}, not {split!r}"
            )
        if sample.gold_graph is None:
            raise R3DatasetBuildError(f"Source sample {sample.id!r} requires Gold GraphIR")
        source_validation = ontology_validator.validate(sample.gold_graph)
        if not source_validation.is_valid:
            raise R3DatasetBuildError(
                f"Source sample {sample.id!r} has ontology-invalid Gold: "
                f"{[error.code for error in source_validation.errors]}"
            )

        for tag in config.difficulty_mix.enabled_tags:
            variant_index = 0
            sample_id = deterministic_sample_id(sample.id, tag, variant_index)
            perturbation_seed = deterministic_perturbation_seed(
                sample.id,
                tag,
                variant_index,
                seed=config.seed,
            )
            definition = DIFFICULTY_DEFINITION_BY_TAG[tag]
            semantic_preservation = (
                SemanticPreservation.PRESERVED
                if definition.preserves_core_graph_semantics
                else SemanticPreservation.ALTERED
            )
            try:
                result = apply_perturbation(
                    sample,
                    tag,
                    seed=perturbation_seed,
                    generated_sample_id=sample_id,
                )
                if semantic_preservation == SemanticPreservation.PRESERVED:
                    if result.gold_graph != sample.gold_graph:
                        raise R3DatasetBuildError(
                            f"Meaning-preserving operator {tag.value!r} changed Gold GraphIR"
                        )
                    gold_strategy = "reused"
                else:
                    if result.gold_graph == sample.gold_graph:
                        raise R3DatasetBuildError(
                            f"Meaning-altering operator {tag.value!r} blindly inherited Gold"
                        )
                    gold_strategy = "transformed"

                validation = ontology_validator.validate(result.gold_graph)
                if not validation.is_valid:
                    raise R3DatasetBuildError(
                        f"Operator {tag.value!r} produced ontology-invalid Gold for "
                        f"{sample.id!r}: {[error.code for error in validation.errors]}"
                    )
                record = R3DatasetRecord(
                    sample_id=sample_id,
                    dataset_id=R3_DATASET_ID,
                    benchmark_id=BENCHMARK_ID,
                    ontology_id=R3_ONTOLOGY_ID,
                    schema_version=R3_DATASET_SCHEMA_VERSION,
                    split=split,
                    text=result.text,
                    gold_graph=result.gold_graph,
                    difficulty_tags=(tag,),
                    parent_sample_id=sample.id,
                    source_sample_id=sample.id,
                    semantic_group_id=f"r3-semantic-group:{sample.id}",
                    semantic_template_id=f"r3-semantic-template:{sample.id}",
                    perturbation_type=tag,
                    perturbation_seed=perturbation_seed,
                    semantic_preservation=semantic_preservation,
                    provenance=PerturbationProvenance(
                        source_sample_id=sample.id,
                        source_dataset=sample.source,
                        operator=tag,
                        operator_version=OPERATOR_VERSIONS[tag],
                        generator_version=R3_DATASET_GENERATOR_VERSION,
                        seed=perturbation_seed,
                        variant_index=variant_index,
                        gold_strategy=gold_strategy,
                        transformations=result.transformations,
                    ),
                )
                records.append(record)
            except PerturbationNotApplicable as exc:
                failures.append(
                    GenerationFailure(
                        parent_sample_id=sample.id,
                        perturbation_type=tag,
                        reason=str(exc),
                    )
                )

    records.sort(key=lambda item: item.sample_id)
    failures.sort(key=lambda item: (item.parent_sample_id, item.perturbation_type.value))
    record_tuple = tuple(records)
    audit = audit_r3_records(record_tuple, ontology_validator)
    if not audit.valid:
        raise R3DatasetBuildError(
            f"Generated dataset failed audit: {[issue.code for issue in audit.issues]}"
        )

    output_bytes = serialize_r3_records(record_tuple)
    ordered_ids_payload = "\n".join(record.sample_id for record in record_tuple).encode("utf-8")
    split_counts, difficulty_counts = count_records(record_tuple)
    issue_counts = dict(sorted(Counter(issue.code for issue in audit.issues).items()))
    manifest = R3DatasetManifest(
        dataset_id=R3_DATASET_ID,
        benchmark_id=BENCHMARK_ID,
        ontology_id=R3_ONTOLOGY_ID,
        schema_version=R3_DATASET_SCHEMA_VERSION,
        seed=config.seed,
        source_input_identity=source_input_identity or _source_identity(source_samples),
        ordered_sample_ids_sha256=sha256_bytes(ordered_ids_payload),
        output_sha256=sha256_bytes(output_bytes),
        config_sha256=config_sha256 or _config_identity(config),
        operator_versions=dict(
            sorted(config.operator_versions.items(), key=lambda item: item[0].value)
        ),
        counts_by_split=split_counts,
        counts_by_difficulty=difficulty_counts,
        generation_failure_count=len(failures),
        audit_result=ManifestAuditResult(
            valid=audit.valid,
            issue_count=len(audit.issues),
            issue_code_counts=issue_counts,
        ),
    )
    return R3DatasetBuildResult(
        records=record_tuple,
        failures=tuple(failures),
        audit=audit,
        manifest=manifest,
        output_bytes=output_bytes,
    )


def atomic_write_bytes(
    path: str | Path,
    payload: bytes,
    *,
    overwrite: bool = False,
) -> None:
    output_path = Path(path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def write_r3_build_outputs(
    result: R3DatasetBuildResult,
    *,
    output_path: str | Path,
    manifest_path: str | Path,
    audit_path: str | Path,
    overwrite: bool = False,
) -> None:
    paths = tuple(Path(path) for path in (output_path, manifest_path, audit_path))
    if len({path.resolve() for path in paths}) != len(paths):
        raise R3DatasetBuildError("dataset, manifest, and audit output paths must differ")
    if not overwrite:
        existing = [str(path) for path in paths if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")

    atomic_write_bytes(paths[0], result.output_bytes, overwrite=overwrite)
    atomic_write_bytes(paths[1], canonical_json_bytes(result.manifest), overwrite=overwrite)
    atomic_write_bytes(paths[2], audit_json_bytes(result.audit), overwrite=overwrite)
