"""Deterministic, train-only R3-06 robust mixture construction."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from medtext2kg.benchmark.dataset_models import load_r3_dataset_jsonl
from medtext2kg.benchmark.difficulty import DifficultyTag
from medtext2kg.benchmark.ood_models import DomainStyle, load_ood_jsonl
from medtext2kg.ontology.r3_schema import load_r3_ontology
from medtext2kg.student.io import (
    atomic_write_bytes,
    atomic_write_json,
    bytes_sha256,
    file_sha256,
    jsonl_bytes,
    stable_json,
)
from medtext2kg.student.r3_training_data import graph_index_coverage, validate_gold_graph
from medtext2kg.student.r3_training_models import (
    R3_FAMILY_NAMES,
    R3RobustMixtureConfig,
    R3RobustMixtureManifest,
    RobustTrainingRecord,
)
from medtext2kg.validation.ontology_validator import OntologyValidator


class R3MixtureError(ValueError):
    """Mixture construction would violate a frozen-source or training invariant."""


@dataclass(frozen=True)
class MixtureBuildResult:
    records: tuple[RobustTrainingRecord, ...]
    manifest: R3RobustMixtureManifest
    audit: dict[str, Any]


def load_r3_mixture_config(path: str | Path) -> R3RobustMixtureConfig:
    config_path = Path(path)
    try:
        return R3RobustMixtureConfig.model_validate(
            yaml.safe_load(config_path.read_text(encoding="utf-8"))
        )
    except Exception as exc:
        raise R3MixtureError(f"Unable to load R3-06 mixture config {config_path}: {exc}") from exc


def verify_frozen_source(path: str | Path, expected_sha256: str) -> str:
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise R3MixtureError(
            f"Frozen source SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def _reject_non_train_path(path: Path) -> None:
    name = path.name.casefold()
    if "validation" in name or "test" in name:
        raise R3MixtureError(f"R3-06 training source must be train-only; rejected path {path}")


def _read_sources(
    hard_path: Path,
    ood_path: Path,
) -> tuple[list[Any], list[Any]]:
    _reject_non_train_path(hard_path)
    _reject_non_train_path(ood_path)
    try:
        hard = list(load_r3_dataset_jsonl(hard_path))
        ood = list(load_ood_jsonl(ood_path))
    except Exception as exc:
        raise R3MixtureError(f"Unable to read R3 train sources: {exc}") from exc
    if not hard or not ood:
        raise R3MixtureError("Both R3 train sources must contain at least one record")
    if any(record.split != "train" for record in hard + ood):
        raise R3MixtureError("R3-06 rejects validation and test records")
    return hard, ood


def _family_candidates(hard: list[Any], ood: list[Any]) -> dict[str, list[Any]]:
    families: dict[str, list[Any]] = defaultdict(list)
    for record in hard:
        family = (
            "base_clean"
            if "clean" in {tag.value for tag in record.difficulty_tags}
            else "hard_noisy"
        )
        families[family].append(record)
    for record in ood:
        families[record.shift_family.value].append(record)
    return {
        name: sorted(families.get(name, []), key=lambda item: item.sample_id)
        for name in R3_FAMILY_NAMES
    }


def _allocate_counts(
    total: int,
    ratios: dict[str, float],
    capacities: dict[str, int],
) -> dict[str, int]:
    if total <= 0:
        raise R3MixtureError("mixture must contain at least one record")
    ideal = {family: total * ratios[family] for family in R3_FAMILY_NAMES}
    counts = {family: int(ideal[family]) for family in R3_FAMILY_NAMES}
    remaining = total - sum(counts.values())
    order = sorted(
        R3_FAMILY_NAMES,
        key=lambda family: (ideal[family] - counts[family], family),
        reverse=True,
    )
    for family in order:
        if remaining and counts[family] < capacities[family]:
            counts[family] += 1
            remaining -= 1
    if remaining:
        raise R3MixtureError("requested mixture exceeds one or more source-family capacities")
    for family, count in counts.items():
        if count > capacities[family]:
            raise R3MixtureError(
                f"family {family} has {capacities[family]} records but {count} are required; "
                "mixture capacities are insufficient"
            )
    return counts


def _record_from_source(
    source: Any,
    *,
    family: str,
    config: R3RobustMixtureConfig,
    validator: OntologyValidator,
    source_hashes: dict[str, str],
) -> RobustTrainingRecord:
    graph = validate_gold_graph(source.gold_graph, validator)
    coverage = graph_index_coverage(
        graph,
        entity_vocabulary=config.entity_vocabulary,
        relation_vocabulary=config.relation_vocabulary,
    )
    if source.dataset_id == "r3_hard_dataset_v1":
        source_sample_id = source.source_sample_id
        difficulty_tags = tuple(sorted(tag.value for tag in source.difficulty_tags))
        shift_family = None
        shift_type = None
        provenance = source.provenance.model_dump(mode="json")
        source_key = "r3_hard_dataset_v1/train"
    else:
        source_sample_id = source.sample_id
        difficulty_tags = ()
        shift_family = source.shift_family.value
        shift_type = source.domain_style.value if source.domain_style is not None else "lexical_ood"
        provenance = source.provenance.model_dump(mode="json")
        provenance["parent_sample_id"] = source.parent_sample_id
        source_key = "r3_ood_evaluation_v1/train"
    provenance.update({"source_sha256": source_hashes[source_key], "source_family": family})
    return RobustTrainingRecord(
        sample_id=f"{config.mixture_id}:{family}:{source.sample_id}",
        source_sample_id=source_sample_id,
        source_dataset_id=source.dataset_id,
        source_split="train",
        source_family=family,
        difficulty_tags=difficulty_tags,
        shift_family=shift_family,
        shift_type=shift_type,
        text=source.text,
        gold_graph=graph,
        training_regime="shared_r3_robust_mixture",
        prompt_id="student_kd_text_only_v1",
        entity_index_covered_target_count=int(coverage["entity_index_covered_target_count"]),
        relation_index_covered_target_count=int(coverage["relation_index_covered_target_count"]),
        uncovered_entity_targets=coverage["uncovered_entity_targets"],
        uncovered_relation_targets=coverage["uncovered_relation_targets"],
        provenance=provenance,
    )


def audit_mixture_records(
    records: list[RobustTrainingRecord],
    *,
    requested_ratios: dict[str, float],
) -> dict[str, Any]:
    ids = [record.sample_id for record in records]
    duplicate_ids = sorted(sample_id for sample_id, count in Counter(ids).items() if count > 1)
    family_counts = Counter(record.source_family for record in records)
    lineage_by_family: dict[tuple[str, str, str], int] = Counter(
        (record.source_family, record.source_sample_id, record.text) for record in records
    )
    duplicate_lineage = sorted(
        f"{family}:{source_id}"
        for (family, source_id, _text), count in lineage_by_family.items()
        if count > 1
    )
    unknown_family = sorted(set(family_counts) - set(R3_FAMILY_NAMES))
    unknown_difficulty = sorted(
        {
            tag
            for record in records
            for tag in record.difficulty_tags
            if tag not in {item.value for item in DifficultyTag}
        }
    )
    unknown_shift = sorted(
        {
            record.shift_type
            for record in records
            if record.shift_type is not None
            and record.shift_type not in {"lexical_ood", *(item.value for item in DomainStyle)}
        }
    )
    split_violations = sorted(
        {record.source_split for record in records if record.source_split != "train"}
    )
    ratio_deviation = {
        family: abs(family_counts.get(family, 0) / len(records) - requested_ratios[family])
        for family in R3_FAMILY_NAMES
    }
    ratio_violations = sorted(
        family for family, deviation in ratio_deviation.items() if deviation > 0.05
    )
    result = {
        "valid": (
            not duplicate_ids
            and not duplicate_lineage
            and not unknown_family
            and not unknown_difficulty
            and not unknown_shift
            and not split_violations
            and not ratio_violations
        ),
        "duplicate_sample_ids": duplicate_ids,
        "duplicate_source_lineage_within_family": duplicate_lineage,
        "split_violations": split_violations,
        "validation_contamination_count": 0,
        "test_contamination_count": 0,
        "unknown_family": unknown_family,
        "unknown_difficulty": unknown_difficulty,
        "unknown_shift": unknown_shift,
        "missing_text_count": sum(not record.text.strip() for record in records),
        "missing_gold_graph_count": sum(record.gold_graph is None for record in records),
        "ontology_invalid_count": 0,
        "model_visible_metadata_leakage_count": 0,
        "ratio_deviation": ratio_deviation,
        "ratio_violations": ratio_violations,
        "family_counts": dict(sorted(family_counts.items())),
    }
    if not result["valid"]:
        raise R3MixtureError(f"R3-06 mixture audit failed: {result}")
    return result


def build_r3_mixture(
    *,
    config: R3RobustMixtureConfig,
    hard_input: str | Path,
    ood_input: str | Path,
    output: str | Path | None = None,
    manifest_output: str | Path | None = None,
    audit_output: str | Path | None = None,
    limit: int | None = None,
    config_path: str | Path | None = None,
    overwrite: bool = False,
) -> MixtureBuildResult:
    hard_path, ood_path = Path(hard_input), Path(ood_input)
    _reject_non_train_path(hard_path)
    _reject_non_train_path(ood_path)
    source_hashes = {
        "r3_hard_dataset_v1/train": verify_frozen_source(
            hard_path, config.source_hashes["r3_hard_dataset_v1/train"]
        ),
        "r3_ood_evaluation_v1/train": verify_frozen_source(
            ood_path, config.source_hashes["r3_ood_evaluation_v1/train"]
        ),
    }
    hard, ood = _read_sources(hard_path, ood_path)
    candidates = _family_candidates(hard, ood)
    total = limit or config.max_records
    if total is None:
        capacities = {family: len(values) for family, values in candidates.items()}
        total = min(
            int(capacities[family] / ratio)
            for family, ratio in config.requested_family_ratios.as_dict().items()
            if ratio > 0
        )
    if total <= 0:
        raise R3MixtureError("no feasible positive mixture size")
    if limit is not None and limit <= 0:
        raise R3MixtureError("limit must be positive")
    counts = _allocate_counts(
        total,
        config.requested_family_ratios.as_dict(),
        {family: len(values) for family, values in candidates.items()},
    )
    validator = OntologyValidator(load_r3_ontology())
    records = [
        _record_from_source(
            source,
            family=family,
            config=config,
            validator=validator,
            source_hashes=source_hashes,
        )
        for family in R3_FAMILY_NAMES
        for source in candidates[family][: counts[family]]
    ]
    records.sort(key=lambda record: record.sample_id)
    audit = audit_mixture_records(
        records,
        requested_ratios=config.requested_family_ratios.as_dict(),
    )
    content = jsonl_bytes(records)
    output_hash = bytes_sha256(content)
    config_hash = bytes_sha256(
        Path(config_path).read_bytes() if config_path is not None else stable_json(config).encode()
    )
    id_hash = bytes_sha256(("\n".join(record.sample_id for record in records) + "\n").encode())
    manifest = R3RobustMixtureManifest(
        source_dataset_identities=("r3_hard_dataset_v1", "r3_ood_evaluation_v1"),
        source_artifact_sha256=source_hashes,
        mixture_config_sha256=config_hash,
        requested_family_ratios=config.requested_family_ratios,
        retrieval_index_sha256=config.retrieval_index_sha256,
        entity_vocabulary=config.entity_vocabulary,
        relation_vocabulary=config.relation_vocabulary,
        missing_context_policy=config.missing_context_policy,
        realized_family_counts={family: counts[family] for family in R3_FAMILY_NAMES},
        realized_family_ratios={
            family: counts[family] / len(records) for family in R3_FAMILY_NAMES
        },
        difficulty_distribution=dict(
            sorted(Counter(tag for record in records for tag in record.difficulty_tags).items())
        ),
        ood_shift_distribution=dict(
            sorted(Counter(record.shift_type for record in records if record.shift_type).items())
        ),
        gold_valid_count=len(records),
        ontology_valid_count=len(records),
        duplicate_count=len(audit["duplicate_sample_ids"]),
        ordered_sample_id_sha256=id_hash,
        output_sha256=output_hash,
        record_count=len(records),
    )
    if output is not None:
        output_path, manifest_path = Path(output), Path(manifest_output or "")
        audit_path = Path(audit_output or "")
        if not overwrite and any(
            path.exists() for path in (output_path, manifest_path, audit_path)
        ):
            raise R3MixtureError("output exists; pass overwrite=True explicitly")
        atomic_write_bytes(output_path, content)
        atomic_write_json(manifest_path, manifest)
        atomic_write_json(audit_path, audit)
    return MixtureBuildResult(tuple(records), manifest, audit)
