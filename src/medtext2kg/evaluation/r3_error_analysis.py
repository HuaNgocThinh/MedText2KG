"""Deterministic R3-07 failure taxonomy and validation-only aggregation.

The module deliberately treats model predictions and retrieval evaluations as
separate evidence sources.  It never opens a sealed test artifact and does not
use an LLM to assign a failure mode.  Classification is based only on typed
GraphIR differences and the frozen retrieval metrics.
"""

import csv
import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from medtext2kg.benchmark.dataset_models import R3DatasetRecord
from medtext2kg.benchmark.ood_models import OODDatasetRecord
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.semantic import (
    SemanticNormalizationError,
    compare_graphs,
    normalize_entity,
)
from medtext2kg.retrieval.r3_ablation_models import RetrievalEvaluationRecord
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.models import StudentPrediction

R3_ERROR_ANALYSIS_SCHEMA_VERSION = 1
R3_VALIDATION_SPLIT = "validation"
R3_CANONICAL_STRATA: tuple[str, ...] = (
    "base_clean",
    "hard_noisy",
    "lexical_ood",
    "domain_shift",
)


class R3ErrorAnalysisError(ValueError):
    """An R3-07 input or deterministic analysis violates its contract."""


class R3SealedTestAccessError(PermissionError, R3ErrorAnalysisError):
    """A caller attempted to inspect a sealed test path or record."""


class R3FailureMode(StrEnum):
    """Formal R3-07 failure taxonomy."""

    ONTOLOGY_VIOLATION = "ONTOLOGY_VIOLATION"
    ENTITY_EXTRACTION_FAILURE = "ENTITY_EXTRACTION_FAILURE"
    ENTITY_GROUNDING_FAILURE = "ENTITY_GROUNDING_FAILURE"
    RELATION_EXTRACTION_FAILURE = "RELATION_EXTRACTION_FAILURE"
    NEGATION_FAILURE = "NEGATION_FAILURE"
    CONTEXT_AMBIGUITY = "CONTEXT_AMBIGUITY"
    HALLUCINATION = "HALLUCINATION"
    RETRIEVAL_FAILURE = "RETRIEVAL_FAILURE"


R3_FAILURE_DESCRIPTIONS: dict[R3FailureMode, str] = {
    R3FailureMode.ONTOLOGY_VIOLATION: "GraphIR violates a node, relation, or property constraint.",
    R3FailureMode.ENTITY_EXTRACTION_FAILURE: "A Gold entity is missing or no GraphIR was produced.",
    R3FailureMode.ENTITY_GROUNDING_FAILURE: (
        "A detected entity is mapped to the wrong semantic identity or type."
    ),
    R3FailureMode.RELATION_EXTRACTION_FAILURE: (
        "A Gold edge is missing, inverted, or has the wrong relation/endpoints."
    ),
    R3FailureMode.NEGATION_FAILURE: "The predicted negated state differs from the Gold relation.",
    R3FailureMode.CONTEXT_AMBIGUITY: (
        "A mismatch occurs in a frozen noisy or context-shift stratum."
    ),
    R3FailureMode.HALLUCINATION: "The prediction contains an entity or relation absent from Gold.",
    R3FailureMode.RETRIEVAL_FAILURE: (
        "Frozen retrieval misses a required ontology target or runtime retrieval fails."
    ),
}


class R3FailureObservation(BaseModel):
    """One auditable validation observation with zero or more failure modes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(min_length=1)
    split: Literal["validation"] = R3_VALIDATION_SPLIT
    stratum: str = Field(min_length=1)
    source_dataset_id: str | None = Field(default=None, min_length=1)
    source_kind: Literal["student_prediction", "retrieval_evaluation"]
    run_id: str = Field(min_length=1)
    condition: str | None = Field(default=None, min_length=1)
    prediction_status: str = Field(min_length=1)
    failure_modes: list[R3FailureMode] = Field(default_factory=list)
    semantic_exact_match: bool | None = None
    ontology_valid: bool | None = None
    rationale: list[str] = Field(default_factory=list)
    details: dict[str, JsonValue] = Field(default_factory=dict)
    test_split_accessed: Literal[False] = False


class R3StratumSummary(BaseModel):
    """Counts and rates for one benchmark stratum."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stratum: str = Field(min_length=1)
    sample_count: int = Field(ge=0)
    failure_counts: dict[str, int]
    failure_rates: dict[str, float]
    test_split_accessed: Literal[False] = False


class R3ErrorAnalysisReport(BaseModel):
    """Machine-readable, reproducible R3-07 report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = R3_ERROR_ANALYSIS_SCHEMA_VERSION
    analysis_id: str = Field(min_length=1)
    split: Literal["validation"] = R3_VALIDATION_SPLIT
    taxonomy: tuple[R3FailureMode, ...] = tuple(R3FailureMode)
    total_samples: int = Field(ge=0)
    observations: list[R3FailureObservation]
    strata: list[R3StratumSummary]
    sample_audit_examples: dict[str, list[R3FailureObservation]]
    input_runs: list[str] = Field(default_factory=list)
    test_split_accessed: Literal[False] = False


def require_validation_analysis_path(path: str | Path) -> Path:
    """Reject sealed-test paths before opening them."""

    candidate = Path(path).expanduser()
    filename_tokens = set(re.split(r"[^a-z0-9]+", candidate.stem.casefold()))
    if "test" in filename_tokens or any(part.casefold() == "test" for part in candidate.parts):
        raise R3SealedTestAccessError(
            f"R3-07 is validation-only; sealed test path rejected: {candidate}"
        )
    return candidate


def infer_stratum(sample: DatasetSample) -> str:
    """Derive a stable stratum from explicit metadata, then frozen lineage."""

    metadata = sample.source_metadata
    for key in ("stratum", "source_family", "shift_family"):
        value = metadata.get(key)
        if isinstance(value, str) and value in R3_CANONICAL_STRATA:
            return value
    tags = metadata.get("difficulty_tags")
    if isinstance(tags, (list, tuple, set)):
        normalized = {str(tag) for tag in tags}
        if "clean" in normalized:
            return "base_clean"
        if normalized:
            return "hard_noisy"
    source = sample.source.casefold()
    for stratum in ("lexical_ood", "domain_shift", "hard_noisy", "base_clean"):
        if stratum in source:
            return stratum
    return "base_clean"


def _source_dataset_id(sample: DatasetSample) -> str | None:
    value = sample.source_metadata.get("source_dataset_id")
    if isinstance(value, str) and value.strip():
        return value
    return sample.source or None


def _context_signal(sample: DatasetSample, stratum: str) -> bool:
    tags = sample.source_metadata.get("difficulty_tags")
    normalized = {str(tag) for tag in tags} if isinstance(tags, (list, tuple, set)) else set()
    return stratum in {"hard_noisy", "lexical_ood", "domain_shift"} or bool(
        normalized.intersection(
            {
                "long_context",
                "irrelevant_context",
                "historical_context",
                "conflicting_information",
                "uncertainty",
            }
        )
    )


def _relation_key_map(
    graph: GraphIR,
) -> tuple[dict[str, object], list[tuple[tuple[str, ...], bool]]]:
    entities = {entity.id: normalize_entity(entity) for entity in graph.entities}
    relations: list[tuple[tuple[str, ...], bool]] = []
    for relation in graph.relations:
        try:
            source = entities[relation.source]
            target = entities[relation.target]
        except KeyError as exc:
            raise SemanticNormalizationError(
                f"Relation references missing entity ID: {exc.args[0]!r}"
            ) from exc
        relations.append(
            (
                (source.type, source.name, relation.relation, target.type, target.name),
                bool(relation.negated),
            )
        )
    return entities, relations


def _has_negation_mismatch(predicted: GraphIR, gold: GraphIR) -> bool:
    try:
        _, predicted_relations = _relation_key_map(predicted)
        _, gold_relations = _relation_key_map(gold)
    except SemanticNormalizationError:
        return False
    predicted_counts = Counter(predicted_relations)
    gold_counts = Counter(gold_relations)
    predicted_by_core: dict[tuple[str, ...], Counter[bool]] = {}
    gold_by_core: dict[tuple[str, ...], Counter[bool]] = {}
    for (core, negated), count in predicted_counts.items():
        predicted_by_core.setdefault(core, Counter())[negated] += count
    for (core, negated), count in gold_counts.items():
        gold_by_core.setdefault(core, Counter())[negated] += count
    for core in set(predicted_by_core).intersection(gold_by_core):
        if sum(predicted_by_core[core].values()) == sum(gold_by_core[core].values()) and (
            predicted_by_core[core] != gold_by_core[core]
        ):
            return True
    return False


def classify_failure(
    prediction: StudentPrediction,
    sample: DatasetSample,
    *,
    retrieval_failure: bool = False,
) -> tuple[R3FailureMode, ...]:
    """Classify one prediction from deterministic GraphIR differences."""

    if sample.split != R3_VALIDATION_SPLIT:
        raise R3ErrorAnalysisError("R3-07 prediction analysis accepts validation samples only")
    if sample.gold_graph is None:
        raise R3ErrorAnalysisError("R3-07 requires Gold GraphIR for every sample")
    if prediction.sample_id != sample.id:
        raise R3ErrorAnalysisError("Prediction and sample IDs differ")

    modes: set[R3FailureMode] = set()
    if prediction.graph is None:
        modes.add(R3FailureMode.ENTITY_EXTRACTION_FAILURE)
        if _context_signal(sample, infer_stratum(sample)):
            modes.add(R3FailureMode.CONTEXT_AMBIGUITY)
        if retrieval_failure:
            modes.add(R3FailureMode.RETRIEVAL_FAILURE)
        return _ordered_modes(modes)
    if prediction.validation is None or not prediction.validation.is_valid:
        modes.add(R3FailureMode.ONTOLOGY_VIOLATION)

    try:
        comparison = compare_graphs(prediction.graph, sample.gold_graph)
    except SemanticNormalizationError:
        comparison = None
    if comparison is None:
        modes.add(R3FailureMode.ENTITY_EXTRACTION_FAILURE)
    else:
        if comparison.missing_entities:
            modes.add(R3FailureMode.ENTITY_EXTRACTION_FAILURE)
        if comparison.extra_entities:
            modes.add(R3FailureMode.HALLUCINATION)
        if any(
            missing.name == extra.name and missing.type != extra.type
            for missing in comparison.missing_entities
            for extra in comparison.extra_entities
        ) or any(
            missing.type == extra.type
            for missing in comparison.missing_entities
            for extra in comparison.extra_entities
        ):
            modes.add(R3FailureMode.ENTITY_GROUNDING_FAILURE)
        if comparison.missing_relations or comparison.extra_relations:
            modes.add(R3FailureMode.RELATION_EXTRACTION_FAILURE)
        if comparison.extra_relations:
            modes.add(R3FailureMode.HALLUCINATION)
        if _has_negation_mismatch(prediction.graph, sample.gold_graph):
            modes.add(R3FailureMode.NEGATION_FAILURE)

    if retrieval_failure and modes:
        modes.add(R3FailureMode.RETRIEVAL_FAILURE)
    if (
        modes
        and _context_signal(sample, infer_stratum(sample))
        and modes
        <= {
            R3FailureMode.ENTITY_EXTRACTION_FAILURE,
            R3FailureMode.ENTITY_GROUNDING_FAILURE,
            R3FailureMode.RELATION_EXTRACTION_FAILURE,
            R3FailureMode.HALLUCINATION,
        }
    ):
        modes.add(R3FailureMode.CONTEXT_AMBIGUITY)
    return _ordered_modes(modes)


def _ordered_modes(modes: Iterable[R3FailureMode]) -> tuple[R3FailureMode, ...]:
    order = {mode: index for index, mode in enumerate(R3FailureMode)}
    return tuple(sorted(set(modes), key=lambda mode: order[mode]))


def analyze_predictions(
    predictions: Iterable[StudentPrediction],
    samples: Iterable[DatasetSample],
    *,
    run_id: str,
    retrieval_failures: Mapping[str, bool] | None = None,
) -> list[R3FailureObservation]:
    """Join R3-06 predictions to validation Gold and classify every sample."""

    prediction_rows = list(predictions)
    sample_rows = list(samples)
    if not sample_rows:
        raise R3ErrorAnalysisError("At least one validation sample is required")
    if any(sample.split != R3_VALIDATION_SPLIT for sample in sample_rows):
        raise R3ErrorAnalysisError("R3-07 is restricted to validation samples")
    if any(sample.gold_graph is None for sample in sample_rows):
        raise R3ErrorAnalysisError("Every validation sample requires Gold GraphIR")
    by_prediction: dict[str, StudentPrediction] = {}
    for prediction in prediction_rows:
        if prediction.sample_id in by_prediction:
            raise R3ErrorAnalysisError(f"Duplicate prediction ID: {prediction.sample_id!r}")
        by_prediction[prediction.sample_id] = prediction
    by_sample = {sample.id: sample for sample in sample_rows}
    if set(by_prediction) != set(by_sample):
        raise R3ErrorAnalysisError("Prediction and validation sample IDs must match exactly")
    evidence = retrieval_failures or {}
    observations: list[R3FailureObservation] = []
    for sample in sorted(sample_rows, key=lambda item: item.id):
        prediction = by_prediction[sample.id]
        modes = classify_failure(
            prediction,
            sample,
            retrieval_failure=bool(evidence.get(sample.id, False)),
        )
        semantic_exact = False
        if prediction.graph is not None and sample.gold_graph is not None:
            try:
                semantic_exact = compare_graphs(
                    prediction.graph, sample.gold_graph
                ).semantic_exact_match
            except SemanticNormalizationError:
                semantic_exact = False
        observations.append(
            R3FailureObservation(
                sample_id=sample.id,
                stratum=infer_stratum(sample),
                source_dataset_id=_source_dataset_id(sample),
                source_kind="student_prediction",
                run_id=run_id,
                prediction_status=prediction.status.value,
                failure_modes=list(modes),
                semantic_exact_match=semantic_exact,
                ontology_valid=(
                    prediction.validation.is_valid if prediction.validation is not None else None
                ),
                rationale=_prediction_rationale(prediction, modes),
                details={"retrieval_failure_evidence": bool(evidence.get(sample.id, False))},
            )
        )
    return observations


def _prediction_rationale(
    prediction: StudentPrediction, modes: Sequence[R3FailureMode]
) -> list[str]:
    if not modes:
        return ["No deterministic failure signal; prediction is semantically exact."]
    rationale: list[str] = []
    if prediction.graph is None:
        rationale.append(f"No GraphIR was produced ({prediction.status.value}).")
    if prediction.validation is not None and not prediction.validation.is_valid:
        rationale.append("GraphIR failed deterministic ontology validation.")
    rationale.extend(mode.value for mode in modes)
    return rationale


def analyze_retrieval_records(
    records: Iterable[RetrievalEvaluationRecord],
    *,
    run_id: str,
) -> list[R3FailureObservation]:
    """Convert frozen R3-05 retrieval rows into taxonomy observations."""

    rows = list(records)
    keys = [(row.sample_id, row.condition.value) for row in rows]
    if len(keys) != len(set(keys)):
        raise R3ErrorAnalysisError("Duplicate retrieval sample-condition key")
    observations: list[R3FailureObservation] = []
    for row in sorted(rows, key=lambda item: (item.sample_id, item.condition.value)):
        if row.split != R3_VALIDATION_SPLIT:
            raise R3ErrorAnalysisError("R3-05 retrieval analysis accepts validation rows only")
        failed = (
            row.retrieval_runtime_failed
            or row.has_uncovered_entity_target
            or row.has_uncovered_relation_target
            or not row.joint_success_at_k["5"]
        )
        stratum = _retrieval_stratum(row.source_dataset_id, row.difficulty_tags, row.shift_family)
        reasons: list[str] = []
        if row.retrieval_runtime_failed:
            reasons.append(row.runtime_failure_reason or "retrieval runtime failure")
        if row.has_uncovered_entity_target:
            reasons.append("ontology index did not cover one or more Gold entity types")
        if row.has_uncovered_relation_target:
            reasons.append("ontology index did not cover one or more Gold relation types")
        if not row.joint_success_at_k["5"]:
            reasons.append("joint retrieval did not recover all Gold targets at k=5")
        observations.append(
            R3FailureObservation(
                sample_id=row.sample_id,
                stratum=stratum,
                source_dataset_id=row.source_dataset_id,
                source_kind="retrieval_evaluation",
                run_id=run_id,
                condition=row.condition.value,
                prediction_status="retrieval_evaluation",
                failure_modes=[R3FailureMode.RETRIEVAL_FAILURE] if failed else [],
                semantic_exact_match=None,
                ontology_valid=None,
                rationale=reasons or ["All retrieval targets recovered at k=5."],
                details={
                    "entity_hit_at_5": row.entity_hit_at_k["5"],
                    "relation_hit_at_5": row.relation_hit_at_k["5"],
                    "joint_success_at_5": row.joint_success_at_k["5"],
                },
            )
        )
    return observations


def _retrieval_stratum(
    source_dataset_id: str,
    difficulty_tags: Sequence[str],
    shift_family: str | None,
) -> str:
    if shift_family in {"lexical_ood", "domain_shift"}:
        return shift_family
    if source_dataset_id == "r3_hard_dataset_v1":
        return "base_clean" if "clean" in difficulty_tags else "hard_noisy"
    return "base_clean"


def aggregate_failure_records(
    observations: Iterable[R3FailureObservation],
) -> list[R3StratumSummary]:
    """Aggregate deterministic failure counts, always retaining all four strata."""

    rows = list(observations)
    strata = set(R3_CANONICAL_STRATA).union(row.stratum for row in rows)
    summaries: list[R3StratumSummary] = []
    for stratum in sorted(
        strata,
        key=lambda value: (
            R3_CANONICAL_STRATA.index(value)
            if value in R3_CANONICAL_STRATA
            else len(R3_CANONICAL_STRATA),
            value,
        ),
    ):
        group = [row for row in rows if row.stratum == stratum]
        counts = {mode.value: 0 for mode in R3FailureMode}
        for row in group:
            for mode in row.failure_modes:
                counts[mode.value] += 1
        denominator = len(group)
        summaries.append(
            R3StratumSummary(
                stratum=stratum,
                sample_count=denominator,
                failure_counts=counts,
                failure_rates={
                    mode: (count / denominator if denominator else 0.0)
                    for mode, count in counts.items()
                },
            )
        )
    return summaries


def build_error_analysis_report(
    observations: Iterable[R3FailureObservation],
    *,
    analysis_id: str = "r3_07_error_analysis_v1",
    input_runs: Iterable[str] = (),
) -> R3ErrorAnalysisReport:
    rows = sorted(
        observations,
        key=lambda row: (
            row.stratum,
            row.sample_id,
            row.source_kind,
            row.condition or "",
            row.run_id,
        ),
    )
    examples: dict[str, list[R3FailureObservation]] = {}
    for mode in R3FailureMode:
        examples[mode.value] = [row for row in rows if mode in row.failure_modes][:3]
    return R3ErrorAnalysisReport(
        analysis_id=analysis_id,
        total_samples=len(rows),
        observations=rows,
        strata=aggregate_failure_records(rows),
        sample_audit_examples=examples,
        input_runs=sorted(set(input_runs)),
    )


def load_analysis_samples(path: str | Path) -> list[DatasetSample]:
    """Load canonical, hard-benchmark, or OOD validation rows without test access."""

    input_path = require_validation_analysis_path(path)
    try:
        lines = [
            line for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    except (OSError, UnicodeError) as exc:
        raise R3ErrorAnalysisError(f"Unable to read analysis dataset {input_path}: {exc}") from exc
    samples: list[DatasetSample] = []
    for line_number, line in enumerate(lines, start=1):
        try:
            sample = DatasetSample.model_validate_json(line)
        except ValidationError:
            try:
                hard = R3DatasetRecord.model_validate_json(line)
            except ValidationError:
                try:
                    ood = OODDatasetRecord.model_validate_json(line)
                except ValidationError as exc:
                    raise R3ErrorAnalysisError(
                        f"Invalid validation dataset row at {input_path}:{line_number}"
                    ) from exc
                sample = DatasetSample(
                    id=ood.sample_id,
                    source=ood.dataset_id,
                    text=ood.text,
                    source_metadata={
                        "source_dataset_id": ood.dataset_id,
                        "shift_family": ood.shift_family.value,
                        "shift_type": ood.shift_type,
                    },
                    gold_graph=ood.gold_graph,
                    split=ood.split,
                )
            else:
                sample = DatasetSample(
                    id=hard.sample_id,
                    source=hard.dataset_id,
                    text=hard.text,
                    source_metadata={
                        "source_dataset_id": hard.dataset_id,
                        "difficulty_tags": [tag.value for tag in hard.difficulty_tags],
                    },
                    gold_graph=hard.gold_graph,
                    split=hard.split,
                )
        if sample.split != R3_VALIDATION_SPLIT:
            raise R3ErrorAnalysisError(
                f"R3-07 accepts validation rows only; row {sample.id!r} has split {sample.split!r}"
            )
        samples.append(sample)
    if not samples:
        raise R3ErrorAnalysisError(f"Analysis dataset is empty: {input_path}")
    return samples


def load_retrieval_records(path: str | Path) -> list[RetrievalEvaluationRecord]:
    """Load typed R3-05 retrieval JSONL, rejecting sealed-test rows."""

    input_path = require_validation_analysis_path(path)
    records: list[RetrievalEvaluationRecord] = []
    try:
        with input_path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if line.strip():
                    try:
                        record = RetrievalEvaluationRecord.model_validate_json(line)
                    except ValidationError as exc:
                        raise R3ErrorAnalysisError(
                            f"Invalid retrieval row at {input_path}:{line_number}"
                        ) from exc
                    if record.split != R3_VALIDATION_SPLIT:
                        raise R3ErrorAnalysisError(
                            "R3-07 retrieval analysis accepts validation rows only"
                        )
                    records.append(record)
    except (OSError, UnicodeError) as exc:
        raise R3ErrorAnalysisError(
            f"Unable to read retrieval analysis input {input_path}: {exc}"
        ) from exc
    if not records:
        raise R3ErrorAnalysisError(f"Retrieval analysis input is empty: {input_path}")
    return records


def write_error_analysis(
    report: R3ErrorAnalysisReport,
    output_dir: str | Path,
    *,
    report_path: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    """Write JSON, CSV, and Markdown atomically enough for a local analysis run."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "r3_07_error_analysis.json"
    csv_path = directory / "r3_07_error_analysis.csv"
    markdown_path = (
        Path(report_path) if report_path is not None else directory / "r3_07_error_analysis.md"
    )
    _atomic_text_write(json_path, report.model_dump_json(indent=2, exclude_none=False) + "\n")
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "stratum",
                "sample_count",
                "failure_mode",
                "failure_count",
                "failure_rate",
                "test_split_accessed",
            ),
        )
        writer.writeheader()
        for summary in report.strata:
            for mode in R3FailureMode:
                writer.writerow(
                    {
                        "stratum": summary.stratum,
                        "sample_count": summary.sample_count,
                        "failure_mode": mode.value,
                        "failure_count": summary.failure_counts[mode.value],
                        "failure_rate": summary.failure_rates[mode.value],
                        "test_split_accessed": False,
                    }
                )
    _atomic_text_write(markdown_path, render_report_markdown(report))
    return json_path, csv_path, markdown_path


def render_report_markdown(report: R3ErrorAnalysisReport) -> str:
    lines = [
        "# R3-07 Error Analysis & Failure Taxonomy",
        "",
        f"Analysis ID: `{report.analysis_id}`  ",
        f"Split: `{report.split}`  ",
        f"Total observations: `{report.total_samples}`  ",
        "`test_split_accessed: false`",
        "",
        "## Deterministic method",
        "",
        "R3-06 predictions are joined to validation Gold GraphIR by sample ID. "
        "GraphIR differences are compared without an LLM; R3-05 retrieval rows are "
        "classified from their typed coverage and hit-at-k fields. No sealed test "
        "artifact is opened. The input-runs list below is authoritative for which "
        "validation artifacts were supplied to this invocation.",
        "",
        "## Formal taxonomy",
        "",
        "| Code | Definition |",
        "|---|---|",
    ]
    lines.extend(f"| {mode.value} | {R3_FAILURE_DESCRIPTIONS[mode]} |" for mode in R3FailureMode)
    lines.extend(
        [
            "",
            "## Failure distribution",
            "",
            "| Stratum | Samples | " + " | ".join(mode.value for mode in R3FailureMode) + " |",
            "|---|---:|" + "---:|" * len(R3FailureMode),
        ]
    )
    for summary in report.strata:
        lines.append(
            "| "
            + summary.stratum
            + " | "
            + str(summary.sample_count)
            + " | "
            + " | ".join(
                f"{summary.failure_counts[mode.value]} ({summary.failure_rates[mode.value]:.3f})"
                for mode in R3FailureMode
            )
            + " |"
        )
    lines.extend(["", "## Sample-level audit examples", ""])
    for mode in R3FailureMode:
        examples = report.sample_audit_examples.get(mode.value, [])
        lines.append(f"### {mode.value}")
        if not examples:
            lines.append("No observation in the supplied validation artifacts.")
            lines.append("")
            continue
        for example in examples:
            rationale = "; ".join(example.rationale)
            lines.append(
                f"- `{example.sample_id}` ({example.stratum}, {example.source_kind}) — {rationale}"
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation limits",
            "",
            "The taxonomy reports deterministic observable error signals. "
            "Context ambiguity is attached only when the frozen stratum or difficulty "
            "metadata identifies a noisy/context-shift condition; it is not a causal "
            "claim. Entity grounding is inferred from same-type or same-name semantic "
            "substitutions. Raw clinical text is intentionally excluded from this report.",
            "",
            "Input runs: " + (", ".join(f"`{item}`" for item in report.input_runs) or "none") + ".",
            "",
        ]
    )
    return "\n".join(lines)


def _atomic_text_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


__all__ = [
    "R3_CANONICAL_STRATA",
    "R3ErrorAnalysisError",
    "R3ErrorAnalysisReport",
    "R3FailureMode",
    "R3FailureObservation",
    "R3SealedTestAccessError",
    "R3StratumSummary",
    "aggregate_failure_records",
    "analyze_predictions",
    "analyze_retrieval_records",
    "build_error_analysis_report",
    "classify_failure",
    "infer_stratum",
    "load_analysis_samples",
    "load_retrieval_records",
    "require_validation_analysis_path",
    "render_report_markdown",
    "write_error_analysis",
]
