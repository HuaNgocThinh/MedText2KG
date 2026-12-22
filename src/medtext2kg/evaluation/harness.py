"""Complete offline evaluation harness, prediction providers, and error export."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from medtext2kg.evaluation.authorization import (
    authorize_prediction_path,
    enforce_gold_eligibility,
)
from medtext2kg.evaluation.gold_contract import GoldDataset, GoldRecord
from medtext2kg.evaluation.gold_validator import validate_gold_dataset
from medtext2kg.evaluation.models import (
    EvaluationErrorCase,
    EvaluationReport,
    EvaluationRunConfig,
    ModelInputRecord,
    NormalizedPredictionRecord,
    PredictionOutcome,
    RunRecord,
)
from medtext2kg.evaluation.scientific_scoring import (
    ScientificEvaluationReport,
    ScientificEvaluationScope,
    score_scientific_dataset,
)
from medtext2kg.evaluation.scoring import (
    DeterministicScorer,
    ScoringError,
    evaluate_dataset,
    score_dataset,
    score_graph_pair,
)
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.models import StudentPrediction

PredictionMap = Mapping[str, StudentPrediction | GraphIR | None]
PredictionSeq = Sequence[StudentPrediction | GraphIR | None]
PredictionInput = PredictionSeq | PredictionMap


class PredictionProvider(ABC):
    """Abstract interface for supplying candidate predictions to the harness."""

    @abstractmethod
    def get_predictions(
        self, inputs: Sequence[ModelInputRecord] | GoldDataset
    ) -> PredictionSeq | PredictionMap:
        """Produce or retrieve predictions for model input records."""


class OfflinePredictionProvider(PredictionProvider):
    """Loads pre-generated prediction records from a file or in-memory sequence."""

    def __init__(
        self,
        source: Path | str | PredictionInput,
    ) -> None:
        self._path: Path | None = Path(source) if isinstance(source, (Path, str)) else None
        self._predictions: list[StudentPrediction | GraphIR] | PredictionMap | None = (
            None
            if self._path is not None
            else (dict(source) if isinstance(source, Mapping) else list(source))
        )

    @property
    def source_reference(self) -> str | None:
        if self._path is None:
            return None
        return str(self._path.resolve())

    def _ensure_loaded(self, *, expected_dataset_id: str | None = None) -> None:
        if self._predictions is None:
            if self._path is None:
                raise ScoringError("No prediction source provided")
            authorize_prediction_path(self._path, expected_dataset_id=expected_dataset_id)
            self._predictions = self._load_from_path(self._path)

    @staticmethod
    def _load_from_path(path: Path) -> list[StudentPrediction | GraphIR]:
        if not path.is_file():
            raise ScoringError(f"Prediction file does not exist: {path}")
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            payload = json.loads(text)
            rows = payload if isinstance(payload, list) else [payload]
        else:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        result: list[StudentPrediction | GraphIR] = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Prediction row must be a JSON object")
            if "status" in row:
                result.append(StudentPrediction.model_validate(row))
            else:
                result.append(GraphIR.model_validate(row))
        return result

    def get_predictions(
        self, inputs: Sequence[ModelInputRecord] | GoldDataset
    ) -> PredictionSeq | PredictionMap:
        self._ensure_loaded()
        assert self._predictions is not None
        return self._predictions


class MockPredictionProvider(PredictionProvider):
    """Supplies fixed mock predictions or synthetic test fixtures."""

    def __init__(
        self,
        predictions: PredictionInput,
    ) -> None:
        self._predictions = predictions

    def get_predictions(
        self, inputs: Sequence[ModelInputRecord] | GoldDataset
    ) -> PredictionSeq | PredictionMap:
        return self._predictions


class SafeExtractionProvider(PredictionProvider):
    """Safely executes an offline extractor callable without network access."""

    def __init__(
        self,
        extractor: Callable[[ModelInputRecord], StudentPrediction | GraphIR | None] | None = None,
    ) -> None:
        if extractor is None:
            from medtext2kg.pipeline.e2e import MockStudentEngine

            engine = MockStudentEngine()
            self._extractor = lambda inp: engine.extract(  # type: ignore[assignment]
                inp.source_text or "", sample_id=inp.sample_id
            )
        else:
            self._extractor = extractor

    def get_predictions(
        self, inputs: Sequence[ModelInputRecord] | GoldDataset
    ) -> Mapping[str, StudentPrediction | GraphIR | None]:
        records = inputs.records if isinstance(inputs, GoldDataset) else inputs
        predictions: dict[str, StudentPrediction | GraphIR | None] = {}
        for rec in records:
            inp = (
                rec
                if isinstance(rec, ModelInputRecord)
                else ModelInputRecord(
                    sample_id=rec.sample_id,
                    document_id=rec.source_document_id,
                    source_text=rec.source_document.source_text,
                )
            )
            try:
                predictions[inp.sample_id] = self._extractor(inp)
            except Exception as exc:  # noqa: BLE001
                from medtext2kg.student.models import StudentPredictionStatus

                predictions[inp.sample_id] = StudentPrediction(
                    sample_id=inp.sample_id,
                    status=StudentPredictionStatus.GENERATION_ERROR,
                    error=f"Safe extractor exception: {exc}",
                    latency_ms=0.0,
                )
        return predictions


def filter_dataset(
    gold_dataset: GoldDataset,
    *,
    scenario: str | None = None,
    stratum: str | None = None,
    entity_type: str | None = None,
    sample_ids: Sequence[str] | None = None,
    predicate: Callable[[GoldRecord], bool] | None = None,
    record_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> GoldDataset:
    """Extract a subset of dataset records based on declared metadata or identifiers."""
    allowed_ids = set(sample_ids) if sample_ids is not None else None
    filtered_records: list[GoldRecord] = []

    for record in gold_dataset.records:
        if allowed_ids is not None and record.sample_id not in allowed_ids:
            continue
        ext_meta = (record_metadata or {}).get(record.sample_id, {})
        rec_meta = (
            ext_meta
            or getattr(record.source_document, "metadata", None)
            or getattr(record, "metadata", None)
            or {}
        )
        if stratum is not None:
            rec_stratum = rec_meta.get("stratum") or record.lineage_parent_id
            if rec_stratum != stratum:
                continue
        if scenario is not None:
            rec_scenario = rec_meta.get("scenario") or rec_meta.get("clinical_scenario")
            if rec_scenario is None or scenario.lower() != str(rec_scenario).lower():
                continue
        if entity_type is not None and not any(
            e.entity_type == entity_type for e in record.entities
        ):
            continue
        if predicate is not None and not predicate(record):
            continue
        filtered_records.append(record)

    if not filtered_records:
        raise ScoringError("Filtered dataset contains zero matching records")

    return gold_dataset.model_copy(update={"records": filtered_records})


def export_error_cases(
    report: EvaluationReport,
    output_path: Path | None = None,
) -> list[EvaluationErrorCase]:
    """Identify and serialize detailed error cases from an evaluation report."""
    error_cases: list[EvaluationErrorCase] = []

    for sample in report.samples:
        if sample.outcome in {
            PredictionOutcome.GENERATION_ERROR,
            PredictionOutcome.MALFORMED_JSON,
            PredictionOutcome.MISSING_PREDICTION,
            PredictionOutcome.SCHEMA_FAILURE,
        }:
            error_cases.append(
                EvaluationErrorCase(
                    sample_id=sample.sample_id,
                    error_category="inference_failure",
                    outcome=sample.outcome,
                    description=f"Inference failure with outcome {sample.outcome.value}",
                    details={
                        "generation_success": sample.generation_success,
                        "parse_success": sample.parse_success,
                    },
                )
            )
            continue

        if sample.outcome is PredictionOutcome.ONTOLOGY_INVALID:
            error_cases.append(
                EvaluationErrorCase(
                    sample_id=sample.sample_id,
                    error_category="ontology_invalid",
                    outcome=sample.outcome,
                    description="Parsed graph violated ontology rules",
                    details={"score_present": sample.score is not None},
                )
            )

        if sample.score is not None:
            entity_score = sample.score.entity_metrics.get("entity_full_f1_v1")
            if entity_score and (entity_score.counts.fp > 0 or entity_score.counts.fn > 0):
                error_cases.append(
                    EvaluationErrorCase(
                        sample_id=sample.sample_id,
                        error_category="entity_mismatch",
                        outcome=sample.outcome,
                        description="Entity extraction mismatch",
                        details={
                            "counts": entity_score.counts.model_dump(),
                            "unmatched_gold": sample.score.entity_alignment.unmatched_gold_ids,
                            "unmatched_prediction": (
                                sample.score.entity_alignment.unmatched_prediction_ids
                            ),
                        },
                    )
                )

            rel_score = sample.score.relation_metrics.get("relation_full_f1_v1")
            if rel_score and (rel_score.counts.fp > 0 or rel_score.counts.fn > 0):
                error_cases.append(
                    EvaluationErrorCase(
                        sample_id=sample.sample_id,
                        error_category="relation_mismatch",
                        outcome=sample.outcome,
                        description="Relation extraction mismatch",
                        details={
                            "counts": rel_score.counts.model_dump(),
                            "unmatched_gold": sample.score.relation_alignment.unmatched_gold_ids,
                            "unmatched_prediction": (
                                sample.score.relation_alignment.unmatched_prediction_ids
                            ),
                        },
                    )
                )

            for metric_name, score in sample.score.context_metrics.items():
                if score.status.value == "APPLICABLE" and (
                    score.counts.fp > 0 or score.counts.fn > 0
                ):
                    error_cases.append(
                        EvaluationErrorCase(
                            sample_id=sample.sample_id,
                            error_category="context_mismatch",
                            outcome=sample.outcome,
                            description=f"Context assertion mismatch for {metric_name}",
                            details={"metric": metric_name, "counts": score.counts.model_dump()},
                        )
                    )

            for metric_name, score in sample.score.grounding_metrics.items():
                if score.status.value == "APPLICABLE" and (
                    score.counts.fp > 0 or score.counts.fn > 0
                ):
                    error_cases.append(
                        EvaluationErrorCase(
                            sample_id=sample.sample_id,
                            error_category="grounding_mismatch",
                            outcome=sample.outcome,
                            description=f"Grounding mismatch for {metric_name}",
                            details={"metric": metric_name, "counts": score.counts.model_dump()},
                        )
                    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = [case.model_dump(mode="json") for case in error_cases]
        output_path.write_text(json.dumps(serialized, indent=2) + "\n", encoding="utf-8")

    return error_cases


def _validate_and_select_predictions(
    predictions: PredictionSeq | PredictionMap,
    *,
    original_ids: set[str],
    subset_ids: set[str],
) -> tuple[list[StudentPrediction | GraphIR], dict[str, StudentPrediction | GraphIR]]:
    """Validate predictions against full Gold population before subset selection.

    Prevents duplicate or unknown sample IDs from being hidden during subset runs.
    """
    if isinstance(predictions, Mapping):
        rows: list[StudentPrediction | GraphIR] = []
        for sample_id, prediction in predictions.items():
            if prediction is None:
                continue
            if isinstance(prediction, StudentPrediction) and prediction.sample_id != sample_id:
                raise ScoringError(f"prediction map key does not match {sample_id!r}")
            if isinstance(prediction, GraphIR) and prediction.document_id != sample_id:
                raise ScoringError(f"prediction map key does not match {sample_id!r}")
            rows.append(prediction)
    else:
        rows = list(predictions)

    validated_by_id: dict[str, StudentPrediction | GraphIR] = {}
    for prediction in rows:
        if prediction is None:
            raise ScoringError("None predictions require a mapping key or an omitted row")
        sample_id = (
            prediction.sample_id
            if isinstance(prediction, StudentPrediction)
            else prediction.document_id
        )
        if not sample_id:
            raise ScoringError("prediction requires a sample ID")
        if sample_id in validated_by_id:
            raise ScoringError(f"duplicate prediction sample ID: {sample_id!r}")
        validated_by_id[sample_id] = prediction

    unknown_ids = set(validated_by_id) - original_ids
    if unknown_ids:
        raise ScoringError(f"prediction IDs are not present in Gold: {sorted(unknown_ids)!r}")

    selected_rows = [pred for sid, pred in validated_by_id.items() if sid in subset_ids]
    selected_map = {sid: pred for sid, pred in validated_by_id.items() if sid in subset_ids}
    return selected_rows, selected_map


class EvaluationHarness(DeterministicScorer):
    """High-level harness orchestrating dataset filtering, prediction retrieval, and scoring."""

    def run_evaluation(
        self,
        gold_dataset: GoldDataset,
        provider: PredictionProvider,
        config: EvaluationRunConfig | None = None,
        *,
        scenario: str | None = None,
        stratum: str | None = None,
        sample_ids: Sequence[str] | None = None,
        predicate: Callable[[GoldRecord], bool] | None = None,
        record_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> RunRecord:
        """Run an end-to-end evaluation pass and emit a versioned RunRecord."""
        # 1. Enforce complete eligibility & contract gate BEFORE provider invocation
        enforce_gold_eligibility(
            gold_dataset.eligibility,
            gold_dataset.contract_id,
            gold_dataset.contract_version,
        )

        # 2. Full Gold dataset validation before filtering or provider access
        validation_result = validate_gold_dataset(gold_dataset)
        if not validation_result.is_valid:
            error_msgs = "; ".join(f"{err.code}: {err.message}" for err in validation_result.errors)
            raise ScoringError(f"Gold dataset contract validation failed: {error_msgs}")

        # 3. Subset filtering (preserving lineage_parent_id)
        effective_dataset = gold_dataset
        is_subset = (
            scenario is not None
            or stratum is not None
            or sample_ids is not None
            or predicate is not None
        )
        if is_subset:
            effective_dataset = filter_dataset(
                gold_dataset,
                scenario=scenario,
                stratum=stratum,
                sample_ids=sample_ids,
                predicate=predicate,
                record_metadata=record_metadata,
            )

        # 4. Validate complete configuration identity against selected dataset BEFORE provider
        if config is not None:
            if config.dataset_id != effective_dataset.dataset_id:
                raise ScoringError(
                    f"Config dataset_id {config.dataset_id!r} does not match "
                    f"dataset_id {effective_dataset.dataset_id!r}"
                )
            if config.dataset_version != effective_dataset.dataset_version:
                raise ScoringError(
                    f"Config dataset_version {config.dataset_version!r} does not match "
                    f"dataset_version {effective_dataset.dataset_version!r}"
                )
            if config.split != effective_dataset.split:
                raise ScoringError(
                    f"Config split {config.split!r} does not match "
                    f"split {effective_dataset.split!r}"
                )
            if config.eligibility != effective_dataset.eligibility:
                raise ScoringError(
                    f"Config eligibility {config.eligibility!r} does not match "
                    f"eligibility {effective_dataset.eligibility!r}"
                )
            cfg = config
        else:
            cfg = EvaluationRunConfig(
                model_name="evaluated_model",
                dataset_id=effective_dataset.dataset_id,
                dataset_version=effective_dataset.dataset_version,
                split=effective_dataset.split,
                eligibility=effective_dataset.eligibility,
                scenario=scenario,
                stratum=stratum,
                sample_ids=list(sample_ids) if sample_ids else None,
            )

        # 5. Build ModelInputRecord sequence (zero Gold annotation leakage!)
        inputs = [
            ModelInputRecord(
                sample_id=record.sample_id,
                document_id=record.source_document_id,
                source_text=record.source_document.source_text,
                source_text_reference=record.source_document.source_text_reference,
                inference_config=cfg.inference_config,
            )
            for record in effective_dataset.records
        ]

        # 6. Retrieve predictions (rejected/mismatched datasets never reach here!)
        if isinstance(provider, OfflinePredictionProvider):
            provider._ensure_loaded(expected_dataset_id=effective_dataset.dataset_id)
        predictions = provider.get_predictions(inputs)

        # 7. Validate all predictions against original population before subset selection
        original_ids = {record.sample_id for record in gold_dataset.records}
        subset_ids = {record.sample_id for record in effective_dataset.records}
        selected_predictions, pred_map = _validate_and_select_predictions(
            predictions,
            original_ids=original_ids,
            subset_ids=subset_ids,
        )

        # 8. Score dataset
        report = self.score_dataset(
            effective_dataset,
            selected_predictions,
            allow_sealed=cfg.allow_sealed,
            _validated_population=gold_dataset if is_subset else None,
        )

        # 9. Error cases and normalized prediction records (never fabricate raw output)
        error_cases = export_error_cases(report)
        norm_ref = (
            provider.source_reference if isinstance(provider, OfflinePredictionProvider) else None
        )
        normalized_predictions: list[NormalizedPredictionRecord] = []
        for sample in report.samples:
            p_obj = pred_map.get(sample.sample_id)
            raw_text: str | None = None
            if isinstance(p_obj, StudentPrediction) and p_obj.raw_response is not None:
                raw_text = p_obj.raw_response
            norm_graph = None
            if isinstance(p_obj, GraphIR):
                norm_graph = p_obj
            elif isinstance(p_obj, StudentPrediction):
                norm_graph = p_obj.graph
            normalized_predictions.append(
                NormalizedPredictionRecord(
                    sample_id=sample.sample_id,
                    outcome=sample.outcome,
                    raw_output=raw_text,
                    raw_output_available=raw_text is not None,
                    normalized_graph=norm_graph,
                    normalized_reference=norm_ref if norm_graph is not None else None,
                    generation_success=sample.generation_success,
                    parse_success=sample.parse_success,
                    ontology_valid=sample.ontology_valid,
                )
            )

        return RunRecord(
            run_id=cfg.run_id,
            config=cfg,
            report=report,
            error_cases=error_cases,
            predictions=normalized_predictions,
        )

    def run_scientific_evaluation(
        self,
        gold_dataset: GoldDataset,
        provider: PredictionProvider,
        scope: ScientificEvaluationScope,
    ) -> ScientificEvaluationReport:
        """Run the explicit scientific scoring family through the harness.

        The same eligibility and Gold validation gates run before a provider is
        called.  This path intentionally returns a scientific report rather than
        rewriting the historical ``RunRecord`` metric identities.  Scientific
        authorization/provenance remains the caller's existing trusted boundary.
        """
        enforce_gold_eligibility(
            gold_dataset.eligibility,
            gold_dataset.contract_id,
            gold_dataset.contract_version,
        )
        validation_result = validate_gold_dataset(gold_dataset)
        if not validation_result.is_valid:
            error_msgs = "; ".join(f"{err.code}: {err.message}" for err in validation_result.errors)
            raise ScoringError(f"Gold dataset contract validation failed: {error_msgs}")
        inputs = [
            ModelInputRecord(
                sample_id=record.sample_id,
                document_id=record.source_document_id,
                source_text=record.source_document.source_text,
                source_text_reference=record.source_document.source_text_reference,
            )
            for record in gold_dataset.records
        ]
        if isinstance(provider, OfflinePredictionProvider):
            provider._ensure_loaded(expected_dataset_id=gold_dataset.dataset_id)
        provided = provider.get_predictions(inputs)
        if isinstance(provided, Mapping):
            prediction_map = dict(provided)
        else:
            prediction_map = {}
            for prediction in provided:
                if prediction is None:
                    continue
                sample_id = (
                    prediction.sample_id
                    if isinstance(prediction, StudentPrediction)
                    else prediction.document_id
                )
                if not sample_id or sample_id in prediction_map:
                    raise ScoringError("scientific provider returned duplicate or empty sample IDs")
                prediction_map[sample_id] = prediction
        return score_scientific_dataset(gold_dataset, prediction_map, scope=scope)


R5EvaluationHarness = EvaluationHarness

__all__ = [
    "DeterministicScorer",
    "EvaluationHarness",
    "MockPredictionProvider",
    "OfflinePredictionProvider",
    "PredictionProvider",
    "R5EvaluationHarness",
    "SafeExtractionProvider",
    "ScoringError",
    "evaluate_dataset",
    "export_error_cases",
    "filter_dataset",
    "score_dataset",
    "score_graph_pair",
    "ScientificEvaluationReport",
    "ScientificEvaluationScope",
    "score_scientific_dataset",
]
