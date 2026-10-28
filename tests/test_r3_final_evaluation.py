"""R3-08 sealed-test authorization and aligned final-evaluation tests."""

import json
from pathlib import Path

import pytest

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.evaluation.r3_final import (
    R3FinalEvaluationError,
    R3FinalModelSpec,
    R3SealedTestAccessError,
    build_r3_final_summary,
    evaluate_r3_predictions,
    load_r3_final_test_context,
    run_r3_final_model,
    validate_r3_prediction_alignment,
)
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus
from medtext2kg.validation.ontology_validator import OntologyValidator
from scripts.evaluate_r3_final_benchmark import main as final_cli_main
from tests.dataset_sample_factory import make_dataset_sample


def test_sealed_gate_rejects_before_opening_dataset(tmp_path: Path):
    path = tmp_path / "sealed-benchmark.jsonl"
    path.write_text("this is intentionally not JSON\n", encoding="utf-8")

    with pytest.raises(R3SealedTestAccessError, match="allow-sealed-test"):
        load_r3_final_test_context(path)


def test_final_cli_requires_explicit_allow_flag(tmp_path: Path, capsys):
    exit_code = final_cli_main(
        [
            "--benchmark-path",
            str(tmp_path / "sealed.jsonl"),
            "--model-a-adapter",
            str(tmp_path / "a"),
            "--model-b-adapter",
            str(tmp_path / "b"),
            "--model-c-adapter",
            str(tmp_path / "c"),
        ]
    )

    assert exit_code == 1
    assert "allow-sealed-test" in capsys.readouterr().err


def test_authorized_synthetic_test_preserves_alignment_metrics_and_strata(tmp_path: Path):
    first = make_dataset_sample("r3-test-1").model_copy(update={"split": "test"})
    second = make_dataset_sample("r3-test-2", diagnosis="Healthy").model_copy(
        update={"split": "test"}
    )
    path = tmp_path / "benchmark.jsonl"
    path.write_text(
        "".join(sample.model_dump_json() + "\n" for sample in (first, second)),
        encoding="utf-8",
    )
    context = load_r3_final_test_context(path, allow_sealed_test=True)

    class FakeEngine:
        def __init__(self, graphs):
            self.graphs = graphs
            self.validator = OntologyValidator(load_ontology())

        def predict(self, sample: DatasetSample) -> StudentPrediction:
            graph = self.graphs[sample.id]
            validation = self.validator.validate(graph)
            return StudentPrediction(
                sample_id=sample.id,
                status=StudentPredictionStatus.VALID,
                raw_response=json.dumps(graph.model_dump(mode="json")),
                graph=graph,
                validation=validation,
                latency_ms=1,
            )

    graphs = {sample.id: sample.gold_graph for sample in (first, second)}
    spec = R3FinalModelSpec(
        label="A",
        adapter_path=str(tmp_path / "adapter-a"),
        training_id="r2_08_direct_sft_frozen_adapter",
    )
    predictions, metrics, manifest = run_r3_final_model(
        context,
        model=spec,
        engine=FakeEngine(graphs),
        output_dir=tmp_path / "artifacts",
    )

    assert [prediction.sample_id for prediction in predictions] == [first.id, second.id]
    assert metrics.semantic_exact_match_rate == 1
    assert manifest["test_split_accessed"] is True
    assert (tmp_path / "artifacts/model_a_predictions.jsonl").is_file()

    overall, outcomes, stratified = evaluate_r3_predictions(
        predictions, context.samples, model_label="A"
    )
    assert overall.semantic_exact_match_rate == 1
    assert len(outcomes) == 2
    assert set(stratified) == {"base_clean", "hard_noisy", "lexical_ood", "domain_shift"}
    assert stratified["hard_noisy"].total_samples == 0
    summary = build_r3_final_summary(
        context,
        predictions_by_model={"A": predictions, "B": predictions, "C": predictions},
        output_dir=tmp_path / "summary",
    )
    assert summary["test_split_accessed"] is True
    assert len(summary["paired_statistics"]) == 15
    assert all(item["ceiling_effect"] for item in summary["paired_statistics"])


def test_prediction_alignment_rejects_wrong_order():
    sample = make_dataset_sample("alignment").model_copy(update={"split": "test"})
    other = make_dataset_sample("alignment-other").model_copy(update={"split": "test"})
    graph = sample.gold_graph
    assert graph is not None
    validator = OntologyValidator(load_ontology())
    validation = validator.validate(graph)
    prediction = StudentPrediction(
        sample_id=sample.id,
        status=StudentPredictionStatus.VALID,
        graph=graph,
        validation=validation,
        latency_ms=1,
    )
    with pytest.raises(R3FinalEvaluationError, match="canonical order"):
        validate_r3_prediction_alignment([prediction], [sample, other], model_label="A")
