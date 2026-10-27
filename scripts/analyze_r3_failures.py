"""Run deterministic R3-07 failure analysis on validation artifacts only."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.evaluation.r3_error_analysis import (  # noqa: E402
    R3ErrorAnalysisError,
    analyze_predictions,
    analyze_retrieval_records,
    build_error_analysis_report,
    load_analysis_samples,
    load_retrieval_records,
    require_validation_analysis_path,
    write_error_analysis,
)
from medtext2kg.student.evaluation import load_predictions_jsonl  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        action="append",
        type=Path,
        default=[],
        help="R3-06 StudentPrediction JSONL; repeat with --dataset for another run",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        type=Path,
        default=[],
        help="Validation canonical/R3 hard/OOD JSONL paired with --predictions",
    )
    parser.add_argument(
        "--retrieval-results",
        action="append",
        type=Path,
        default=[],
        help="R3-05 RetrievalEvaluationRecord JSONL (validation only)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/r3_07_error_analysis"),
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("docs/r3/r3_07_error_analysis.md"),
    )
    parser.add_argument("--analysis-id", default="r3_07_error_analysis_v1")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if len(args.predictions) != len(args.dataset):
            raise R3ErrorAnalysisError(
                "--predictions and --dataset must be supplied the same number of times"
            )
        if not args.predictions and not args.retrieval_results:
            raise R3ErrorAnalysisError("At least one prediction or retrieval input is required")

        observations = []
        input_runs: list[str] = []
        for index, (prediction_path, dataset_path) in enumerate(
            zip(args.predictions, args.dataset, strict=True),
            start=1,
        ):
            prediction_input = require_validation_analysis_path(prediction_path)
            dataset_input = require_validation_analysis_path(dataset_path)
            samples = load_analysis_samples(dataset_input)
            predictions = list(load_predictions_jsonl(prediction_input))
            run_id = f"r3_06_run_{index}:{prediction_input.name}"
            observations.extend(analyze_predictions(predictions, samples, run_id=run_id))
            input_runs.extend((str(prediction_input), str(dataset_input)))

        for retrieval_path in args.retrieval_results:
            retrieval_input = require_validation_analysis_path(retrieval_path)
            retrieval_records = load_retrieval_records(retrieval_input)
            observations.extend(
                analyze_retrieval_records(
                    retrieval_records,
                    run_id=f"r3_05:{retrieval_input.name}",
                )
            )
            input_runs.append(str(retrieval_input))

        report = build_error_analysis_report(
            observations,
            analysis_id=args.analysis_id,
            input_runs=input_runs,
        )
        json_path, csv_path, markdown_path = write_error_analysis(
            report,
            args.output_dir,
            report_path=args.report_output,
        )
    except (OSError, UnicodeError, ValueError, R3ErrorAnalysisError) as exc:
        print(f"R3-07 error analysis failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "analysis_id": report.analysis_id,
                "total_observations": report.total_samples,
                "json": str(json_path),
                "csv": str(csv_path),
                "report": str(markdown_path),
                "test_split_accessed": report.test_split_accessed,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
