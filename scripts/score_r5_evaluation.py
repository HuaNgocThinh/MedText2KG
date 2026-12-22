"""Score an R5-05 Gold envelope and Student prediction JSON/JSONL offline.

This command is intentionally sealed-data closed by default. It authorizes
dataset and prediction paths through the owner-approved registry before any
payload read, then executes ``EvaluationHarness`` to produce a versioned
``RunRecord`` with normalized predictions and machine-readable error cases.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.evaluation.authorization import (  # noqa: E402
    _is_sealed_path,
    authorize_evaluation_dataset,
    authorize_prediction_path,
)
from medtext2kg.evaluation.gold_contract import GoldDataset  # noqa: E402
from medtext2kg.evaluation.harness import (  # noqa: E402
    EvaluationHarness,
    OfflinePredictionProvider,
    export_error_cases,
)
from medtext2kg.evaluation.models import EvaluationRunConfig  # noqa: E402
from medtext2kg.evaluation.provenance import (  # noqa: E402
    ArtifactRole,
    capture_pre_run_provenance,
    export_evaluation_manifest_json,
    finalize_evaluation_manifest,
    load_authorized_gold_dataset_with_provenance,
    load_offline_predictions_with_provenance,
)
from medtext2kg.evaluation.scoring import ScoringError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True, help="GoldDataset JSON file")
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="StudentPrediction JSONL (or JSON array) file",
    )
    parser.add_argument("--output", type=Path, required=True, help="RunRecord JSON destination")
    parser.add_argument(
        "--errors-output",
        type=Path,
        default=None,
        help="Optional machine-readable error cases JSON destination",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=None,
        help="Optional R5-05-06 EvaluationManifest JSON destination",
    )
    parser.add_argument("--allow-sealed", action="store_true")
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Optional external metadata JSON verified against trusted registry",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Optional run identifier")
    parser.add_argument("--model-name", type=str, default="evaluated_model", help="Model name")
    parser.add_argument("--model-revision", type=str, default=None, help="Model revision")
    parser.add_argument("--prompt-version", type=str, default=None, help="Prompt version")
    parser.add_argument("--dataset-id", type=str, default=None, help="Expected dataset ID")
    parser.add_argument(
        "--dataset-version", type=str, default=None, help="Expected dataset version"
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["train", "validation", "test"],
        help="Expected split",
    )
    parser.add_argument("--eligibility", type=str, default=None, help="Expected eligibility")
    parser.add_argument("--scenario", type=str, default=None, help="Subset scenario filter")
    parser.add_argument("--stratum", type=str, default=None, help="Subset stratum filter")
    parser.add_argument(
        "--sample-id",
        dest="sample_ids",
        action="append",
        default=None,
        help="Optional subset sample ID (repeatable)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.manifest_output is not None:
        if _is_sealed_path(args.manifest_output) or _is_sealed_path(args.manifest_output.resolve()):
            sys.stderr.write("Manifest output error: sealed path is prohibited\n")
            return 1
        manifest_resolved = args.manifest_output.resolve()
        protected_paths = [
            args.gold,
            args.predictions,
            args.output,
            *(p for p in (args.errors_output, args.meta) if p is not None),
        ]
        if any(manifest_resolved == p.resolve() for p in protected_paths):
            sys.stderr.write(
                "Manifest output error: --manifest-output cannot overwrite inputs or outputs\n"
            )
            return 1

    # 1. Authorize Gold dataset BEFORE opening any payload
    try:
        gold_auth = authorize_evaluation_dataset(
            args.gold,
            allow_sealed=args.allow_sealed,
            external_metadata_path=args.meta,
        )
    except ScoringError as exc:
        del exc
        sys.stderr.write("Dataset authorization error\n")
        return 1

    # 2. Authorize prediction path BEFORE opening predictions payload
    try:
        authorize_prediction_path(args.predictions, expected_dataset_id=gold_auth.dataset_id)
    except ScoringError as exc:
        del exc
        sys.stderr.write("Prediction authorization error\n")
        return 1

    # 3. Only after both authorizations pass, load Gold payload and verify identity binding
    ds_binding = None
    try:
        if args.manifest_output is not None:
            gold_dataset, ds_binding = load_authorized_gold_dataset_with_provenance(
                args.gold,
                allow_sealed=args.allow_sealed,
                external_metadata_path=args.meta,
            )
        else:
            if not args.gold.is_file():
                raise ScoringError(f"Gold dataset file does not exist: {args.gold}")
            gold_raw = json.loads(args.gold.read_text(encoding="utf-8"))
            gold_dataset = GoldDataset.model_validate(gold_raw)
            if gold_dataset.eligibility != gold_auth.eligibility:
                raise ScoringError(
                    f"Loaded Gold eligibility {gold_dataset.eligibility!r} mismatches "
                    f"authorized eligibility {gold_auth.eligibility!r}"
                )
            if gold_auth.dataset_id is not None and gold_dataset.dataset_id != gold_auth.dataset_id:
                raise ScoringError(
                    f"Loaded dataset_id {gold_dataset.dataset_id!r} mismatches "
                    f"authorized dataset_id {gold_auth.dataset_id!r}"
                )
            if (
                gold_auth.dataset_version is not None
                and gold_dataset.dataset_version != gold_auth.dataset_version
            ):
                raise ScoringError(
                    f"Loaded dataset_version {gold_dataset.dataset_version!r} mismatches "
                    f"authorized dataset_version {gold_auth.dataset_version!r}"
                )
    except Exception as exc:
        del exc
        sys.stderr.write("Failed to load Gold dataset: contract or authorization error\n")
        return 1

    # 4. Construct EvaluationRunConfig & execute EvaluationHarness
    pre_run = None
    try:
        config_kwargs: dict[str, object] = {
            "model_name": args.model_name,
            "model_revision": args.model_revision,
            "prompt_version": args.prompt_version,
            "dataset_id": args.dataset_id or gold_dataset.dataset_id,
            "dataset_version": args.dataset_version or gold_dataset.dataset_version,
            "split": args.split or gold_dataset.split,
            "eligibility": args.eligibility or gold_dataset.eligibility,
            "allow_sealed": args.allow_sealed,
            "scenario": args.scenario,
            "stratum": args.stratum,
            "sample_ids": args.sample_ids,
        }
        if args.run_id is not None:
            config_kwargs["run_id"] = args.run_id
        config = EvaluationRunConfig(**config_kwargs)  # type: ignore[arg-type]

        harness = EvaluationHarness()
        if args.manifest_output is not None:
            started_utc = datetime.now(timezone.utc)
            provider, pred_prov = load_offline_predictions_with_provenance(
                args.predictions,
                expected_dataset_id=gold_dataset.dataset_id,
            )
            pre_run = capture_pre_run_provenance(
                config,
                gold_dataset,
                dataset_binding=ds_binding,
                provider=provider,
                prediction_provenance=pred_prov,
                started_at=started_utc,
            )
        else:
            provider = OfflinePredictionProvider(args.predictions)

        run_record = harness.run_evaluation(
            gold_dataset,
            provider,
            config,
            scenario=args.scenario,
            stratum=args.stratum,
            sample_ids=args.sample_ids,
        )
    except ScoringError as exc:
        del exc
        sys.stderr.write("Scoring error: evaluation contract error\n")
        return 1
    except Exception as exc:
        del exc
        sys.stderr.write("Unexpected evaluation failure\n")
        return 1

    # 5. Save RunRecord, optional error cases, and optional EvaluationManifest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(run_record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if args.errors_output is not None:
        export_error_cases(run_record.report, output_path=args.errors_output)

    if args.manifest_output is not None:
        assert pre_run is not None
        written_artifacts: dict[ArtifactRole, Path] = {"run_record_json": args.output}
        if args.errors_output is not None:
            written_artifacts["error_cases_json"] = args.errors_output
        required_roles = tuple(written_artifacts.keys())
        manifest_dir = args.manifest_output.resolve().parent
        if all(p.resolve().is_relative_to(manifest_dir) for p in written_artifacts.values()):
            artifact_base_dir = manifest_dir
        else:
            artifact_base_dir = Path(
                os.path.commonpath(
                    [str(p.resolve()) for p in [args.manifest_output, *written_artifacts.values()]]
                )
            )
        try:
            manifest = finalize_evaluation_manifest(
                pre_run,
                run_record,
                artifact_paths=written_artifacts,
                artifact_base_dir=artifact_base_dir,
                required_artifact_roles=required_roles,
                completed_at=datetime.now(timezone.utc),
            )
            export_evaluation_manifest_json(manifest, args.manifest_output)
        except Exception as exc:
            del exc
            sys.stderr.write("Failed to export evaluation manifest\n")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
