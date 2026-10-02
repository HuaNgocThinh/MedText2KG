"""Prepare and audit the frozen R2-06 text-only Student SFT dataset."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.student.dataset import prepare_student_dataset  # noqa: E402

DEFAULT_TRAIN = Path("data/processed/disease_diagnosis/train.jsonl")
DEFAULT_VALIDATION = Path("data/processed/disease_diagnosis/validation.jsonl")
DEFAULT_TEST = Path("data/processed/disease_diagnosis/test.jsonl")
DEFAULT_ACCEPTED = Path("data/distillation/disease_diagnosis/accepted.jsonl")
DEFAULT_FROZEN_MANIFEST = Path("data/manifests/disease_diagnosis_distillation_v1.yaml")
DEFAULT_OUTPUT = Path("data/student/disease_diagnosis/student_sft_v1/train.jsonl")
DEFAULT_MANIFEST_OUTPUT = Path("data/student/disease_diagnosis/student_sft_v1/manifest.json")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--accepted", type=Path, default=DEFAULT_ACCEPTED)
    parser.add_argument("--freeze-manifest", type=Path, default=DEFAULT_FROZEN_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = prepare_student_dataset(
            train_path=args.train,
            accepted_path=args.accepted,
            frozen_manifest_path=args.freeze_manifest,
            validation_path=args.validation,
            test_path=args.test,
            output_path=args.output,
            manifest_output_path=args.manifest_output,
            verify_only=args.verify_only,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Student dataset preparation failed: {exc}", file=sys.stderr)
        return 1

    summary = {
        **result.audit.model_dump(mode="json"),
        "accepted_sha256": result.manifest.input_accepted_sha256,
        "derived_dataset_sha256": result.manifest.derived_dataset_sha256,
        "prompt_version": result.manifest.prompt_version,
        "verify_only": args.verify_only,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
