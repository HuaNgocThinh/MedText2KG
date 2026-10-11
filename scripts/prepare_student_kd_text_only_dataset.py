"""Derive the R2-08 text-only KD dataset from the frozen R2-07 KD JSONL."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.training.kd_text_only_dataset import (  # noqa: E402
    prepare_student_kd_text_only_dataset,
)

DEFAULT_SOURCE = Path("data/student/disease_diagnosis/student_kd_v1/train.jsonl")
DEFAULT_SOURCE_MANIFEST = Path("data/student/disease_diagnosis/student_kd_v1/manifest.json")
DEFAULT_OUTPUT = Path("data/student/disease_diagnosis/student_kd_text_only_v1/train.jsonl")
DEFAULT_MANIFEST = Path("data/student/disease_diagnosis/student_kd_text_only_v1/manifest.json")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = prepare_student_kd_text_only_dataset(
            source_dataset_path=args.source,
            source_manifest_path=args.source_manifest,
            output_path=args.output,
            manifest_output_path=args.manifest_output,
        )
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Text-only KD preparation failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "dataset_version": result.manifest.dataset_version,
                "records": len(result.records),
                "output": str(args.output),
                "output_sha256": result.manifest.output_sha256,
                "ordered_sample_ids_sha256": result.manifest.ordered_sample_ids_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
