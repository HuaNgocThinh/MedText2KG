"""Run the full R2-07 target-only token-mask audit without loading model weights."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.student.io import atomic_write_json, file_sha256  # noqa: E402
from medtext2kg.training.kd_config import load_student_kd_config  # noqa: E402
from medtext2kg.training.kd_dataset import verify_prepared_kd_dataset  # noqa: E402
from medtext2kg.training.kd_training import (  # noqa: E402
    EXPECTED_KD_DATASET_SHA256,
    EXPECTED_KD_RECORD_COUNT,
    preprocess_student_kd_records,
)

DEFAULT_CONFIG = Path("configs/experiments/student_kd_qwen3_1_7b_v1.yaml")
DEFAULT_OUTPUT = Path("data/student/disease_diagnosis/student_kd_v1/preprocessing_audit.json")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require the Qwen tokenizer to exist in the local Hugging Face cache",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        from transformers import AutoTokenizer

        config = load_student_kd_config(args.config)
        dataset_sha = file_sha256(config.dataset.path)
        if dataset_sha != EXPECTED_KD_DATASET_SHA256:
            raise ValueError(
                f"Frozen Student KD dataset SHA mismatch: {dataset_sha}; "
                f"expected {EXPECTED_KD_DATASET_SHA256}"
            )
        records, manifest = verify_prepared_kd_dataset(
            config.dataset.path,
            config.dataset.manifest_path,
        )
        if manifest.source_split != "train" or len(records) != EXPECTED_KD_RECORD_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_KD_RECORD_COUNT} train records; received {len(records)}"
            )
        tokenizer = AutoTokenizer.from_pretrained(
            config.model.name_or_path,
            revision=config.model.revision,
            local_files_only=args.local_files_only,
        )
        result = preprocess_student_kd_records(
            records,
            tokenizer,
            model_name=config.model.name_or_path,
            max_seq_length=config.training.max_seq_length,
        )
        atomic_write_json(args.output, result.audit)
    except (ImportError, OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Student KD preprocessing audit failed: {exc}", file=sys.stderr)
        return 1
    print(result.audit.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
