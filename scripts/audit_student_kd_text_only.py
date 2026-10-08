"""Audit all text-only KD labels and lengths with the real Qwen tokenizer."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.student.io import atomic_write_json  # noqa: E402
from medtext2kg.training.kd_text_only_config import (  # noqa: E402
    load_student_kd_text_only_config,
)
from medtext2kg.training.kd_text_only_dataset import (  # noqa: E402
    verify_prepared_student_kd_text_only_dataset,
)
from medtext2kg.training.kd_text_only_training import (  # noqa: E402
    preprocess_student_kd_text_only_records,
)

DEFAULT_CONFIG = Path("configs/experiments/student_kd_text_only_qwen3_1_7b_v1.yaml")
DEFAULT_OUTPUT = Path(
    "data/student/disease_diagnosis/student_kd_text_only_v1/preprocessing_audit.json"
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        from transformers import AutoTokenizer

        config = load_student_kd_text_only_config(args.config)
        records, _manifest = verify_prepared_student_kd_text_only_dataset(
            config.dataset.path, config.dataset.manifest_path
        )
        tokenizer = AutoTokenizer.from_pretrained(
            config.model.name_or_path,
            revision=config.model.revision,
            local_files_only=args.local_files_only,
        )
        result = preprocess_student_kd_text_only_records(
            records,
            tokenizer,
            model_name=config.model.name_or_path,
        )
        atomic_write_json(args.output, result.audit)
    except (ImportError, OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Text-only KD audit failed: {exc}", file=sys.stderr)
        return 1
    print(result.audit.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
