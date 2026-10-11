"""Analyze R2-06 sequence lengths with the actual Qwen chat template."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.student.dataset import verify_prepared_dataset  # noqa: E402
from medtext2kg.student.inference import DEFAULT_STUDENT_MODEL  # noqa: E402
from medtext2kg.student.io import atomic_write_json  # noqa: E402
from medtext2kg.training.dataset import analyze_token_lengths  # noqa: E402

DEFAULT_DATASET = Path("data/student/disease_diagnosis/student_sft_v1/train.jsonl")
DEFAULT_MANIFEST = Path("data/student/disease_diagnosis/student_sft_v1/manifest.json")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model", default=DEFAULT_STUDENT_MODEL)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        from transformers import AutoTokenizer

        records, _manifest = verify_prepared_dataset(args.dataset, args.manifest)
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        analysis = analyze_token_lengths(records, tokenizer, model_name=args.model)
        if args.output is not None:
            atomic_write_json(args.output, analysis)
    except (ImportError, OSError, UnicodeError, ValueError) as exc:
        print(f"Student tokenizer analysis failed: {exc}", file=sys.stderr)
        return 1
    print(analysis.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
