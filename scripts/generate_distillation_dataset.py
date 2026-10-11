"""Generate retrieval-grounded Teacher records from the immutable training split."""

import argparse
import hashlib
import math
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.loader import load_dataset_jsonl  # noqa: E402
from medtext2kg.distillation.generator import (  # noqa: E402
    DEFAULT_CONSECUTIVE_429_THRESHOLD,
    DistillationDatasetGenerator,
)
from medtext2kg.distillation.storage import DistillationRecordStore  # noqa: E402
from medtext2kg.llm.teacher import create_teacher  # noqa: E402
from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402

DEFAULT_INPUT = Path("data/processed/disease_diagnosis/train.jsonl")
DEFAULT_OUTPUT = Path("data/distillation/disease_diagnosis/teacher_records.jsonl")
DEFAULT_RETRIEVAL_INDEX = Path("data/processed/ontology_index")
PROTECTED_DATASET_FILES = {
    "canonical.jsonl",
    "train.jsonl",
    "validation.jsonl",
    "test.jsonl",
}
FORBIDDEN_INPUT_FILES = {"validation.jsonl", "test.jsonl"}


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def non_negative_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--retrieval-index", type=Path, default=DEFAULT_RETRIEVAL_INDEX)
    parser.add_argument("--limit", type=positive_integer)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="With --resume, replace provider_error records; ontology errors are not repaired.",
    )
    parser.add_argument(
        "--provider-retries",
        type=non_negative_integer,
        default=2,
        help="Bounded retries after the initial call for transient provider failures.",
    )
    parser.add_argument(
        "--retry-backoff-seconds",
        type=non_negative_float,
        default=1.0,
    )
    parser.add_argument(
        "--request-interval-seconds",
        type=non_negative_float,
        default=0.0,
        help=(
            "Minimum interval between provider request start times; 0 disables pacing. "
            "Use 6 for about 10 requests/minute."
        ),
    )
    parser.add_argument(
        "--consecutive-429-threshold",
        type=positive_integer,
        default=DEFAULT_CONSECUTIVE_429_THRESHOLD,
        help="Stop safely after this many consecutive samples end in HTTP 429.",
    )
    parser.add_argument(
        "--max-provider-attempts",
        type=positive_integer,
        help="Stop safely after this many actual provider calls, including retries.",
    )
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_paths(args: argparse.Namespace) -> None:
    if args.input.name in FORBIDDEN_INPUT_FILES:
        raise ValueError("Distillation generation accepts only the training split")
    if args.retry_failed and not args.resume:
        raise ValueError("--retry-failed requires --resume")
    input_path = args.input.resolve()
    output_path = args.output.resolve()
    statistics_path = (args.output.parent / "generation_statistics.json").resolve()
    if output_path == input_path or statistics_path == input_path:
        raise ValueError("Distillation outputs must not overwrite their input")
    if args.output.name in PROTECTED_DATASET_FILES:
        raise ValueError("Distillation output must not overwrite canonical dataset files")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        _validate_paths(args)
        input_hash = _sha256(args.input)
        store = DistillationRecordStore(args.output)
        retriever = OntologyRetriever.load(args.retrieval_index)
        teacher = create_teacher()
        try:
            generator = DistillationDatasetGenerator(
                teacher=teacher,
                retriever=retriever,
                max_provider_retries=args.provider_retries,
                retry_backoff_seconds=args.retry_backoff_seconds,
                request_interval_seconds=args.request_interval_seconds,
                consecutive_429_threshold=args.consecutive_429_threshold,
                max_provider_attempts=args.max_provider_attempts,
            )
            statistics = generator.generate(
                load_dataset_jsonl(args.input),
                store=store,
                statistics_path=str(args.output.parent / "generation_statistics.json"),
                limit=args.limit,
                resume=args.resume,
                retry_failed=args.retry_failed,
            )
        finally:
            teacher.close()
        if _sha256(args.input) != input_hash:
            raise RuntimeError("training input changed during distillation generation")
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Distillation generation failed: {exc}", file=sys.stderr)
        return 1

    print(statistics.model_dump_json(indent=2, exclude_none=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
