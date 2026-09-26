"""Apply the deterministic R2-05 quality gate to R2-04 Teacher records."""

import argparse
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.distillation.filtering import (  # noqa: E402
    MAX_REPAIR_ATTEMPTS,
    DistillationQualityGate,
)
from medtext2kg.distillation.filtering_storage import write_filtering_result  # noqa: E402
from medtext2kg.distillation.models import DistillationStatus  # noqa: E402
from medtext2kg.distillation.storage import DistillationRecordStore  # noqa: E402
from medtext2kg.llm.teacher import create_teacher  # noqa: E402

DEFAULT_INPUT = Path("data/distillation/disease_diagnosis/teacher_records.jsonl")
DEFAULT_ACCEPTED_OUTPUT = Path("data/distillation/disease_diagnosis/accepted.jsonl")
DEFAULT_REJECTED_OUTPUT = Path("data/distillation/disease_diagnosis/rejected.jsonl")
DEFAULT_STATISTICS_OUTPUT = Path("data/distillation/disease_diagnosis/filtering_statistics.json")


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--accepted-output", type=Path, default=DEFAULT_ACCEPTED_OUTPUT)
    parser.add_argument("--rejected-output", type=Path, default=DEFAULT_REJECTED_OUTPUT)
    parser.add_argument("--statistics-output", type=Path, default=DEFAULT_STATISTICS_OUTPUT)
    parser.add_argument("--limit", type=positive_integer)
    parser.add_argument(
        "--enable-repair",
        action="store_true",
        help="Allow paid Teacher calls only for parse or ontology-invalid records.",
    )
    parser.add_argument(
        "--max-repair-attempts",
        type=positive_integer,
        default=MAX_REPAIR_ATTEMPTS,
    )
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_paths(args: argparse.Namespace) -> None:
    paths = [
        args.input.resolve(),
        args.accepted_output.resolve(),
        args.rejected_output.resolve(),
        args.statistics_output.resolve(),
    ]
    if len(paths) != len(set(paths)):
        raise ValueError("input and filtering output paths must all be distinct")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    teacher = None
    try:
        _validate_paths(args)
        input_hash = _sha256(args.input)
        records = DistillationRecordStore(args.input).records()
        if args.limit is not None:
            records = records[: args.limit]
        has_repair_candidates = any(
            record.status in {DistillationStatus.PARSE_ERROR, DistillationStatus.ONTOLOGY_INVALID}
            for record in records
        )
        repair_active = args.enable_repair and has_repair_candidates
        if repair_active:
            teacher = create_teacher()
        quality_gate = DistillationQualityGate(
            teacher=teacher,
            enable_repair=repair_active,
            max_repair_attempts=args.max_repair_attempts,
        )
        result = quality_gate.filter(records)
        write_filtering_result(
            result,
            accepted_path=args.accepted_output,
            rejected_path=args.rejected_output,
            statistics_path=args.statistics_output,
        )
        if _sha256(args.input) != input_hash:
            raise RuntimeError("teacher_records.jsonl changed during filtering")
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Distillation filtering failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if teacher is not None:
            teacher.close()

    print(result.statistics.model_dump_json(indent=2, exclude_none=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
