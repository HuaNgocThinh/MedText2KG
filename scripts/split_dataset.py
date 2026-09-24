"""Create deterministic, semantic-group-safe train/validation/test files."""

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

# Make direct execution from a source checkout work before an editable install.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.loader import load_dataset_jsonl, write_dataset_jsonl  # noqa: E402
from medtext2kg.datasets.splitter import (  # noqa: E402
    SPLIT_NAMES,
    SplitRatios,
    split_dataset_samples,
)
from medtext2kg.datasets.statistics import (  # noqa: E402
    build_split_statistics,
    write_split_statistics,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Canonical JSONL input path.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Split output directory.")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    output_paths = {split: args.output_dir / f"{split}.jsonl" for split in SPLIT_NAMES}
    statistics_path = args.output_dir / "split_statistics.json"
    input_path = args.input.resolve()
    if any(path.resolve() == input_path for path in [*output_paths.values(), statistics_path]):
        print("Canonical input and split output paths must differ.", file=sys.stderr)
        return 2

    try:
        ratios = SplitRatios(
            train=args.train_ratio,
            validation=args.validation_ratio,
            test=args.test_ratio,
        )
        input_hash = _file_sha256(args.input)
        samples = list(load_dataset_jsonl(args.input))
        result = split_dataset_samples(samples, ratios=ratios, seed=args.seed)
        for split in SPLIT_NAMES:
            write_dataset_jsonl(result.samples_for(split), output_paths[split])
        statistics = build_split_statistics(samples, result, ratios=ratios, seed=args.seed)
        write_split_statistics(statistics, statistics_path)
        if _file_sha256(args.input) != input_hash:
            raise RuntimeError("canonical input changed during splitting")
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Dataset splitting failed: {exc}", file=sys.stderr)
        return 1

    summary = statistics.model_dump(mode="json")
    summary["output_files"] = {
        **{split: str(output_paths[split]) for split in SPLIT_NAMES},
        "statistics": str(statistics_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
