"""Build a deterministic R3 hard dataset from pre-split non-test canonical samples."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.benchmark.dataset_builder import (  # noqa: E402
    R3DatasetBuildError,
    R3SealedTestAccessError,
    authorize_source_split,
    build_r3_hard_dataset,
    sha256_file,
    write_r3_build_outputs,
)
from medtext2kg.benchmark.dataset_models import (  # noqa: E402
    DEFAULT_R3_DATASET_CONFIG_PATH,
    load_r3_dataset_config,
)
from medtext2kg.datasets.loader import load_dataset_jsonl  # noqa: E402
from medtext2kg.ontology.r3_schema import load_r3_ontology  # noqa: E402
from medtext2kg.validation.ontology_validator import OntologyValidator  # noqa: E402


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_R3_DATASET_CONFIG_PATH)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--limit", type=positive_integer)
    parser.add_argument("--allow-test", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        # This guard must precede every operation on args.input.
        authorize_source_split(args.split, allow_test=args.allow_test)
        config = load_r3_dataset_config(args.config)
        config_hash = sha256_file(args.config)
        input_hash = sha256_file(args.input)
        samples = list(load_dataset_jsonl(args.input))
        if sha256_file(args.input) != input_hash:
            raise R3DatasetBuildError("source input changed while it was being read")
        result = build_r3_hard_dataset(
            samples,
            split=args.split,
            config=config,
            validator=OntologyValidator(load_r3_ontology()),
            allow_test=args.allow_test,
            limit=args.limit,
            source_input_identity=input_hash,
            config_sha256=config_hash,
        )
        write_r3_build_outputs(
            result,
            output_path=args.output,
            manifest_path=args.manifest_output,
            audit_path=args.audit_output,
            overwrite=args.overwrite,
        )
    except (
        FileExistsError,
        OSError,
        UnicodeError,
        ValueError,
        R3SealedTestAccessError,
    ) as exc:
        print(f"R3 hard dataset build failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "dataset_id": result.manifest.dataset_id,
                "records": len(result.records),
                "generation_failures": len(result.failures),
                "output_sha256": result.manifest.output_sha256,
                "audit_valid": result.audit.valid,
                "output": str(args.output),
                "manifest": str(args.manifest_output),
                "audit": str(args.audit_output),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
