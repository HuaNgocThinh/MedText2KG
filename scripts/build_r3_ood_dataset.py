"""Build deterministic R3-04 OOD records from a frozen R3-03 artifact."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.benchmark.dataset_builder import sha256_file  # noqa: E402
from medtext2kg.benchmark.dataset_models import load_r3_dataset_jsonl  # noqa: E402
from medtext2kg.benchmark.ood_builder import (  # noqa: E402
    OODBuildError,
    OODSealedTestError,
    authorize_ood_split,
    build_ood_dataset,
    write_ood_build_outputs,
)
from medtext2kg.benchmark.ood_models import DEFAULT_OOD_CONFIG_PATH, load_ood_config  # noqa: E402


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_OOD_CONFIG_PATH)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--limit", type=_positive)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        # This irreversible guard precedes config loading and all source-path access.
        authorize_ood_split(args.split)
        config = load_ood_config(args.config)
        repository_root = Path(__file__).resolve().parents[1]
        allowed = {
            (repository_root / path).resolve() for path in config.source_policy.allowed_artifacts
        }
        if args.input.resolve() not in allowed:
            raise OODBuildError("Input is not an allowed frozen R3-03 train/validation artifact")
        source_hash = sha256_file(args.input)
        records = list(load_r3_dataset_jsonl(args.input))
        if sha256_file(args.input) != source_hash:
            raise OODBuildError("Source artifact changed while being read")
        result = build_ood_dataset(
            records,
            split=args.split,
            config=config,
            limit=args.limit,
            source_artifact_sha256=source_hash,
            config_sha256=sha256_file(args.config),
        )
        write_ood_build_outputs(
            result,
            output_path=args.output,
            manifest_path=args.manifest_output,
            audit_path=args.audit_output,
            overwrite=args.overwrite,
        )
    except (FileExistsError, OSError, UnicodeError, ValueError, OODSealedTestError) as exc:
        print(f"R3 OOD build failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "dataset_id": result.manifest.dataset_id,
                "records": len(result.records),
                "generation_failures": len(result.failures),
                "audit_valid": result.audit.valid,
                "shift_distribution": result.manifest.counts_by_shift_type,
                "output_sha256": result.manifest.output_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
