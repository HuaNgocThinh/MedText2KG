"""Create or verify the external, source-only R6-05 annotation package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.r6_05_pilot import (  # noqa: E402
    R605_V2_OUTPUT_ROOT,
    R605PreparationError,
    prepare_r605_artifacts,
    verify_r605_artifacts,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPOSITORY_ROOT / "configs" / "evaluation" / "r6_05_pilot_protocol_v1.yaml"
GUIDELINE_PATH = (
    REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_pilot_annotation_guideline_v1.md"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=R605_V2_OUTPUT_ROOT,
        help="The owner-approved external artifact directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_r605_artifacts(
                output_root=args.output_root,
                repository_root=REPOSITORY_ROOT,
                protocol_path=PROTOCOL_PATH,
                guideline_path=GUIDELINE_PATH,
            )
        else:
            result = verify_r605_artifacts(
                args.output_root,
                repository_root=REPOSITORY_ROOT,
            )
    except (OSError, ValueError, R605PreparationError) as exc:
        print(f"R6-05 annotation package {args.command} failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("valid") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
