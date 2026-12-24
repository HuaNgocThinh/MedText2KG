"""Create or verify the external, source-only R6-05 annotation package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.r6_05_pilot import (  # noqa: E402
    R605_PROTOCOL_V2_PATH,
    R605_PROTOCOL_V3_PATH,
    R605_V3_OUTPUT_ROOT,
    R605_V4_OUTPUT_ROOT,
    R605PreparationError,
    prepare_r605_artifacts,
    prepare_r605_artifacts_v4,
    verify_r605_artifacts,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_V2_PATH = R605_PROTOCOL_V2_PATH
PROTOCOL_V3_PATH = R605_PROTOCOL_V3_PATH
GUIDELINE_V1_PATH = (
    REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_pilot_annotation_guideline_v1.md"
)
GUIDELINE_V2_PATH = (
    REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_pilot_annotation_guideline_v2.md"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify", "prepare-v4", "verify-v4"))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="The approved external artifact directory for the selected versioned command.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    default_root = R605_V4_OUTPUT_ROOT if args.command.endswith("-v4") else R605_V3_OUTPUT_ROOT
    output_root = args.output_root or default_root
    try:
        if args.command == "prepare":
            result = prepare_r605_artifacts(
                output_root=output_root,
                repository_root=REPOSITORY_ROOT,
                protocol_path=PROTOCOL_V2_PATH,
                guideline_path=GUIDELINE_V1_PATH,
            )
        elif args.command == "prepare-v4":
            result = prepare_r605_artifacts_v4(
                output_root=output_root,
                repository_root=REPOSITORY_ROOT,
                protocol_path=PROTOCOL_V3_PATH,
                guideline_path=GUIDELINE_V2_PATH,
            )
        else:
            result = verify_r605_artifacts(
                output_root,
                repository_root=REPOSITORY_ROOT,
            )
            if args.command == "verify-v4" and result.get("artifact_version") != "v4":
                raise R605PreparationError(
                    "verify-v4 requires artifact version v4; "
                    f"the selected artifact is {result.get('artifact_version')!r}."
                )
    except (OSError, ValueError, R605PreparationError) as exc:
        print(f"R6-05 annotation package {args.command} failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("valid") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
