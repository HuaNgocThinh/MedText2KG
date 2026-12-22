"""Prepare the bounded R6 synthetic development fixture in an explicit external root."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.r6_synthetic import (  # noqa: E402
    R6PreparationError,
    fixture_summary,
    prepare_development_artifacts,
    prepare_development_fixture,
    verify_prepared_artifacts,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Owner-approved external artifact root; output inside the repository is rejected.",
    )
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--guideline", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    kwargs = {}
    if args.spec is not None:
        kwargs["spec_path"] = args.spec
    if args.guideline is not None:
        kwargs["guideline_path"] = args.guideline
    try:
        fixture = prepare_development_fixture(**kwargs)
        dataset_dir = prepare_development_artifacts(
            args.output_root, prepared_fixture=fixture, **kwargs
        )
        verification = verify_prepared_artifacts(dataset_dir)
    except (OSError, ValueError, R6PreparationError) as exc:
        print(f"R6 synthetic preparation failed: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                **fixture_summary(fixture),
                "artifact_directory": str(dataset_dir),
                "artifact_manifest_sha256": verification["manifest_sha256"],
                "artifact_verification": verification,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if verification["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
