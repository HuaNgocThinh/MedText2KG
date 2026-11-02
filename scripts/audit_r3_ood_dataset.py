"""Audit an R3-04 OOD dataset without model execution or test access."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.benchmark.dataset_builder import atomic_write_bytes  # noqa: E402
from medtext2kg.benchmark.ood_audit import (  # noqa: E402
    load_and_audit_ood_dataset,
    ood_audit_json_bytes,
)
from medtext2kg.benchmark.ood_builder import authorize_ood_split  # noqa: E402
from medtext2kg.ontology.r3_schema import load_r3_ontology  # noqa: E402
from medtext2kg.validation.ontology_validator import OntologyValidator  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        authorize_ood_split(args.split)
        report = load_and_audit_ood_dataset(args.input, OntologyValidator(load_r3_ontology()))
        payload = ood_audit_json_bytes(report)
        if args.output:
            atomic_write_bytes(args.output, payload, overwrite=args.overwrite)
        sys.stdout.buffer.write(payload)
        return 0 if report.valid else 1
    except (OSError, UnicodeError, ValueError, PermissionError) as exc:
        print(f"R3 OOD audit failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
