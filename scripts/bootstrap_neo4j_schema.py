#!/usr/bin/env python3
"""Inspect or explicitly bootstrap the versioned MedText2KG Neo4j schema.

The default mode is read-only. Use ``--apply`` only against a disposable or
operator-approved database after reviewing the printed plan. Credentials come
from the normal NEO4J_* environment settings and are never accepted as CLI
arguments or printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.storage.schema_bootstrap import (
    SCHEMA_VERSION,
    SchemaBootstrapError,
    SchemaBootstrapper,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply missing schema objects after a non-destructive preflight.",
    )
    parser.add_argument(
        "--database",
        default=None,
        help="Optional Neo4j database name; defaults to the driver default.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the inspection/apply result as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        with SchemaBootstrapper.from_settings(database=args.database) as bootstrapper:
            plan = bootstrapper.apply() if args.apply else bootstrapper.inspect()
            payload: dict[str, Any] = {
                "mode": "apply" if args.apply else "plan",
                "schema_version": SCHEMA_VERSION,
                "result": plan.as_dict(),
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            if (
                plan.invalid_constraints
                or plan.invalid_indexes
                or plan.legacy_constraints
                or plan.incompatible_constraints
                or not plan.can_apply
            ):
                return 2
            if args.apply and not plan.ready:
                return 2
            return 0
    except (SchemaBootstrapError, ValueError) as exc:
        print(f"schema bootstrap failed closed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print("schema bootstrap could not complete safely", file=sys.stderr)
        print(f"reason: {type(exc).__name__}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
