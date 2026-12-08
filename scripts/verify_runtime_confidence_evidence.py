"""Verify a downloaded Runtime Confidence Smoke Test V2 evidence archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from medtext2kg.student.runtime_confidence import (
    ConfidenceExpectedIdentity,
    RuntimeConfidenceError,
    verify_confidence_archive,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--condition", action="append", default=[])
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--require-synthetic", action="store_true")
    parser.add_argument("--expected-source-commit")
    parser.add_argument("--expected-runtime-source-identity")
    parser.add_argument("--model-revision")
    parser.add_argument("--adapter-identity", action="append", default=[])
    parser.add_argument("--retrieval-identity")
    parser.add_argument("--generation-config-identity")
    parser.add_argument("--allow-missing-equivalence", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        adapter_identities = {}
        for value in args.adapter_identity:
            if "=" not in value:
                raise RuntimeConfidenceError("--adapter-identity must use CONDITION=IDENTITY")
            condition, identity = value.split("=", 1)
            if not condition or not identity:
                raise RuntimeConfidenceError("--adapter-identity must use CONDITION=IDENTITY")
            adapter_identities[condition] = identity
        expected = ConfidenceExpectedIdentity(
            source_commit=args.expected_source_commit,
            runtime_source_identity=args.expected_runtime_source_identity,
            conditions=tuple(sorted(args.condition)),
            sample_ids=tuple(sorted(args.sample_id)),
            model_revision=args.model_revision,
            adapter_identities=adapter_identities,
            retrieval_identity=args.retrieval_identity,
            generation_config_identity=args.generation_config_identity,
            require_instrumentation_equivalence=not args.allow_missing_equivalence,
        )
        manifest = verify_confidence_archive(
            args.archive,
            args.output_dir,
            expected=expected,
        )
        if args.condition and tuple(sorted(args.condition)) != manifest.conditions:
            raise RuntimeConfidenceError("verified conditions do not match the requested set")
        if args.sample_id and tuple(sorted(args.sample_id)) != manifest.sample_ids:
            raise RuntimeConfidenceError("verified samples do not match the requested set")
        if args.require_synthetic and not manifest.synthetic_evidence_only:
            raise RuntimeConfidenceError("evidence is not marked synthetic-only")
    except (OSError, RuntimeConfidenceError, ValueError) as exc:
        print(f"RUNTIME_CONFIDENCE_EVIDENCE_REJECTED: {exc}")
        return 2
    print(json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True))
    print("RUNTIME_CONFIDENCE_EVIDENCE_VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
