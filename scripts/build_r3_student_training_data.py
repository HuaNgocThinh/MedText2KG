"""Build the deterministic R3-06 train-only robust Student mixture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.student.r3_mixture import build_r3_mixture, load_r3_mixture_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--r3-hard-input", required=True, type=Path)
    parser.add_argument("--r3-ood-input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest-output", required=True, type=Path)
    parser.add_argument("--audit-output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_r3_mixture_config(args.config)
    result = build_r3_mixture(
        config=config,
        config_path=args.config,
        hard_input=args.r3_hard_input,
        ood_input=args.r3_ood_input,
        output=args.output,
        manifest_output=args.manifest_output,
        audit_output=args.audit_output,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "record_count": result.manifest.record_count,
                "requested_family_ratios": result.manifest.requested_family_ratios.model_dump(
                    mode="json"
                ),
                "realized_family_counts": result.manifest.realized_family_counts,
                "realized_family_ratios": result.manifest.realized_family_ratios,
                "difficulty_distribution": result.manifest.difficulty_distribution,
                "ood_shift_distribution": result.manifest.ood_shift_distribution,
                "gold_valid_count": result.manifest.gold_valid_count,
                "ontology_valid_count": result.manifest.ontology_valid_count,
                "audit_result": result.manifest.audit_result,
                "output_sha256": result.manifest.output_sha256,
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
