"""Audit an R3-06 robust Student mixture without model loading."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.student.r3_mixture import audit_mixture_records, load_r3_mixture_config
from medtext2kg.student.r3_training_data import load_r3_training_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_r3_mixture_config(args.config)
    records = list(load_r3_training_jsonl(args.input))
    audit = audit_mixture_records(
        records,
        requested_ratios=config.requested_family_ratios.as_dict(),
    )
    payload = json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
