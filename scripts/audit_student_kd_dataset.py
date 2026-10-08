"""Audit the complete R2-07 KD train dataset without reading sealed splits."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets.loader import load_dataset_jsonl  # noqa: E402
from medtext2kg.ontology.loader import load_ontology  # noqa: E402
from medtext2kg.retrieval.config import load_ontology_retrieval_config  # noqa: E402
from medtext2kg.student.dataset import load_accepted_jsonl  # noqa: E402
from medtext2kg.student.io import atomic_write_json  # noqa: E402
from medtext2kg.training.kd_audit import audit_student_kd_records  # noqa: E402
from medtext2kg.training.kd_dataset import verify_prepared_kd_dataset  # noqa: E402

DEFAULT_TRAIN = Path("data/processed/disease_diagnosis/train.jsonl")
DEFAULT_ACCEPTED = Path("data/distillation/disease_diagnosis/accepted.jsonl")
DEFAULT_DATASET = Path("data/student/disease_diagnosis/student_kd_v1/train.jsonl")
DEFAULT_MANIFEST = Path("data/student/disease_diagnosis/student_kd_v1/manifest.json")
DEFAULT_RETRIEVAL_CONFIG = Path("configs/ontology_retrieval.yaml")
DEFAULT_OUTPUT = Path("data/student/disease_diagnosis/student_kd_v1/integrity_audit.json")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--accepted", type=Path, default=DEFAULT_ACCEPTED)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--retrieval-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        records, _manifest = verify_prepared_kd_dataset(args.dataset, args.manifest)
        audit = audit_student_kd_records(
            load_dataset_jsonl(args.train),
            load_accepted_jsonl(args.accepted),
            records,
            retrieval_config=load_ontology_retrieval_config(args.retrieval_config),
            ontology=load_ontology(),
        )
        atomic_write_json(args.output, audit)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Student KD integrity audit failed: {exc}", file=sys.stderr)
        return 1
    print(audit.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
