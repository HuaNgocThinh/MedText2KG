"""Extract and validate medical text with the configured Teacher LLM."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

# Make direct execution from a source checkout work before an editable install.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.services.extraction import (  # noqa: E402
    ExtractionServiceError,
    create_extraction_service,
)

DEFAULT_MEDICAL_TEXT = (
    "Patient P001 has hypertension and takes amlodipine. Amlodipine treats hypertension."
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        default=DEFAULT_MEDICAL_TEXT,
        help="Medical text to extract. Defaults to the Release 1 example.",
    )
    parser.add_argument(
        "--document-id",
        default="demo_teacher_extraction",
        help="Document ID assigned to the resulting Graph IR.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        with create_extraction_service() as service:
            result = service.extract(args.text, document_id=args.document_id)
    except ExtractionServiceError as exc:
        print("Extraction failed:", file=sys.stderr)
        print(exc.failure.model_dump_json(indent=2, exclude_none=True), file=sys.stderr)
        return 1

    print("GraphIR:")
    print(result.graph.model_dump_json(indent=2, exclude_none=True))
    print("\nValidation result:")
    print(result.validation.model_dump_json(indent=2))
    print("\nTeacher metadata:")
    print(result.teacher_metadata.model_dump_json(indent=2, exclude_none=True))
    print("\nExtraction complete. No database persistence was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
