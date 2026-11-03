#!/usr/bin/env python3
"""Build, validate, and summarize the multi-specialty clinical entity dictionary for R4-02."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger("build_dictionary")

DICTIONARY_PATH = Path("data/ontology/multi_specialty_dictionary.json")

REQUIRED_SPECIALTIES = {"Respiratory", "Gastrointestinal", "Cardiology", "Infectious"}


def validate_concept(concept: dict[str, Any], idx: int) -> list[str]:
    """Validate a single clinical concept structure."""
    errors = []
    if not concept.get("canonical_id"):
        errors.append(f"Concept #{idx}: Missing 'canonical_id'")
    if not concept.get("preferred_label"):
        errors.append(f"Concept #{idx}: Missing 'preferred_label'")
    if not concept.get("specialty"):
        errors.append(f"Concept #{idx}: Missing 'specialty'")
    elif concept["specialty"] not in REQUIRED_SPECIALTIES:
        errors.append(
            f"Concept #{idx} ({concept.get('canonical_id')}): "
            f"Specialty '{concept['specialty']}' not in {REQUIRED_SPECIALTIES}"
        )
    if not isinstance(concept.get("aliases"), list) or len(concept["aliases"]) == 0:
        errors.append(f"Concept #{idx}: 'aliases' must be a non-empty list")
    return errors


def build_and_validate_dictionary() -> int:
    """Load, validate, and verify the multi-specialty clinical dictionary."""
    if not DICTIONARY_PATH.exists():
        print(f"Error: Dictionary file not found at {DICTIONARY_PATH}")
        return 1

    with open(DICTIONARY_PATH, "r", encoding="utf-8") as f:
        concepts: list[dict[str, Any]] = json.load(f)

    print("=" * 80)
    print("MEDTEXT2KG - MULTI-SPECIALTY CLINICAL DICTIONARY BUILD & AUDIT")
    print("=" * 80)
    print(f"Loaded {len(concepts)} concepts from {DICTIONARY_PATH}")

    all_errors = []
    canonical_ids = set()
    specialty_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    total_aliases = 0

    for idx, c in enumerate(concepts, 1):
        errs = validate_concept(c, idx)
        if errs:
            all_errors.extend(errs)

        cid = c.get("canonical_id")
        if cid:
            if cid in canonical_ids:
                all_errors.append(f"Duplicate canonical_id: {cid}")
            canonical_ids.add(cid)

        spec = c.get("specialty", "Unknown")
        specialty_counts[spec] += 1
        cat = c.get("category", "Unspecified")
        category_counts[cat] += 1
        total_aliases += len(c.get("aliases", []))

    if all_errors:
        print(f"\nVALIDATION FAILED with {len(all_errors)} errors:")
        for err in all_errors[:10]:
            print(f"  - {err}")
        return 1

    print("\nSPECIALTY BREAKDOWN:")
    for spec in sorted(REQUIRED_SPECIALTIES):
        count = specialty_counts.get(spec, 0)
        print(f"  - {spec:<20}: {count} concepts")

    print("\nCATEGORY BREAKDOWN:")
    for cat, count in category_counts.most_common():
        print(f"  - {cat:<20}: {count} concepts")

    print("\nSUMMARY METRICS:")
    avg_aliases = total_aliases / len(concepts) if concepts else 0.0
    print(f"  Total Aliases        : {total_aliases} (Average: {avg_aliases:.1f}/concept)")
    print(f"  Covered Specialties  : {len(specialty_counts)} / {len(REQUIRED_SPECIALTIES)}")

    # Ensure formatted JSON output
    with open(DICTIONARY_PATH, "w", encoding="utf-8") as f:
        json.dump(concepts, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"\nSuccessfully validated and saved formatted dictionary to {DICTIONARY_PATH}")
    print("=" * 80)
    return 0


def rebuild_faiss_index(output_dir: Path | str = "data/processed/ontology_index") -> bool:
    """Optionally rebuild or update FAISS Index for the pipeline retrieval module."""
    config_path = Path("configs/retrieval/retrieval_v1.yaml")
    if not config_path.exists():
        print(f"Retrieval config not found at {config_path}, skipping FAISS rebuild.")
        return False
    try:
        from medtext2kg.ontology.loader import load_ontology
        from medtext2kg.retrieval.config import load_ontology_retrieval_config
        from medtext2kg.retrieval.embedder import SentenceTransformerEmbedder
        from medtext2kg.retrieval.retriever import OntologyRetriever

        config = load_ontology_retrieval_config(config_path)
        embedder = SentenceTransformerEmbedder(config.embedding_model)
        retriever = OntologyRetriever.build(
            ontology=load_ontology(),
            config=config,
            embedder=embedder,
        )
        retriever.save(Path(output_dir))
        print(f"FAISS index successfully rebuilt at {output_dir}")
        return True
    except Exception as exc:
        print(f"FAISS rebuild skipped or unavailable: {exc}")
        return False


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Multi-specialty dictionary builder & indexer")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild FAISS ontology index")
    args = parser.parse_args()

    exit_code = build_and_validate_dictionary()
    if exit_code == 0 and args.rebuild_index:
        rebuild_faiss_index()
    sys.exit(exit_code)
