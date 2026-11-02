#!/usr/bin/env python3
"""Milestone R4-01: End-to-End Medical Knowledge Graph Pipeline Demo CLI.

Runs the complete pipeline:
  Raw Clinical Text
  -> Preprocessing
  -> FAISS Ontology Retrieval (Optional)
  -> Student Model C Engine (or Mock Engine)
  -> GraphIR Transformation
  -> Schema & Ontology Validation
  -> Neo4j Knowledge Graph Ingestion

Usage Examples:
    # 1. Run demo with default sample text and local Neo4j:
    uv run python scripts/run_r4_pipeline_demo.py

    # 2. Run with custom input text:
    uv run python scripts/run_r4_pipeline_demo.py --text "Patient with hypertension."

    # 3. Run from text file without Neo4j ingestion:
    uv run python scripts/run_r4_pipeline_demo.py --file clinical_note.txt --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure 'src' is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medtext2kg.config import get_settings
from medtext2kg.graphir.models import GraphIRDocument
from medtext2kg.pipeline.e2e import EndToEndPipeline, MockStudentEngine
from medtext2kg.storage.neo4j_sink import Neo4jSink
from medtext2kg.validator.schema_validator import SchemaValidator

DEFAULT_SAMPLE_TEXT = (
    "A 58-year-old patient presents with shortness of breath and fatigue. "
    "Clinical evaluation confirmed congestive heart failure and essential hypertension. "
    "The patient was prescribed lisinopril and furosemide, and an ECG was performed."
)


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MedText2KG Milestone R4-01 End-to-End Pipeline Demo CLI"
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--text",
        type=str,
        default=None,
        help="Direct clinical text input string",
    )
    input_group.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Path to file containing clinical text",
    )
    parser.add_argument(
        "--document-id",
        type=str,
        default=None,
        help="Optional custom document identifier (auto-generated if omitted)",
    )
    parser.add_argument(
        "--neo4j-uri",
        type=str,
        default=None,
        help="Neo4j Bolt URI (default: from .env or bolt://localhost:7687)",
    )
    parser.add_argument(
        "--neo4j-user",
        type=str,
        default=None,
        help="Neo4j username (default: from .env or neo4j)",
    )
    parser.add_argument(
        "--neo4j-password",
        type=str,
        default=None,
        help="Neo4j password (default: from .env or MedText2KG@2026)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip Neo4j database ingestion; only run extraction and validation",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional file path to export the resulting GraphIRDocument JSON",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable detailed debug logging",
    )
    return parser


def print_banner() -> None:
    print("=" * 80)
    print("  MedText2KG - Milestone R4-01: End-to-End Medical KG Integration Demo")
    print("=" * 80)


def print_summary(doc: GraphIRDocument, dry_run: bool) -> None:
    print("\n" + "-" * 80)
    print(" PIPELINE EXECUTION SUMMARY")
    print("-" * 80)
    print(f"Document ID:       {doc.document_id}")
    print(f"Input Text Length: {len(doc.raw_text)} characters")
    print(f"Extracted Nodes:   {len(doc.nodes)}")
    print(f"Extracted Edges:   {len(doc.edges)}")

    report = doc.metadata.get("validation_report", {})
    dead_letters = report.get("dead_letter_edges", [])
    if dead_letters:
        print(f"Dead-Letter Edges: {len(dead_letters)} (skipped safely)")

    print("\n[Extracted Nodes]")
    for i, node in enumerate(doc.nodes, 1):
        span_info = f" (span: {node.provenance_span!r})" if node.provenance_span else ""
        print(f"  {i}. [{node.label}] ID: {node.id:<35} Name: {node.name}{span_info}")

    print("\n[Extracted Relationships]")
    for i, edge in enumerate(doc.edges, 1):
        rel_str = f"-[:{edge.relation_type} (conf: {edge.confidence:.2f})]->"
        print(f"  {i}. ({edge.source_id}) {rel_str} ({edge.target_id})")

    if not dry_run:
        ingest_info = doc.metadata.get("neo4j_ingestion")
        if ingest_info:
            print(f"\n[Neo4j Ingestion Status]: SUCCESS at {ingest_info.get('timestamp')}")
        else:
            print("\n[Neo4j Ingestion Status]: NOT INGESTED")

        print("\n" + "=" * 80)
        print(" VERIFY IN NEO4J BROWSER UI (http://localhost:7474)")
        print("=" * 80)
        print("Run the following Cypher queries in Neo4j Browser to inspect your graph:\n")
        print("1. View document and mentioned entities:")
        print(
            f'   MATCH (d:Document {{id: "{doc.document_id}"}})-[r:MENTIONS]->(e:Entity)\n'
            f"   RETURN d, r, e LIMIT 25;\n"
        )
        print("2. View all medical relationships for this document:")
        print(
            f'   MATCH (d:Document {{id: "{doc.document_id}"}})-[:MENTIONS]->(s:Entity)\n'
            f"   MATCH (s)-[r]->(t:Entity)\n"
            f"   RETURN s, r, t LIMIT 50;\n"
        )
        print("3. View full subgraph around extracted entities:")
        print(
            "   MATCH (s:Entity)-[r]->(t:Entity)\n"
            "   RETURN s, r, t LIMIT 100;\n"
        )
    print("=" * 80 + "\n")


def main() -> int:
    parser = parse_args()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print_banner()

    # Determine input text
    if args.file:
        if not args.file.exists():
            print(f"Error: Specified file not found: {args.file}", file=sys.stderr)
            return 1
        raw_text = args.file.read_text(encoding="utf-8")
        print(f"Loaded clinical text from file: {args.file}")
    elif args.text:
        raw_text = args.text
        print("Using clinical text from command line argument.")
    else:
        raw_text = DEFAULT_SAMPLE_TEXT
        print("No input text provided; using default clinical case scenario.")

    print(f"\nInput Text Snippet:\n  \"{raw_text[:120]}...\"\n")

    # Setup Neo4j Sink
    neo4j_sink: Neo4jSink | None = None
    if not args.dry_run:
        settings = get_settings()
        uri = args.neo4j_uri or settings.neo4j_uri
        user = args.neo4j_user or settings.neo4j_username
        pw = args.neo4j_password
        if pw is None and settings.neo4j_password is not None:
            raw_pw = settings.neo4j_password
            pw = raw_pw.get_secret_value() if hasattr(raw_pw, "get_secret_value") else str(raw_pw)
        pw = pw or "MedText2KG@2026"

        print(f"Connecting to Neo4j at {uri} (user: {user})...")
        try:
            neo4j_sink = Neo4jSink(uri=uri, user=user, password=pw)
            neo4j_sink.init_constraints()
            print("Connected to Neo4j and verified/created Unique Constraints.")
        except Exception as exc:
            print(
                f"\nWarning: Could not connect to Neo4j ({exc}).\n"
                "To start Neo4j, run: docker compose up -d\n"
                "Continuing in dry-run mode (no database ingestion)...\n",
                file=sys.stderr,
            )
            neo4j_sink = None
            args.dry_run = True

    # Assemble and run pipeline
    pipeline = EndToEndPipeline(
        student_model=MockStudentEngine(),
        validator=SchemaValidator(enforce_ontology_catalog=True),
        neo4j_sink=neo4j_sink,
    )

    print("Running pipeline: Preprocessing -> Inference -> Validation -> Neo4j Ingestion...")
    try:
        doc = pipeline.process_text(
            raw_text,
            document_id=args.document_id,
            ingest=not args.dry_run,
        )
    except Exception as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        return 1

    print_summary(doc, dry_run=args.dry_run)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(doc.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Exported GraphIRDocument to: {args.output_json}")

    if neo4j_sink is not None:
        neo4j_sink.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
