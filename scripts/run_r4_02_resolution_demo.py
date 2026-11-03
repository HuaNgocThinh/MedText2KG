#!/usr/bin/env python3
"""Milestone R4-02: Entity Resolution & Canonical Deduplication Demo.

Demonstrates that clinical texts mentioning the same medical concept using different
synonyms/aliases (e.g., 'nhức đầu', 'đau đầu', 'cephalalgia') resolve to a single
canonical entity node in Neo4j (SNOMED:25064002) linked by multiple Document nodes.

Usage:
    uv run python scripts/run_r4_02_resolution_demo.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

# Ensure 'src' is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medtext2kg.config import get_settings
from medtext2kg.pipeline.e2e import EndToEndPipeline, MockStudentEngine
from medtext2kg.resolution.entity_resolver import EntityResolver
from medtext2kg.storage.neo4j_sink import Neo4jSink

logger = logging.getLogger("r4_02_demo")


DEMO_DOCUMENTS = [
    {
        "id": "doc-r402-mention-nhuc-dau",
        "text": "Bệnh nhân 1 nhập viện với biểu hiện nhức đầu dữ dội kèm theo sốt cao.",
        "synonym": "nhức đầu",
    },
    {
        "id": "doc-r402-mention-dau-dau",
        "text": "Bệnh nhân 2 than phiền về tình trạng đau đầu kéo dài và mệt mỏi.",
        "synonym": "đau đầu",
    },
    {
        "id": "doc-r402-mention-cephalalgia",
        "text": "Bệnh nhân 3 ghi nhận hội chứng cephalalgia từng cơn kéo dài nhiều ngày.",
        "synonym": "cephalalgia",
    },
]

EXPECTED_CANONICAL_ID = "SNOMED:25064002"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MedText2KG Milestone R4-02 Entity Resolution & Deduplication Demo"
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
        help="Neo4j password",
    )
    parser.add_argument(
        "--database",
        type=str,
        default="neo4j",
        help="Neo4j database name (default: neo4j)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose DEBUG logging",
    )
    return parser.parse_args()


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )


def cleanup_demo_nodes(sink: Neo4jSink, doc_ids: list[str], canonical_id: str) -> None:
    """Safely cleanup prior demo nodes from Neo4j."""
    query = (
        "MATCH (d:Document) WHERE d.id IN $doc_ids DETACH DELETE d\n"
        "WITH 1 AS dummy\n"
        "MATCH (e:Entity {id: $canonical_id}) DETACH DELETE e"
    )
    with sink.driver.session(database=sink.database) as session:
        session.run(query, doc_ids=doc_ids, canonical_id=canonical_id).consume()


def query_neo4j_canonical_entity(sink: Neo4jSink, canonical_id: str) -> dict[str, Any] | None:
    """Query Neo4j for the single resolved canonical entity and its document mentions."""
    query = (
        "MATCH (e:Entity {id: $canonical_id}) "
        "OPTIONAL MATCH (d:Document)-[r:MENTIONS]->(e) "
        "RETURN e.id AS id, "
        "       e.name AS name, "
        "       e.canonical_id AS canonical_id, "
        "       e.label AS label, "
        "       e.aliases_observed AS aliases_observed, "
        "       e.resolution_confidence AS resolution_confidence, "
        "       collect({doc_id: d.id, raw_mention: r.raw_mention}) AS mentions"
    )
    with sink.driver.session(database=sink.database) as session:
        result = session.run(query, canonical_id=canonical_id)
        record = result.single()
        if record is None:
            return None
        return dict(record)


def count_entities_with_names(sink: Neo4jSink, names: list[str]) -> int:
    """Count how many entity nodes exist matching any of the alias names."""
    query = (
        "MATCH (e:Entity) "
        "WHERE e.name IN $names OR e.id IN $names OR e.id = $canonical_id "
        "RETURN count(DISTINCT e) AS count"
    )
    with sink.driver.session(database=sink.database) as session:
        result = session.run(query, names=names, canonical_id=EXPECTED_CANONICAL_ID)
        record = result.single()
        return record["count"] if record else 0


def main() -> int:
    args = parse_args()
    setup_logging(args.verbose)

    print("=" * 80)
    print("MEDTEXT2KG - MILESTONE R4-02: ENTITY RESOLUTION & DEDUPLICATION DEMO")
    print("=" * 80)

    # 1. Initialize Pipeline & Neo4j Sink
    print("\n[Step 1/4] Connecting to Neo4j Knowledge Graph...")
    settings = get_settings()
    neo4j_uri = args.neo4j_uri or settings.neo4j_uri
    neo4j_user = args.neo4j_user or settings.neo4j_username
    neo4j_password = args.neo4j_password or (
        settings.neo4j_password.get_secret_value() if settings.neo4j_password else "MedText2KG@2026"
    )

    try:
        sink = Neo4jSink(
            uri=neo4j_uri,
            user=neo4j_user,
            password=neo4j_password,
            database=args.database,
        )
        sink.init_constraints()
        print(f"Connected to Neo4j at {neo4j_uri} (database: {args.database})")
    except Exception as exc:
        print(f"ERROR: Failed to connect to Neo4j: {exc}", file=sys.stderr)
        return 1

    resolver = EntityResolver()
    pipeline = EndToEndPipeline(
        student_model=MockStudentEngine(),
        neo4j_sink=sink,
        entity_resolver=resolver,
    )

    doc_ids = [d["id"] for d in DEMO_DOCUMENTS]
    print(f"Cleaning previous demo nodes (docs: {doc_ids}, canonical: {EXPECTED_CANONICAL_ID})...")
    cleanup_demo_nodes(sink, doc_ids, EXPECTED_CANONICAL_ID)

    # 2. Ingest Multiple Documents with Different Synonyms
    print("\n[Step 2/4] Processing clinical texts with distinct synonym mentions...")
    for idx, doc_meta in enumerate(DEMO_DOCUMENTS, 1):
        print(f"\n  Document #{idx}: {doc_meta['id']}")
        print(f'  Input text: "{doc_meta["text"]}"')
        print(f'  Synonym mention: "{doc_meta["synonym"]}"')

        doc = pipeline.process_text(
            doc_meta["text"],
            document_id=doc_meta["id"],
            ingest=True,
        )

        # Check resolved node
        headache_node = next(
            (
                n
                for n in doc.nodes
                if n.canonical_id == EXPECTED_CANONICAL_ID
                or EXPECTED_CANONICAL_ID.lower() in n.id.lower()
            ),
            None,
        )
        if headache_node:
            print(
                f"  -> Resolved Node: canonical_id={headache_node.canonical_id}, "
                f"name='{headache_node.name}', "
                f"raw_mention='{headache_node.raw_mention}', "
                f"confidence={headache_node.resolution_confidence}"
            )
        else:
            print("  -> WARNING: Headache node not resolved in document!")

    # 3. Query Neo4j to Prove Deduplication
    print("\n[Step 3/4] Querying Neo4j for Entity Deduplication Proof...")
    entity_data = query_neo4j_canonical_entity(sink, EXPECTED_CANONICAL_ID)
    if not entity_data:
        print(
            f"FAIL: Canonical entity {EXPECTED_CANONICAL_ID} not found in Neo4j!", file=sys.stderr
        )
        sink.close()
        return 1

    total_entity_count = count_entities_with_names(
        sink, ["nhức đầu", "đau đầu", "cephalalgia", "Headache"]
    )

    # 4. Display Results & Verify Acceptance Criteria
    print("\n[Step 4/4] Verification & Deduplication Results:")
    print("-" * 80)
    print(f"Canonical Node ID   : {entity_data.get('id')}")
    print(f"Preferred Label     : {entity_data.get('name')}")
    print(f"Canonical ID        : {entity_data.get('canonical_id')}")
    print(f"Node Label          : {entity_data.get('label')}")
    print(f"Aliases Observed    : {entity_data.get('aliases_observed')}")
    print(f"Document References : {len(entity_data.get('mentions', []))}")
    for m in entity_data.get("mentions", []):
        print(f"  - Document '{m.get('doc_id')}' via raw_mention: '{m.get('raw_mention')}'")
    print("-" * 80)

    # Assertions
    aliases_observed = entity_data.get("aliases_observed") or []
    mentions = entity_data.get("mentions") or []

    checks = [
        ("Total distinct Headache Entity nodes in Neo4j == 1", total_entity_count == 1),
        (
            "Canonical ID is SNOMED:25064002",
            entity_data.get("canonical_id") == EXPECTED_CANONICAL_ID,
        ),
        ("Entity observed alias 'nhức đầu'", "nhức đầu" in aliases_observed),
        ("Entity observed alias 'đau đầu'", "đau đầu" in aliases_observed),
        ("Entity observed alias 'cephalalgia'", "cephalalgia" in aliases_observed),
        ("Document reference count == 3", len(mentions) == 3),
    ]

    all_passed = True
    print("\nACCEPTANCE CRITERIA AUDIT:")
    for check_name, passed in checks:
        status = "PASSED" if passed else "FAILED"
        print(f"  [{status}] {check_name}")
        if not passed:
            all_passed = False

    sink.close()

    print("\n" + "=" * 80)
    if all_passed:
        print("DEMO SUCCESS: Entity Deduplication PROVED!")
        print("Multiple synonym mentions resolved to exactly ONE canonical node in Neo4j.")
        print("=" * 80)
        return 0
    else:
        print("DEMO FAILED: One or more acceptance checks failed.", file=sys.stderr)
        print("=" * 80)
        return 1


if __name__ == "__main__":
    sys.exit(main())
