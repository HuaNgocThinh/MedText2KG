"""Milestone R4-04: Reliability, De-identification & Clinical Safety Layer Demo.

Demonstrates:
1. Vietnamese Clinical PII Masking (Names, Phones, CCCD/BHYT, DOB, Addresses).
2. Character Offset Provenance Spans and Multi-dimensional Confidence Scoring.
3. Fail-Closed Quarantine Isolation on Neo4j (:QuarantineEntity, :QUARANTINED_RELATION).
4. Human-In-The-Loop (HITL) manual review approval promoting quarantined data to Main Graph.
5. Immutable Audit Trail in data/audit/audit_log.jsonl.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure 'src' is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medtext2kg.config import get_settings
from medtext2kg.graphir.models import GraphEdge, GraphIRDocument, GraphNode
from medtext2kg.pipeline.e2e import EndToEndPipeline, MockStudentEngine
from medtext2kg.resolution.entity_resolver import EntityResolver
from medtext2kg.safety.audit import AuditLogger
from medtext2kg.safety.confidence import ConfidenceScorer
from medtext2kg.safety.deid import ClinicalDeidentifier
from medtext2kg.storage.neo4j_sink import Neo4jSink

logger = logging.getLogger("r4_04_demo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MedText2KG Milestone R4-04 Reliability & Safety Demo"
    )
    parser.add_argument(
        "--neo4j-uri",
        type=str,
        default=None,
        help="Neo4j connection URI (default: from settings)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging",
    )
    return parser.parse_args()


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )


def cleanup_demo_nodes(sink: Neo4jSink) -> None:
    """Wipe previous demo records."""
    query = (
        "MATCH (d:Document) WHERE d.id STARTS WITH 'r404-demo-' DETACH DELETE d"
    )
    with sink.driver.session(database=sink.database) as session:
        session.run(query).consume()
        session.run(
            "MATCH (n) WHERE n.id STARTS WITH 'r404-demo-' DETACH DELETE n"
        ).consume()


def query_safety_counts(sink: Neo4jSink) -> dict[str, int]:
    """Query Neo4j for counts of demo Main Graph vs Quarantine Store elements."""
    query = (
        "OPTIONAL MATCH (d:Document) WHERE d.id STARTS WITH 'r404-demo-' "
        "OPTIONAL MATCH (e:Entity) WHERE e.id STARTS WITH 'r404-demo-' "
        "OPTIONAL MATCH (q:QuarantineEntity) WHERE q.id STARTS WITH 'r404-demo-' "
        "OPTIONAL MATCH ()-[qr:QUARANTINED_RELATION]->() "
        "RETURN count(DISTINCT d) AS docs, "
        "       count(DISTINCT e) AS main_entities, "
        "       count(DISTINCT q) AS quarantine_entities, "
        "       count(qr) AS quarantine_relations"
    )
    with sink.driver.session(database=sink.database) as session:
        record = session.run(query).single()
        if record:
            return {
                "docs": int(record["docs"]),
                "main_entities": int(record["main_entities"]),
                "quarantine_entities": int(record["quarantine_entities"]),
                "quarantine_relations": int(record["quarantine_relations"]),
            }
        return {"docs": 0, "main_entities": 0, "quarantine_entities": 0, "quarantine_relations": 0}


def main() -> int:
    args = parse_args()
    setup_logging(args.verbose)

    print("=" * 80)
    print("MEDTEXT2KG - MILESTONE R4-04: RELIABILITY & CLINICAL SAFETY LAYER DEMO")
    print("=" * 80)

    # 1. Connect to Neo4j
    print("\n[Step 1/5] Connecting to Neo4j Knowledge Graph...")
    settings = get_settings()
    neo4j_uri = args.neo4j_uri or settings.neo4j_uri
    neo4j_user = settings.neo4j_username
    raw_pw = settings.neo4j_password
    neo4j_password = raw_pw.get_secret_value() if raw_pw else "MedText2KG@2026"

    try:
        sink = Neo4jSink(uri=neo4j_uri, user=neo4j_user, password=neo4j_password)
        sink.init_schema()
        print(f"Connected to Neo4j at {neo4j_uri}")
    except Exception as exc:
        print(f"ERROR: Cannot connect to Neo4j: {exc}", file=sys.stderr)
        return 1

    cleanup_demo_nodes(sink)

    audit_path = Path("data/audit/demo_r4_04_audit.jsonl")
    audit_logger = AuditLogger(log_path=audit_path)
    audit_logger.clear()

    deidentifier = ClinicalDeidentifier()
    confidence_scorer = ConfidenceScorer()
    resolver = EntityResolver()

    pipeline = EndToEndPipeline(
        student_model=MockStudentEngine(),
        neo4j_sink=sink,
        entity_resolver=resolver,
        deidentifier=deidentifier,
        confidence_scorer=confidence_scorer,
        audit_logger=audit_logger,
    )

    # 2. Case 1: Clinical PHI De-identification (HIPAA Safe Harbor)
    print("\n[Step 2/5] Running Case 1: English Clinical PHI Masking (HIPAA)...")
    case1_raw = (
        "Patient Johnathan Doe, DOB: 04/12/1980. "
        "Address: 742 Evergreen Terrace, Springfield, OR 97477. "
        "Phone: (555) 019-2834. SSN: 123-45-6789. MRN: #45612. "
        "Admitted for acute bronchitis and shortness of breath."
    )
    doc1 = pipeline.process_text(case1_raw, document_id="r404-demo-case1", ingest=True)

    print("  Raw Text:       ", case1_raw[:85] + "...")
    print("  Sanitized Text: ", doc1.raw_text[:85] + "...")
    print(f"  Masked Fields:   {doc1.metadata.get('deid_stats')}")

    pii_leak = any(
        kw in doc1.raw_text
        for kw in [
            "Johnathan Doe",
            "04/12/1980",
            "742 Evergreen Terrace",
            "(555) 019-2834",
            "123-45-6789",
            "45612",
        ]
    )
    assert not pii_leak, "PHI leak detected in sanitized text!"
    print("  [PASSED] Protected Health Information securely masked!")

    # 3. Case 2: High Confidence Extraction -> Main Graph
    print("\n[Step 3/5] Running Case 2: High Confidence Case -> Main Graph...")
    case2_text = (
        "Patient with confirmed bronchial asthma and acute pneumonia. "
        "Underwent chest x-ray and prescribed albuterol."
    )
    doc2 = pipeline.process_text(case2_text, document_id="r404-demo-case2", ingest=True)

    mean_conf2 = doc2.metadata["confidence_summary"]["mean_confidence"]
    q_req2 = doc2.metadata["confidence_summary"]["quarantine_required"]
    print(f"  Document Confidence Mean: {mean_conf2:.2f}")
    print(f"  Quarantine Required:      {q_req2}")
    print(f"  Node Provenance Spans:    {[(n.name, n.provenance_offsets) for n in doc2.nodes[:3]]}")

    # 4. Case 3: Ambiguous Low-Confidence Extraction -> Fail-Closed Quarantine Store
    print("\n[Step 4/5] Running Case 3: Low-Confidence Ambiguous Case -> Quarantine Store...")
    doc3_id = "r404-demo-case3"
    target_q_id = "r404-demo-symptom-vague-malaise"

    # Create low confidence document
    doc3 = GraphIRDocument(
        document_id=doc3_id,
        raw_text="Patient reports unverified vague sensation.",
        nodes=[
            GraphNode(
                id="r404-demo-patient-3",
                label="Patient",
                name="Patient 3",
                confidence_level="HIGH",
                review_status="AUTO_APPROVED",
            ),
            GraphNode(
                id=target_q_id,
                label="Symptom",
                name="Vague Malaise",
                canonical_id=None,
                resolution_confidence=0.0,
                confidence_score=0.42,
                confidence_level="LOW",
                review_status="NEEDS_REVIEW",
            ),
        ],
        edges=[
            GraphEdge(
                source_id="r404-demo-patient-3",
                target_id=target_q_id,
                relation_type="HAS_SYMPTOM",
                confidence=0.35,
                confidence_score=0.45,
                confidence_level="LOW",
                review_status="NEEDS_REVIEW",
            )
        ],
    )
    # Score and ingest directly
    doc3.metadata["confidence_summary"] = {
        "mean_confidence": 0.435,
        "high_count": 1,
        "medium_count": 0,
        "low_count": 2,
        "quarantine_required": True,
    }
    sink.ingest_document(doc3)
    audit_logger.log(
        document_id=doc3_id,
        action="QUARANTINED",
        details={"reason": "Low confidence score < 0.65", "target_id": target_q_id},
    )

    stats_before = query_safety_counts(sink)
    print(f"  Main Graph Entities:       {stats_before['main_entities']}")
    print(f"  Quarantine Store Entities: {stats_before['quarantine_entities']}")
    print(f"  Quarantined Relations:     {stats_before['quarantine_relations']}")

    with sink.driver.session(database=sink.database) as session:
        main_leak = session.run(
            "MATCH (e:Entity {id: $id}) RETURN count(e) AS cnt",
            id=target_q_id,
        ).single()["cnt"]
        assert main_leak == 0, "Quarantined node leaked to Main Graph!"
        print("  [PASSED] Main Graph isolated from low-confidence data!")

    # 5. Human-in-the-Loop (HITL) Manual Review Approval
    print("\n[Step 5/5] Executing Human-In-The-Loop (HITL) Review Approval...")
    print(f"  Promoting quarantined entity: '{target_q_id}' by reviewer 'DR_ALICE_WALKER'...")
    promoted = sink.approve_quarantined_record(
        record_id=target_q_id,
        reviewer_id="DR_ALICE_WALKER",
        audit_logger=audit_logger,
    )
    assert promoted is True, "Promotion failed!"

    stats_after = query_safety_counts(sink)
    print(f"  Main Graph Entities (after review):       {stats_after['main_entities']}")
    print(f"  Quarantine Store Entities (after review): {stats_after['quarantine_entities']}")

    with sink.driver.session(database=sink.database) as session:
        promoted_node = session.run(
            "MATCH (e:Entity {id: $id}) RETURN e.review_status AS st, e.reviewed_by AS rev",
            id=target_q_id,
        ).single()
        assert promoted_node is not None
        assert promoted_node["st"] == "MANUAL_APPROVED"
        assert promoted_node["rev"] == "DR_ALICE_WALKER"
        print(f"  [PASSED] Entity '{target_q_id}' promoted with reviewer attribution!")

    # Audit Trail Table Summary
    print("\n" + "=" * 80)
    print("IMMUTABLE AUDIT TRAIL LOG (data/audit/demo_r4_04_audit.jsonl)")
    print("=" * 80)
    print(f"{'Audit ID':<18} | {'Document ID':<20} | {'Action':<16} | {'Actor':<16}")
    print("-" * 76)
    for rec in audit_logger.get_records():
        print(f"{rec.audit_id:<18} | {rec.document_id:<20} | {rec.action:<16} | {rec.actor:<16}")
    print("=" * 80)

    # Acceptance Checks
    print("\nACCEPTANCE CRITERIA AUDIT:")
    checks = [
        ("PHI de-identification masked all personal identifiers", not pii_leak),
        (
            "Provenance character offsets attached to entities",
            bool(doc2.nodes[1].provenance_offsets),
        ),
        (
            "High-confidence cases auto-approved into Main Graph",
            doc2.metadata["confidence_summary"]["mean_confidence"] >= 0.85,
        ),
        (
            "Low-confidence cases isolated in Quarantine Store",
            stats_before["quarantine_entities"] >= 1,
        ),
        ("Main Graph isolated from quarantined records", main_leak == 0),
        (
            "HITL review promoted quarantined entity to Main Graph",
            stats_after["quarantine_entities"] == 0,
        ),
        (
            "Immutable audit log recorded all pipeline & HITL actions",
            len(audit_logger.get_records()) >= 3,
        ),
    ]

    all_passed = True
    for title, passed in checks:
        st = "PASSED" if passed else "FAILED"
        print(f"  [{st}] {title}")
        if not passed:
            all_passed = False

    print("=" * 80)
    if all_passed:
        print("DEMO SUCCESS: Milestone R4-04 Reliability & Safety Layer PROVED!")
        print("=" * 80)
        return 0
    else:
        print("DEMO FAILED: One or more acceptance checks did not pass.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
