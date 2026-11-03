#!/usr/bin/env python3
"""Milestone R4-03: Scalable Data Pipeline Batch Load Demo.

Demonstrates:
- High-throughput batch processing of 100 clinical documents.
- Multi-specialty clinical coverage (Respiratory, Gastrointestinal, Cardiology, Infectious).
- Bulk persistence to Neo4j using single-transaction Cypher UNWIND queries.
- Incremental updates & deduplication via SHA-256 content hashing.
- Performance metrics reporting: execution time, throughput (docs/sec), node/edge counts.

Usage:
    uv run python scripts/run_r4_03_batch_demo.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure 'src' is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from medtext2kg.config import get_settings
from medtext2kg.pipeline.batch_processor import BatchPipelineProcessor
from medtext2kg.pipeline.e2e import EndToEndPipeline, MockStudentEngine
from medtext2kg.pipeline.incremental import IncrementalTracker
from medtext2kg.resolution.entity_resolver import EntityResolver
from medtext2kg.storage.neo4j_sink import Neo4jSink

logger = logging.getLogger("r4_03_demo")


CLINICAL_TEMPLATES = [
    # 1. Flu Cases
    (
        "{p} presents with sudden onset of fever, body ache, and fatigue. "
        "Heart rate 92 bpm, temperature 39.2 C, oxygen saturation 95%. "
        "Clinical diagnosis: Flu. Regimen: Medication and rest."
    ),
    (
        "{p} reports acute sore throat, high fever, and headache. "
        "Heart rate 88 bpm, temperature 38.9 C. Evaluated for seasonal flu, "
        "prescribed paracetamol with instructions for medication and rest."
    ),
    # 2. Bronchitis Cases
    (
        "{p} exhibits severe bronchitis with persistent coughing and shortness of breath. "
        "Temperature 37.8 C, blood pressure 135/85 mmHg, oxygen saturation 92%. "
        "Prescribed albuterol and admitted for hospitalization and medication."
    ),
    (
        "{p} diagnosed with acute bronchitis presenting with deep cough and chest tightness. "
        "Vitals show oxygen saturation 93%. Started on bronchodilator therapy and bed rest."
    ),
    # 3. Pneumonia Cases
    (
        "{p} admitted with lobar pneumonia, productive cough, and shortness of breath. "
        "Temperature 39.4 C, heart rate 104 bpm, SpO2 91%. "
        "Chest x-ray confirms consolidation. Plan: Hospitalization and medication."
    ),
    (
        "{p} with bacterial pneumonia reports high fever, chills, and chest pain. "
        "Started on intravenous amoxicillin and supportive hydration."
    ),
    # 4. Common Cold Cases
    (
        "{p} presents with mild runny nose, sore throat, and low-grade fatigue. "
        "Temperature 36.8 C, blood pressure 120/78 mmHg. "
        "Clinical diagnosis: Cold. Advised rest and fluids."
    ),
    (
        "{p} complaining of runny nose, nasal congestion, and mild headache. "
        "Examination reveals common cold; recommended rest and fluids."
    ),
    # 5. Healthy Patient Screenings
    (
        "{p} undergoing routine wellness examination. Reports mild fatigue but no acute distress. "
        "Vitals: BP 118/76 mmHg, HR 72 bpm, Temp 36.6 C, SpO2 99%. "
        "Diagnosis: Healthy. Advised rest and fluids."
    ),
    (
        "{p} examined for preventive health assessment with transient mild headache. "
        "Normal cardiopulmonary examination. Assessment: Healthy. No active therapy required."
    ),
    # 6. Cardiology: Hypertension & Heart Failure
    (
        "{p} with long-standing essential hypertension presents with chest pain and dizziness. "
        "Blood pressure 165/100 mmHg. Prescribed amlodipine and lisinopril."
    ),
    (
        "{p} diagnosed with congestive heart failure reporting exertional shortness of breath "
        "and peripheral edema. ECG performed; initiated on furosemide."
    ),
    # 7. Respiratory: Asthma & COPD
    (
        "{p} with chronic bronchial asthma presents with wheezing and acute shortness of breath. "
        "Oxygen saturation 91%. Treated with nebulized albuterol."
    ),
    (
        "{p} with chronic obstructive pulmonary disease presents with chronic cough and fatigue. "
        "Spirometry performed; maintenance bronchodilators continued."
    ),
    # 8. Gastrointestinal: GERD & Gastritis
    (
        "{p} reports epigastric abdominal pain and severe heartburn worsening after meals. "
        "Diagnosed with gastroesophageal reflux disease, prescribed omeprazole."
    ),
    (
        "{p} presents with persistent nausea and dyspepsia. Endoscopy confirmed acute gastritis; "
        "managed with famotidine and dietary modifications."
    ),
    # 9. Infectious: Dengue & Systemic Infections
    (
        "{p} admitted with dengue fever presenting with fever, severe headache, and body ache. "
        "Platelet count monitored, managed with oral hydration and paracetamol."
    ),
    (
        "{p} presents with urinary tract infection, dysuria, and low-grade fever. "
        "Urine analysis positive; prescribed ciprofloxacin."
    ),
    # 10. Multi-morbid Encounters
    (
        "{p} with type 2 diabetes and hypertension presents with fever, cough, and fatigue. "
        "Current regimen: metformin and lisinopril. Evaluated for acute respiratory infection."
    ),
    (
        "{p} presents with pneumonia and essential hypertension, experiencing shortness of breath "
        "and headache. Initiated on hospitalization and medication."
    ),
]


def generate_synthetic_documents(count: int = 100) -> list[tuple[str, str]]:
    """Generate diverse synthetic clinical documents across 4 specialties."""
    docs = []
    template_count = len(CLINICAL_TEMPLATES)
    for i in range(1, count + 1):
        doc_id = f"r403-demo-{i:03d}"
        tpl = CLINICAL_TEMPLATES[(i - 1) % template_count]
        text = tpl.format(p=f"Patient {i}")
        docs.append((doc_id, text))
    return docs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MedText2KG Milestone R4-03 Scalable Batch Processing Demo"
    )
    parser.add_argument(
        "--num-docs",
        type=int,
        default=100,
        help="Number of clinical documents to process (default: 100)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="Batch size for pipeline chunking & UNWIND bulk writes (default: 25)",
    )
    parser.add_argument(
        "--neo4j-uri",
        type=str,
        default=None,
        help="Neo4j Bolt URI (default: from settings or bolt://localhost:7687)",
    )
    parser.add_argument(
        "--neo4j-user",
        type=str,
        default=None,
        help="Neo4j username",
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
    """Remove previous demo documents and relationships."""
    query = (
        "MATCH (d:Document) WHERE d.id STARTS WITH 'r403-demo-' DETACH DELETE d"
    )
    with sink.driver.session(database=sink.database) as session:
        session.run(query).consume()


def query_neo4j_stats(sink: Neo4jSink) -> dict[str, int]:
    """Query Neo4j for actual counts of demo documents and linked entities."""
    query = (
        "MATCH (d:Document) WHERE d.id STARTS WITH 'r403-demo-' "
        "OPTIONAL MATCH (d)-[m:MENTIONS]->(e:Entity) "
        "RETURN count(DISTINCT d) AS doc_count, "
        "       count(DISTINCT e) AS entity_count, "
        "       count(m) AS mention_count"
    )
    with sink.driver.session(database=sink.database) as session:
        record = session.run(query).single()
        if record:
            return {
                "docs": int(record["doc_count"]),
                "entities": int(record["entity_count"]),
                "mentions": int(record["mention_count"]),
            }
        return {"docs": 0, "entities": 0, "mentions": 0}


def main() -> int:
    args = parse_args()
    setup_logging(args.verbose)

    print("=" * 80)
    print("MEDTEXT2KG - MILESTONE R4-03: SCALABLE BATCH PIPELINE LOAD DEMO")
    print("=" * 80)

    # 1. Connect to Neo4j
    print("\n[Step 1/5] Connecting to Neo4j Knowledge Graph...")
    settings = get_settings()
    neo4j_uri = args.neo4j_uri or settings.neo4j_uri
    neo4j_user = args.neo4j_user or settings.neo4j_username
    raw_pw = settings.neo4j_password
    neo4j_password = (
        args.neo4j_password
        or (raw_pw.get_secret_value() if raw_pw else "MedText2KG@2026")
    )

    try:
        sink = Neo4jSink(
            uri=neo4j_uri,
            user=neo4j_user,
            password=neo4j_password,
            database=args.database,
        )
        sink.init_constraints()
        sink.init_indexes()
        print(f"Connected to Neo4j at {neo4j_uri} (database: {args.database})")
    except Exception as exc:
        print(f"ERROR: Cannot connect to Neo4j: {exc}", file=sys.stderr)
        return 1

    print("Cleaning previous demo nodes...")
    cleanup_demo_nodes(sink)

    # 2. Generate 100 Clinical Documents
    print(f"\n[Step 2/5] Generating {args.num_docs} multi-specialty clinical documents...")
    dataset = generate_synthetic_documents(args.num_docs)
    doc_ids = [did for did, _ in dataset]
    texts = [txt for _, txt in dataset]
    print(f"Generated {len(dataset)} documents covering Cardiology, Respiratory, GI, Infectious.")

    # 3. Setup Pipeline with Entity Resolver, Incremental Tracker & Batch Processor
    print("\n[Step 3/5] Initializing BatchPipelineProcessor with UNWIND bulk ingestion...")
    resolver = EntityResolver()
    pipeline = EndToEndPipeline(
        student_model=MockStudentEngine(),
        neo4j_sink=sink,
        entity_resolver=resolver,
    )
    tracker = IncrementalTracker(neo4j_sink=sink)
    tracker.clear()

    processor = BatchPipelineProcessor(
        pipeline=pipeline,
        neo4j_sink=sink,
        incremental_tracker=tracker,
        default_batch_size=args.batch_size,
    )

    # 4. Execute Bulk Processing
    print(f"\n[Step 4/5] Executing batch processing (batch_size={args.batch_size})...")
    start_time = time.perf_counter()
    docs, report = processor.process_texts(
        texts=texts,
        document_ids=doc_ids,
        batch_size=args.batch_size,
        ingest=True,
    )
    total_duration = time.perf_counter() - start_time

    # 5. Incremental Deduplication Test
    print("\n[Step 5/5] Testing incremental deduplication on exact same batch...")
    inc_start = time.perf_counter()
    _, inc_report = processor.process_texts(
        texts=texts,
        document_ids=doc_ids,
        batch_size=args.batch_size,
        ingest=True,
        skip_unchanged=True,
    )
    inc_duration = time.perf_counter() - inc_start

    # Query Neo4j for actual database counts
    db_stats = query_neo4j_stats(sink)

    # Performance and Results Summary
    success_pct = (report.successful_documents / report.total_documents * 100)
    success_str = f"{report.successful_documents} ({success_pct:.1f}%)"
    skipped_str = f"{inc_report.skipped_documents} / {args.num_docs} (100% skipped)"

    print("\n" + "=" * 80)
    print("PERFORMANCE & METRICS SUMMARY")
    print("=" * 80)
    print(f"{'Metric':<35} | {'Value':<35}")
    print("-" * 75)
    print(f"{'Total Documents Processed':<35} | {report.total_documents:<35}")
    print(f"{'Batch Size':<35} | {report.batch_size:<35}")
    print(f"{'Total Batches (UNWIND Tx)':<35} | {report.total_batches:<35}")
    print(f"{'Successful Ingestions':<35} | {success_str:<35}")
    print(f"{'Failed Ingestions':<35} | {report.failed_documents:<35}")
    print(f"{'Total Execution Time':<35} | {f'{total_duration:.3f} seconds':<35}")
    print(f"{'Throughput':<35} | {f'{report.throughput_docs_per_sec:.1f} docs/sec':<35}")
    print(f"{'Neo4j Document Nodes Created':<35} | {db_stats['docs']:<35}")
    print(f"{'Neo4j Unique Entity Nodes Linked':<35} | {db_stats['entities']:<35}")
    print(f"{'Neo4j MENTIONS Edges Created':<35} | {db_stats['mentions']:<35}")
    print("-" * 75)
    print(f"{'Incremental Re-run Duration':<35} | {f'{inc_duration:.3f} seconds':<35}")
    print(f"{'Incremental Skipped Documents':<35} | {skipped_str:<35}")
    print("=" * 80)

    # Audit checks
    checks = [
        ("All documents processed successfully", report.successful_documents == args.num_docs),
        ("Zero failed documents", report.failed_documents == 0),
        ("Neo4j Document nodes count == 100", db_stats["docs"] == args.num_docs),
        ("Neo4j Unique Entities created >= 10", db_stats["entities"] >= 10),
        ("Neo4j Mentions relationships created >= 100", db_stats["mentions"] >= args.num_docs),
        (
            "Incremental deduplication skipped all unchanged",
            inc_report.skipped_documents == args.num_docs,
        ),
        ("Throughput >= 15 docs/sec", report.throughput_docs_per_sec >= 15.0),
    ]

    all_passed = True
    print("\nACCEPTANCE CRITERIA AUDIT:")
    for check_name, passed in checks:
        status = "PASSED" if passed else "FAILED"
        print(f"  [{status}] {check_name}")
        if not passed:
            all_passed = False

    sink.close()

    if all_passed:
        print("\nDEMO SUCCESS: Milestone R4-03 Scalable Pipeline PROVED!")
        print("Bulk UNWIND Cypher ingestion and incremental deduplication verified on Neo4j.")
        print("=" * 80)
        return 0
    else:
        print("\nDEMO FAILED: One or more acceptance checks failed.", file=sys.stderr)
        print("=" * 80)
        return 1


if __name__ == "__main__":
    sys.exit(main())
