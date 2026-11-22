"""Live retrieval benchmark; gold graphs never enter ingestion or generation."""

import json
from itertools import islice
from pathlib import Path

import pytest

from medtext2kg.batch.batch_processor import ClinicalBatchProcessor
from medtext2kg.config import get_settings
from medtext2kg.eval.rag_triad import ClinicalRAGTriadEvaluator
from medtext2kg.rag.graphrag_pipeline import ClinicalGraphRAGPipeline

ROOT = Path(__file__).resolve().parents[2]
CORPUS = "data/processed/disease_diagnosis/test.jsonl"
CORPUS_SIZE = 40


def gold_facts(record: dict) -> list[tuple[str, str, str]]:
    """Annotated relations plus document provenance, named like the retrieval display."""
    graph = record["gold_graph"]
    document = f"Document {record['id']}"
    names = {
        entity["id"]: (
            f"{entity['type']} [{record['id']}]"
            if entity["type"] == "Patient"
            else entity["canonical_name"]
        )
        for entity in graph["entities"]
    }
    facts = [(document, "MENTIONS", name) for name in names.values()]
    facts.extend(
        (names[rel["source"]], rel["relation"], names[rel["target"]])
        for rel in graph["relations"]
        if not rel["negated"]
    )
    return facts


def reference_triplets(records: list[dict], kind: str, focus: str) -> list[list[str]]:
    reference = []
    for record in records:
        facts = gold_facts(record)
        diagnosed = (f"Patient [{record['id']}]", "HAS_DISEASE", focus) in facts
        for subject, predicate, obj in facts:
            keep = {
                "diagnosis_cohort": predicate == "HAS_DISEASE" and obj == focus,
                "symptom_profile": diagnosed
                and (predicate == "HAS_SYMPTOM" or (predicate == "HAS_DISEASE" and obj == focus)),
                "entity_neighborhood": obj == focus,
                "document_mentions": predicate == "MENTIONS" and obj == focus,
            }[kind]
            if keep:
                reference.append([subject, predicate, obj])
    return reference


@pytest.fixture
def benchmark_dataset() -> list[dict]:
    with (ROOT / "tests/fixtures/clinical_benchmark_dataset.json").open(encoding="utf-8") as source:
        return json.load(source)


@pytest.fixture
def evaluator() -> ClinicalRAGTriadEvaluator:
    return ClinicalRAGTriadEvaluator()


@pytest.fixture
def corpus_records() -> list[dict]:
    with (ROOT / CORPUS).open(encoding="utf-8") as source:
        return [json.loads(line) for line in islice(source, CORPUS_SIZE)]


@pytest.fixture
def benchmark_corpus(r5_live, corpus_records):
    tenant, sink, store, _ = r5_live
    processor = ClinicalBatchProcessor(neo4j_sink=sink, store=store)
    items = processor.build_items(
        [{"doc_id": record["id"], "text": record["text"]} for record in corpus_records]
    )
    for item in items:
        outcome = processor.process_document_item(item, tenant_id=tenant)
        assert outcome.ok, outcome.error_code
    return ClinicalGraphRAGPipeline(driver=sink.driver), tenant, len(items)


@pytest.mark.artifact
@pytest.mark.sealed
def test_gold_facts_scope_patients_to_their_document(corpus_records):
    facts = gold_facts(corpus_records[1])
    assert ("Patient [disease_diagnosis:6]", "HAS_DISEASE", "Flu") in facts
    assert ("Document disease_diagnosis:6", "MENTIONS", "Fever") in facts


@pytest.mark.integration
@pytest.mark.artifact
@pytest.mark.sealed
def test_20_case_clinical_benchmark_suite(
    benchmark_dataset,
    benchmark_corpus,
    corpus_records,
    evaluator,
    record_property,
):
    assert len(benchmark_dataset) == 20
    pipeline, tenant, document_count = benchmark_corpus
    results = []
    failures = []
    for case in benchmark_dataset:
        reference = reference_triplets(corpus_records, **case["reference"])
        assert reference, f"{case['case_id']} has no grounded reference in the corpus"
        response = pipeline.query(case["query"], tenant_id=tenant)
        evidence = response["evidence_graph"]
        metrics = evaluator.evaluate(
            query=case["query"],
            retrieved_nodes=evidence["nodes"],
            retrieved_edges=evidence["edges"],
            generated_answer=response["answer"],
            ground_truth_triplets=reference,
        )
        results.append(
            {
                "case_id": case["case_id"],
                "context_precision": metrics.context_precision,
                "faithfulness": metrics.faithfulness,
                "answer_relevance": metrics.answer_relevance,
                "triad_score": metrics.triad_score,
                "evidence_count": metrics.details["evidence_count"],
                "reference_count": len(reference),
                "unsupported_claims": metrics.hallucinated_claims,
            }
        )
        if metrics.faithfulness < 0.90 or metrics.hallucinated_claims:
            failures.append(f"{case['case_id']}: faithfulness={metrics.faithfulness}")
    averages = {
        metric: sum(result[metric] for result in results) / len(results)
        for metric in ("faithfulness", "context_precision", "answer_relevance", "triad_score")
    }
    report = {
        "source": CORPUS,
        "source_documents": document_count,
        "reference": "gold_graph relations + document provenance",
        "demo_mode": get_settings().demo_mode,
        "method": "conservative_lexical",
        "clinical_semantic_validation": False,
        "averages": averages,
        "cases": results,
    }
    record_property("benchmark_metrics", json.dumps(report))
    thresholds = {
        "faithfulness": 0.95,
        "context_precision": 0.70,
        "answer_relevance": 0.70,
        "triad_score": 0.80,
    }
    failures.extend(
        f"{metric}: {averages[metric]:.4f} < {threshold}"
        for metric, threshold in thresholds.items()
        if averages[metric] < threshold
    )
    assert not failures, json.dumps({"failures": failures, "report": report}, indent=2)


def test_benchmark_hallucination_injection_fails(evaluator):
    query = "What is the primary treatment for Community-Acquired Pneumonia?"
    nodes = [
        {"id": "n1", "name": "Community-Acquired Pneumonia", "label": "Disease"},
        {"id": "n2", "name": "Amoxicillin-Clavulanate", "label": "Medication"},
    ]
    edges = [{"source": "n1", "target": "n2", "relation_type": "TREATED_WITH"}]
    result = evaluator.evaluate(
        query=query,
        retrieved_nodes=nodes,
        retrieved_edges=edges,
        generated_answer=(
            "Community-Acquired Pneumonia must be treated with brain surgery and leg amputation. "
            "The patient developed melanoma cancer and schizophrenia during treatment."
        ),
    )
    assert result.faithfulness < 0.50
    assert len(result.hallucinated_claims) >= 2
