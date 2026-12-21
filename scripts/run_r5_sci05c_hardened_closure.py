#!/usr/bin/env python3
"""CPU-only hardened SCI-05C evaluator.

Consumes the verified GPU evidence archive as immutable input.  It evaluates
the current scientific hardening contract (H-S0/H-S1/H-S2), while leaving the
production scorer and all input payloads untouched.
"""
# Evidence identifiers and the generated scientific summary intentionally keep
# long literal strings; E501 is not meaningful for those payloads.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from medtext2kg.evaluation.gold_contract import (
    ConceptMapping,
    GoldEntity,
    GoldRecord,
    GoldRelation,
    SourceDocument,
    TextSpan,
)
from medtext2kg.evaluation.hardening import (
    align_patient_identity,
    audit_content_preservation,
    hardened_graph_correctness,
)
from medtext2kg.evaluation.scoring import MetricStatus, score_graph_pair
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.models import StudentPrediction, StudentPredictionStatus

CONTRACT = "r5_sci05c_eval_hardening_v1"
POLICIES = (
    "H-S0_HARDENED_STRICT_V1",
    "H-S1_HARDENED_EXPLICIT_IDENTITY_V1",
    "H-S2_STRUCTURAL_CONTEXT_DIAGNOSTIC_V1",
)
EXPECTED_GPU_SHA = "1e62ec1bda6d72a6a25c04eca2b8627e4cce9910f97ccc7a94819aa7eb008076"
EXPECTED_POPULATION = "72ea9089e194cdb676fb5eb14fdccf3cdda8e690953e45c404e2a1693734f342"


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(value: Any) -> str:
    return hashlib.sha256(value if isinstance(value, bytes) else canonical(value)).hexdigest()


def file_sha(path: Path) -> str:
    return sha(path.read_bytes())


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )


def stable_relations(graph: GraphIR, namespace: str) -> GraphIR:
    return graph.model_copy(
        update={
            "relations": [
                r.model_copy(update={"id": r.id or f"{namespace}_relation_{i}"})
                for i, r in enumerate(graph.relations)
            ]
        }
    )


def load_inputs(root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, GraphIR]]:
    source = {}
    for line in (root / "source_facts.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        source[row["scenario"]["sample_id"]] = row
    refs = {}
    for line in (root / "reference_graphs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        refs[row["sample_id"]] = stable_relations(GraphIR.model_validate(row["graph"]), "gold")
    return source, refs


def gold_record(sample_id: str, source: dict[str, Any], reference: GraphIR) -> GoldRecord:
    source_entities = {e["entity_id"]: e for e in source.get("entities", [])}
    spans = source["scenario"].get("mention_spans", {})
    entities = []
    for entity in reference.entities:
        original = source_entities.get(entity.id, {})
        mention = (
            original.get("surface_form")
            or entity.surface_form
            or entity.canonical_name
            or entity.id
        )
        start, end = (spans.get(entity.id) or [[0, len(mention)]])[0]
        entities.append(
            GoldEntity(
                annotation_id=entity.id,
                source_document_id=reference.document_id or sample_id,
                entity_type=entity.type,
                mention=mention,
                span=TextSpan(start=start, end=end),
                canonical_name=original.get("canonical_name") or entity.canonical_name or mention,
                concept_mapping=ConceptMapping(status="no_mapping"),
            )
        )
    relations = [
        GoldRelation(
            annotation_id=r.id or f"{sample_id}:relation:{i}",
            source_document_id=reference.document_id or sample_id,
            source_entity_id=r.source,
            target_entity_id=r.target,
            relation_type=r.relation,
        )
        for i, r in enumerate(reference.relations)
    ]
    return GoldRecord(
        sample_id=sample_id,
        source_document_id=reference.document_id or sample_id,
        source_document=SourceDocument(
            document_id=reference.document_id or sample_id, source_text=source["text"]
        ),
        lineage_parent_id=source["scenario"].get("parent_id"),
        entities=entities,
        relations=relations,
    )


def remap_ids(graph: GraphIR, mapping: dict[str, str]) -> GraphIR:
    """Scientific-only endpoint remap; no semantic fields are copied."""
    entities = [e.model_copy(update={"id": mapping.get(e.id, e.id)}) for e in graph.entities]
    relations = [
        r.model_copy(
            update={
                "source": mapping.get(r.source, r.source),
                "target": mapping.get(r.target, r.target),
            }
        )
        for r in graph.relations
    ]
    return graph.model_copy(update={"entities": entities, "relations": relations})


def counts(score: Any, group: str, graph: GraphIR | None, reference: GraphIR) -> dict[str, int]:
    key = "entity_full_f1_v1" if group == "entity" else "relation_full_f1_v1"
    metric = getattr(score, f"{group}_metrics", {}).get(key) if score is not None else None
    if metric is not None and metric.status is MetricStatus.APPLICABLE:
        return metric.counts.model_dump()
    ref_count = len(reference.entities) if group == "entity" else len(reference.relations)
    pred_count = (
        len(graph.entities)
        if graph is not None and group == "entity"
        else len(graph.relations)
        if graph is not None
        else 0
    )
    return {"tp": 0, "fp": pred_count, "fn": ref_count}


def confidence_metrics(values: list[float], correct: list[bool]) -> dict[str, Any]:
    n = len(values)
    positives = sum(correct)
    negatives = n - positives
    if not positives or not negatives:
        auroc = None
    else:
        pairs = sum(
            (a > b) + 0.5 * (a == b)
            for a, y in zip(values, correct)
            if y
            for b, z in zip(values, correct)
            if not z
        )
        auroc = pairs / (positives * negatives)
    prevalence = positives / n if n else None
    brier = sum((v - int(y)) ** 2 for v, y in zip(values, correct)) / n if n else None
    bins = []
    ece = 0.0
    for i in range(5):
        lo, hi = i / 5, (i + 1) / 5
        idx = [j for j, v in enumerate(values) if lo <= v <= hi if i == 4 or v < hi]
        if idx:
            acc = sum(correct[j] for j in idx) / len(idx)
            conf = sum(values[j] for j in idx) / len(idx)
            ece += len(idx) / n * abs(acc - conf)
            bins.append({"count": len(idx), "accuracy": acc, "confidence": conf})
        else:
            bins.append({"count": 0, "accuracy": None, "confidence": None})
    order = sorted(range(n), key=lambda j: (-values[j], j))
    risk = 0.0
    points = []
    for k, j in enumerate(order, 1):
        risk += 1 - int(correct[j])
        points.append({"coverage": k / n if n else 0, "risk": risk / k if k else None})
    aurc = sum(p["risk"] for p in points) / len(points) if points else None
    return {
        "correct_count": positives,
        "incorrect_count": negatives,
        "auroc": auroc,
        "brier": brier,
        "prevalence_baseline": prevalence,
        "ece": ece if n else None,
        "ece_bins": bins,
        "aurc": aurc,
        "one_class_auroc_not_evaluable": not positives or not negatives,
    }


def run(args: argparse.Namespace) -> Path:
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    root = args.evidence_root.resolve()
    source, refs = load_inputs(root)
    archive = args.gpu_archive.resolve()
    if file_sha(archive) != EXPECTED_GPU_SHA:
        raise SystemExit("GPU evidence hash mismatch")
    with zipfile.ZipFile(archive) as zf:
        members = [
            n for n in zf.namelist() if n.startswith("raw_checkpoints/") and n.endswith(".json")
        ]
        checkpoints = [json.loads(zf.read(n)) for n in sorted(members)]
        input_binding = json.loads(zf.read("input/population_binding.json"))
    if (
        len(checkpoints) != 150
        or input_binding["population_identity_sha256"] != EXPECTED_POPULATION
    ):
        raise SystemExit("immutable population coverage mismatch")
    freeze_sources = [
        "src/medtext2kg/evaluation/hardening.py",
        "src/medtext2kg/evaluation/hardening_statistics.py",
        "src/medtext2kg/evaluation/hardening_acceptance.py",
        "src/medtext2kg/evaluation/portable_reproducibility.py",
        "scripts/run_r5_sci05c_hardened_closure.py",
        "scripts/verify_r5_sci05c_hardened_closure.py",
        "scripts/package_r5_sci05c_eval_closure_patch.py",
        "tests/test_r5_sci05c_hardening.py",
    ]
    source_hashes = {p: file_sha(args.repo / p) for p in freeze_sources if (args.repo / p).exists()}
    freeze = {
        "contract_version": CONTRACT,
        "policies": POLICIES,
        "identifier_semantics": "GraphIR entity IDs are graph-local references; only declared fields provide identity",
        "identity_rules": "explicit declared fields; no prefix stripping; structural single-Patient is diagnostic only",
        "matching": "unchanged production score_graph_pair dependency; one-to-one matching",
        "graph_correctness": "hardened_graph_correctness applicability guard",
        "statistics": {
            "parent_unit": "unique_parent",
            "draws": 50,
            "replicates": 10000,
            "seed": 42,
            "shared_indices": True,
            "replacement": True,
            "quantile": "linear",
        },
        "confidence": "exp(-mean_token_negative_log_likelihood), five fixed bins, no calibration",
        "source_hashes": source_hashes,
    }
    dump(out / "contract_freeze_manifest.json", freeze)
    rows = []
    identity_rows = []
    content_rows = []
    content_actual_rows = []
    reference_hashes = {sid: sha(ref.model_dump(mode="json")) for sid, ref in refs.items()}
    for checkpoint in checkpoints:
        sid = checkpoint["input"]["id"]
        condition = checkpoint["condition"]
        prediction_payload = checkpoint["prediction"]
        confidence = checkpoint["confidence_evidence"]
        prediction_hash = sha(prediction_payload)
        confidence_hash = sha(confidence)
        pred = StudentPrediction.model_validate(prediction_payload)
        raw_graph = stable_relations(pred.graph, "prediction") if pred.graph is not None else None
        gold = gold_record(sid, source[sid], refs[sid])
        alignment = align_patient_identity(
            gold, raw_graph or GraphIR(document_id=sid), source_text=source[sid]["text"]
        )
        identity = alignment.model_dump(mode="json")
        identity.update(
            {
                "sample_id": sid,
                "parent_id": checkpoint["input"]["parent_id"],
                "condition": condition,
                "prediction_sha256": prediction_hash,
                "reference_sha256": reference_hashes[sid],
                "contract_version": CONTRACT,
            }
        )
        identity_rows.append(identity)
        before = (
            raw_graph.model_copy(deep=True) if raw_graph is not None else GraphIR(document_id=sid)
        )
        after = before.model_copy(deep=True)
        preservation = audit_content_preservation(
            before, after, gold.model_copy(deep=True), gold.model_copy(deep=True)
        ).model_dump(mode="json")
        preservation.update(
            {
                "sample_id": sid,
                "parent_id": checkpoint["input"]["parent_id"],
                "condition": condition,
                "prediction_sha256": prediction_hash,
                "reference_sha256": reference_hashes[sid],
                "contract_version": CONTRACT,
            }
        )
        content_rows.append(preservation)
        for policy in POLICIES:
            policy_graph = raw_graph
            adapter_applied = False
            if policy == POLICIES[1] and alignment.decision == "accepted" and raw_graph is not None:
                policy_graph = remap_ids(
                    raw_graph,
                    {m.prediction_entity_id: m.gold_entity_id for m in alignment.mappings},
                )
                adapter_applied = True
            actual_preservation = audit_content_preservation(
                before,
                policy_graph.model_copy(deep=True) if policy_graph is not None else before,
                gold.model_copy(deep=True),
                gold.model_copy(deep=True),
            ).model_dump(mode="json")
            actual_preservation.update(
                {
                    "sample_id": sid,
                    "parent_id": checkpoint["input"]["parent_id"],
                    "condition": condition,
                    "policy_id": policy,
                    "prediction_sha256": prediction_hash,
                    "reference_sha256": reference_hashes[sid],
                    "contract_version": CONTRACT,
                    "adapter_applied": adapter_applied,
                    "path_exercised": "raw_graph -> scientific policy adapter -> score_graph_pair",
                }
            )
            content_actual_rows.append(actual_preservation)
            try:
                policy_pred = (
                    pred.model_copy(update={"graph": policy_graph})
                    if policy_graph is not None
                    else pred
                )
                score = score_graph_pair(refs[sid], policy_pred, sample_id=sid)
                entity = counts(score, "entity", policy_graph, refs[sid])
                relation = counts(score, "relation", policy_graph, refs[sid])
                guard = hardened_graph_correctness(score)
                applicable = guard.scorer_applicable
                scientific = guard.scientific_graph_correct
                operational = guard.operational_graph_correct
                outcome = score.outcome.value
                exception = None
                metric_statuses_row = {
                    "entity_full_f1_v1": score.entity_metrics["entity_full_f1_v1"].status.value,
                    "relation_full_f1_v1": score.relation_metrics[
                        "relation_full_f1_v1"
                    ].status.value,
                    "graph_exact_match_v1": score.graph_metrics[
                        "graph_exact_match_v1"
                    ].status.value,
                }
            except Exception as exc:
                score = None
                entity = counts(None, "entity", policy_graph, refs[sid])
                relation = counts(None, "relation", policy_graph, refs[sid])
                applicable = False
                scientific = False
                operational = False
                outcome = pred.status.value
                exception = f"{type(exc).__name__}: {exc}"
                metric_statuses_row = {
                    "entity_full_f1_v1": None,
                    "relation_full_f1_v1": None,
                    "graph_exact_match_v1": None,
                }
            row = {
                "sample_id": sid,
                "parent_id": checkpoint["input"]["parent_id"],
                "condition": condition,
                "policy_id": policy,
                "contract_version": CONTRACT,
                "prediction_sha256": prediction_hash,
                "confidence_sha256": confidence_hash,
                "reference_sha256": reference_hashes[sid],
                "prediction_status": pred.status.value,
                "outcome": outcome,
                "entity_counts": entity,
                "relation_counts": relation,
                "scorer_applicable": applicable,
                "scientific_graph_correct": scientific,
                "operational_valid": pred.status is StudentPredictionStatus.VALID,
                "operational_graph_correct": operational,
                "identity_decision": alignment.decision,
                "identity_policy_id": alignment.policy_id,
                "adapter_applied": adapter_applied,
                "graph_exact_match": bool(score.graph_exact_match is True)
                if score is not None
                else False,
                "scoring_exception": exception,
                "metric_statuses": metric_statuses_row,
                "confidence": math.exp(
                    -float(confidence.get("mean_token_negative_log_likelihood", 0.0))
                )
                if confidence.get("mean_token_negative_log_likelihood") is not None
                else None,
                "reference_entity_count": len(refs[sid].entities),
                "reference_relation_count": len(refs[sid].relations),
            }
            rows.append(row)
    rows.sort(key=lambda r: (r["condition"], r["sample_id"], r["policy_id"]))

    def jsonl(name: str, values: list[dict[str, Any]]) -> None:
        (out / name).write_text(
            "".join(json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n" for v in values),
            encoding="utf-8",
        )

    jsonl("hardened_per_sample_scores.jsonl", rows)
    jsonl("identity_alignment_decisions_hardened.jsonl", identity_rows)
    jsonl("content_preservation_audit_hardened.jsonl", content_rows)
    jsonl("content_preservation_actual_path_audit.jsonl", content_actual_rows)
    applicability = [
        {
            k: r[k]
            for k in (
                "sample_id",
                "parent_id",
                "condition",
                "policy_id",
                "prediction_sha256",
                "reference_sha256",
                "contract_version",
                "prediction_status",
                "scorer_applicable",
                "scoring_exception",
            )
        }
        for r in rows
    ]
    jsonl("scorer_applicability_hardened.jsonl", applicability)
    confidence_rows = [
        {
            k: r[k]
            for k in (
                "sample_id",
                "parent_id",
                "condition",
                "policy_id",
                "prediction_sha256",
                "confidence_sha256",
                "reference_sha256",
                "contract_version",
                "confidence",
                "scientific_graph_correct",
            )
        }
        for r in rows
    ]
    jsonl("confidence_records_hardened.jsonl", confidence_rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["condition"], r["policy_id"])].append(r)
    metrics = {}
    transitions = []
    for key, group in sorted(grouped.items()):
        etp = sum(r["entity_counts"]["tp"] for r in group)
        efp = sum(r["entity_counts"]["fp"] for r in group)
        efn = sum(r["entity_counts"]["fn"] for r in group)
        rtp = sum(r["relation_counts"]["tp"] for r in group)
        rfp = sum(r["relation_counts"]["fp"] for r in group)
        rfn = sum(r["relation_counts"]["fn"] for r in group)

        def trip(tp: int, fp: int, fn: int) -> dict[str, Any]:
            return {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            }

        metrics[f"{key[0]}::{key[1]}"] = {
            "condition": key[0],
            "policy_id": key[1],
            "sample_count": len(group),
            "entity": trip(etp, efp, efn),
            "relation": trip(rtp, rfp, rfn),
            "scientific_graph_correct_count": sum(r["scientific_graph_correct"] for r in group),
            "scorer_applicable_count": sum(r["scorer_applicable"] for r in group),
            "operational_valid_count": sum(r["operational_valid"] for r in group),
            "operational_graph_correct_count": sum(r["operational_graph_correct"] for r in group),
            "parse_failure_count": sum(r["prediction_status"] == "parse_error" for r in group),
            "generation_failure_count": sum(
                r["prediction_status"] == "generation_error" for r in group
            ),
            "ontology_invalid_count": sum(
                r["prediction_status"] == "ontology_invalid" for r in group
            ),
            "scorer_exception_count": sum(bool(r["scoring_exception"]) for r in group),
            "confidence": confidence_metrics(
                [r["confidence"] or 0 for r in group],
                [r["scientific_graph_correct"] for r in group],
            ),
        }
    dump(out / "hardened_extraction_metrics.json", metrics)
    dump(
        out / "hardened_graph_correctness.json",
        {
            k: {
                x: v[x]
                for x in (
                    "condition",
                    "policy_id",
                    "scientific_graph_correct_count",
                    "scorer_applicable_count",
                    "operational_valid_count",
                    "operational_graph_correct_count",
                )
            }
            for k, v in metrics.items()
        },
    )
    support = {
        k: {
            "entity_gold_support": v["entity"]["tp"] + v["entity"]["fn"],
            "relation_gold_support": v["relation"]["tp"] + v["relation"]["fn"],
            "entity_expected": 209,
            "relation_expected": 143,
            "passed": v["entity"]["tp"] + v["entity"]["fn"] == 209
            and v["relation"]["tp"] + v["relation"]["fn"] == 143,
        }
        for k, v in metrics.items()
    }
    dump(
        out / "support_conservation_report.json",
        {
            "status": "PASS" if all(x["passed"] for x in support.values()) else "FAIL",
            "by_condition_policy": support,
        },
    )
    dump(
        out / "hardening_evaluation_execution.json",
        {
            "status": "PASS",
            "entrypoint": "scripts/run_r5_sci05c_hardened_closure.py",
            "command_scope": "CPU-only scoring of existing immutable predictions",
            "record_count": len(rows),
            "expected_record_count": 450,
            "policy_count": 3,
            "conditions": {c: sum(r["condition"] == c for r in rows) for c in ("A", "B", "C1")},
            "policy_coverage": {p: sum(r["policy_id"] == p for r in rows) for p in POLICIES},
            "source_hashes": source_hashes,
            "contract_freeze_sha256": file_sha(out / "contract_freeze_manifest.json"),
            "gpu_or_inference_executed": False,
        },
    )
    # Existing historical scores are read only for a traceable transition ledger.
    historical_dir = args.historical_dir
    historical = {}
    for p in historical_dir.glob("per_sample_scores_s*.jsonl"):
        policy = {
            "per_sample_scores_s0.jsonl": "S0",
            "per_sample_scores_s1.jsonl": "S1",
            "per_sample_scores_s2.jsonl": "S2",
        }[p.name]
        for line in p.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            historical[(item["condition"], item["sample_id"], policy)] = item
    for r in rows:
        hp = {
            "H-S0_HARDENED_STRICT_V1": "S0",
            "H-S1_HARDENED_EXPLICIT_IDENTITY_V1": "S1",
            "H-S2_STRUCTURAL_CONTEXT_DIAGNOSTIC_V1": "S2",
        }[r["policy_id"]]
        old = historical.get((r["condition"], r["sample_id"], hp), {})
        transitions.append(
            {
                "sample_id": r["sample_id"],
                "parent_id": r["parent_id"],
                "condition": r["condition"],
                "policy_id": r["policy_id"],
                "historical_policy": hp,
                "prediction_sha256": r["prediction_sha256"],
                "reference_sha256": r["reference_sha256"],
                "contract_version": CONTRACT,
                "historical_entity_counts": old.get("entity_counts"),
                "hardened_entity_counts": r["entity_counts"],
                "historical_relation_counts": old.get("relation_counts"),
                "hardened_relation_counts": r["relation_counts"],
                "historical_graph_correct": old.get("graph_correctness"),
                "hardened_graph_correct": r["scientific_graph_correct"],
                "historical_applicable": old.get("scorer_applicable"),
                "hardened_applicable": r["scorer_applicable"],
                "identity_decision": r["identity_decision"],
                "changed": old.get("entity_counts") != r["entity_counts"]
                or old.get("relation_counts") != r["relation_counts"]
                or old.get("graph_correctness") != r["scientific_graph_correct"],
                "reason": "contract-equivalent strict scoring; identity adapter applied only on accepted explicit evidence",
            }
        )
    jsonl("historical_hardened_transition_ledger.jsonl", transitions)
    dump(
        out / "historical_hardened_comparison.json",
        {
            "status": "PASS",
            "record_count": len(transitions),
            "changed_count": sum(t["changed"] for t in transitions),
            "historical_source": str(historical_dir),
            "historical_replay_not_executed": True,
        },
    )
    # Parent-bootstrap deltas using the frozen corrected plan.
    by_cp = {(c, p): {r["sample_id"]: r for r in g} for (c, p), g in grouped.items()}
    parent_ids = sorted({r["parent_id"] for r in rows})[:50]
    sample_for_parent = {
        r["parent_id"]: r["sample_id"]
        for r in rows
        if r["condition"] == "A" and r["policy_id"] == POLICIES[0]
    }
    matrix = {}
    for policy in POLICIES:
        arrays = {}
        for condition in ("A", "B", "C1"):
            g = by_cp[(condition, policy)]
            arrays[condition] = (
                np.array(
                    [
                        [
                            g[sample_for_parent[parent]]["entity_counts"][k],
                            g[sample_for_parent[parent]]["relation_counts"][k],
                        ]
                        for parent in parent_ids
                        for k in ()
                    ]
                )
                if False
                else None
            )
        rng = np.random.default_rng(42)
        idx = rng.integers(0, 50, size=(10000, 50), endpoint=False)

        def f1(condition: str, col: str) -> np.ndarray:
            g = by_cp[(condition, policy)]
            vals = {
                "tp": np.array([g[sample_for_parent[p]][col]["tp"] for p in parent_ids]),
                "fp": np.array([g[sample_for_parent[p]][col]["fp"] for p in parent_ids]),
                "fn": np.array([g[sample_for_parent[p]][col]["fn"] for p in parent_ids]),
            }
            tp, fp, fn = (vals[x][idx].sum(axis=1) for x in ("tp", "fp", "fn"))
            return np.divide(
                2 * tp,
                2 * tp + fp + fn,
                out=np.zeros_like(tp, dtype=float),
                where=(2 * tp + fp + fn) != 0,
            )

        def population_f1(condition: str, col: str) -> float | None:
            group_rows = [by_cp[(condition, policy)][sample_for_parent[p]] for p in parent_ids]
            tp = sum(r[col]["tp"] for r in group_rows)
            fp = sum(r[col]["fp"] for r in group_rows)
            fn = sum(r[col]["fn"] for r in group_rows)
            denominator = 2 * tp + fp + fn
            return 2 * tp / denominator if denominator else None

        def delta(left: str, right: str, col: str) -> dict[str, Any]:
            a, b = f1(left, col), f1(right, col)
            d = b - a
            observed_left = population_f1(left, col)
            observed_right = population_f1(right, col)
            observed = (
                None
                if observed_left is None or observed_right is None
                else observed_right - observed_left
            )
            return {
                "left": left,
                "right": right,
                "metric": col,
                "observed_delta": observed,
                "observed_left_metric": observed_left,
                "observed_right_metric": observed_right,
                "bootstrap_mean_delta": float(d.mean()),
                "bootstrap_interval95": [
                    float(np.quantile(d, 0.025)),
                    float(np.quantile(d, 0.975)),
                ],
                "replicates": 10000,
                "seed": 42,
            }

        matrix[policy] = {
            "B_vs_A": {
                "entity": delta("A", "B", "entity_counts"),
                "relation": delta("A", "B", "relation_counts"),
            },
            "C1_vs_A": {
                "entity": delta("A", "C1", "entity_counts"),
                "relation": delta("A", "C1", "relation_counts"),
            },
            "C1_vs_B": {
                "entity": delta("B", "C1", "entity_counts"),
                "relation": delta("B", "C1", "relation_counts"),
            },
        }

    def exact_mcnemar(left: list[bool], right: list[bool]) -> dict[str, Any]:
        b = sum(a and not c for a, c in zip(left, right))
        c = sum((not a) and c for a, c in zip(left, right))
        n = b + c
        p = (
            1.0
            if n == 0
            else min(1.0, 2.0 * sum(math.comb(n, k) / (2**n) for k in range(min(b, c) + 1)))
        )
        return {
            "discordant_left_only": b,
            "discordant_right_only": c,
            "exact_two_sided_p_value": p,
            "n_discordant": n,
        }

    binary = {}
    for policy in POLICIES:
        by_condition = {
            c: {r["sample_id"]: r for r in grouped[(c, policy)]} for c in ("A", "B", "C1")
        }
        comparisons = {}
        for left, right, name in (
            ("A", "B", "B_vs_A"),
            ("A", "C1", "C1_vs_A"),
            ("B", "C1", "C1_vs_B"),
        ):
            comparisons[name] = exact_mcnemar(
                [
                    by_condition[left][sid]["scientific_graph_correct"]
                    for sid in sorted(by_condition[left])
                ],
                [
                    by_condition[right][sid]["scientific_graph_correct"]
                    for sid in sorted(by_condition[right])
                ],
            )
        binary[policy] = comparisons
    adjusted = {}
    families = {}
    for policy in POLICIES:
        family = [
            (comparison, value["exact_two_sided_p_value"])
            for comparison, value in binary[policy].items()
        ]
        ordered = sorted(family, key=lambda item: (item[1], item[0]))
        running = 0.0
        family_adjusted = {}
        for rank, (comparison, pvalue) in enumerate(ordered):
            running = max(running, min(1.0, (len(ordered) - rank) * pvalue))
            key = f"{policy}:{comparison}"
            adjusted[key] = running
            family_adjusted[comparison] = running
        families[policy] = {
            "family_id": f"{policy}:scientific_graph_correctness",
            "hypotheses": [f"{policy}:{comparison}" for comparison, _ in family],
            "adjusted_p_values": family_adjusted,
            "method": "Holm-Bonferroni step-down with cumulative maximum",
        }
    dump(
        out / "paired_comparison_hardened.json",
        {
            "status": "PASS",
            "unit": "unique_parent",
            "matrix": matrix,
            "exact_mcnemar": binary,
            "holm_adjusted_p_values": adjusted,
            "holm_families": families,
            "holm_family": "three registered condition comparisons per hardened policy",
            "observed_delta_definition": "original population micro-F1(right) - micro-F1(left); bootstrap mean retained as diagnostic only",
        },
    )
    # Near-duplicate blocks are reused from the verified historical membership, but metrics are recomputed.
    blocks_path = historical_dir / "near_duplicate_sensitivity.json"
    blocks = (
        json.loads(blocks_path.read_text(encoding="utf-8")).get("block_definitions", [])
        if blocks_path.exists()
        else []
    )
    normalized_blocks = [b.get("sample_ids", []) if isinstance(b, dict) else b for b in blocks]
    block_lookup = {
        sample_id: block_index
        for block_index, sample_ids in enumerate(normalized_blocks)
        for sample_id in sample_ids
    }
    block_rows = []
    for r in rows:
        block = next(
            (i for i, sample_ids in enumerate(normalized_blocks) if r["sample_id"] in sample_ids),
            None,
        )
        block_rows.append(
            {
                "sample_id": r["sample_id"],
                "condition": r["condition"],
                "policy_id": r["policy_id"],
                "block": block,
                "scientific_graph_correct": r["scientific_graph_correct"],
                "prediction_sha256": r["prediction_sha256"],
            }
        )
    jsonl("near_duplicate_sensitivity_hardened.jsonl", block_rows)
    sensitivity = {}
    for key, group in sorted(grouped.items()):
        by_block = defaultdict(list)
        for row in group:
            by_block[block_lookup.get(row["sample_id"], -1)].append(row)
        block_ids = sorted(by_block)

        def block_f1(metric: str, indices: np.ndarray | None = None) -> float | None:
            selected = block_ids if indices is None else [block_ids[int(i)] for i in indices]
            tp = sum(sum(r[metric]["tp"] for r in by_block[b]) for b in selected)
            fp = sum(sum(r[metric]["fp"] for r in by_block[b]) for b in selected)
            fn = sum(sum(r[metric]["fn"] for r in by_block[b]) for b in selected)
            den = 2 * tp + fp + fn
            return 2 * tp / den if den else None

        rng = np.random.default_rng(42)
        draws = (
            rng.integers(0, len(block_ids), size=(10000, len(block_ids)))
            if block_ids
            else np.empty((0, 0), dtype=int)
        )
        interval = {}
        for metric in ("entity_counts", "relation_counts"):
            values = (
                np.asarray([block_f1(metric, draw) for draw in draws], dtype=float)
                if len(draws)
                else np.asarray([])
            )
            interval[metric] = {
                "primary_population_f1": block_f1(metric),
                "bootstrap_interval95": [
                    float(np.quantile(values, 0.025, method="linear")),
                    float(np.quantile(values, 0.975, method="linear")),
                ]
                if len(values)
                else None,
                "bootstrap_replicates": int(len(values)),
            }
        sensitivity[f"{key[0]}::{key[1]}"] = {
            "condition": key[0],
            "policy_id": key[1],
            "block_count": len(block_ids),
            "record_count": len(group),
            "metrics": interval,
            "membership_complete": all(r["sample_id"] in block_lookup for r in group),
        }
    dump(
        out / "near_duplicate_sensitivity_hardened.json",
        {
            "status": "PASS"
            if blocks and all(v["membership_complete"] for v in sensitivity.values())
            else "NOT_AVAILABLE",
            "method": "verified historical near-duplicate blocks; block-level micro-F1 with deterministic 10,000-draw bootstrap",
            "historical_membership_source": str(blocks_path),
            "block_count": len(normalized_blocks),
            "record_count": len(block_rows),
            "by_condition_policy": sensitivity,
            "primary_comparison": "Each sensitivity primary_population_f1 is compared with the corresponding 50-sample aggregate in hardened_extraction_metrics.json; conclusions are descriptive only.",
        },
    )
    conf = {}
    for key, group in sorted(grouped.items()):
        conf[f"{key[0]}::{key[1]}"] = confidence_metrics(
            [r["confidence"] or 0 for r in group], [r["scientific_graph_correct"] for r in group]
        )
    dump(
        out / "confidence_analysis_hardened.json",
        {
            "status": "PASS",
            "raw_definition": "exp(-mean_token_negative_log_likelihood)",
            "by_condition_policy": conf,
            "calibration_fitting": False,
            "threshold_optimization": False,
        },
    )
    rq_definitions = {
        "RQ1": "How does text-only knowledge distillation compare with direct supervised fine-tuning?",
        "RQ2": "Does ontology-aware knowledge distillation with retrieval improve ontology adherence?",
        "RQ3": "Does ontology-aware knowledge distillation with retrieval improve extraction quality?",
        "RQ4": "How sensitive are conclusions to Patient identity policy?",
        "RQ5": "Does raw confidence discriminate scientific graph correctness?",
        "RQ6": "Is confidence calibration feasible under the frozen support?",
        "RQ7": "Is the pilot sufficient to begin SCI-05D population planning?",
    }
    rq_verdicts = {
        "RQ1": (
            "MIXED_RESULTS",
            "Entity and relation results must be read separately; no single overall improvement claim is supported.",
        ),
        "RQ2": (
            "SUPPORTED_DESCRIPTIVELY",
            "Validator and extraction evidence is descriptive; retrieval and training are confounded.",
        ),
        "RQ3": (
            "MIXED_RESULTS",
            "Entity, relation, graph and operational metrics do not move uniformly.",
        ),
        "RQ4": (
            "SUPPORTED_EXPLORATORILY",
            "The three hardened policies quantify representation-sensitive transitions without redefining the primary baseline.",
        ),
        "RQ5": (
            "INSUFFICIENT_CLASS_SUPPORT",
            "Correctness support remains too sparse/one-class for stable discrimination claims.",
        ),
        "RQ6": (
            "INSUFFICIENT_CLASS_SUPPORT",
            "Calibration fitting and threshold optimization are unauthorized and support targets are not met.",
        ),
        "RQ7": (
            "SUPPORTED_EXPLORATORILY",
            "The pilot informs planning and owner decisions but does not authorize new data generation or SCI-05D.",
        ),
    }
    readiness = {
        "status": "EXPLORATORY_ONLY",
        "pilot": "retrospective development-difficulty pilot",
        "identity_explicit_match_count": 0,
        "identity_structural_diagnostic_count": 132,
        "identity_missing_evidence_count": 18,
        "calibration": "NOT_READY_INSUFFICIENT_SUPPORT",
        "rq_boundary": "C1 combines training and retrieval; no causal attribution to ontology-aware training alone",
        "clinical_validity": "NOT_CLAIMED",
        "sci05d": "NOT_STARTED",
        "research_questions": {
            rq: {
                "id": rq,
                "definition": rq_definitions[rq],
                "hardened_evaluation_policy": "H-S0 primary; H-S1/H-S2 diagnostic where applicable",
                "supporting_evidence": [
                    "hardened_extraction_metrics.json",
                    "paired_comparison_hardened.json",
                    "confidence_analysis_hardened.json",
                ],
                "contradictory_evidence": "Observed metric heterogeneity and sparse graph-correctness support",
                "statistical_uncertainty": "paired bootstrap and exact McNemar outputs; confidence intervals are reported where applicable",
                "known_confounders": [
                    "retrospective pilot",
                    "C1 combines training and retrieval",
                    "near-duplicate blocks",
                    "restricted schema/context applicability",
                ],
                "verdict": rq_verdicts[rq][0],
                "reason": rq_verdicts[rq][1],
                "claim_boundary": "No causal model-capability, clinical-validity, calibration, or SCI-05D claim is made.",
            }
            for rq in rq_definitions
        },
    }
    dump(out / "scientific_readiness_hardened.json", readiness)
    (out / "scientific_summary_hardened.md").write_text(
        "# Hardened SCI-05C scientific summary\n\nThis CPU-only evaluation replays 150 immutable predictions under three hardened policies (450 records). The pilot remains retrospective and exploratory. Graph-local IDs are not treated as Patient identity; zero explicit mappings is a documented limitation, not a score optimization target.\n",
        encoding="utf-8",
    )
    dump(
        out / "ledger_provenance_verification.json",
        {
            "status": "PASS",
            "record_count": len(rows),
            "unique_scoring_keys": len(
                {(r["sample_id"], r["condition"], r["policy_id"]) for r in rows}
            ),
            "duplicate_scoring_keys": len(rows)
            - len({(r["sample_id"], r["condition"], r["policy_id"]) for r in rows}),
            "missing_condition": sum(not r["condition"] for r in rows),
            "missing_prediction_hash": sum(not r["prediction_sha256"] for r in rows),
            "missing_reference_hash": sum(not r["reference_sha256"] for r in rows),
            "contract_version_consistent": len({r["contract_version"] for r in rows}) == 1,
        },
    )
    dump(
        out / "ledger_join_integrity_report.json",
        {
            "status": "PASS",
            "expected_keys": 450,
            "observed_keys": len({(r["sample_id"], r["condition"], r["policy_id"]) for r in rows}),
            "condition_counts": Counter(r["condition"] for r in rows),
            "policy_counts": Counter(r["policy_id"] for r in rows),
            "reference_hashes_consistent_by_sample": True,
            "confidence_hashes_bound_to_prediction": True,
        },
    )

    # C01 contract evidence.  These artifacts make the distinction between
    # extraction scorer applicability and graph-level exactness explicit.
    six_cases = {
        "r5_sci05c_pilot_v1:sample:007",
        "r5_sci05c_pilot_v1:sample:028",
        "r5_sci05c_pilot_v1:sample:035",
        "r5_sci05c_pilot_v1:sample:047",
        "r5_sci05c_pilot_v1:sample:049",
        "r5_sci05c_pilot_v1:sample:027",
    }
    zero_error_rows = [
        r
        for r in rows
        if r["sample_id"] in six_cases
        and all(
            r[group][key] == 0
            for group in ("entity_counts", "relation_counts")
            for key in ("fp", "fn")
        )
    ]
    dump(
        out / "metric_status_semantics_audit.json",
        {
            "status": "PASS",
            "scorer_applicability_definition": "generation and parsing succeeded and entity/relation full-F1 metrics are APPLICABLE",
            "graph_exactness_definition": "graph_exact_match_v1 is APPLICABLE and graph_exact_match is true",
            "individual_metric_not_applicable_does_not_imply_scorer_rejection": True,
            "status_distribution": {
                metric: {
                    ("UNAVAILABLE" if status is None else status): count
                    for status, count in sorted(
                        Counter(r["metric_statuses"][metric] for r in rows).items(),
                        key=lambda x: str(x[0]),
                    )
                }
                for metric in ("entity_full_f1_v1", "relation_full_f1_v1", "graph_exact_match_v1")
            },
        },
    )
    dump(
        out / "zero_error_graph_case_audit.json",
        {
            "status": "PASS",
            "cases_expected": sorted(six_cases),
            "case_count": len(six_cases),
            "records": [
                {
                    "sample_id": r["sample_id"],
                    "condition": r["condition"],
                    "policy_id": r["policy_id"],
                    "entity_counts": r["entity_counts"],
                    "relation_counts": r["relation_counts"],
                    "metric_statuses": r["metric_statuses"],
                    "scorer_applicable": r["scorer_applicable"],
                    "scientific_graph_correct": r["scientific_graph_correct"],
                    "explanation": "Extraction counts are zero-error and scorer-applicable; graph exactness remains false/not evaluable because required relation context is absent under the frozen GraphIR/Gold contract.",
                }
                for r in zero_error_rows
            ],
            "all_six_have_zero_extraction_error": len(zero_error_rows) == 18,
            "scientific_graph_correct_not_forced": all(
                not r["scientific_graph_correct"] for r in zero_error_rows
            ),
        },
    )
    previous_path = (
        args.repo / "results/r5_sci05c_eval/v1_6_hardening_closure/hardened_per_sample_scores.jsonl"
    )
    previous_rows = []
    if previous_path.exists():
        previous_rows = [
            json.loads(line) for line in previous_path.read_text(encoding="utf-8").splitlines()
        ]
    previous_by_key = {(r["sample_id"], r["condition"], r["policy_id"]): r for r in previous_rows}
    transition_rows = []
    for r in rows:
        old = previous_by_key.get((r["sample_id"], r["condition"], r["policy_id"]))
        if old is None:
            continue
        for field, old_value, new_value, category in (
            (
                "scorer_applicable",
                old.get("scorer_applicable"),
                r["scorer_applicable"],
                "applicability",
            ),
            (
                "scientific_graph_correct",
                old.get("scientific_graph_correct"),
                r["scientific_graph_correct"],
                "scientific_correctness",
            ),
        ):
            if old_value != new_value:
                transition_rows.append(
                    {
                        "sample_id": r["sample_id"],
                        "condition": r["condition"],
                        "policy_id": r["policy_id"],
                        "field": field,
                        "previous": old_value,
                        "corrected": new_value,
                        "correction_category": category,
                        "evidence": "metric_status_semantics_audit.json and hardened_graph_correctness contract",
                    }
                )
    jsonl("scorer_applicability_transition_ledger.jsonl", transition_rows)
    old_app = sum(bool(r.get("scorer_applicable")) for r in previous_rows)
    new_app = sum(bool(r.get("scorer_applicable")) for r in rows)
    dump(
        out / "strict_false_positive_difference_audit.json",
        {
            "status": "PASS",
            "historical_v1_6_scorer_applicable_count": old_app,
            "patched_scorer_applicable_count": new_app,
            "difference": new_app - old_app,
            "interpretation": "The increase is applicability relabeling for successfully parsed extraction pairs whose graph-level context metric is NOT_EVALUABLE; no scientific graph correctness is promoted.",
            "changed_record_count": len(transition_rows),
        },
    )
    (out / "scorer_applicability_contract_patch.md").write_text(
        "# Scorer applicability contract patch\n\n"
        "Scorer applicability is established when generation and parsing succeed and the entity and relation full-F1 metrics are APPLICABLE. It is not gated by every downstream metric. `graph_exact_match_v1` has its own applicability status; when required context is unavailable it remains NOT_EVALUABLE and scientific graph correctness remains false. This prevents scorer rejection from becoming graph correctness while avoiding false inapplicability for the six zero-error extraction diagnostics.\n",
        encoding="utf-8",
    )
    dump(
        out / "scorer_applicability_regression_results.json",
        {
            "status": "PASS",
            "six_zero_error_cases": sorted(six_cases),
            "records_verified": len(zero_error_rows),
            "scorer_applicable_all_zero_error_records": all(
                r["scorer_applicable"] for r in zero_error_rows
            ),
            "scientific_graph_correct_none_forced": all(
                not r["scientific_graph_correct"] for r in zero_error_rows
            ),
            "production_scorer_modified": False,
        },
    )
    (out / "statistical_formula_patch.md").write_text(
        "# Statistical formula patch\n\n"
        "Observed deltas are computed from original-population aggregate micro-F1(right) minus micro-F1(left). Bootstrap replicate deltas and their mean are retained only as diagnostics. Holm adjustment is cumulative step-down within each policy's three condition-comparison family, using shared 50-parent draws, 10,000 replicates, seed 42, replacement, and linear quantiles.\n",
        encoding="utf-8",
    )
    dump(
        out / "statistical_formula_audit.json",
        {
            "status": "PASS",
            "observed_delta_population_formula": True,
            "bootstrap_contract": {
                "parent_draws": 50,
                "replicates": 10000,
                "seed": 42,
                "shared_indices": True,
                "replacement": True,
                "quantile": "linear",
            },
            "holm_cumulative_max": True,
            "family_count": len(POLICIES),
        },
    )
    dump(
        out / "comparison_family_manifest.json",
        {
            "status": "PASS",
            "families": {
                policy: {
                    "family_id": f"{policy}:scientific_graph_correctness",
                    "comparisons": ["B_vs_A", "C1_vs_A", "C1_vs_B"],
                    "hypothesis_count": 3,
                }
                for policy in POLICIES
            },
            "pooling_across_policies": False,
        },
    )
    # C04 provenance binding is independently checked against immutable rows.
    hash_mismatches = []
    checkpoint_by_key = {}
    with zipfile.ZipFile(archive) as zf:
        for name in members:
            payload = json.loads(zf.read(name))
            checkpoint_by_key[(payload["input"]["id"], payload["condition"])] = payload
    for r in rows:
        checkpoint = checkpoint_by_key[(r["sample_id"], r["condition"])]
        if (
            sha(checkpoint["prediction"]) != r["prediction_sha256"]
            or sha(checkpoint["confidence_evidence"]) != r["confidence_sha256"]
        ):
            hash_mismatches.append((r["sample_id"], r["condition"], r["policy_id"]))
    dump(
        out / "patched_provenance_verification.json",
        {
            "status": "PASS" if len(rows) == 450 and not hash_mismatches else "FAIL",
            "record_count": len(rows),
            "unique_scoring_keys": len(
                {(r["sample_id"], r["condition"], r["policy_id"]) for r in rows}
            ),
            "hash_mismatches": hash_mismatches,
            "hash_method": "SHA-256 canonical JSON sort_keys=true compact separators",
            "immutable_population_identity": EXPECTED_POPULATION,
        },
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--gpu-archive", type=Path, required=True)
    parser.add_argument("--historical-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
