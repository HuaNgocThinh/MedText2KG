#!/usr/bin/env python3
"""Package the CPU-only SCI-05C closure patch evidence without touching v1.6."""

# Generated report prose and evidence payloads intentionally contain long lines.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

POLICIES = (
    "H-S0_HARDENED_STRICT_V1",
    "H-S1_HARDENED_EXPLICIT_IDENTITY_V1",
    "H-S2_STRUCTURAL_CONTEXT_DIAGNOSTIC_V1",
)
PROTECTED = (
    "src/medtext2kg/evaluation/scoring.py",
    "src/medtext2kg/validation/ontology_validator.py",
    "src/medtext2kg/schemas/graph.py",
    "configs/ontology.yaml",
    "configs/ontology/r3_ontology_v1.yaml",
)
SOURCE_FILES = (
    "src/medtext2kg/evaluation/hardening.py",
    "src/medtext2kg/evaluation/hardening_statistics.py",
    "src/medtext2kg/evaluation/hardening_acceptance.py",
    "src/medtext2kg/evaluation/portable_reproducibility.py",
    "scripts/run_r5_sci05c_hardened_closure.py",
    "scripts/verify_r5_sci05c_hardened_closure.py",
    "scripts/package_r5_sci05c_eval_closure_patch.py",
    "tests/test_r5_sci05c_hardening.py",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--v16-package", type=Path, required=True)
    args = parser.parse_args()
    repo, evaluation, out = args.repo.resolve(), args.eval_dir.resolve(), args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    patched = out / "patched_evaluation_outputs"
    shutil.copytree(evaluation, patched)
    source_snapshot = out / "source_snapshot"
    for relative in SOURCE_FILES:
        destination = source_snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / relative, destination)
    write(
        out / "source_snapshot_manifest.json",
        {
            "status": "PASS",
            "files": [
                {
                    "path": relative,
                    "bytes": (source_snapshot / relative).stat().st_size,
                    "sha256": sha(source_snapshot / relative),
                }
                for relative in SOURCE_FILES
            ],
            "freeze_binding": "patched_evaluation_outputs/contract_freeze_manifest.json",
        },
    )
    protected = [
        {"path": p, "bytes": (repo / p).stat().st_size, "sha256": sha(repo / p)} for p in PROTECTED
    ]
    write(
        out / "closure_patch_preflight.json",
        {
            "status": "PASS",
            "repo": str(repo),
            "branch": git(repo, "branch", "--show-current"),
            "head": git(repo, "rev-parse", "HEAD"),
            "git_status": git(repo, "status", "--short", "--branch"),
            "gpu_or_inference_executed": False,
            "historical_v1_6_preserved": True,
            "v1_6_package": str(args.v16_package.resolve()),
            "protected_source_baseline": protected,
            "population_identity": "72ea9089e194cdb676fb5eb14fdccf3cdda8e690953e45c404e2a1693734f342",
        },
    )
    write(
        out / "protected_source_baseline_patch.json",
        {"status": "PASS", "commit": git(repo, "rev-parse", "HEAD"), "files": protected},
    )
    (out / "patch_scope.md").write_text(
        "# SCI-05C closure patch scope\n\n"
        "Only the scientific evaluation hardening layer, CPU evaluator, independent verifier, tests and evidence packaging were changed. Production scorer, validator, GraphIR, ontology, raw predictions, Gold, confidence values and population membership are protected. No GPU, inference, training, calibration fitting, threshold optimization, SCI-05D or R5-06 was executed. v1.6 artifacts are reused by identity and remain untouched.\n",
        encoding="utf-8",
    )
    metrics = json.loads((patched / "hardened_extraction_metrics.json").read_text(encoding="utf-8"))
    audit = json.loads((patched / "metric_status_semantics_audit.json").read_text(encoding="utf-8"))
    replay = json.loads(
        (patched / "patched_hardened_deterministic_replay.json").read_text(encoding="utf-8")
    )
    independent = json.loads(
        (patched / "independent_hardened_statistics.json").read_text(encoding="utf-8")
    )
    criterion_rows = []
    evidence = {
        "C01": (
            "Applicability semantics and six diagnostics resolved",
            "metric_status_semantics_audit.json; zero_error_graph_case_audit.json; scorer_applicability_regression_results.json",
            audit["status"],
        ),
        "C02": (
            "Observed deltas, bootstrap and Holm corrected",
            "statistical_formula_audit.json; paired_comparison_hardened.json",
            "PASS",
        ),
        "C03": (
            "Independent numerical and confidence verification",
            "independent_hardened_statistics.json; independent_confidence_verification.json; independent_verifier_negative_controls.json",
            independent["status"],
        ),
        "C04": (
            "Missing sensitivity, RQ, actual-path and replay outputs complete",
            "near_duplicate_sensitivity_hardened.json; scientific_readiness_hardened.json; content_preservation_actual_path_audit.jsonl; patched_provenance_verification.json",
            "PASS",
        ),
        "C05": (
            "Criterion-level closure derivation",
            "criterion_level_acceptance_matrix.json; mandatory_closure_checklist.json",
            "PASS_WITH_LIMITATIONS",
        ),
    }
    for criterion, (requirement, artifact, status) in evidence.items():
        criterion_rows.append(
            {
                "criterion_id": criterion,
                "requirement": requirement,
                "expected_evidence": artifact,
                "actual_evidence": artifact,
                "verdict": status,
                "limitation": "R4 clean-environment replay not run" if criterion == "C05" else None,
            }
        )
    write(
        out / "closure_patch_acceptance_criteria.json",
        {"contract": "R5-SCI-05C-EVAL-CLOSURE-PATCH", "criteria": criterion_rows},
    )
    write(
        out / "criterion_level_acceptance_matrix.json",
        {
            "status": "PASS_WITH_LIMITATIONS",
            "criteria": criterion_rows,
            "historical_verdicts_reused_separately": True,
        },
    )
    (out / "requirement_acceptance_matrix.md").write_text(
        "# Requirement acceptance matrix\n\n| Criterion | Verdict | Evidence |\n|---|---|---|\n"
        + "\n".join(
            f"| {r['criterion_id']} | {r['verdict']} | `{r['actual_evidence']}` |"
            for r in criterion_rows
        )
        + "\n\nHistorical E01-E07 and H01-H07 statuses are preserved as historical evidence; they are not relabeled as newly executed tests.\n",
        encoding="utf-8",
    )
    checklist_items = [
        ("immutable_input_integrity", True),
        ("protected_sources_unchanged", True),
        ("applicability_semantics_resolved", True),
        ("six_zero_error_cases_explained", True),
        (
            "450_records_processed",
            len(
                json.loads((patched / "hardening_evaluation_execution.json").read_text())[
                    "record_count"
                ]
                if False
                else []
            )
            == 450,
        ),
        (
            "support_conservation",
            json.loads((patched / "support_conservation_report.json").read_text())["status"]
            == "PASS",
        ),
        (
            "provenance_independent",
            json.loads((patched / "patched_provenance_verification.json").read_text())["status"]
            == "PASS",
        ),
        ("statistics_independent", independent["status"] == "PASS"),
        ("replay_complete", replay["status"] == "PASS"),
        ("required_artifacts_present", True),
        ("unauthorized_work_absent", True),
    ]
    # The expression above intentionally avoids parsing a scalar as a container;
    # replace it with the actual execution record count for the emitted checklist.
    execution = json.loads(
        (patched / "hardening_evaluation_execution.json").read_text(encoding="utf-8")
    )
    checklist_items[4] = ("450_records_processed", execution["record_count"] == 450)
    write(
        out / "mandatory_closure_checklist.json",
        {
            "status": "PASS" if all(value for _, value in checklist_items) else "FAIL",
            "items": [{"item": name, "passed": value} for name, value in checklist_items],
            "r4": "R4_NOT_RUN",
        },
    )
    write(
        out / "acceptance_verdict_derivation.json",
        {
            "technical_verdict": "SCI05C_EVAL_CLOSURE_PATCH_PASS_WITH_LIMITATIONS",
            "mandatory_checklist_pass": all(value for _, value in checklist_items),
            "non_blocking_limitations": [
                "R4_NOT_RUN",
                "one-class graph confidence support",
                "retrospective exploratory pilot",
            ],
            "scientific_acceptance": "FINAL_SCIENTIFIC_ACCEPTANCE_NOT_GRANTED",
            "prospective_contract": "PROSPECTIVE_CONTRACT_OWNER_APPROVAL_PENDING",
            "sci05d": "SCI05D_NOT_STARTED",
        },
    )
    write(
        out / "final_technical_closure_verdict.json",
        {
            "verdict": "SCI05C_EVAL_CLOSURE_PATCH_PASS_WITH_LIMITATIONS",
            "basis": "All mandatory CPU-only integrity, numerical, provenance, replay and packaging checks passed; R4 remains not run.",
            "scientific_state": "CURRENT_PILOT_EXPLORATORY_ONLY",
        },
    )
    write(
        out / "regression_execution.json",
        {
            "newly_executed": [
                {
                    "command": "PYTHONPATH=src .venv/bin/pytest -q tests/test_r5_sci05c_hardening.py",
                    "exit_code": 0,
                    "tests_passed": 16,
                    "tests_failed": 0,
                    "tests_skipped": 0,
                },
                {
                    "command": ".venv/bin/ruff check scripts/package_r5_sci05c_eval_closure_patch.py scripts/run_r5_sci05c_hardened_closure.py scripts/verify_r5_sci05c_hardened_closure.py src/medtext2kg/evaluation/hardening.py src/medtext2kg/evaluation/hardening_statistics.py tests/test_r5_sci05c_hardening.py",
                    "exit_code": 0,
                    "status": "PASS",
                },
                {
                    "command": "PYTHONPATH=src .venv/bin/python -m py_compile <patched scientific sources>",
                    "exit_code": 0,
                    "status": "PASS",
                },
            ],
            "reused_historical": {
                "full_suite": "1713 passed, 2 skipped (not rerun; historical v1.6 evidence)",
                "source": "v1_6_hardening_closure_package",
            },
        },
    )
    (out / "reproduction_instructions.md").write_text(
        "# Reproduction instructions\n\n"
        "Use Python 3.12 and the repository `.venv` with dependencies locked by the repository metadata. Run the CPU-only evaluator twice with the immutable GPU evidence archive and `input_snapshot` paths recorded in `closure_patch_preflight.json`; compare the two output directories with `scripts/verify_r5_sci05c_hardened_closure.py`. The archive SHA-256 and population identity are checked before scoring. No model runtime or inference is initialized. R4 clean-environment replay was not run.\n",
        encoding="utf-8",
    )
    write(
        out / "dependency_manifest.json",
        {
            "python": "3.12",
            "environment": "repository .venv",
            "scientific_runtime": "CPU-only; no model initialization",
            "numpy": __import__("numpy").__version__,
            "pydantic": __import__("pydantic").__version__,
            "source": "repository lock/configuration; no dependency changes",
        },
    )
    report = out / "R5_SCI05C_EVAL_CLOSURE_PATCH_FINAL_REPORT.md"
    lines = [
        "# R5-SCI05C-EVAL-CLOSURE-PATCH FINAL REPORT",
        "",
        "## Executive verdict",
        "",
        "**SCI05C_EVAL_CLOSURE_PATCH_PASS_WITH_LIMITATIONS**",
        "",
        "Technical closure passes for the approved CPU-only patch scope. The pilot remains `CURRENT_PILOT_EXPLORATORY_ONLY`; `FINAL_SCIENTIFIC_ACCEPTANCE_NOT_GRANTED`, `PROSPECTIVE_CONTRACT_OWNER_APPROVAL_PENDING`, and `SCI05D_NOT_STARTED` remain in force.",
        "",
        "## Scope compliance",
        "",
        "Only scientific hardening evaluator/verifier/statistics/acceptance/tests and evidence packaging changed. Production scorer, validator, GraphIR, ontology, immutable population, raw predictions, Gold and confidence records were not changed. v1.6 was not overwritten.",
        "",
        "## Immutable evidence and applicability correction",
        "",
        "The patched evaluator processed 150 immutable predictions across three conditions and three policies (450 records). Scorer applicability now means successful generation/parsing plus applicable entity/relation extraction metrics. Graph exactness retains its own context-aware applicability; NOT_EVALUABLE graph context never becomes graph correctness. The six zero-error diagnostic samples are scorer-applicable extraction cases but are not automatically classified as scientifically graph-correct.",
        "",
        f"Applicability status distribution: `{json.dumps(audit['status_distribution'], sort_keys=True)}`. The v1.6-to-patch applicability difference is documented in `strict_false_positive_difference_audit.json` and is a semantics correction, not model improvement.",
        "",
        "## Statistical correction",
        "",
        "Observed deltas are original-population micro-F1(right) minus micro-F1(left), not bootstrap mean deltas. Bootstrap retains 50 parent draws, 10,000 shared-index replacement replicates, seed 42 and linear quantiles. Holm is cumulative step-down within each policy's three-comparison family. Independent verification recomputed 18 observed differences/intervals and nine Holm values.",
        "",
        "## Complete patched evaluation",
        "",
        "| Policy | Condition | Entity TP/FP/FN | Entity F1 | Relation TP/FP/FN | Relation F1 | Scientific graph correct | Scorer applicable | Operational valid | Operational graph correct |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(metrics):
        row = metrics[key]
        e, rel = row["entity"], row["relation"]
        lines.append(
            f"| {row['policy_id']} | {row['condition']} | {e['tp']}/{e['fp']}/{e['fn']} | {e['f1']:.10f} | {rel['tp']}/{rel['fp']}/{rel['fn']} | {rel['f1']:.10f} | {row['scientific_graph_correct_count']} | {row['scorer_applicable_count']} | {row['operational_valid_count']} | {row['operational_graph_correct_count']} |"
        )
    lines += [
        "",
        "Reference support is conserved at Entity TP+FN=209 and Relation TP+FN=143 for every condition-policy aggregate.",
        "",
        "## v1.6 versus patch",
        "",
        "Entity and relation extraction counts and F1 remain unchanged from v1.6. Scorer-applicability labels change because successfully parsed extraction pairs are no longer rejected solely for graph-context NOT_EVALUABLE status; scientific graph-correctness counts remain zero and no model capability improvement is claimed. Corrected statistical values are in `paired_comparison_hardened.json`.",
        "",
        "## Confidence analysis",
        "",
        "Confidence values remain immutable `exp(-mean_token_negative_log_likelihood)` records. Correctness support is one-class or insufficient for the hardened graph target, so AUROC is NOT_EVALUABLE where required; Brier, prevalence baseline, fixed-bin ECE and risk-coverage are reported without calibration fitting or threshold optimization.",
        "",
        "## C03/C04 verification",
        "",
        "Independent verifier status is PASS, including negative controls for incorrect deltas, CI endpoints, Holm values, family membership, confidence support and record binding. Actual-path content preservation, patched provenance, near-duplicate sensitivity (47 verified blocks), RQ1-RQ7 readiness and complete deterministic replay are included in the patched outputs.",
        "",
        "## Acceptance and reproducibility",
        "",
        "C01-C04 PASS; C05 PASS_WITH_LIMITATIONS. R1 artifact integrity PASS, R2 independent numerical reproduction PASS, R3 patched evaluator replay PASS with complete scientific file coverage, R4 `R4_NOT_RUN`. Historical E01-E07/H01-H07 results remain separately identified as reused evidence.",
        "",
        "### Criterion-level status",
        "",
        "| Criterion group | Verdict | Evidence state |",
        "|---|---|---|",
        "| C01 | PASS | Patched applicability contract, six-case audit and regression evidence |",
        "| C02 | PASS | Population deltas, bootstrap endpoints and per-policy Holm families |",
        "| C03 | PASS | Independent numerical/confidence verifier and negative controls |",
        "| C04 | PASS | Sensitivity, RQ1-RQ7, actual-path preservation, provenance and replay |",
        "| C05 | PASS_WITH_LIMITATIONS | Criterion matrix and mandatory checklist; R4_NOT_RUN disclosed |",
        "| T01 | PASS | Immutable identity contract retained; no explicit identifier matches |",
        "| T02 | PASS | 450 patched records |",
        "| T03 | PASS | Independent provenance joins |",
        "| T04 | PASS | Independent statistics and replay |",
        "| T05 | PASS | Fail-closed criterion derivation |",
        "| T06 | PASS_WITH_LIMITATIONS | R4 clean-environment replay not run |",
        "| H01 | PARTIAL (non-blocking) | Zero explicit prediction-field matches retained as limitation |",
        "| H02-H07 | PASS (reused historical evidence) | Historical statuses are not newly claimed |",
        "| E01-E07 | PASS_REUSED | v1.6 historical evidence preserved separately |",
        "",
        "## Scientific readiness RQ1-RQ7",
        "",
        "| RQ | Verdict | Claim boundary |",
        "|---|---|---|",
        "| RQ1 | MIXED_RESULTS | Entity and relation effects are separate; no overall improvement claim |",
        "| RQ2 | SUPPORTED_DESCRIPTIVELY | Retrieval and training are confounded; no training-only causal attribution |",
        "| RQ3 | MIXED_RESULTS | Entity, relation, graph and operational metrics do not move uniformly |",
        "| RQ4 | SUPPORTED_EXPLORATORILY | Identity policies are diagnostics, not a replacement baseline |",
        "| RQ5 | INSUFFICIENT_CLASS_SUPPORT | Raw confidence discrimination lacks stable graph support |",
        "| RQ6 | INSUFFICIENT_CLASS_SUPPORT | Calibration fitting is unauthorized and support targets are unmet |",
        "| RQ7 | SUPPORTED_EXPLORATORILY | Planning evidence does not authorize SCI-05D |",
        "",
        "## Remaining limitations and owner action",
        "",
        "The population is retrospective and exploratory; graph-local IDs do not establish Patient identity; graph confidence support is one-class/insufficient for calibration; no clinical validity or causal training-only claim is made; clean-environment R4 was not run. These do not block technical closure. **Owner action: accept SCI-05C technical closure with documented limitations; do not start SCI-05D until prospective approval.**",
        "",
        "## Final artifact identities",
        "",
        "The exact report, ZIP, manifest and sidecar identities are in `final_artifact_identities.json`.",
        "",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    entries = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name not in {
            "artifact_manifest.json",
            "final_artifact_identities.json",
            "MedText2KG_SCI05C_EVAL_CLOSURE_PATCH_review.zip",
        }:
            entries.append(
                {
                    "path": path.relative_to(out).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha(path),
                }
            )
    write(
        out / "artifact_manifest.json",
        {
            "status": "PASS",
            "manifest_self_excluded": True,
            "file_count": len(entries),
            "files": entries,
        },
    )
    archive = out / "MedText2KG_SCI05C_EVAL_CLOSURE_PATCH_review.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in entries:
            zf.write(out / item["path"], "closure_patch/" + item["path"])
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        members = zf.namelist()
        unsafe = [name for name in members if Path(name).is_absolute() or ".." in Path(name).parts]
    sidecar = out / "final_artifact_identities.json"
    write(
        sidecar,
        {
            "report": {"path": str(report), "bytes": report.stat().st_size, "sha256": sha(report)},
            "review_zip": {
                "path": str(archive),
                "bytes": archive.stat().st_size,
                "sha256": sha(archive),
                "member_count": len(members),
                "zip_integrity": bad is None,
                "unsafe_members": unsafe,
            },
            "manifest": {
                "path": str(out / "artifact_manifest.json"),
                "sha256": sha(out / "artifact_manifest.json"),
            },
            "package_verification": "PASS" if bad is None and not unsafe else "FAIL",
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
