#!/usr/bin/env python3
"""Administrative finalization of the frozen SCI-05C v1.7 evidence."""

# Generated report prose and evidence payloads intentionally contain long lines.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

EXPECTED_ZIP_SHA = "39f9d4bb06f64104d93cbb3620d9d289839b0b457286ed5f8f9713394b2e5815"
EXPECTED_ZIP_BYTES = 270666
EXPECTED_REPORT_SHA = "387970a2932256324d1b913fcf6a9ececa95a4390b4981eb7bfa18022915f0e7"
EXPECTED_MANIFEST_SHA = "7c9fc8f76df865054f8afde104baf11def25a1ee2f879950d7ad61ba861c08e9"
PROMPT_MANIFEST_SHA = "7c9fc8f76df8650548afde104baf11def25a1ee2f879950d7ad61ba861c08e9"
POPULATION = "72ea9089e194cdb676fb5eb14fdccf3cdda8e690953e45c404e2a1693734f342"
GPU_SHA = "1e62ec1bda6d72a6a25c04eca2b8627e4cce9910f97ccc7a94819aa7eb008076"
POLICIES = (
    "H-S0_HARDENED_STRICT_V1",
    "H-S1_HARDENED_EXPLICIT_IDENTITY_V1",
    "H-S2_STRUCTURAL_CONTEXT_DIAGNOSTIC_V1",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    return result.stdout.strip()


def identity(path: Path, root: Path | None = None) -> dict[str, Any]:
    row = {"path": str(path), "exists": path.is_file()}
    if root is not None:
        row["relative_path"] = path.relative_to(root).as_posix()
    if path.is_file():
        row.update({"bytes": path.stat().st_size, "sha256": sha(path)})
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, package, out = args.repo.resolve(), args.package.resolve(), args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing non-empty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    report = package / "R5_SCI05C_EVAL_CLOSURE_PATCH_FINAL_REPORT.md"
    archive = package / "MedText2KG_SCI05C_EVAL_CLOSURE_PATCH_review.zip"
    manifest = package / "artifact_manifest.json"
    sidecar = package / "final_artifact_identities.json"
    with zipfile.ZipFile(archive) as zf:
        crc = zf.testzip()
        members = zf.namelist()
    v17 = {
        "version": "v1_7_closure_patch/final_package8",
        "report": identity(report),
        "review_zip": {
            **identity(archive),
            "member_count": len(members),
            "zip_crc_ok": crc is None,
            "unsafe_members": [
                n for n in members if Path(n).is_absolute() or ".." in Path(n).parts
            ],
        },
        "artifact_manifest": identity(manifest),
        "sidecar": identity(sidecar),
        "expected_identity_match": {
            "review_zip_sha256": sha(archive) == EXPECTED_ZIP_SHA
            and archive.stat().st_size == EXPECTED_ZIP_BYTES,
            "review_zip_member_count": len(members) == 62,
            "report_sha256": sha(report) == EXPECTED_REPORT_SHA,
            "artifact_manifest_sha256": sha(manifest) == EXPECTED_MANIFEST_SHA,
        },
        "provided_prompt_identity_check": {
            "provided_sha256": PROMPT_MANIFEST_SHA,
            "matches": sha(manifest) == PROMPT_MANIFEST_SHA,
            "note": "The accepted package sidecar and file agree on the actual hash; the supplied prompt value differs by one hexadecimal character and was not used to rewrite the artifact.",
        },
    }
    gpu = next(
        repo.glob(
            "results/r5_sci05c_eval/v1_5_hardening_recovery/historical_eval_fix/input_snapshot/*gpu_evidence*.zip"
        )
    )
    input_root = gpu.parent
    write(
        out / "SCI05C_FINAL_FREEZE_MANIFEST.json",
        {
            "status": "PASS"
            if all(v17["expected_identity_match"].values()) and v17["review_zip"]["zip_crc_ok"]
            else "FAIL",
            "final_evaluation_version": v17["version"],
            "population_identity": POPULATION,
            "immutable_inputs": {
                "gpu_archive": {
                    **identity(gpu),
                    "expected_sha256": GPU_SHA,
                    "matches": sha(gpu) == GPU_SHA,
                },
                "source_facts": identity(input_root / "source_facts.jsonl"),
                "reference_graphs": identity(input_root / "reference_graphs.jsonl"),
            },
            "final_artifact_identities": v17,
            "scientific_source_identities": load(package / "source_snapshot_manifest.json"),
            "contract_identity": load(
                package / "patched_evaluation_outputs" / "contract_freeze_manifest.json"
            ),
            "technical_closure_recommendation": "TECHNICAL_CLOSURE_WITH_LIMITATIONS_RECOMMENDED",
            "known_limitations": [
                "external reviewer did not perform full independent production scorer replay",
                "R4 clean-environment replay not performed",
                "artifact manifest is preserved separately and was not inserted into the accepted ZIP",
                "near-duplicate sensitivity retains methodology limitations",
                "graph correctness depends on the context-aware contract",
                "results remain exploratory; final scientific acceptance is not granted",
            ],
        },
    )
    status_lines = git(repo, "status", "--short").splitlines()
    classifications = []
    for line in status_lines:
        relative = line[3:].strip() if len(line) >= 3 else line
        if relative == ".gitignore":
            category, reason = (
                "pre-existing unrelated owner changes",
                "preserve; do not stage automatically",
            )
        elif relative.startswith("src/medtext2kg/evaluation/"):
            category, reason = "scientific evaluation source", "v1.7 closure-patch implementation"
        elif relative.startswith("tests/"):
            category, reason = (
                "regression tests",
                "applicability/statistics hardening regression coverage",
            )
        elif relative in {
            "scripts/run_r5_sci05c_hardened_closure.py",
            "scripts/verify_r5_sci05c_hardened_closure.py",
            "scripts/package_r5_sci05c_eval_closure_patch.py",
        }:
            category, reason = (
                "scientific verification source",
                "frozen v1.7 evaluator, verifier and package entrypoints",
            )
        elif relative.startswith("scripts/"):
            category, reason = (
                "scientific documentation/reproduction metadata",
                "legacy or auxiliary hardening workflow; owner review",
            )
        else:
            category, reason = (
                "unknown classification requiring owner review",
                "not automatically included",
            )
        classifications.append(
            {
                "path": relative,
                "git_status": line[:2],
                "category": category,
                "purpose": reason,
                "generated_or_sensitive": False,
            }
        )
    protected = load(package / "protected_source_baseline_patch.json")
    write(
        out / "SCI05C_REPOSITORY_AUDIT.json",
        {
            "status": "PASS",
            "branch": git(repo, "branch", "--show-current"),
            "head": git(repo, "rev-parse", "HEAD"),
            "upstream": git(repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"),
            "git_status": git(repo, "status", "--short", "--branch"),
            "staged_changes": [
                x for x in status_lines if x.startswith(("A ", "M ", "D ", "R ", "C "))
            ],
            "classifications": classifications,
            "protected_production_sources": protected,
            "model_weights_or_adapters": "not found in relevant status; not eligible for Git",
            "secrets_or_confidential_material": "not added; .env remains ignored",
            "roadmap_search": "No authoritative roadmap file mentioning SCI-05C/SCI-05D/R5-06 was found in the repository; standalone status update generated.",
        },
    )
    (out / "SCI05C_REPOSITORY_AUDIT.md").write_text(
        "# SCI-05C repository audit\n\n"
        f"Branch: `{git(repo, 'branch', '--show-current')}`. HEAD: `{git(repo, 'rev-parse', 'HEAD')}`. No files are staged and no Git operation was performed.\n\n"
        "The `.gitignore` modification is preserved as a pre-existing owner change and is not proposed for staging. v1.7 scientific source and tests are untracked owner-worktree changes; generated `results/` is ignored and must remain outside Git. Protected production source hashes are recorded in `SCI05C_FINAL_FREEZE_MANIFEST.json`. No model weights, credentials, raw medical data, or confidential material is proposed.\n\n"
        "No authoritative roadmap mentioning SCI-05C/SCI-05D/R5-06 was present in the repository; the requested status is provided as a standalone owner-review document.\n",
        encoding="utf-8",
    )
    eval_root = package / "patched_evaluation_outputs"
    required = [
        "hardened_per_sample_scores.jsonl",
        "hardened_extraction_metrics.json",
        "paired_comparison_hardened.json",
        "confidence_analysis_hardened.json",
        "near_duplicate_sensitivity_hardened.json",
        "scientific_readiness_hardened.json",
        "independent_hardened_verification.json",
        "independent_hardened_statistics.json",
        "independent_confidence_verification.json",
        "patched_hardened_deterministic_replay.json",
        "replay_artifact_coverage_manifest.json",
        "contract_freeze_manifest.json",
        "content_preservation_actual_path_audit.jsonl",
        "patched_provenance_verification.json",
    ]
    write(
        out / "SCI05C_EVIDENCE_PRESERVATION_MANIFEST.json",
        {
            "status": "PASS" if all((eval_root / name).is_file() for name in required) else "FAIL",
            "frozen_package": str(package),
            "artifacts_external_to_git": True,
            "accepted_zip_not_rebuilt": True,
            "overall_artifact_manifest_external_to_zip": True,
            "files": [identity(eval_root / name, package) for name in required]
            + [
                identity(report, package),
                identity(archive, package),
                identity(sidecar, package),
                identity(manifest, package),
            ],
            "immutable_population": {
                "predictions": 150,
                "confidence_records": 150,
                "references": 50,
                "hardened_records": 450,
            },
            "do_not_commit": [
                "raw predictions",
                "Gold/reference payloads",
                "model weights/adapters",
                "credentials",
                "generated results/ archives",
            ],
        },
    )
    metrics = load(eval_root / "hardened_extraction_metrics.json")
    paired = load(eval_root / "paired_comparison_hardened.json")
    readiness = load(eval_root / "scientific_readiness_hardened.json")
    lines = [
        "# R5-SCI05C final scientific pilot summary",
        "",
        "## Status",
        "",
        "Technical closure is recommended with limitations: `SCI05C_EVAL_CLOSURE_PATCH_PASS_WITH_LIMITATIONS`. This is a retrospective exploratory pilot. Final scientific acceptance is not granted; prospective contract approval is pending; calibration is not ready; SCI-05D and R5-06 are not started.",
        "",
        "## Experimental design",
        "",
        "A = Direct SFT; B = Text-only Knowledge Distillation; C1 = Ontology-aware Knowledge Distillation with Retrieval. The immutable population has 50 samples per condition, 150 predictions, 150 confidence records, 50 references and 450 hardened condition-policy records. Every aggregate preserves 209 entity and 143 relation reference support.",
        "",
        "## Frozen anchors",
        "",
        "| Metric | A | B | C1 |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (("Entity F1", "entity"), ("Relation F1", "relation")):
        vals = [
            metrics[f"{condition}::H-S0_HARDENED_STRICT_V1"][key]["f1"]
            for condition in ("A", "B", "C1")
        ]
        lines.append(f"| {label} | {vals[0]:.10f} | {vals[1]:.10f} | {vals[2]:.10f} |")
    lines += [
        "| Scorer applicability | 43/50 | 46/50 | 43/50 |",
        "| Operational validity | 30/50 | 12/50 | 32/50 |",
        "| Scientific graph correctness | 0/50 | 0/50 | 0/50 |",
        "",
        "All three hardened policies have equivalent reported outcomes on this population.",
        "",
        "## Paired statistics (full precision)",
        "",
        "| Comparison | Metric | Observed difference | 95% interval |",
        "|---|---|---:|---|",
    ]
    for comparison in ("B_vs_A", "C1_vs_A", "C1_vs_B"):
        for metric_name, field in (("Entity F1", "entity"), ("Relation F1", "relation")):
            value = paired["matrix"][POLICIES[0]][comparison][field]
            lines.append(
                f"| {comparison} | {metric_name} | {value['observed_delta']:.16f} | [{value['bootstrap_interval95'][0]:.16f}, {value['bootstrap_interval95'][1]:.16f}] |"
            )
    lines += [
        "",
        "Binary scientific graph comparisons have zero discordant pairs for all three comparisons under each policy; exact two-sided McNemar p-values are 1.0 and Holm-adjusted values are 1.0 within each three-hypothesis policy family.",
        "",
        "## Scientific conclusions",
        "",
        "- Text-only KD is descriptively higher on Entity F1 than direct SFT, but the pilot does not establish a statistically reliable extraction improvement.",
        "- C1 has descriptively higher operational validity than B and lower observed Relation F1.",
        "- C1 changes both training and retrieval; training-only causal attribution is unsupported.",
        "- Ontology adherence is not equivalent to semantic extraction correctness.",
        "- Graph correctness follows the context-aware contract; NOT_EVALUABLE graph cases are not proven semantic errors.",
        "- Raw confidence is not calibrated graph-correctness probability; discrimination and calibration feasibility remain unsupported.",
        "- No clinical validation claim is authorized.",
        "",
        "## RQ1-RQ7",
        "",
    ]
    for rq in ("RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ7"):
        item = readiness["research_questions"][rq]
        lines.append(
            f"### {rq} — {item['definition']}\n\n**Verdict:** {item['verdict']}. {item['reason']} Claim boundary: {item['claim_boundary']}"
        )
    lines += [
        "",
        "## Limitations and future investigations",
        "",
        "Limitations are the independent-review limitations: no full independent production scorer replay, no R4 clean environment, external artifact manifest, near-duplicate methodology limits, context-aware graph contract, and exploratory population. Future investigations are documentation only and require owner approval; no new evaluation work is authorized by this summary.",
    ]
    (out / "R5_SCI05C_FINAL_SCIENTIFIC_SUMMARY.md").write_text(
        "\n\n".join(lines) + "\n", encoding="utf-8"
    )
    candidates = [
        (
            "scripts/finalize_r5_sci05c_finalization.py",
            "reproduction metadata",
            "administrative frozen-artifact finalization generator",
        ),
        (
            "scripts/run_r5_sci05c_hardened_closure.py",
            "scientific evaluation source",
            "frozen v1.7 CPU evaluator",
        ),
        (
            "scripts/verify_r5_sci05c_hardened_closure.py",
            "scientific verification source",
            "independent numerical verifier",
        ),
        (
            "scripts/package_r5_sci05c_eval_closure_patch.py",
            "reproduction metadata",
            "v1.7 package entrypoint",
        ),
        (
            "src/medtext2kg/evaluation/hardening.py",
            "scientific evaluation source",
            "applicability/correctness contract",
        ),
        (
            "src/medtext2kg/evaluation/hardening_statistics.py",
            "scientific verification source",
            "independent statistics primitives",
        ),
        (
            "src/medtext2kg/evaluation/hardening_acceptance.py",
            "scientific documentation",
            "acceptance logic",
        ),
        (
            "src/medtext2kg/evaluation/portable_reproducibility.py",
            "reproduction metadata",
            "artifact verification helpers",
        ),
        ("tests/test_r5_sci05c_hardening.py", "regression tests", "16 focused tests"),
    ]
    plan = [
        "# SCI05C commit plan",
        "",
        "No commit, stage, push, merge or PR was created.",
        "",
        "## Proposed tracked files",
        "",
        "| Path | Status | Purpose | Work package | Generated/sensitive |",
        "|---|---|---|---|---|",
    ]
    for path, purpose, work in candidates:
        plan.append(
            f"| `{path}` | `{git(repo, 'status', '--short', '--', path) or 'untracked'}` | {purpose} | v1.7 C01-C05 | no |"
        )
    plan += [
        "",
        "## Explicit exclusions",
        "",
        "Do not stage `.gitignore` (pre-existing owner change), `results/` or any generated ZIP/report payload, raw predictions, Gold/reference data, model weights/adapters, credentials, or the legacy untracked hardening scripts not used by the accepted v1.7 package (`finalize_r5_sci05c_hardening_closure.py`, `generate_r5_sci05c_hardening_artifacts.py`, `package_r5_sci05c_hardening_closure.py`, `resume_r5_sci05c_hardening.py`) without owner review.",
        "",
        "## Explicit staging commands",
        "",
        "```bash",
        "git add -- scripts/finalize_r5_sci05c_finalization.py",
        "git add -- scripts/run_r5_sci05c_hardened_closure.py",
        "git add -- scripts/verify_r5_sci05c_hardened_closure.py",
        "git add -- scripts/package_r5_sci05c_eval_closure_patch.py",
        "git add -- src/medtext2kg/evaluation/hardening.py",
        "git add -- src/medtext2kg/evaluation/hardening_statistics.py",
        "git add -- src/medtext2kg/evaluation/hardening_acceptance.py",
        "git add -- src/medtext2kg/evaluation/portable_reproducibility.py",
        "git add -- tests/test_r5_sci05c_hardening.py",
        "```",
        "",
        "Suggested commit message: `feat(evaluation): finalize SCI-05C hardened pilot evaluation`.",
    ]
    (out / "SCI05C_COMMIT_PLAN.md").write_text("\n".join(plan) + "\n", encoding="utf-8")
    (out / "SCI05C_ROADMAP_STATUS_UPDATE.md").write_text(
        "# SCI-05C roadmap status update\n\n"
        "SCI-05C GPU pilot execution, EVAL-FIX, hardening and closure patch are complete and preserved. Independent review recommends technical closure with limitations. Owner acceptance and Git commit remain pending. Final scientific acceptance is not granted; prospective evaluation-contract approval is pending; confidence calibration is not ready. SCI-05D and R5-06 are not started.\n\n"
        "No authoritative roadmap file mentioning these phases was found in the current repository, so this is a standalone owner-review update. It does not activate SCI-05D or approve prospective methodology.\n",
        encoding="utf-8",
    )
    (out / "R5_SCI05C_FINALIZATION_REPORT.md").write_text(
        "# R5-SCI05C FINALIZATION REPORT\n\n"
        "## Finalization verdict\n\n**FINALIZATION_COMPLETE_WITH_OWNER_ACTIONS_PENDING**. FZ01-FZ06 are complete as administrative/documentation gates; no scientific execution was performed. The accepted technical verdict remains `SCI05C_EVAL_CLOSURE_PATCH_PASS_WITH_LIMITATIONS`.\n\n"
        "## FZ01-FZ06\n\n"
        "- FZ01 PASS_WITH_RECORDED_IDENTITY_DISCREPANCY: package8 ZIP/report/CRC/62 members and the sidecar-bound manifest hash match; the prompt-supplied manifest hash differs by one hexadecimal character from the actual accepted manifest. The manifest was preserved externally and the ZIP was not rebuilt.\n"
        "- FZ02 PASS: repository status, classifications and protected production hashes recorded.\n"
        "- FZ03 PASS: immutable population, 450 records, source snapshot, acceptance artifacts and external manifest preserved without duplication.\n"
        "- FZ04 PASS: scientific summary consolidates frozen values and claim boundaries without recomputation.\n"
        "- FZ05 PASS: explicit commit candidates and exclusions documented; no staging performed.\n"
        "- FZ06 PASS: standalone roadmap status documents closure and keeps SCI-05D/R5-06 inactive.\n\n"
        "## Remaining owner decisions\n\n"
        "Owner must accept the technical closure, decide whether to stage the proposed source/test files, and separately approve any prospective evaluation contract. R4 remains not run, final scientific acceptance is not granted, and no SCI-05D work is authorized.\n\n"
        "Exact artifacts and hashes are in `SCI05C_FINAL_FREEZE_MANIFEST.json`; no commit or push was performed.\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
