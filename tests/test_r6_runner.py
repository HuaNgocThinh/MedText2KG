"""Hermetic tests for R6-04 identity binding and fail-closed execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from medtext2kg.evaluation.r6_runner import R6ConditionRunner, R6RunnerBlocked

pytestmark = pytest.mark.hermetic


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_registry_plan_preserves_exact_mapping_and_blocks_execution():
    runner = R6ConditionRunner()
    plan = runner.plan()

    assert tuple(item.condition_id for item in plan.conditions) == ("B0", "B1", "C0", "C1")
    assert tuple(item.registry_condition_id for item in plan.conditions) == (
        "R2-B",
        "R2-B",
        "R2-C",
        "R2-C",
    )
    assert tuple(item.r3_primary_condition_id for item in plan.conditions) == (
        "R3-B-ROBUST-TEXT-ONLY",
        "R3-B-ROBUST-TEXT-ONLY",
        "R3-C-ROBUST-ONTOLOGY-AWARE",
        "R3-C-ROBUST-ONTOLOGY-AWARE",
    )
    assert plan.readiness == "BLOCKED"
    assert any("tokenizer provenance" in blocker for blocker in plan.blockers)
    assert any("retrieval" in blocker for blocker in plan.blockers)


def test_dry_run_never_calls_injected_engine():
    class NeverCalled:
        def predict(self, sample):  # pragma: no cover - failure is the assertion
            raise AssertionError(f"engine called with {sample!r}")

    result = R6ConditionRunner().run("B0", ["synthetic-sample"], engine=NeverCalled())

    assert result.executed is False
    assert result.prediction_count == 0
    assert result.readiness == "BLOCKED"


def test_registry_hash_mismatch_is_reported_fail_closed(tmp_path: Path):
    registry = Path(
        "../MedText2KG-r6-artifacts/r6-03b-r3-checkpoint-recovery-v1/model_registry.json"
    )
    altered = tmp_path / "model_registry.json"
    altered.write_bytes(registry.read_bytes() + b"\n")

    plan = R6ConditionRunner(registry_path=altered).plan()

    assert plan.readiness == "BLOCKED"
    assert any("SHA-256 mismatch" in blocker for blocker in plan.blockers)


def _write_ready_runner_contract(tmp_path: Path) -> R6ConditionRunner:
    mapping_source = tmp_path / "mapping.md"
    mapping_source.write_text("approved mapping source\n", encoding="utf-8")
    mapping_hash = _sha256(mapping_source)
    registry_path = tmp_path / "registry.json"
    r2 = []
    r3 = []
    for registry_id, primary_id in (
        ("R2-B", "R3-B-ROBUST-TEXT-ONLY"),
        ("R2-C", "R3-C-ROBUST-ONTOLOGY-AWARE"),
    ):
        r2.append(
            {
                "condition_id": registry_id,
                "status": "VERIFIED_AVAILABLE",
                "full_condition_status": "AVAILABLE_PROVENANCE_INCOMPLETE",
                "adapter_config_sha256": "1" * 64,
                "adapter_weight_sha256": "2" * 64,
            }
        )
        r3.append(
            {
                "condition_id": primary_id,
                "tokenizer_provenance": "COMPLETE",
                "runtime_status": "NOT_EXECUTED",
            }
        )
    registry_path.write_text(
        json.dumps(
            {
                "registry_id": "synthetic-r6-03b",
                "research_scope": {
                    "deployment_comparisons": ["B0", "B1", "C0", "C1"],
                    "primary_model_family": "R3",
                },
                "base_model": {
                    "repo_id": "synthetic/base",
                    "revision": "a" * 40,
                    "runtime_status": "NOT_EXECUTED",
                },
                "r2_conditions": r2,
                "r3_primary_conditions": r3,
            }
        ),
        encoding="utf-8",
    )
    retrieval_dir = tmp_path / "retrieval"
    retrieval_dir.mkdir()
    (retrieval_dir / "artifact_metadata.json").write_text(
        json.dumps(
            {
                "artifact_id": "r6_full_schema_retrieval_v1",
                "artifact_version": "1.0.0",
                "index_ready": True,
                "construction_status": "READY",
            }
        ),
        encoding="utf-8",
    )
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(
        yaml.safe_dump(
            {
                "contract_id": "r6_04_condition_contract_v1",
                "registry_path": str(registry_path),
                "registry_sha256": _sha256(registry_path),
                "mapping_source": str(mapping_source),
                "mapping_source_sha256": mapping_hash,
                "retrieval_artifact_path": str(retrieval_dir),
                "conditions": {
                    "B0": {
                        "registry_condition_id": "R2-B",
                        "r3_primary_condition_id": "R3-B-ROBUST-TEXT-ONLY",
                        "retrieval_enabled": False,
                        "input_contract": "medical_text_only",
                        "qualification": "synthetic",
                    },
                    "B1": {
                        "registry_condition_id": "R2-B",
                        "r3_primary_condition_id": "R3-B-ROBUST-TEXT-ONLY",
                        "retrieval_enabled": True,
                        "input_contract": "medical_text_plus_retrieved_ontology_context",
                        "qualification": "synthetic",
                    },
                    "C0": {
                        "registry_condition_id": "R2-C",
                        "r3_primary_condition_id": "R3-C-ROBUST-ONTOLOGY-AWARE",
                        "retrieval_enabled": False,
                        "input_contract": "medical_text_only",
                        "qualification": "synthetic",
                    },
                    "C1": {
                        "registry_condition_id": "R2-C",
                        "r3_primary_condition_id": "R3-C-ROBUST-ONTOLOGY-AWARE",
                        "retrieval_enabled": True,
                        "input_contract": "medical_text_plus_retrieved_ontology_context",
                        "qualification": "synthetic",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return R6ConditionRunner(contract_path=contract_path, repository_root=tmp_path)


def test_ready_contract_executes_only_an_injected_fake_engine(tmp_path: Path):
    runner = _write_ready_runner_contract(tmp_path)
    plan = runner.plan()
    assert plan.readiness == "NOT_EXECUTED"

    class FakeEngine:
        def __init__(self):
            self.calls = []

        def predict(self, sample):
            self.calls.append(sample)
            return {"status": "synthetic"}

    engine = FakeEngine()
    result = runner.run("C1", ["a", "b"], engine=engine, dry_run=False)

    assert result.executed is True
    assert result.prediction_count == 2
    assert engine.calls == ["a", "b"]


def test_blocked_non_dry_run_refuses_before_engine(tmp_path: Path):
    runner = R6ConditionRunner()
    with pytest.raises(R6RunnerBlocked):
        runner.run("C0", [], engine=object(), dry_run=False)
