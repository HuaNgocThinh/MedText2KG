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
    r3_b_config = "71e72676f1d1e2107d0c9f1660f1791c61a289c210afecf469d1f8ff6f038e39"
    r3_b_weights = "c5b2de93d8ffdaf40827902c83b110c2fdd23468dbcaf21d84533a8d139895c4"
    r3_c_config = "1fecc325f9137a9c8e893c609f1a6ae780e44128ace8e8405a3d8ec2e430067d"
    r3_c_weights = "e53b3ee2aed6b78bff3aaddd627ed1f4a186d16ad23a7107708ce92bf6967ed8"
    observed_primary_hashes = [
        (item.adapter_config_sha256, item.adapter_weight_sha256) for item in plan.conditions
    ]
    assert observed_primary_hashes == [
        (r3_b_config, r3_b_weights),
        (r3_b_config, r3_b_weights),
        (r3_c_config, r3_c_weights),
        (r3_c_config, r3_c_weights),
    ]
    assert tuple(item.selected_checkpoint for item in plan.conditions) == (
        "checkpoint-1180",
        "checkpoint-1180",
        "checkpoint-1185",
        "checkpoint-1185",
    )
    assert tuple(item.selected_step for item in plan.conditions) == (1180, 1180, 1185, 1185)
    assert all(item.parent_condition_id == item.registry_condition_id for item in plan.conditions)
    assert all(
        item.parent_adapter_config_sha256 is not None
        and item.parent_adapter_weight_sha256 is not None
        for item in plan.conditions
    )
    assert plan.readiness == "BLOCKED"
    assert any("tokenizer provenance" in blocker for blocker in plan.blockers)
    assert plan.retrieval_status == "READY"
    assert plan.retrieval_artifact_version == "1.1.0"
    assert not any("retrieval index is not runtime-ready" in blocker for blocker in plan.blockers)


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
    synthetic_rows = [
        (
            "R2-B",
            "R3-B-ROBUST-TEXT-ONLY",
            "1" * 64,
            "2" * 64,
            "3" * 64,
            "4" * 64,
            "checkpoint-1180",
            1180,
        ),
        (
            "R2-C",
            "R3-C-ROBUST-ONTOLOGY-AWARE",
            "5" * 64,
            "6" * 64,
            "7" * 64,
            "8" * 64,
            "checkpoint-1185",
            1185,
        ),
    ]
    for (
        registry_id,
        primary_id,
        parent_config,
        parent_weight,
        config_hash,
        weight_hash,
        checkpoint,
        step,
    ) in synthetic_rows:
        r2.append(
            {
                "condition_id": registry_id,
                "status": "VERIFIED_AVAILABLE",
                "full_condition_status": "AVAILABLE_PROVENANCE_INCOMPLETE",
                "adapter_config_sha256": parent_config,
                "adapter_weight_sha256": parent_weight,
            }
        )
        r3.append(
            {
                "condition_id": primary_id,
                "status": "RECOVERED_SELECTION_SUPPORTED",
                "adapter_config_sha256": config_hash,
                "adapter_weight_sha256": weight_hash,
                "parent_r2_condition": registry_id,
                "parent_adapter_sha256": parent_weight,
                "selected_checkpoint": checkpoint,
                "selected_step": step,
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
                "artifact_version": "1.1.0",
                "index_ready": True,
                "construction_status": "READY",
                "index_files": [
                    "vector_index/entities.faiss",
                    "vector_index/entities.json",
                    "vector_index/metadata.json",
                    "vector_index/relations.faiss",
                    "vector_index/relations.json",
                ],
                "document_counts": {"entities": 5, "relations": 6, "total": 11},
                "retrieval_config": {
                    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                    "embedding_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                },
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


def test_r3_parent_hash_mismatch_fails_closed(tmp_path: Path):
    runner = _write_ready_runner_contract(tmp_path)
    contract_payload = yaml.safe_load(runner.contract.model_dump_json())
    registry_path = Path(contract_payload["registry_path"])
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry["r3_primary_conditions"][0]["parent_adapter_sha256"] = "f" * 64
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    contract_payload["registry_sha256"] = _sha256(registry_path)
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(yaml.safe_dump(contract_payload), encoding="utf-8")

    plan = R6ConditionRunner(contract_path=contract_path, repository_root=tmp_path).plan()

    assert plan.readiness == "BLOCKED"
    assert plan.conditions[0].readiness == "BLOCKED"
    assert any(
        "parent adapter SHA-256 does not match R2-B weights" in item for item in plan.blockers
    )
