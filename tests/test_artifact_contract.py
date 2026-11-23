"""Synthetic integrity tests for the read-only artifact contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from medtext2kg.artifact_contract import (
    ArtifactContract,
    ArtifactContractError,
    ArtifactDefinition,
    build_artifact_physical_registry,
    load_artifact_contract,
    ordered_sample_digest,
    preflight_artifacts,
)

CONTRACT_PATH = Path("configs/artifacts/r5_artifact_contract_v1.yaml")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bundle_sha(directory: Path, names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(_sha(directory / name).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _synthetic_contract(root: Path) -> ArtifactContract:
    records = root / "records.jsonl"
    records.write_text('{"sample_id":"a"}\n{"sample_id":"b"}\n', encoding="utf-8")
    count, digest, error = ordered_sample_digest(records)
    assert error is None
    index = root / "index"
    index.mkdir()
    names = [
        "entities.faiss",
        "entities.json",
        "metadata.json",
        "relations.faiss",
        "relations.json",
    ]
    for name in names:
        (index / name).write_bytes(name.encode())
    (index / "metadata.json").write_text(
        json.dumps(
            {
                "embedding_dimension": 8,
                "config": {"embedding_model": "synthetic-model"},
                "entity_document_count": 1,
                "relation_document_count": 1,
            }
        ),
        encoding="utf-8",
    )
    return ArtifactContract.model_validate(
        {
            "contract_id": "synthetic",
            "contract_version": 1,
            "description": "synthetic contract",
            "test_tiers": [{"id": "hermetic", "description": "synthetic"}],
            "artifacts": [
                {
                    "artifact_id": "records",
                    "version": "1",
                    "path": "records.jsonl",
                    "kind": "jsonl",
                    "sha256": _sha(records),
                    "size_bytes": records.stat().st_size,
                    "record_count": count,
                    "ordered_sample_digest": digest,
                },
                {
                    "artifact_id": "index",
                    "version": "1",
                    "path": "index",
                    "kind": "index_bundle",
                    "bundle_sha256": _bundle_sha(index, names),
                    "files": names,
                    "metadata_expectations": {
                        "embedding_dimension": 8,
                        "config.embedding_model": "synthetic-model",
                        "entity_document_count": 1,
                        "relation_document_count": 1,
                    },
                },
            ],
        }
    )


def test_tracked_contract_loads_and_has_explicit_owner_unknown_fields():
    contract = load_artifact_contract(CONTRACT_PATH)
    assert contract.contract_id == "r5_artifact_contract_v1"
    assert {tier.id for tier in contract.test_tiers} == {
        "hermetic",
        "artifact_backed",
        "sealed_final_evaluation",
    }
    test_artifact = next(
        artifact
        for artifact in contract.artifacts
        if artifact.artifact_id == "disease_diagnosis_held_out_test"
    )
    assert test_artifact.sealed is True
    assert "sha256" in test_artifact.owner_required
    mixture = next(
        artifact
        for artifact in contract.artifacts
        if artifact.artifact_id == "r3_robust_mixture_train"
    )
    assert mixture.record_count == 6352
    assert mixture.ordered_sample_digest_trailing_newline is True
    assert all(not Path(artifact.path).is_absolute() for artifact in contract.artifacts)


def test_real_artifact_backed_registry_represents_all_index_member_declarations():
    contract = load_artifact_contract(CONTRACT_PATH)
    registry = build_artifact_physical_registry(contract, tier_id="artifact_backed")

    selected = next(tier for tier in contract.test_tiers if tier.id == "artifact_backed")
    assert len(selected.artifact_ids) == 13
    for member in (
        "entities.faiss",
        "entities.json",
        "metadata.json",
        "relations.faiss",
        "relations.json",
    ):
        entry = registry[f"data/processed/ontology_index/{member}"]
        assert "ontology_index_bundle" in entry.artifact_ids
    assert (
        "ontology_index_entities"
        in registry["data/processed/ontology_index/entities.faiss"].artifact_ids
    )
    assert (
        "ontology_index_relations_metadata"
        in registry["data/processed/ontology_index/relations.json"].artifact_ids
    )


def test_artifact_backed_tier_does_not_touch_sealed_artifact(tmp_path):
    contract = load_artifact_contract(CONTRACT_PATH)
    result = preflight_artifacts(contract, root=tmp_path, tier_id="artifact_backed")
    assert result.tier_id == "artifact_backed"
    assert "disease_diagnosis_held_out_test" not in result.selected_artifact_ids
    assert not any(check.status == "sealed_not_authorized" for check in result.checks)
    assert all("sealed artifact requires" not in error for error in result.errors)


def test_unknown_preflight_tier_fails_closed(tmp_path):
    contract = load_artifact_contract(CONTRACT_PATH)
    with pytest.raises(ArtifactContractError, match="unknown artifact preflight tier"):
        preflight_artifacts(contract, root=tmp_path, tier_id="not-a-tier")


def test_selected_tier_is_incomplete_when_any_required_artifact_is_missing(tmp_path):
    contract = _synthetic_contract(tmp_path)
    payload = contract.model_dump(mode="python")
    payload["test_tiers"][0]["artifact_ids"] = ["records", "index"]
    scoped = ArtifactContract.model_validate(payload)
    (tmp_path / "records.jsonl").unlink()
    result = preflight_artifacts(scoped, root=tmp_path, tier_id="hermetic")
    assert result.valid is False
    assert result.selected_artifact_ids == ("records", "index")
    assert any("records: missing file" in error for error in result.errors)


def test_preflight_accepts_synthetic_files_and_checks_metadata(tmp_path):
    contract = _synthetic_contract(tmp_path)
    result = preflight_artifacts(contract, root=tmp_path)
    repeat = preflight_artifacts(contract, root=tmp_path)
    assert result.valid is True
    assert [check.status for check in result.checks] == ["verified", "verified"]
    assert result.errors == ()
    assert result.model_dump_json(indent=2) == repeat.model_dump_json(indent=2)


@pytest.mark.parametrize("mutation", ["bytes", "record_count", "ordered_sample_digest"])
def test_preflight_rejects_integrity_mismatch(tmp_path, mutation):
    contract = _synthetic_contract(tmp_path)
    payload = contract.model_dump(mode="python")
    record = payload["artifacts"][0]
    if mutation == "bytes":
        (tmp_path / "records.jsonl").write_text('{"sample_id":"changed"}\n', encoding="utf-8")
    elif mutation == "record_count":
        record["record_count"] = 3
    else:
        record["ordered_sample_digest"] = "0" * 64
    changed = ArtifactContract.model_validate(payload)
    result = preflight_artifacts(changed, root=tmp_path)
    assert result.valid is False
    assert any("mismatch" in error for error in result.errors)


def test_preflight_reports_missing_artifact_without_rebuilding(tmp_path):
    contract = _synthetic_contract(tmp_path)
    (tmp_path / "records.jsonl").unlink()
    result = preflight_artifacts(contract, root=tmp_path)
    assert result.valid is False
    assert any("records: missing file" in error for error in result.errors)


def test_sealed_artifact_is_not_opened_without_explicit_authorization(tmp_path):
    path = tmp_path / "sealed.jsonl"
    path.write_text('{"sample_id":"sealed"}\n', encoding="utf-8")
    contract = ArtifactContract.model_validate(
        {
            "contract_id": "sealed",
            "contract_version": 1,
            "description": "sealed synthetic contract",
            "test_tiers": [
                {
                    "id": "sealed",
                    "description": "sealed",
                    "sealed": True,
                    "artifact_ids": ["sealed"],
                }
            ],
            "artifacts": [
                {
                    "artifact_id": "sealed",
                    "version": "1",
                    "path": "sealed.jsonl",
                    "kind": "sealed",
                    "sha256": _sha(path),
                    "sealed": True,
                    "requires_explicit_authorization": True,
                }
            ],
        }
    )
    result = preflight_artifacts(contract, root=tmp_path, tier_id="sealed")
    assert result.valid is False
    assert result.checks[0].status == "sealed_not_authorized"
    assert result.checks[0].actual_sha256 is None


def test_preflight_rejects_symlink_file_before_hashing_target(tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "outside.jsonl"
    root.mkdir()
    outside.write_text('{"sample_id":"outside"}\n', encoding="utf-8")
    (root / "records.jsonl").symlink_to(outside)
    contract = ArtifactContract.model_validate(
        {
            "contract_id": "symlink-file",
            "contract_version": 1,
            "description": "symlink file",
            "test_tiers": [
                {"id": "artifact_backed", "description": "selected", "artifact_ids": ["a"]}
            ],
            "artifacts": [
                {
                    "artifact_id": "a",
                    "version": "1",
                    "path": "records.jsonl",
                    "kind": "jsonl",
                    "sha256": _sha(outside),
                    "record_count": 1,
                }
            ],
        }
    )

    result = preflight_artifacts(contract, root=root, tier_id="artifact_backed")

    assert result.valid is False
    assert result.checks[0].status == "invalid"
    assert result.checks[0].actual_sha256 is None
    assert any("symlink" in error for error in result.errors)


def test_preflight_rejects_symlink_bundle_member_and_directory(tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    bundle = root / "index"
    bundle.mkdir()
    (bundle / "metadata.json").write_text("{}", encoding="utf-8")
    external_member = outside / "entities.faiss"
    external_member.write_bytes(b"outside")
    (bundle / "entities.faiss").symlink_to(external_member)
    contract = ArtifactContract.model_validate(
        {
            "contract_id": "symlink-bundle-member",
            "contract_version": 1,
            "description": "symlink bundle member",
            "test_tiers": [
                {"id": "artifact_backed", "description": "selected", "artifact_ids": ["a"]}
            ],
            "artifacts": [
                {
                    "artifact_id": "a",
                    "version": "1",
                    "path": "index",
                    "kind": "index_bundle",
                    "bundle_sha256": "0" * 64,
                    "files": ["entities.faiss", "metadata.json"],
                }
            ],
        }
    )

    result = preflight_artifacts(contract, root=root, tier_id="artifact_backed")

    assert result.valid is False
    assert result.checks[0].status == "invalid"
    assert result.checks[0].actual_sha256 is None
    assert any("symlink" in error for error in result.errors)

    root_link = tmp_path / "root-link"
    root_link.symlink_to(outside, target_is_directory=True)
    regular_contract = contract.model_copy(
        update={"artifacts": (contract.artifacts[0].model_copy(update={"path": "index"}),)}
    )
    # A symlink at the declared bundle directory is rejected before is_dir().
    regular_result = preflight_artifacts(
        regular_contract, root=root_link, tier_id="artifact_backed"
    )
    assert regular_result.valid is False
    assert any("symlink" in error for error in regular_result.errors)


def test_sealed_symlink_is_not_opened_without_authorization(tmp_path):
    root = tmp_path / "root"
    target = tmp_path / "sealed.jsonl"
    root.mkdir()
    target.write_text('{"sample_id":"sealed"}\n', encoding="utf-8")
    (root / "sealed.jsonl").symlink_to(target)
    contract = ArtifactContract.model_validate(
        {
            "contract_id": "sealed-symlink",
            "contract_version": 1,
            "description": "sealed symlink",
            "test_tiers": [
                {
                    "id": "sealed",
                    "description": "sealed",
                    "sealed": True,
                    "artifact_ids": ["sealed"],
                }
            ],
            "artifacts": [
                {
                    "artifact_id": "sealed",
                    "version": "1",
                    "path": "sealed.jsonl",
                    "kind": "sealed",
                    "sha256": _sha(target),
                    "sealed": True,
                    "requires_explicit_authorization": True,
                }
            ],
        }
    )

    result = preflight_artifacts(contract, root=root, tier_id="sealed")

    assert result.valid is False
    assert result.checks[0].status == "sealed_not_authorized"
    assert result.checks[0].actual_sha256 is None


def test_contract_rejects_absolute_or_parent_paths():
    for path in ("/tmp/data.jsonl", "../data.jsonl"):
        with pytest.raises(ValueError, match="repository-relative"):
            ArtifactDefinition(
                artifact_id="bad",
                version="1",
                path=path,
                kind="file",
                sha256="0" * 64,
            )


def test_contract_rejects_non_normalized_relative_paths():
    with pytest.raises(ValueError, match="repository-relative"):
        ArtifactDefinition(
            artifact_id="artifact",
            version="v1",
            path="data/./artifact.jsonl",
            kind="jsonl",
            sha256="0" * 64,
        )


def test_physical_registry_rejects_conflicting_declaration_kinds():
    contract = ArtifactContract.model_validate(
        {
            "contract_id": "kind-conflict",
            "contract_version": 1,
            "description": "conflicting declaration kinds",
            "test_tiers": [
                {
                    "id": "hermetic",
                    "description": "selected",
                    "artifact_ids": ["first", "second"],
                }
            ],
            "artifacts": [
                {
                    "artifact_id": "first",
                    "version": "1",
                    "path": "records.jsonl",
                    "kind": "source_records",
                    "sha256": "0" * 64,
                },
                {
                    "artifact_id": "second",
                    "version": "1",
                    "path": "records.jsonl",
                    "kind": "generated_records",
                    "sha256": "0" * 64,
                },
            ],
        }
    )

    with pytest.raises(ArtifactContractError, match="conflicting declaration kinds"):
        build_artifact_physical_registry(contract, tier_id="hermetic")


def test_physical_registry_allows_matching_bundle_member_declarations():
    contract = ArtifactContract.model_validate(
        {
            "contract_id": "overlap",
            "contract_version": 1,
            "description": "bundle and member declarations",
            "test_tiers": [
                {
                    "id": "artifact_backed",
                    "description": "selected",
                    "artifact_ids": ["bundle", "member"],
                }
            ],
            "artifacts": [
                {
                    "artifact_id": "bundle",
                    "version": "1",
                    "path": "index",
                    "kind": "index_bundle",
                    "bundle_sha256": "0" * 64,
                    "files": ["entities.json"],
                },
                {
                    "artifact_id": "member",
                    "version": "1",
                    "path": "index/entities.json",
                    "kind": "generated_index_metadata",
                    "sha256": "1" * 64,
                    "size_bytes": 3,
                    "record_format": "none",
                },
            ],
        }
    )

    registry = build_artifact_physical_registry(contract, tier_id="artifact_backed")
    assert registry["index/entities.json"].artifact_ids == ("bundle", "member")
    assert registry["index/entities.json"].expected_sha256 == "1" * 64


def test_physical_registry_rejects_conflicting_duplicate_integrity_metadata():
    contract = ArtifactContract.model_validate(
        {
            "contract_id": "conflict",
            "contract_version": 1,
            "description": "conflicting declarations",
            "test_tiers": [
                {
                    "id": "hermetic",
                    "description": "selected",
                    "artifact_ids": ["first", "second"],
                }
            ],
            "artifacts": [
                {
                    "artifact_id": "first",
                    "version": "1",
                    "path": "records.jsonl",
                    "kind": "jsonl",
                    "sha256": "0" * 64,
                },
                {
                    "artifact_id": "second",
                    "version": "1",
                    "path": "records.jsonl",
                    "kind": "jsonl",
                    "sha256": "1" * 64,
                },
            ],
        }
    )

    with pytest.raises(ArtifactContractError, match="conflicting expected_sha256"):
        build_artifact_physical_registry(contract, tier_id="hermetic")


def test_physical_registry_rejects_non_bundle_parent_child_overlap():
    contract = ArtifactContract.model_validate(
        {
            "contract_id": "parent-child",
            "contract_version": 1,
            "description": "invalid overlap",
            "test_tiers": [
                {
                    "id": "hermetic",
                    "description": "selected",
                    "artifact_ids": ["parent", "child"],
                }
            ],
            "artifacts": [
                {
                    "artifact_id": "parent",
                    "version": "1",
                    "path": "data/item",
                    "kind": "file",
                    "sha256": "0" * 64,
                },
                {
                    "artifact_id": "child",
                    "version": "1",
                    "path": "data/item/child",
                    "kind": "file",
                    "sha256": "1" * 64,
                },
            ],
        }
    )

    with pytest.raises(ArtifactContractError, match="overlap"):
        build_artifact_physical_registry(contract, tier_id="hermetic")
