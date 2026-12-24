from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from medtext2kg.datasets import r6_05_pilot as pilot

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GUIDELINE_PATH = (
    REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_pilot_annotation_guideline_v1.md"
)
GUIDELINE_V2_PATH = pilot.R605_GUIDELINE_V2_PATH


def _prepare_temporary_v3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    output_root = tmp_path / "r6-05-v3"
    monkeypatch.setattr(pilot, "R605_V3_OUTPUT_ROOT", output_root)
    result = pilot.prepare_r605_artifacts(
        output_root=output_root,
        repository_root=REPOSITORY_ROOT,
        protocol_path=pilot.R605_PROTOCOL_V2_PATH,
        guideline_path=GUIDELINE_PATH,
    )
    assert result["valid"] is True
    assert result["source_document_count"] == 104
    assert result["scenario_family_count"] == 52
    assert result["authoring_template_count"] == 52
    return output_root


def _prepare_temporary_v4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    v3_root = _prepare_temporary_v3(tmp_path, monkeypatch)
    v4_root = tmp_path / "r6-05-v4"
    monkeypatch.setattr(pilot, "R605_V4_OUTPUT_ROOT", v4_root)
    result = pilot.prepare_r605_artifacts_v4(
        output_root=v4_root,
        repository_root=REPOSITORY_ROOT,
    )
    assert result["valid"] is True
    assert result["artifact_version"] == "v4"
    assert (v3_root / "source_documents.jsonl").read_bytes() == (
        v4_root / "source_documents.jsonl"
    ).read_bytes()
    return v4_root


def test_v4_binds_deferred_mapping_policies_and_exact_v3_source_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v4_root = _prepare_temporary_v4(tmp_path, monkeypatch)
    manifest_bytes = (v4_root / "artifact_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    protocol_bytes = pilot.R605_PROTOCOL_V3_PATH.read_bytes()
    guideline_bytes = GUIDELINE_V2_PATH.read_bytes()
    contract_bytes = pilot.R605_GOLD_CONTRACT_V2_PATH.read_bytes()
    ontology_bytes = pilot.R605_ONTOLOGY_PATH.read_bytes()
    protocol = yaml.safe_load((v4_root / manifest["protocol_file"]).read_bytes())
    source_records = pilot._read_jsonl(v4_root / "source_documents.jsonl")
    registry = pilot._read_jsonl(v4_root / "source_registry.jsonl")

    assert manifest["protocol_id"] == pilot.R605_V3_PROTOCOL_ID
    assert manifest["protocol_sha256"] == hashlib.sha256(protocol_bytes).hexdigest()
    assert manifest["guideline_id"] == pilot.R605_V2_GUIDELINE_ID
    assert manifest["guideline_version"] == "v2"
    assert manifest["guideline_sha256"] == hashlib.sha256(guideline_bytes).hexdigest()
    assert manifest["gold_contract_id"] == "r5_05_gold_validation_contract_v2"
    assert manifest["gold_contract_version"] == "2.0.0"
    assert manifest["gold_contract_sha256"] == hashlib.sha256(contract_bytes).hexdigest()
    assert manifest["ontology_id"] == pilot.R605_ONTOLOGY_ID
    assert manifest["ontology_version"] == pilot.R605_ONTOLOGY_VERSION
    assert manifest["ontology_sha256"] == hashlib.sha256(ontology_bytes).hexdigest()
    assert protocol["gold_contract"]["concept_mapping_status"] == "not_assessed"
    assert protocol["annotation"]["concept_mapping"]["metric"] == "not_applicable_to_r6_05"
    assert manifest["source_documents_sha256"] == hashlib.sha256(
        (v4_root / "source_documents.jsonl").read_bytes()
    ).hexdigest()
    assert len(source_records) == len(registry) == 104
    assert len({record["document_id"] for record in source_records}) == 104
    assert (v4_root / "protocol" / pilot.R605_PROTOCOL_V3_PATH.name).read_bytes() == protocol_bytes
    for packet in ("annotator_packet_01", "annotator_packet_02"):
        assert (v4_root / packet / "annotation_guideline.md").read_bytes() == guideline_bytes
        packet_text = (v4_root / packet / "documents.jsonl").read_text()
        assert "scenario_family_id" not in packet_text
        assert "authoring_template_id" not in packet_text
        form = json.loads((v4_root / packet / "blank_annotation_form.json").read_text())
        assert form["concept_mapping_default"]["status"] == "not_assessed"
    review_state = json.loads((v4_root / "review_state.json").read_text())
    assert review_state["human_reviewed"] == 0
    assert review_state["adjudicated"] == 0
    assert review_state["eligible_gold"] == 0
    assert review_state["reviewer_assignments"] == "PENDING_UNASSIGNED"
    assert hashlib.sha256(manifest_bytes).hexdigest() == pilot.verify_r605_artifacts(
        v4_root, repository_root=REPOSITORY_ROOT
    )["manifest_sha256"]


def test_v4_verifier_rejects_guideline_tampering_even_with_payload_hash_updated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v4_root = _prepare_temporary_v4(tmp_path, monkeypatch)
    guideline_path = v4_root / "annotator_packet_01" / "annotation_guideline.md"
    guideline_path.write_bytes(guideline_path.read_bytes() + b"\nchanged\n")
    manifest_path = v4_root / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    changed = guideline_path.read_bytes()
    for entry in manifest["entries"]:
        if entry["relative_path"] == "annotator_packet_01/annotation_guideline.md":
            entry["size_bytes"] = len(changed)
            entry["sha256"] = hashlib.sha256(changed).hexdigest()
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n")

    with pytest.raises(
        pilot.R605PreparationError, match="guideline checksum differs from registry"
    ):
        pilot.verify_r605_artifacts(v4_root, repository_root=REPOSITORY_ROOT)


def test_prepare_v4_refuses_existing_root_without_modifying_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v4_root = _prepare_temporary_v4(tmp_path, monkeypatch)
    manifest_path = v4_root / "artifact_manifest.json"
    before = manifest_path.read_bytes()

    with pytest.raises(pilot.R605PreparationError, match="refusing overwrite"):
        pilot.prepare_r605_artifacts_v4(output_root=v4_root, repository_root=REPOSITORY_ROOT)

    assert manifest_path.read_bytes() == before


def test_v4_prepare_cleans_its_staging_directory_after_mid_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_temporary_v3(tmp_path, monkeypatch)
    v4_root = tmp_path / "r6-05-v4-failure"
    monkeypatch.setattr(pilot, "R605_V4_OUTPUT_ROOT", v4_root)
    original_write = pilot._write_exclusive
    write_count = 0

    def fail_second_write(path: Path, payload: bytes) -> None:
        nonlocal write_count
        write_count += 1
        if write_count == 2:
            raise OSError("injected v4 staging failure")
        original_write(path, payload)

    monkeypatch.setattr(pilot, "_write_exclusive", fail_second_write)
    with pytest.raises(OSError, match="injected v4 staging failure"):
        pilot.prepare_r605_artifacts_v4(output_root=v4_root, repository_root=REPOSITORY_ROOT)

    assert not v4_root.exists()
    assert list(tmp_path.glob(f".{v4_root.name}.staging-*")) == []


def test_external_v3_manifest_remains_unchanged_and_verifiable() -> None:
    if not pilot.R605_V3_OUTPUT_ROOT.is_dir():
        pytest.skip("external immutable v3 artifact is not mounted")
    manifest_path = pilot.R605_V3_OUTPUT_ROOT / "artifact_manifest.json"
    before = manifest_path.read_bytes()
    assert hashlib.sha256(before).hexdigest() == (
        "ed8a52c6d12a249f93ca93ea2b35ab08bbf8525b52631e73116d0be8c68004b4"
    )

    result = pilot.verify_r605_artifacts(
        pilot.R605_V3_OUTPUT_ROOT,
        repository_root=REPOSITORY_ROOT,
    )

    assert result["valid"] is True
    assert result["artifact_version"] == "v3"
    assert result["manifest_sha256"] == hashlib.sha256(before).hexdigest()
    assert manifest_path.read_bytes() == before


def test_v3_protocol_checksum_binds_exact_v2_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = _prepare_temporary_v3(tmp_path, monkeypatch)
    protocol_bytes = pilot.R605_PROTOCOL_V2_PATH.read_bytes()
    manifest = json.loads((output_root / "artifact_manifest.json").read_text())
    packaged_protocol = (output_root / "protocol/r6_05_pilot_protocol_v2.yaml").read_bytes()
    protocol = yaml.safe_load(packaged_protocol)

    assert protocol["protocol_id"] == pilot.R605_V2_PROTOCOL_ID
    assert manifest["protocol_id"] == pilot.R605_V2_PROTOCOL_ID
    assert manifest["protocol_file"] == "protocol/r6_05_pilot_protocol_v2.yaml"
    assert manifest["protocol_sha256"] == hashlib.sha256(protocol_bytes).hexdigest()
    assert packaged_protocol == protocol_bytes
    assert (
        pilot._verify_protocol_binding(manifest, packaged_protocol, protocol_bytes)
        == manifest["protocol_sha256"]
    )
    assert protocol["sample_size_planning"]["planning_cluster_size"] == 2
    assert protocol["sample_size_planning"]["target_source_units_to_collect"] == 104
    assert protocol["sample_size_planning"]["approved_sensitivity_scenario"] == "d_0_30"
    assert protocol["sample_size_planning"]["alpha_two_sided"] == 0.05
    assert protocol["sample_size_planning"]["power"] == 0.80
    assert protocol["sample_size_planning"]["planning_icc"] == 0.05
    assert protocol["sample_size_planning"]["planned_attrition"] == 0.10
    assert protocol["scope"]["scenario_family_grouping"]["cluster_id_field"] == (
        "scenario_family_id"
    )
    assert protocol["conditions"] == ["B0", "B1", "C0", "C1"]
    assert protocol["scope"]["claims"] == "descriptive_only"
    with pytest.raises(pilot.R605PreparationError, match="manifest protocol checksum"):
        pilot._verify_protocol_binding(
            {"protocol_sha256": "0" * 64}, packaged_protocol, protocol_bytes
        )


def test_verifier_rejects_protocol_file_that_differs_from_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = _prepare_temporary_v3(tmp_path, monkeypatch)
    mismatched_protocol = tmp_path / "different-protocol.yaml"
    mismatched_protocol.write_bytes(pilot.R605_PROTOCOL_V2_PATH.read_bytes() + b"\n")

    with pytest.raises(pilot.R605PreparationError, match="manifest protocol checksum"):
        pilot.verify_r605_artifacts(
            output_root,
            repository_root=REPOSITORY_ROOT,
            protocol_path=mismatched_protocol,
        )


def test_v3_template_lineage_is_52_by_2_and_deterministic() -> None:
    sources, relation_counts, template_counts = pilot._render_sources()
    repeated_sources, repeated_relations, repeated_templates = pilot._render_sources()
    registry = pilot._source_registry(sources, guideline_sha256="a" * 64)
    audit = pilot._leakage_audit(
        sources,
        registry,
        template_counts,
        relation_counts,
        planning_cluster_size=2,
        source_family_grouping_required=True,
    )
    family_sizes = Counter(record["scenario_family_id"] for record in registry)
    family_templates: dict[str, set[str]] = {}
    template_families: dict[str, set[str]] = {}
    for record in registry:
        family_templates.setdefault(record["scenario_family_id"], set()).add(
            record["authoring_template_id"]
        )
        template_families.setdefault(record["authoring_template_id"], set()).add(
            record["scenario_family_id"]
        )

    assert sources == repeated_sources
    assert relation_counts == repeated_relations
    assert template_counts == repeated_templates
    assert len(sources) == 104
    assert len(family_sizes) == 52
    assert set(family_sizes.values()) == {2}
    assert len(template_counts) == 52
    assert set(template_counts.values()) == {2}
    assert all(len(ids) == 1 for ids in family_templates.values())
    assert all(len(ids) == 1 for ids in template_families.values())
    assert relation_counts == {
        "HAS_DISEASE": 18,
        "HAS_SYMPTOM": 18,
        "TAKES": 18,
        "TREATS": 18,
        "UNDERWENT_TEST": 16,
        "INDICATES": 16,
    }
    normalized = [" ".join(source["source_text"].casefold().split()) for source in sources]
    assert len(set(normalized)) == 104
    assert audit["scenario_unit_count"] == 104
    assert audit["source_document_count"] == 104
    assert audit["source_family_count"] == 52
    assert audit["authoring_template_count"] == 52
    assert audit["scenario_families_with_exactly_two_documents"] == 52
    assert audit["templates_with_exactly_two_documents"] == 52
    assert audit["family_template_bijection"] is True
    assert audit["templates_reused_across_families"] == 0
    assert audit["semantic_independence_established"] is False
    assert audit["grouping_assessment_status"] == "OWNER_APPROVED_GROUPING_APPLIED"
    assert audit["r2_historical_overlap"].startswith("UNVERIFIED")
    assert audit["r3_historical_overlap"].startswith("UNVERIFIED")
    assert audit["r6_02_fixture_overlap"].startswith("UNVERIFIED")


def test_prepare_refuses_to_overwrite_existing_v3_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = _prepare_temporary_v3(tmp_path, monkeypatch)

    with pytest.raises(pilot.R605PreparationError, match="refusing overwrite"):
        pilot.prepare_r605_artifacts(
            output_root=output_root,
            repository_root=REPOSITORY_ROOT,
            protocol_path=pilot.R605_PROTOCOL_V2_PATH,
            guideline_path=GUIDELINE_PATH,
        )


def test_v3_packet_does_not_expose_family_or_template_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = _prepare_temporary_v3(tmp_path, monkeypatch)
    packet_path = output_root / "annotator_packet_01/documents.jsonl"
    packet_records = pilot._read_jsonl(packet_path)
    packet_text = packet_path.read_text()

    assert len(packet_records) == 104
    assert all(
        set(record)
        == {
            "document_id",
            "source_sha256",
            "source_text",
            "ontology_id",
            "ontology_version",
            "guideline_id",
            "guideline_version",
            "blank_annotation_form",
        }
        for record in packet_records
    )
    assert "scenario_family_id" not in packet_text
    assert "authoring_template_id" not in packet_text
    assert "r6-05-v3-family-" not in packet_text
    assert "r605-v3-template-" not in packet_text
    assert all(
        record["blank_annotation_form"] == pilot._BLANK_ANNOTATION_FORM for record in packet_records
    )


def test_verifier_rejects_modified_v3_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = _prepare_temporary_v3(tmp_path, monkeypatch)
    packet_path = output_root / "annotator_packet_01/documents.jsonl"
    packet_path.write_bytes(packet_path.read_bytes() + b"\n")

    with pytest.raises(pilot.R605PreparationError, match="manifest checksum mismatch"):
        pilot.verify_r605_artifacts(output_root, repository_root=REPOSITORY_ROOT)


@pytest.mark.parametrize(
    ("root", "expected_version", "expected_templates"),
    [
        (pilot.R605_V1_OUTPUT_ROOT, "v1", None),
        (pilot.R605_V2_OUTPUT_ROOT, "v2", 24),
    ],
)
def test_verifier_preserves_legacy_v1_and_v2_profiles(
    root: Path, expected_version: str, expected_templates: int | None
) -> None:
    if not root.is_dir():
        pytest.skip(f"external immutable {expected_version} artifact is not mounted")
    result = pilot.verify_r605_artifacts(root, repository_root=REPOSITORY_ROOT)

    assert result["valid"] is True
    assert result["artifact_version"] == expected_version
    assert result["source_document_count"] == 104
    assert result["authoring_template_count"] == expected_templates
    if expected_version == "v1":
        assert result["protocol_sha256"] is None
    else:
        assert (
            result["protocol_sha256"]
            == hashlib.sha256(pilot.R605_PROTOCOL_V1_PATH.read_bytes()).hexdigest()
        )
