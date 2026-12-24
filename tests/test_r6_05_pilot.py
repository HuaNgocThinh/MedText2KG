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
