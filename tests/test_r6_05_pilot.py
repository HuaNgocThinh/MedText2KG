from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from medtext2kg.datasets import r6_05_pilot as pilot

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GUIDELINE_PATH = (
    REPOSITORY_ROOT / "configs" / "benchmarks" / "r6_05_pilot_annotation_guideline_v1.md"
)


def _prepare_temporary_v2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    output_root = tmp_path / "r6-05-v2"
    monkeypatch.setattr(pilot, "R605_V2_OUTPUT_ROOT", output_root)
    result = pilot.prepare_r605_artifacts(
        output_root=output_root,
        repository_root=REPOSITORY_ROOT,
        protocol_path=pilot.R605_PROTOCOL_PATH,
        guideline_path=GUIDELINE_PATH,
    )
    assert result["valid"] is True
    return output_root


def test_protocol_checksum_binds_exact_repository_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = _prepare_temporary_v2(tmp_path, monkeypatch)
    protocol_bytes = pilot.R605_PROTOCOL_PATH.read_bytes()
    manifest = json.loads((output_root / "artifact_manifest.json").read_text())
    packaged_protocol = (output_root / "protocol/r6_05_pilot_protocol_v1.yaml").read_bytes()
    expected_hash = hashlib.sha256(protocol_bytes).hexdigest()

    assert manifest["protocol_sha256"] == expected_hash
    assert packaged_protocol == protocol_bytes
    assert (
        pilot._verify_protocol_binding(manifest, packaged_protocol, protocol_bytes)
        == expected_hash
    )
    with pytest.raises(pilot.R605PreparationError, match="manifest protocol checksum"):
        pilot._verify_protocol_binding(
            {"protocol_sha256": "0" * 64}, packaged_protocol, protocol_bytes
        )


def test_verifier_rejects_protocol_file_that_differs_from_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = _prepare_temporary_v2(tmp_path, monkeypatch)
    mismatched_protocol = tmp_path / "different-protocol.yaml"
    mismatched_protocol.write_bytes(pilot.R605_PROTOCOL_PATH.read_bytes() + b"\n")

    with pytest.raises(pilot.R605PreparationError, match="manifest protocol checksum"):
        pilot.verify_r605_artifacts(
            output_root,
            repository_root=REPOSITORY_ROOT,
            protocol_path=mismatched_protocol,
        )


def test_template_lineage_is_stable_and_never_enters_packets() -> None:
    sources, relation_counts, template_counts = pilot._render_sources()
    repeated_sources, repeated_relations, repeated_templates = pilot._render_sources()
    registry = pilot._source_registry(sources, guideline_sha256="a" * 64)
    packet_documents = pilot._packet_documents(sources)
    audit = pilot._leakage_audit(
        sources,
        registry,
        template_counts,
        planning_cluster_size=2,
        source_family_grouping_required=True,
    )

    assert sources == repeated_sources
    assert relation_counts == repeated_relations
    assert template_counts == repeated_templates
    assert len(sources) == 104
    assert len({record["scenario_family_id"] for record in registry}) == 104
    assert len(template_counts) == 24
    assert set(template_counts.values()) == {4, 5}
    assert sum(template_counts.values()) == 104
    assert all(record["authoring_template_id"] for record in registry)
    assert all("authoring_template_id" not in record for record in packet_documents)
    assert audit["scenario_unit_count"] == 104
    assert audit["source_family_count"] == 104
    assert audit["authoring_template_count"] == 24
    assert audit["grouping_assessment_status"] == "BLOCKED_OWNER_DECISION_REQUIRED"
    assert audit["semantic_independence_established"] is False
    assert audit["template_cluster_size_assumption_compatible"] is False


def test_verifier_rejects_modified_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = _prepare_temporary_v2(tmp_path, monkeypatch)
    packet_path = output_root / "annotator_packet_01/documents.jsonl"
    packet_path.write_bytes(packet_path.read_bytes() + b"\n")

    with pytest.raises(pilot.R605PreparationError, match="manifest checksum mismatch"):
        pilot.verify_r605_artifacts(
            output_root,
            repository_root=REPOSITORY_ROOT,
            protocol_path=pilot.R605_PROTOCOL_PATH,
        )


def test_v2_packet_records_have_no_authoring_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = _prepare_temporary_v2(tmp_path, monkeypatch)
    packet = pilot._read_jsonl(output_root / "annotator_packet_01/documents.jsonl")

    assert len(packet) == 104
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
        for record in packet
    )
    assert all(record["blank_annotation_form"] == pilot._BLANK_ANNOTATION_FORM for record in packet)
