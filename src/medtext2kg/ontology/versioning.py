"""Ontology versioning, content hashing, and registry management for MedText2KG."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

SEMVER_PATTERN = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-[\w.-]+)?$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_SPECIALTIES = [
    "Respiratory",
    "Gastrointestinal",
    "Cardiology",
    "Infectious",
]

DEFAULT_NODE_TYPES = [
    "Patient",
    "Disease",
    "Drug",
    "Symptom",
    "Test",
    "Anatomy",
    "Procedure",
]

DEFAULT_RELATION_TYPES = [
    "HAS_DISEASE",
    "HAS_SYMPTOM",
    "TAKES",
    "TREATS",
    "UNDERWENT_TEST",
    "INDICATES",
    "AFFECTS_ANATOMY",
]


def compute_content_hash(data: dict[str, Any] | str | bytes) -> str:
    """Compute deterministic SHA-256 hash of ontology data."""
    if isinstance(data, dict):
        canonical_json = json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        payload = canonical_json.encode("utf-8")
    elif isinstance(data, str):
        payload = data.encode("utf-8")
    else:
        payload = data
    return hashlib.sha256(payload).hexdigest()


class OntologyManifest(BaseModel):
    """Metadata describing a specific version of the clinical ontology."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    version: str = Field(..., description="SemVer version tag, e.g. 4.2.0")
    content_hash: str = Field(..., description="Deterministic SHA-256 digest of the schema")
    description: str = Field(default="", description="Ontology release notes or scope")
    supported_specialties: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SPECIALTIES),
        description="Clinical specialties covered by this ontology version",
    )
    node_types: list[str] = Field(
        default_factory=lambda: list(DEFAULT_NODE_TYPES),
        description="Permitted entity node types",
    )
    allowed_relation_types: list[str] = Field(
        default_factory=lambda: list(DEFAULT_RELATION_TYPES),
        description="Permitted ontology relationship types",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Creation timestamp",
    )
    schema_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional schema metadata (source files, backward compatibility flags)",
    )

    @field_validator("version")
    @classmethod
    def validate_semver(cls, value: str) -> str:
        trimmed = value.strip()
        if not SEMVER_PATTERN.match(trimmed):
            raise ValueError(
                f"Version {trimmed!r} does not follow semantic versioning (e.g. 4.2.0)"
            )
        return trimmed

    @field_validator("content_hash")
    @classmethod
    def validate_content_hash(cls, value: str) -> str:
        trimmed = value.strip().lower()
        if not SHA256_PATTERN.match(trimmed):
            raise ValueError(
                f"content_hash {trimmed!r} must be a 64-character lowercase hex digest"
            )
        return trimmed


class OntologyRegistry:
    """Manages ontology versions, snapshots, and schema migration compatibility."""

    def __init__(self) -> None:
        self._manifests: dict[str, OntologyManifest] = {}
        self._schemas: dict[str, dict[str, Any]] = {}
        self._active_version: str | None = None

    @property
    def active_version(self) -> str | None:
        return self._active_version

    def register_version(
        self,
        manifest: OntologyManifest,
        schema_data: dict[str, Any],
        *,
        set_active: bool = False,
    ) -> None:
        """Register a new ontology version after verifying content hash integrity."""
        calculated_hash = compute_content_hash(schema_data)
        if calculated_hash != manifest.content_hash:
            raise ValueError(
                f"Content hash mismatch for ontology version {manifest.version}: "
                f"manifest specifies {manifest.content_hash!r}, but calculated {calculated_hash!r}"
            )

        self._manifests[manifest.version] = manifest
        self._schemas[manifest.version] = dict(schema_data)

        if set_active or self._active_version is None:
            self._active_version = manifest.version

    def get_version(self, version: str) -> OntologyManifest | None:
        """Retrieve manifest for a specific version."""
        return self._manifests.get(version)

    def get_schema(self, version: str) -> dict[str, Any] | None:
        """Retrieve underlying schema data for a specific version."""
        return self._schemas.get(version)

    def get_active_version(self) -> OntologyManifest:
        """Return the currently active ontology manifest."""
        if self._active_version is None or self._active_version not in self._manifests:
            raise ValueError("No active ontology version configured in registry")
        return self._manifests[self._active_version]

    def set_active_version(self, version: str) -> None:
        """Switch the active ontology version."""
        if version not in self._manifests:
            raise KeyError(f"Ontology version {version!r} is not registered")
        self._active_version = version

    def list_versions(self) -> list[OntologyManifest]:
        """List all registered ontology version manifests."""
        return list(self._manifests.values())

    def export_schema(self, version: str | None = None) -> dict[str, Any]:
        """Export standard JSON Schema representation for an ontology version."""
        target_version = version or self._active_version
        if target_version is None or target_version not in self._manifests:
            raise KeyError(f"Version {target_version!r} not found in registry")

        manifest = self._manifests[target_version]
        schema_data = self._schemas.get(target_version, {})

        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": f"MedText2KG Medical Ontology Schema v{manifest.version}",
            "version": manifest.version,
            "content_hash": manifest.content_hash,
            "description": manifest.description,
            "properties": {
                "supported_specialties": manifest.supported_specialties,
                "node_types": manifest.node_types,
                "allowed_relation_types": manifest.allowed_relation_types,
                "schema_definitions": schema_data,
            },
        }

    def import_schema(
        self,
        schema_dict: dict[str, Any],
        version: str | None = None,
        description: str = "",
        *,
        set_active: bool = False,
    ) -> OntologyManifest:
        """Import schema dictionary, calculate content hash, and register it."""
        raw_version = version or schema_dict.get("version") or "4.2.0"
        schema_definitions = schema_dict.get("properties", {}).get(
            "schema_definitions", schema_dict
        )
        content_hash = compute_content_hash(schema_definitions)

        specialties = schema_dict.get("properties", {}).get(
            "supported_specialties", DEFAULT_SPECIALTIES
        )
        node_types = schema_dict.get("properties", {}).get("node_types", DEFAULT_NODE_TYPES)
        rel_types = schema_dict.get("properties", {}).get(
            "allowed_relation_types", DEFAULT_RELATION_TYPES
        )

        manifest = OntologyManifest(
            version=raw_version,
            content_hash=content_hash,
            description=description or schema_dict.get("description", "Imported ontology schema"),
            supported_specialties=specialties,
            node_types=node_types,
            allowed_relation_types=rel_types,
        )

        self.register_version(manifest, schema_definitions, set_active=set_active)
        return manifest
