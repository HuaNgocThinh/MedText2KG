"""Read-only contract and preflight checks for reproducible research artifacts.

The contract deliberately describes artifacts without downloading or rebuilding them.
It is safe to run from a clean source archive: missing files are reported as data
availability failures rather than being silently generated.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SHA256_PATTERN = r"^[0-9a-f]{64}$"


class ArtifactContractError(ValueError):
    """The artifact contract is malformed or cannot be read."""


class ArtifactDefinition(BaseModel):
    """One file or deterministic artifact bundle in the contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    path: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    required: bool = True
    verification_status: Literal["verified", "owner_required", "optional"] = "verified"
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    size_bytes: int | None = Field(default=None, ge=0)
    record_count: int | None = Field(default=None, ge=0)
    ordered_sample_digest: str | None = Field(default=None, pattern=SHA256_PATTERN)
    ordered_sample_digest_trailing_newline: bool = False
    generator: str | None = None
    config: str | None = None
    manifest: str | None = None
    record_format: Literal["jsonl", "csv", "none"] = "jsonl"
    bundle_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    files: tuple[str, ...] = ()
    model: dict[str, Any] = Field(default_factory=dict)
    metadata_expectations: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    license: dict[str, Any] = Field(default_factory=dict)
    access: dict[str, Any] = Field(default_factory=dict)
    sealed: bool = False
    requires_explicit_authorization: bool = False
    unknown_fields: tuple[str, ...] = ()
    owner_required: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_identity(self) -> ArtifactDefinition:
        path = Path(self.path)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"artifact path must be repository-relative: {self.path!r}")
        if self.kind == "index_bundle":
            if not self.files:
                raise ValueError(f"index bundle {self.artifact_id!r} must list files")
            if self.bundle_sha256 is None:
                raise ValueError(f"index bundle {self.artifact_id!r} needs bundle_sha256")
        if self.sealed and not self.requires_explicit_authorization:
            raise ValueError(f"sealed artifact {self.artifact_id!r} needs explicit authorization")
        if (
            self.verification_status == "verified"
            and self.sha256 is None
            and self.kind != "index_bundle"
        ):
            raise ValueError(f"verified artifact {self.artifact_id!r} needs sha256")
        return self


class TestTier(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    requires_preflight: bool = False
    sealed: bool = False
    artifact_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_artifact_ids(self) -> TestTier:
        if len(self.artifact_ids) != len(set(self.artifact_ids)):
            raise ValueError(f"test tier {self.id!r} contains duplicate artifact IDs")
        return self


class ArtifactContract(BaseModel):
    """Versioned, machine-readable inventory of test and research inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_id: str = Field(min_length=1)
    contract_version: int = Field(ge=1)
    description: str = Field(min_length=1)
    artifacts: tuple[ArtifactDefinition, ...] = Field(min_length=1)
    test_tiers: tuple[TestTier, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> ArtifactContract:
        ids = [artifact.artifact_id for artifact in self.artifacts]
        if len(ids) != len(set(ids)):
            raise ValueError("artifact_id values must be unique")
        tier_ids = [tier.id for tier in self.test_tiers]
        if len(tier_ids) != len(set(tier_ids)):
            raise ValueError("test tier IDs must be unique")
        artifact_id_set = set(ids)
        artifacts_by_id = {artifact.artifact_id: artifact for artifact in self.artifacts}
        for tier in self.test_tiers:
            unknown = sorted(set(tier.artifact_ids) - artifact_id_set)
            if unknown:
                raise ValueError(
                    f"test tier {tier.id!r} references unknown artifact IDs: {unknown}"
                )
            if tier.sealed and not any(
                artifacts_by_id[artifact_id].sealed for artifact_id in tier.artifact_ids
            ):
                raise ValueError(f"sealed test tier {tier.id!r} must select a sealed artifact")
        return self


class ArtifactCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: str
    path: str
    status: str
    required: bool
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    expected_size_bytes: int | None = None
    actual_size_bytes: int | None = None
    expected_record_count: int | None = None
    actual_record_count: int | None = None
    expected_ordered_sample_digest: str | None = None
    actual_ordered_sample_digest: str | None = None
    issues: tuple[str, ...] = ()


class ArtifactPreflightResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: bool
    contract_id: str
    contract_version: int
    root: str
    tier_id: str
    selected_artifact_ids: tuple[str, ...]
    sealed_test_authorized: bool
    checks: tuple[ArtifactCheck, ...]
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        """Compatibility alias used by callers that prefer validation terminology."""
        return self.valid


def load_artifact_contract(path: str | Path) -> ArtifactContract:
    """Load and validate a YAML contract without touching declared artifacts."""
    contract_path = Path(path)
    try:
        payload = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
        return ArtifactContract.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError, TypeError) as exc:
        raise ArtifactContractError(
            f"Unable to load artifact contract {contract_path}: {exc}"
        ) from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def ordered_sample_digest(
    path: Path, *, trailing_newline: bool = False
) -> tuple[int, str | None, str | None]:
    """Return JSONL count and deterministic sample-ID digest."""
    ids: list[str] = []
    try:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    return len(ids), None, f"line {line_number} is not a JSON object"
                sample_id = payload.get("sample_id", payload.get("id"))
                if not isinstance(sample_id, str):
                    return len(ids), None, f"line {line_number} has no string sample_id/id"
                ids.append(sample_id)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return len(ids), None, f"unable to parse JSONL: {exc}"
    serialized_ids = "\n".join(ids)
    if trailing_newline:
        serialized_ids += "\n"
    return len(ids), hashlib.sha256(serialized_ids.encode("utf-8")).hexdigest(), None


def csv_record_count(path: Path) -> tuple[int, str | None]:
    """Count data rows in a CSV source without treating it as JSONL."""
    try:
        with path.open(newline="", encoding="utf-8") as source:
            return max(sum(1 for _ in csv.reader(source)) - 1, 0), None
    except (OSError, UnicodeError, csv.Error) as exc:
        return 0, f"unable to parse CSV: {exc}"


def _bundle_sha256(directory: Path, artifact: ArtifactDefinition) -> tuple[str | None, str | None]:
    digest = hashlib.sha256()
    for name in sorted(artifact.files):
        path = directory / name
        if not path.is_file():
            return None, f"missing bundle file {name}"
        actual = _sha256(path)
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(actual.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest(), None


def _metadata_value(payload: dict[str, Any], dotted_path: str) -> Any:
    current: Any = payload
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def preflight_artifacts(
    contract: ArtifactContract,
    *,
    root: str | Path = ".",
    allow_sealed_test: bool = False,
    tier_id: str | None = None,
) -> ArtifactPreflightResult:
    """Verify the selected contract scope without mutating or rebuilding data.

    ``tier_id`` is intentionally explicit for acceptance runs.  ``None`` keeps
    the historical Python API behaviour (inspect every declared artifact) for
    callers constructing small synthetic contracts; the CLI always supplies a
    concrete tier.
    """
    root_path = Path(root).resolve()
    checks: list[ArtifactCheck] = []
    errors: list[str] = []
    warnings: list[str] = []

    if tier_id is None:
        selected_tier_id = "all"
        selected_artifacts = contract.artifacts
    else:
        tier = next(
            (candidate for candidate in contract.test_tiers if candidate.id == tier_id),
            None,
        )
        if tier is None:
            raise ArtifactContractError(
                f"unknown artifact preflight tier {tier_id!r}; "
                f"expected one of {[candidate.id for candidate in contract.test_tiers]}"
            )
        selected_tier_id = tier.id
        selected_ids = set(tier.artifact_ids)
        selected_artifacts = tuple(
            artifact for artifact in contract.artifacts if artifact.artifact_id in selected_ids
        )
        if tier.sealed and not allow_sealed_test:
            errors.append(f"tier {tier.id}: sealed evaluation requires --allow-sealed-test")

    selected_artifact_ids = tuple(artifact.artifact_id for artifact in selected_artifacts)
    for artifact in selected_artifacts:
        relative = Path(artifact.path)
        path = root_path / relative
        issues: list[str] = []
        status = "verified"
        actual_sha: str | None = None
        actual_size: int | None = None
        actual_count: int | None = None
        actual_ordered: str | None = None

        if artifact.sealed and not allow_sealed_test:
            status = "sealed_not_authorized"
            message = f"{artifact.artifact_id}: sealed artifact requires --allow-sealed-test"
            errors.append(message)
            checks.append(
                ArtifactCheck(
                    artifact_id=artifact.artifact_id,
                    path=artifact.path,
                    status=status,
                    required=artifact.required,
                    expected_sha256=artifact.sha256,
                    expected_size_bytes=artifact.size_bytes,
                    expected_record_count=artifact.record_count,
                    expected_ordered_sample_digest=artifact.ordered_sample_digest,
                    issues=(message,),
                )
            )
            continue

        if artifact.owner_required:
            owner_message = (
                f"{artifact.artifact_id}: owner-required fields unresolved: "
                + ", ".join(artifact.owner_required)
            )
            if artifact.required:
                errors.append(owner_message)
                status = "owner_required"
            else:
                warnings.append(owner_message)
                status = "owner_required"

        if artifact.kind == "index_bundle":
            if not path.is_dir():
                issues.append("missing directory")
            else:
                actual_bundle, bundle_error = _bundle_sha256(path, artifact)
                actual_sha = actual_bundle
                if bundle_error:
                    issues.append(bundle_error)
                elif actual_bundle != artifact.bundle_sha256:
                    issues.append(
                        "bundle SHA-256 mismatch: "
                        f"expected {artifact.bundle_sha256}, received {actual_bundle}"
                    )
                metadata_path = path / "metadata.json"
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                    issues.append(f"unable to read metadata.json: {exc}")
                else:
                    for key, expected in artifact.metadata_expectations.items():
                        actual = _metadata_value(metadata, key)
                        if actual != expected:
                            issues.append(
                                f"metadata {key} mismatch: expected {expected!r}, "
                                f"received {actual!r}"
                            )
        else:
            if not path.is_file():
                issues.append("missing file")
            else:
                actual_size = path.stat().st_size
                actual_sha = _sha256(path)
                if artifact.sha256 is not None and actual_sha != artifact.sha256:
                    issues.append(
                        f"SHA-256 mismatch: expected {artifact.sha256}, received {actual_sha}"
                    )
                if artifact.size_bytes is not None and actual_size != artifact.size_bytes:
                    issues.append(
                        f"size mismatch: expected {artifact.size_bytes}, received {actual_size}"
                    )
                if artifact.record_format == "csv":
                    actual_count, parse_error = csv_record_count(path)
                elif artifact.record_format == "none":
                    actual_count, parse_error = None, None
                else:
                    actual_count, actual_ordered, parse_error = ordered_sample_digest(
                        path, trailing_newline=artifact.ordered_sample_digest_trailing_newline
                    )
                if artifact.record_count is not None or artifact.ordered_sample_digest is not None:
                    if parse_error:
                        issues.append(parse_error)
                    if artifact.record_count is not None and actual_count != artifact.record_count:
                        issues.append(
                            "record count mismatch: "
                            f"expected {artifact.record_count}, received {actual_count}"
                        )
                    if (
                        artifact.ordered_sample_digest is not None
                        and actual_ordered != artifact.ordered_sample_digest
                    ):
                        issues.append(
                            "ordered sample digest mismatch: "
                            f"expected {artifact.ordered_sample_digest}, received {actual_ordered}"
                        )

        if issues:
            messages = [f"{artifact.artifact_id}: {issue}" for issue in issues]
            if artifact.required:
                errors.extend(messages)
            else:
                warnings.extend(messages)
            status = "invalid"
        elif status == "verified" and artifact.verification_status != "verified":
            status = artifact.verification_status

        checks.append(
            ArtifactCheck(
                artifact_id=artifact.artifact_id,
                path=artifact.path,
                status=status,
                required=artifact.required,
                expected_sha256=artifact.sha256,
                actual_sha256=actual_sha,
                expected_size_bytes=artifact.size_bytes,
                actual_size_bytes=actual_size,
                expected_record_count=artifact.record_count,
                actual_record_count=actual_count,
                expected_ordered_sample_digest=artifact.ordered_sample_digest,
                actual_ordered_sample_digest=actual_ordered,
                issues=tuple(issues),
            )
        )

    return ArtifactPreflightResult(
        valid=not errors,
        contract_id=contract.contract_id,
        contract_version=contract.contract_version,
        root=str(root_path),
        tier_id=selected_tier_id,
        selected_artifact_ids=selected_artifact_ids,
        sealed_test_authorized=allow_sealed_test,
        checks=tuple(checks),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
