"""Fail-closed, condition-aware planning for the R6-04 descriptive run.

The runner validates identities and readiness only.  It never constructs a
Student model, loads a tokenizer, calls an LLM, opens a database, or reads a
benchmark/prediction payload.  A caller may inject a fake engine in a future
owner-approved run after every readiness gate is satisfied.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

ConditionId = Literal["B0", "B1", "C0", "C1"]
ConditionInputContract = Literal[
    "medical_text_only", "medical_text_plus_retrieved_ontology_context"
]
ConditionReadiness = Literal["READY", "BLOCKED"]
RunReadiness = Literal["NOT_EXECUTED", "BLOCKED"]

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACT_PATH = (
    REPOSITORY_ROOT / "configs" / "evaluation" / "r6_04_condition_contract_v1.yaml"
)
EXPECTED_CONDITION_IDS: tuple[ConditionId, ...] = ("B0", "B1", "C0", "C1")
EXPECTED_RETRIEVAL_ARTIFACT_VERSION = "1.1.0"
EXPECTED_RETRIEVAL_INDEX_FILES = frozenset(
    {
        "vector_index/entities.faiss",
        "vector_index/entities.json",
        "vector_index/metadata.json",
        "vector_index/relations.faiss",
        "vector_index/relations.json",
    }
)
R3_PRIMARY_CHECKPOINTS: dict[str, tuple[str, int]] = {
    "R3-B-ROBUST-TEXT-ONLY": ("checkpoint-1180", 1180),
    "R3-C-ROBUST-ONTOLOGY-AWARE": ("checkpoint-1185", 1185),
}


class R6RunnerError(RuntimeError):
    """The R6-04 condition contract or execution request is invalid."""


class R6RunnerBlocked(R6RunnerError):
    """Execution was refused because a required readiness gate is blocked."""


class ConditionEngine(Protocol):
    """Minimal injectable engine contract used only after explicit readiness."""

    def predict(self, sample: Any) -> Any: ...


class ConditionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    registry_condition_id: str = Field(min_length=1)
    r3_primary_condition_id: str = Field(min_length=1)
    retrieval_enabled: bool
    input_contract: ConditionInputContract
    qualification: str = Field(min_length=1)


class R6ConditionContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_id: Literal["r6_04_condition_contract_v1"]
    registry_path: str = Field(min_length=1)
    registry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mapping_source: str = Field(min_length=1)
    mapping_source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    retrieval_artifact_path: str = Field(min_length=1)
    conditions: dict[ConditionId, ConditionDefinition]

    @model_validator(mode="after")
    def validate_condition_set(self) -> "R6ConditionContract":
        if tuple(self.conditions) != EXPECTED_CONDITION_IDS:
            raise ValueError("condition contract must declare B0, B1, C0, C1 in order")
        return self


class ConditionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    condition_id: ConditionId
    registry_condition_id: str
    r3_primary_condition_id: str
    retrieval_enabled: bool
    input_contract: ConditionInputContract
    qualification: str
    base_model: str
    base_revision: str
    adapter_config_sha256: str | None
    adapter_weight_sha256: str | None
    selected_checkpoint: str | None
    selected_step: int | None
    parent_condition_id: str | None
    parent_adapter_config_sha256: str | None
    parent_adapter_weight_sha256: str | None
    tokenizer_provenance: str
    runtime_status: str
    readiness: ConditionReadiness
    blockers: tuple[str, ...] = ()


class R6ReadinessPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_id: Literal["r6_04_condition_contract_v1"]
    registry_id: str
    registry_sha256: str
    primary_model_family: str
    conditions: tuple[ConditionPlan, ...]
    retrieval_artifact_id: str | None = None
    retrieval_artifact_version: str | None = None
    retrieval_status: str
    blockers: tuple[str, ...] = ()
    readiness: RunReadiness
    execution_status: Literal["NOT_EXECUTED"] = "NOT_EXECUTED"


class R6ExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    condition_id: ConditionId
    executed: bool
    readiness: RunReadiness
    prediction_count: int = Field(ge=0)
    engine_failures: int = Field(ge=0)
    blockers: tuple[str, ...] = ()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise R6RunnerError(f"Unable to hash identity file {path}: {exc}") from exc
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise R6RunnerError(f"Unable to load JSON identity {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise R6RunnerError(f"JSON identity must be an object: {path}")
    return payload


def _resolve_reference(repository_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (repository_root / path).resolve()


def load_condition_contract(path: str | Path = DEFAULT_CONTRACT_PATH) -> R6ConditionContract:
    """Load the typed condition mapping without falling back to another contract."""

    contract_path = Path(path)
    try:
        payload = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
        return R6ConditionContract.model_validate(payload)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
        raise R6RunnerError(
            f"Unable to load R6-04 condition contract {contract_path}: {exc}"
        ) from exc


class R6ConditionRunner:
    """Validate the frozen identities and optionally execute an injected fake engine."""

    def __init__(
        self,
        *,
        contract_path: str | Path = DEFAULT_CONTRACT_PATH,
        registry_path: str | Path | None = None,
        retrieval_artifact_path: str | Path | None = None,
        repository_root: str | Path = REPOSITORY_ROOT,
    ) -> None:
        self.repository_root = Path(repository_root).expanduser().resolve()
        self.contract = load_condition_contract(contract_path)
        self.registry_path_override = Path(registry_path).expanduser() if registry_path else None
        self.retrieval_artifact_path_override = (
            Path(retrieval_artifact_path).expanduser() if retrieval_artifact_path else None
        )

    def _registry_path(self) -> Path:
        return (
            self.registry_path_override.resolve()
            if self.registry_path_override
            else _resolve_reference(self.repository_root, self.contract.registry_path)
        )

    def _retrieval_path(self) -> Path:
        return (
            self.retrieval_artifact_path_override.resolve()
            if self.retrieval_artifact_path_override
            else _resolve_reference(self.repository_root, self.contract.retrieval_artifact_path)
        )

    def _mapping_source_blocker(self) -> str | None:
        path = _resolve_reference(self.repository_root, self.contract.mapping_source)
        if not path.is_file():
            return f"mapping source is missing: {path}"
        observed = sha256_file(path)
        if observed != self.contract.mapping_source_sha256:
            return (
                f"mapping source SHA-256 mismatch: expected {self.contract.mapping_source_sha256}, "
                f"received {observed}"
            )
        return None

    def _load_registry(self) -> tuple[dict[str, Any], str, list[str]]:
        path = self._registry_path()
        blockers: list[str] = []
        if not path.is_file():
            return {}, "", [f"R6-03B model registry is missing: {path}"]
        observed = sha256_file(path)
        if observed != self.contract.registry_sha256:
            blockers.append(
                "R6-03B model registry SHA-256 mismatch: "
                f"expected {self.contract.registry_sha256}, "
                f"received {observed}"
            )
        return _read_json(path), observed, blockers

    def _load_retrieval_metadata(self) -> tuple[dict[str, Any], list[str]]:
        path = self._retrieval_path()
        metadata_path = path / "artifact_metadata.json"
        blockers: list[str] = []
        if not metadata_path.is_file():
            return {}, [f"R6-04 retrieval artifact metadata is missing: {metadata_path}"]
        metadata = _read_json(metadata_path)
        if metadata.get("artifact_id") != "r6_full_schema_retrieval_v1":
            blockers.append("retrieval artifact identity is not r6_full_schema_retrieval_v1")
        if metadata.get("artifact_version") != EXPECTED_RETRIEVAL_ARTIFACT_VERSION:
            blockers.append(
                "retrieval artifact version is "
                f"{metadata.get('artifact_version', '<missing>')!r}; expected "
                f"{EXPECTED_RETRIEVAL_ARTIFACT_VERSION!r}"
            )
        if metadata.get("index_ready") is not True:
            blockers.append(
                "full-schema retrieval index is not runtime-ready; "
                "no vector index may be substituted"
            )
        if metadata.get("construction_status") != "READY":
            blockers.append(
                "retrieval construction status is "
                f"{metadata.get('construction_status', '<missing>')!r}"
            )
        index_files = metadata.get("index_files")
        if (
            not isinstance(index_files, list)
            or not all(isinstance(item, str) for item in index_files)
            or set(index_files) != EXPECTED_RETRIEVAL_INDEX_FILES
        ):
            blockers.append(
                "retrieval artifact does not declare the complete entity/relation index"
            )
        if metadata.get("document_counts") != {"entities": 5, "relations": 6, "total": 11}:
            blockers.append("retrieval artifact document counts do not match the full R3 schema")
        retrieval_config = metadata.get("retrieval_config", {})
        if (
            not isinstance(retrieval_config, dict)
            or retrieval_config.get("embedding_model")
            != "sentence-transformers/all-MiniLM-L6-v2"
            or retrieval_config.get("embedding_revision")
            != "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        ):
            blockers.append("retrieval artifact embedding identity is not the pinned revision")
        return metadata, blockers

    @staticmethod
    def _find_condition(items: Any, condition_id: str) -> dict[str, Any] | None:
        if not isinstance(items, list):
            return None
        return next(
            (
                item
                for item in items
                if isinstance(item, dict) and item.get("condition_id") == condition_id
            ),
            None,
        )

    def plan(self, *, owner_accepts_incomplete_tokenizer: bool = False) -> R6ReadinessPlan:
        """Return a deterministic dry-run readiness plan; never loads model artifacts."""

        registry, registry_sha, blockers = self._load_registry()
        mapping_blocker = self._mapping_source_blocker()
        if mapping_blocker:
            blockers.append(mapping_blocker)
        retrieval_metadata, retrieval_blockers = self._load_retrieval_metadata()
        blockers.extend(retrieval_blockers)

        scope = registry.get("research_scope", {})
        if scope.get("deployment_comparisons") != list(EXPECTED_CONDITION_IDS):
            blockers.append("R6-03B deployment comparison list does not exactly equal B0/B1/C0/C1")
        primary_family = str(scope.get("primary_model_family", "<missing>"))
        r2_conditions = registry.get("r2_conditions", [])
        r3_conditions = registry.get("r3_primary_conditions", [])
        base_model = registry.get("base_model", {})
        base_name = str(base_model.get("repo_id", "<missing>"))
        base_revision = str(base_model.get("revision", "<missing>"))
        if base_model.get("runtime_status") != "NOT_EXECUTED":
            blockers.append("R6-03B base model runtime status is not NOT_EXECUTED")

        plans: list[ConditionPlan] = []
        for condition_id in EXPECTED_CONDITION_IDS:
            definition = self.contract.conditions[condition_id]
            local_blockers: list[str] = []
            r2 = self._find_condition(r2_conditions, definition.registry_condition_id)
            r3 = self._find_condition(r3_conditions, definition.r3_primary_condition_id)
            if r2 is None:
                local_blockers.append(
                    f"registry condition {definition.registry_condition_id} is missing"
                )
                r2 = {}
            if r3 is None:
                local_blockers.append(
                    f"R3 primary condition {definition.r3_primary_condition_id} is missing"
                )
                r3 = {}
            if r2.get("status") != "VERIFIED_AVAILABLE":
                local_blockers.append(
                    f"{definition.registry_condition_id} status is "
                    f"{r2.get('status', '<missing>')!r}"
                )
            if r2.get("full_condition_status") != "AVAILABLE_PROVENANCE_INCOMPLETE":
                local_blockers.append(
                    f"{definition.registry_condition_id} full condition status is "
                    f"{r2.get('full_condition_status', '<missing>')!r}"
                )
            r3_config_hash = r3.get("adapter_config_sha256")
            r3_weight_hash = r3.get("adapter_weight_sha256")
            r2_config_hash = r2.get("adapter_config_sha256")
            r2_weight_hash = r2.get("adapter_weight_sha256")
            for label, value in (
                ("R3 adapter config", r3_config_hash),
                ("R3 adapter weights", r3_weight_hash),
                ("R2 parent adapter config", r2_config_hash),
                ("R2 parent adapter weights", r2_weight_hash),
            ):
                if not _is_sha256(value):
                    local_blockers.append(f"{label} SHA-256 is missing or malformed")
            expected_checkpoint = R3_PRIMARY_CHECKPOINTS.get(definition.r3_primary_condition_id)
            selected_checkpoint = r3.get("selected_checkpoint")
            selected_step = r3.get("selected_step")
            if expected_checkpoint is None:
                local_blockers.append(
                    f"no pinned checkpoint mapping for {definition.r3_primary_condition_id}"
                )
            elif (selected_checkpoint, selected_step) != expected_checkpoint:
                local_blockers.append(
                    f"{definition.r3_primary_condition_id} selected checkpoint/step is "
                    f"{selected_checkpoint!r}/{selected_step!r}; expected "
                    f"{expected_checkpoint[0]!r}/{expected_checkpoint[1]}"
                )
            if r3.get("status") != "RECOVERED_SELECTION_SUPPORTED":
                local_blockers.append(
                    f"{definition.r3_primary_condition_id} recovery status is "
                    f"{r3.get('status', '<missing>')!r}"
                )
            if r3.get("parent_r2_condition") != definition.registry_condition_id:
                local_blockers.append(
                    f"{definition.r3_primary_condition_id} parent R2 condition is "
                    f"{r3.get('parent_r2_condition', '<missing>')!r}; expected "
                    f"{definition.registry_condition_id!r}"
                )
            if (
                isinstance(r3.get("parent_adapter_sha256"), str)
                and isinstance(r2_weight_hash, str)
                and r3["parent_adapter_sha256"] != r2_weight_hash
            ):
                local_blockers.append(
                    f"{definition.r3_primary_condition_id} parent adapter SHA-256 does not "
                    f"match {definition.registry_condition_id} weights"
                )
            tokenizer_provenance = str(r3.get("tokenizer_provenance", "<missing>"))
            if tokenizer_provenance != "COMPLETE" and not owner_accepts_incomplete_tokenizer:
                local_blockers.append(
                    f"{definition.r3_primary_condition_id} tokenizer provenance is "
                    f"{tokenizer_provenance!r}; "
                    "owner acceptance is required"
                )
            if r3.get("runtime_status") != "NOT_EXECUTED":
                local_blockers.append(
                    f"{definition.r3_primary_condition_id} runtime status is "
                    f"{r3.get('runtime_status', '<missing>')!r}"
                )
            condition_readiness: ConditionReadiness = "READY" if not local_blockers else "BLOCKED"
            plans.append(
                ConditionPlan(
                    condition_id=condition_id,
                    registry_condition_id=definition.registry_condition_id,
                    r3_primary_condition_id=definition.r3_primary_condition_id,
                    retrieval_enabled=definition.retrieval_enabled,
                    input_contract=definition.input_contract,
                    qualification=definition.qualification,
                    base_model=base_name,
                    base_revision=base_revision,
                    adapter_config_sha256=(r3_config_hash if _is_sha256(r3_config_hash) else None),
                    adapter_weight_sha256=(r3_weight_hash if _is_sha256(r3_weight_hash) else None),
                    selected_checkpoint=(
                        selected_checkpoint if isinstance(selected_checkpoint, str) else None
                    ),
                    selected_step=selected_step if isinstance(selected_step, int) else None,
                    parent_condition_id=(
                        r2.get("condition_id") if isinstance(r2.get("condition_id"), str) else None
                    ),
                    parent_adapter_config_sha256=(
                        r2_config_hash if _is_sha256(r2_config_hash) else None
                    ),
                    parent_adapter_weight_sha256=(
                        r2_weight_hash if _is_sha256(r2_weight_hash) else None
                    ),
                    tokenizer_provenance=tokenizer_provenance,
                    runtime_status=str(r3.get("runtime_status", "<missing>")),
                    readiness=condition_readiness,
                    blockers=tuple(local_blockers),
                )
            )
            blockers.extend(f"{condition_id}: {reason}" for reason in local_blockers)

        retrieval_id = retrieval_metadata.get("artifact_id")
        retrieval_version = retrieval_metadata.get("artifact_version")
        return R6ReadinessPlan(
            contract_id=self.contract.contract_id,
            registry_id=str(registry.get("registry_id", "<missing>")),
            registry_sha256=registry_sha,
            primary_model_family=primary_family,
            conditions=tuple(plans),
            retrieval_artifact_id=retrieval_id if isinstance(retrieval_id, str) else None,
            retrieval_artifact_version=(
                retrieval_version if isinstance(retrieval_version, str) else None
            ),
            retrieval_status=str(retrieval_metadata.get("construction_status", "MISSING")),
            blockers=tuple(dict.fromkeys(blockers)),
            readiness="BLOCKED" if blockers else "NOT_EXECUTED",
        )

    def run(
        self,
        condition_id: ConditionId,
        samples: Iterable[Any],
        *,
        engine: ConditionEngine,
        dry_run: bool = True,
        owner_accepts_incomplete_tokenizer: bool = False,
    ) -> R6ExecutionResult:
        """Execute only an injected engine after all identity gates pass.

        The default is a dry-run and therefore never calls ``engine.predict``.
        This method records counts only; it does not persist predictions or
        expose raw model output.
        """

        plan = self.plan(owner_accepts_incomplete_tokenizer=owner_accepts_incomplete_tokenizer)
        condition = next(item for item in plan.conditions if item.condition_id == condition_id)
        if dry_run:
            return R6ExecutionResult(
                condition_id=condition_id,
                executed=False,
                readiness=plan.readiness,
                prediction_count=0,
                engine_failures=0,
                blockers=plan.blockers,
            )
        if plan.blockers or condition.readiness != "READY":
            raise R6RunnerBlocked(
                f"R6-04 condition {condition_id} is blocked: "
                + "; ".join(plan.blockers or condition.blockers)
            )
        prediction_count = 0
        for index, sample in enumerate(samples):
            try:
                engine.predict(sample)
            except Exception as exc:
                raise R6RunnerError(
                    f"Injected engine failed for condition {condition_id} at sample index {index}: "
                    f"{type(exc).__name__}"
                ) from exc
            prediction_count += 1
        return R6ExecutionResult(
            condition_id=condition_id,
            executed=True,
            readiness="NOT_EXECUTED",
            prediction_count=prediction_count,
            engine_failures=0,
            blockers=(),
        )
