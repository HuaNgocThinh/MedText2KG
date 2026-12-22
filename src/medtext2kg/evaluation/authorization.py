"""External dataset authorization and pre-access sealed protection for R5-05-04."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medtext2kg.evaluation.gold_contract import (
    GOLD_CONTRACT_ID,
    GOLD_CONTRACT_VERSION,
)
from medtext2kg.evaluation.scoring import ScoringError

ALLOWED_EVALUATION_ELIGIBILITIES: frozenset[str] = frozenset(
    {"ELIGIBLE_VALIDATION", "ELIGIBLE_DEVELOPMENT_ONLY"}
)
PROHIBITED_EVALUATION_ELIGIBILITIES: frozenset[str] = frozenset(
    {
        "SEALED_RESTRICTED",
        "TRAINING_ONLY",
        "HISTORICAL_BENCHMARK_ONLY",
        "INSUFFICIENT_EVIDENCE",
    }
)
_PAYLOAD_MARKER_KEYS: frozenset[str] = frozenset(
    {"records", "entities", "relations", "source_document", "graph"}
)


@dataclass(frozen=True)
class DatasetAuthorization:
    """Owner-approved registry binding for an authorized evaluation dataset."""

    artifact_id: str
    contract_id: str
    contract_version: str
    eligibility: str
    sealed: bool = False
    source_path: str | None = None
    dataset_id: str | None = None
    dataset_version: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class PredictionAuthorization:
    """Owner-approved registry binding for an authorized prediction artifact."""

    artifact_id: str
    canonical_path: str
    eligibility: str = "ELIGIBLE_VALIDATION"
    dataset_id: str | None = None
    sealed: bool = False
    metadata: dict[str, Any] | None = None


# Trusted allowlist registries keyed strictly by canonical resolved path
_AUTHORIZED_REGISTRY: dict[str, DatasetAuthorization] = {}
_AUTHORIZED_PREDICTION_REGISTRY: dict[str, PredictionAuthorization] = {}


def enforce_gold_eligibility(
    eligibility: str,
    contract_id: str = GOLD_CONTRACT_ID,
    contract_version: str = GOLD_CONTRACT_VERSION,
) -> None:
    """Enforce complete contract and eligibility gate unconditionally."""
    if eligibility == "SEALED_RESTRICTED":
        raise ScoringError(
            "Sealed dataset cannot be evaluated in offline scoring harness; "
            "execution rejected unconditionally."
        )
    if contract_id != GOLD_CONTRACT_ID or contract_version != GOLD_CONTRACT_VERSION:
        raise ScoringError(
            f"Unsupported contract {contract_id} v{contract_version}; "
            f"expected {GOLD_CONTRACT_ID} v{GOLD_CONTRACT_VERSION}"
        )
    if eligibility not in ALLOWED_EVALUATION_ELIGIBILITIES:
        raise ScoringError(
            f"Dataset eligibility {eligibility} is not authorized for independent validation"
        )


def register_authorized_dataset(
    path: str | Path,
    *,
    contract_id: str = GOLD_CONTRACT_ID,
    contract_version: str = GOLD_CONTRACT_VERSION,
    eligibility: str = "ELIGIBLE_VALIDATION",
    sealed: bool = False,
    artifact_id: str | None = None,
    dataset_id: str | None = None,
    dataset_version: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> DatasetAuthorization:
    """Bind an owner-approved dataset artifact to its canonical path and eligibility."""
    canonical_path = str(Path(path).resolve())
    art_id = artifact_id or Path(path).stem
    auth = DatasetAuthorization(
        artifact_id=art_id,
        contract_id=contract_id,
        contract_version=contract_version,
        eligibility=eligibility,
        sealed=sealed or (eligibility == "SEALED_RESTRICTED"),
        source_path=canonical_path,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        metadata=metadata,
    )
    _AUTHORIZED_REGISTRY[canonical_path] = auth
    return auth


def register_authorized_prediction(
    path: str | Path,
    *,
    artifact_id: str | None = None,
    dataset_id: str | None = None,
    eligibility: str = "ELIGIBLE_VALIDATION",
    sealed: bool = False,
    metadata: dict[str, Any] | None = None,
) -> PredictionAuthorization:
    """Bind an owner-approved prediction artifact to its canonical path and eligibility."""
    canonical_path = str(Path(path).resolve())
    art_id = artifact_id or Path(path).stem
    auth = PredictionAuthorization(
        artifact_id=art_id,
        canonical_path=canonical_path,
        eligibility=eligibility,
        dataset_id=dataset_id,
        sealed=sealed or (eligibility == "SEALED_RESTRICTED"),
        metadata=metadata,
    )
    _AUTHORIZED_PREDICTION_REGISTRY[canonical_path] = auth
    return auth


def unregister_authorized_dataset(path: str | Path) -> None:
    """Remove a dataset path binding from the trusted registry."""
    _AUTHORIZED_REGISTRY.pop(str(Path(path).resolve()), None)


def unregister_authorized_prediction(path: str | Path) -> None:
    """Remove a prediction path binding from the trusted registry."""
    _AUTHORIZED_PREDICTION_REGISTRY.pop(str(Path(path).resolve()), None)


def _is_sealed_path(path: Path) -> bool:
    """Heuristic check on path name and directory components for sealed indicators."""
    candidate_tokens = set(re.split(r"[^a-z0-9]+", path.stem.casefold()))
    if "sealed" in candidate_tokens:
        return True
    return any(part.casefold() in {"sealed", "sealed_restricted"} for part in path.parts)


def _validate_external_metadata_against_registry(
    meta_path: Path,
    dataset_path: Path,
    canonical_dataset_path: str,
    auth: DatasetAuthorization,
) -> None:
    """Verify explicit external metadata matches trusted registry without trusting payloads."""
    canonical_meta_path = str(meta_path.resolve())
    if canonical_meta_path == canonical_dataset_path:
        raise ScoringError(
            "Dataset payload cannot be supplied as external metadata; authorization rejected."
        )
    if not meta_path.is_file():
        raise ScoringError(f"External metadata file not found: {meta_path}")
    try:
        meta_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ScoringError(f"Invalid external metadata JSON {meta_path}: {exc}") from exc

    if not isinstance(meta_dict, dict):
        raise ScoringError("External metadata must be a JSON object")
    if any(key in meta_dict for key in _PAYLOAD_MARKER_KEYS):
        raise ScoringError(
            "Payload-shaped JSON cannot be supplied as external metadata; authorization rejected."
        )

    if "source_path" in meta_dict:
        if str(Path(str(meta_dict["source_path"])).resolve()) != canonical_dataset_path:
            raise ScoringError("External metadata source_path mismatches registered dataset path")
    if "canonical_path" in meta_dict:
        if str(Path(str(meta_dict["canonical_path"])).resolve()) != canonical_dataset_path:
            raise ScoringError(
                "External metadata canonical_path mismatches registered dataset path"
            )
    if "artifact_id" in meta_dict and meta_dict["artifact_id"] != auth.artifact_id:
        raise ScoringError("External metadata artifact_id mismatches registered dataset")
    if "contract_id" in meta_dict and meta_dict["contract_id"] != auth.contract_id:
        raise ScoringError("External metadata contract_id mismatches registered dataset")
    if (
        "contract_version" in meta_dict
        and str(meta_dict["contract_version"]) != auth.contract_version
    ):
        raise ScoringError("External metadata contract_version mismatches registered dataset")
    if "eligibility" in meta_dict and meta_dict["eligibility"] != auth.eligibility:
        raise ScoringError("External metadata eligibility mismatches registered dataset")
    if "sealed" in meta_dict and (
        bool(meta_dict["sealed"]) or bool(meta_dict["sealed"]) != auth.sealed
    ):
        raise ScoringError("External metadata sealed flag mismatches registered dataset")
    if (
        auth.dataset_id is not None
        and "dataset_id" in meta_dict
        and meta_dict["dataset_id"] != auth.dataset_id
    ):
        raise ScoringError("External metadata dataset_id mismatches registered dataset")
    if (
        auth.dataset_version is not None
        and "dataset_version" in meta_dict
        and str(meta_dict["dataset_version"]) != auth.dataset_version
    ):
        raise ScoringError("External metadata dataset_version mismatches registered dataset")


def authorize_evaluation_dataset(
    path: str | Path,
    *,
    allow_sealed: bool = False,
    external_metadata_path: str | Path | None = None,
) -> DatasetAuthorization:
    """Validate owner-approved registry authorization before opening dataset payload.

    Never opens or reads the dataset payload file during authorization, and
    never trusts unbound adjacent or user-supplied companion metadata.
    Sealed execution is unconditionally disabled in R5-05-04; supplying
    --allow-sealed cannot bypass this protection.
    """
    del allow_sealed  # Unconditionally disabled in R5-05-04
    dataset_path = Path(path)
    canonical_dataset_path = str(dataset_path.resolve())

    # 1. Immediate path-level sealed check without opening the file
    if _is_sealed_path(dataset_path):
        raise ScoringError(
            "Sealed dataset cannot be evaluated in offline scoring harness; "
            "execution rejected unconditionally."
        )

    # 2. Reject payload-as-metadata before any registry or file access
    if external_metadata_path is not None:
        meta_path = Path(external_metadata_path)
        if str(meta_path.resolve()) == canonical_dataset_path:
            raise ScoringError(
                "Dataset payload cannot be supplied as external metadata; authorization rejected."
            )

    # 3. Require explicit trusted registry entry bound to canonical resolved path
    auth = _AUTHORIZED_REGISTRY.get(canonical_dataset_path)
    if auth is None:
        raise ScoringError(
            f"Dataset {path} is not registered in the owner-approved artifact registry; "
            "unknown artifacts and unbound companion metadata are rejected before access."
        )

    # 4. Enforce sealed rejection unconditionally
    if auth.sealed or auth.eligibility == "SEALED_RESTRICTED":
        raise ScoringError(
            "Sealed dataset cannot be evaluated in offline scoring harness; "
            "execution rejected unconditionally."
        )

    # 5. Enforce complete contract & eligibility gate
    enforce_gold_eligibility(auth.eligibility, auth.contract_id, auth.contract_version)

    # 6. If external metadata path is also supplied, confirm it matches trusted registry
    if external_metadata_path is not None:
        _validate_external_metadata_against_registry(
            Path(external_metadata_path),
            dataset_path,
            canonical_dataset_path,
            auth,
        )

    return auth


def authorize_prediction_path(
    path: str | Path,
    *,
    expected_dataset_id: str | None = None,
) -> PredictionAuthorization:
    """Verify prediction artifact is registered and eligible before opening payload."""
    pred_path = Path(path)
    if _is_sealed_path(pred_path):
        raise ScoringError(
            "Sealed prediction cannot be evaluated; execution rejected unconditionally."
        )

    canonical_pred_path = str(pred_path.resolve())
    auth = _AUTHORIZED_PREDICTION_REGISTRY.get(canonical_pred_path)
    if auth is None:
        raise ScoringError(
            f"Prediction path {path} is not registered in the owner-approved prediction registry; "
            "unregistered prediction artifacts are rejected before access."
        )

    if auth.sealed or auth.eligibility == "SEALED_RESTRICTED":
        raise ScoringError(
            "Sealed prediction cannot be evaluated; execution rejected unconditionally."
        )

    if auth.eligibility not in ALLOWED_EVALUATION_ELIGIBILITIES:
        raise ScoringError(
            f"Prediction eligibility {auth.eligibility} is not authorized for evaluation"
        )

    if (
        expected_dataset_id is not None
        and auth.dataset_id is not None
        and auth.dataset_id != expected_dataset_id
    ):
        raise ScoringError(
            f"Prediction artifact dataset_id {auth.dataset_id!r} does not match "
            f"authorized dataset {expected_dataset_id!r}"
        )

    return auth


# Register known tracked repository fixtures for hermetic tests
_KNOWN_FIXTURES = [
    Path("tests/fixtures/r5_05_03_valid_gold.json"),
    Path("tests/fixtures/r5_05_03_invalid_cases.json"),
]
for fixture in _KNOWN_FIXTURES:
    if fixture.is_file():
        register_authorized_dataset(
            fixture,
            contract_id=GOLD_CONTRACT_ID,
            contract_version=GOLD_CONTRACT_VERSION,
            eligibility="ELIGIBLE_VALIDATION"
            if "valid" in fixture.name
            else "INSUFFICIENT_EVIDENCE",
        )
