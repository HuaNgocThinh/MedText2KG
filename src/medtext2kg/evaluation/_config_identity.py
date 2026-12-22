"""Shared credential-filtering, strict canonical JSON, and configuration identity helpers.

Reused identically by R5-05-05 error analysis and R5-05-06 evaluation provenance
without introducing competing canonicalization or truncation semantics.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from medtext2kg.evaluation.models import EvaluationRunConfig, RunRecord
from medtext2kg.evaluation.scoring import ScoringError

DEFAULT_ALLOWED_SCENARIOS = frozenset(
    {"acute_care", "chronic_care", "clean", "clean_sc", "sc-demo", "baseline"}
)
DEFAULT_ALLOWED_STRATA = frozenset(
    {"clean", "hard", "easy", "ambiguous", "negated", "temporal", "grounding"}
)
EXACT_CREDENTIAL_KEYS = frozenset(
    {
        "auth",
        "authorization",
        "api_key",
        "apikey",
        "access_key",
        "private_key",
        "client_secret",
        "credential",
        "credentials",
        "password",
        "passwd",
        "secret",
        "secrets",
        "token",
        "bearer",
        "cookie",
        "cookies",
        "headers",
    }
)
CREDENTIAL_KEY_SUFFIXES = (
    "_api_key",
    "_apikey",
    "_token",
    "_secret",
    "_password",
    "_passwd",
    "_credential",
    "_credentials",
    "_auth",
    "_authorization",
)


def surrogate_id(prefix: str, value: str, *, length: int = 10) -> str:
    """Return a deterministic unkeyed opaque surrogate tag."""
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def safe_metadata_tag(
    value: str | None,
    *,
    allowed: frozenset[str],
    approved_exact_set: frozenset[str],
    kind: str,
) -> str | None:
    """Emit allowlisted/approved metadata verbatim; redact arbitrary strings to surrogates."""
    if value is None:
        return None
    if value in allowed or value in approved_exact_set:
        return value
    return surrogate_id(kind, value)


def is_credential_key(key: str) -> bool:
    """Identify secret/credential keys while preserving scientific keys like max_tokens."""
    norm = key.strip().casefold().replace("-", "_")
    return norm in EXACT_CREDENTIAL_KEYS or norm.endswith(CREDENTIAL_KEY_SUFFIXES)


def canonicalize_strict_json(value: Any) -> Any:
    """Validate strict JSON structure without filtering any keys."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ScoringError("Non-finite float in structured payload is not permitted")
        return 0.0 if value == 0.0 else value
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for raw_key in value:
            if not isinstance(raw_key, str):
                raise ScoringError(
                    f"Unsupported non-string key type in JSON structure: {type(raw_key).__name__}"
                )
            cleaned[raw_key] = canonicalize_strict_json(value[raw_key])
        return cleaned
    if isinstance(value, (list, tuple)):
        return [canonicalize_strict_json(item) for item in value]
    raise ScoringError(f"Unsupported value type in strict canonical JSON: {type(value).__name__}")


def canonical_json_dumps(value: Any) -> str:
    """Deterministically serialize strict JSON structures without key filtering."""
    normalized = canonicalize_strict_json(value)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def compute_ontology_content_sha256(ontology_payload: Any) -> str:
    """Compute canonical 64-hex SHA-256 of full ontology content without credential filtering."""
    return hashlib.sha256(canonical_json_dumps(ontology_payload).encode("utf-8")).hexdigest()


def extract_scientific_config(value: Any) -> Any:
    """Validate JSON-strict structure and exclude credential keys recursively."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ScoringError("Non-finite float in inference configuration is not permitted")
        return 0.0 if value == 0.0 else value
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for raw_key in value:
            if not isinstance(raw_key, str):
                raise ScoringError(
                    f"Unsupported non-string configuration key type: {type(raw_key).__name__}"
                )
            if is_credential_key(raw_key):
                continue
            cleaned[raw_key] = extract_scientific_config(value[raw_key])
        return cleaned
    if isinstance(value, (list, tuple)):
        return [extract_scientific_config(item) for item in value]
    raise ScoringError(
        f"Unsupported configuration value type in inference_config: {type(value).__name__}"
    )


def strict_canonical_json(value: Any) -> str:
    """Serialize validated scientific config deterministically with credential filtering."""
    scientific = extract_scientific_config(value)
    return json.dumps(
        scientific,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def compute_scientific_config_sha256(inference_config: Any) -> str:
    """Compute the full 64-hex SHA-256 of credential-filtered strict inference config."""
    return hashlib.sha256(strict_canonical_json(inference_config).encode("utf-8")).hexdigest()


def compute_canonical_sample_set_sha256(sample_ids: list[str] | tuple[str, ...]) -> str:
    """Compute order-insensitive 64-hex SHA-256 over unique sorted sample IDs."""
    return hashlib.sha256(canonical_json_dumps(sorted(sample_ids)).encode("utf-8")).hexdigest()


def compute_full_config_identity_sha256(run_or_config: RunRecord | EvaluationRunConfig) -> str:
    """Compute full 64-hex canonical digest across scientific execution config fields."""
    cfg = run_or_config.config if isinstance(run_or_config, RunRecord) else run_or_config
    payload = {
        "model_name": cfg.model_name,
        "model_revision": cfg.model_revision,
        "prompt_version": cfg.prompt_version,
        "dataset_id": cfg.dataset_id,
        "dataset_version": cfg.dataset_version,
        "split": cfg.split,
        "eligibility": cfg.eligibility,
        "scientific_config_sha256": compute_scientific_config_sha256(cfg.inference_config),
        "scenario": cfg.scenario,
        "stratum": cfg.stratum,
        "sample_ids": sorted(cfg.sample_ids) if cfg.sample_ids is not None else None,
        # ``allow_sealed`` is an execution-safety decision.  It is deliberately
        # bound to the run identity even though the evaluator rejects sealed
        # data unconditionally; a caller must not be able to reuse a run ID
        # while changing that safety posture.
        "allow_sealed": cfg.allow_sealed,
    }
    return hashlib.sha256(canonical_json_dumps(payload).encode("utf-8")).hexdigest()


def build_safe_configuration_reference(
    run_or_config: RunRecord | EvaluationRunConfig,
    *,
    safe_model_name: str,
    safe_model_revision: str | None,
    safe_prompt_version: str | None,
    allowed_scenarios: frozenset[str] = DEFAULT_ALLOWED_SCENARIOS,
    allowed_strata: frozenset[str] = DEFAULT_ALLOWED_STRATA,
    approved_strata: frozenset[str] = frozenset(),
) -> str:
    """Build manifest-safe configuration reference using redacted model/revision/prompt."""
    cfg = run_or_config.config if isinstance(run_or_config, RunRecord) else run_or_config
    inf_digest = compute_scientific_config_sha256(cfg.inference_config)[:12]
    parts = [
        f"model={safe_model_name}",
        f"rev={safe_model_revision or 'none'}",
        f"prompt={safe_prompt_version or 'none'}",
        f"split={cfg.split}",
        f"inf={inf_digest}",
    ]
    if cfg.sample_ids is not None:
        subset_digest = compute_canonical_sample_set_sha256(list(cfg.sample_ids))[:12]
        parts.append(f"subset={len(cfg.sample_ids)}:{subset_digest}")
    if cfg.scenario:
        safe_sc = safe_metadata_tag(
            cfg.scenario,
            allowed=allowed_scenarios,
            approved_exact_set=frozenset(),
            kind="scenario",
        )
        parts.append(f"scenario={safe_sc}")
    if cfg.stratum:
        safe_st = safe_metadata_tag(
            cfg.stratum,
            allowed=allowed_strata,
            approved_exact_set=approved_strata,
            kind="stratum",
        )
        parts.append(f"stratum={safe_st}")
    return ";".join(parts)


def build_configuration_reference(
    run_or_config: RunRecord | EvaluationRunConfig,
    *,
    allowed_scenarios: frozenset[str] = DEFAULT_ALLOWED_SCENARIOS,
    allowed_strata: frozenset[str] = DEFAULT_ALLOWED_STRATA,
    approved_strata: frozenset[str] = frozenset(),
) -> str:
    """Build the exact R5-05-05 canonical configuration reference string."""
    cfg = run_or_config.config if isinstance(run_or_config, RunRecord) else run_or_config
    return build_safe_configuration_reference(
        cfg,
        safe_model_name=cfg.model_name,
        safe_model_revision=cfg.model_revision,
        safe_prompt_version=cfg.prompt_version,
        allowed_scenarios=allowed_scenarios,
        allowed_strata=allowed_strata,
        approved_strata=approved_strata,
    )
