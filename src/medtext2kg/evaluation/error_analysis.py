"""Deterministic R5-05-05 error classification engine consuming R5-05-04 artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from typing import Any

from medtext2kg.evaluation.authorization import enforce_gold_eligibility
from medtext2kg.evaluation.error_taxonomy import (
    ERROR_TAXONOMY_REGISTRY,
    ApplicabilityState,
    ClassificationOrigin,
    DetailedErrorRecord,
    ErrorAnalysisReport,
    ErrorCategory,
    SampleAnalysisSummary,
    UnavailableDimensionSummary,
    UncertaintyState,
    VerificationStatus,
)
from medtext2kg.evaluation.gold_contract import (
    EvidenceAnnotation,
    GoldDataset,
    GoldEntity,
    GoldRecord,
)
from medtext2kg.evaluation.gold_validator import validate_gold_dataset
from medtext2kg.evaluation.models import NormalizedPredictionRecord, RunRecord
from medtext2kg.evaluation.scoring import (
    ENTITY_CATEGORIES,
    RELATION_CATEGORIES,
    UNAVAILABLE_GOLD_STATUSES,
    GraphPairScore,
    PredictionOutcome,
    ScoringError,
    _entity_concept,
    _entity_span,
    _is_gold_record_available,
    normalize_text,
)
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation


def _stable_error_id(
    *,
    run_id: str,
    sample_id: str,
    category: ErrorCategory,
    reason_code: str,
    gold_id: str | None,
    pred_id: str | None,
    seq: int = 0,
) -> str:
    payload = "|".join(
        (
            run_id,
            sample_id,
            category.value,
            reason_code,
            gold_id or "-",
            pred_id or "-",
            str(seq),
        )
    )
    return f"err_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _span_overlap(left: tuple[int, int], right: tuple[int, int]) -> int:
    return max(0, min(left[1], right[1]) - max(left[0], right[0]))


def _diagnostic_boundary_pairs(
    gold_entities: dict[str, GoldEntity],
    pred_entities: dict[str, MedicalEntity],
    unmatched_gold_ids: set[str],
    unmatched_pred_ids: set[str],
    *,
    source_document_id: str,
) -> list[tuple[str, str]]:
    """Find diagnostic-only 1-to-1 same-type boundary correspondences.

    Never alters accepted R5-05-04 scorer metrics. Requires same entity type,
    compatible document identity, non-empty span overlap, and normalized token
    or substring containment.
    """
    candidates: list[tuple[int, str, str]] = []
    for g_id in sorted(unmatched_gold_ids):
        g_ent = gold_entities[g_id]
        g_span = (g_ent.span.start, g_ent.span.end)
        g_norm = normalize_text(g_ent.mention) or ""
        for p_id in sorted(unmatched_pred_ids):
            p_ent = pred_entities[p_id]
            if g_ent.entity_type != p_ent.type:
                continue
            p_span = _entity_span(p_ent)
            if p_span is None:
                continue
            p_doc = p_ent.provenance.document_id if p_ent.provenance else None
            if p_doc is not None and p_doc != source_document_id:
                continue
            overlap = _span_overlap(g_span, p_span)
            if overlap <= 0:
                continue
            p_norm = normalize_text(p_ent.surface_form) or ""
            if g_norm and p_norm and (g_norm in p_norm or p_norm in g_norm):
                candidates.append((-overlap, g_id, p_id))

    candidates.sort()
    used_g: set[str] = set()
    used_p: set[str] = set()
    matched: list[tuple[str, str]] = []
    for _, g_id, p_id in candidates:
        if g_id in used_g or p_id in used_p:
            continue
        used_g.add(g_id)
        used_p.add(p_id)
        matched.append((g_id, p_id))
    return matched


_CANONICAL_TEMPORAL_TOKENS = frozenset(
    {
        "current",
        "historical",
        "past",
        "present",
        "future",
        "planned",
        "hypothetical",
        "unknown",
        "unspecified",
        "not_applicable",
        "unavailable",
    }
)
_KNOWN_ENTITY_TYPE_SET = frozenset(ENTITY_CATEGORIES)
_KNOWN_RELATION_TYPE_SET = frozenset(RELATION_CATEGORIES)
_ONTOLOGY_CONCEPT_ID_RE = re.compile(r"^[A-Za-z]{1,8}(?::[A-Za-z0-9.-]{1,20}|[0-9]{1,12})$")
_SYNTHETIC_LOCAL_ID_RE = re.compile(
    r"^(?:[epd]r?[0-9]{0,5}|relation_[0-9]+|(?:pp|pd|sy|dr|pat)[0-9]{0,4}|"
    r"node_[0-9]+|edge_[0-9]+|hallu)$"
)
_DEFAULT_ALLOWED_SCENARIOS = frozenset(
    {"acute_care", "chronic_care", "clean", "clean_sc", "sc-demo", "baseline"}
)
_DEFAULT_ALLOWED_STRATA = frozenset(
    {"clean", "hard", "easy", "ambiguous", "negated", "temporal", "grounding"}
)
_EXACT_CREDENTIAL_KEYS = frozenset(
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
_CREDENTIAL_KEY_SUFFIXES = (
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


def _surrogate_id(prefix: str, value: str, *, length: int = 10) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def _safe_exact_match(
    value: str | None,
    *,
    approved_exact: str | None,
    placeholder: str,
) -> str | None:
    """Allow verbatim output ONLY when matching an approved Gold identifier; never regex."""
    if value is None:
        return None
    if approved_exact is not None and value == approved_exact:
        return value
    return placeholder


def _safe_allowlist(
    value: str | None,
    *,
    allowed: frozenset[str],
    placeholder: str,
) -> str | None:
    if value is None:
        return None
    return value if value in allowed else placeholder


def _safe_entity_type(value: str | None) -> str:
    return (
        _safe_allowlist(value, allowed=_KNOWN_ENTITY_TYPE_SET, placeholder="<non_canonical_type>")
        or "<non_canonical_type>"
    )


def _safe_relation_type(value: str | None) -> str:
    return (
        _safe_allowlist(
            value, allowed=_KNOWN_RELATION_TYPE_SET, placeholder="<non_canonical_relation>"
        )
        or "<non_canonical_relation>"
    )


def _safe_temporal_value(value: str | None) -> str | None:
    return _safe_allowlist(
        value, allowed=_CANONICAL_TEMPORAL_TOKENS, placeholder="<non_canonical_temporal>"
    )


def _safe_concept_id(
    value: str | None,
    *,
    approved_concepts: frozenset[str] = frozenset(),
) -> str | None:
    if value is None:
        return None
    if value in approved_concepts:
        return value
    if value.isascii() and _ONTOLOGY_CONCEPT_ID_RE.match(value):
        return value
    return "<non_canonical_concept_id>"


def _safe_pred_item_id(value: str | None, *, kind: str = "entity") -> str | None:
    """Allow only bounded local synthetic IDs; replace arbitrary IDs with opaque surrogates."""
    if value is None:
        return None
    if value.isascii() and _SYNTHETIC_LOCAL_ID_RE.match(value):
        return value
    return _surrogate_id(f"pred_{kind}", value)


def _safe_sample_id(value: str, *, approved_sample_ids: frozenset[str]) -> str:
    if value in approved_sample_ids:
        return value
    return _surrogate_id("unexpected_sample", value)


def _safe_metadata_tag(
    value: str | None,
    *,
    allowed: frozenset[str],
    approved_exact_set: frozenset[str],
    kind: str,
) -> str | None:
    if value is None:
        return None
    if value in allowed or value in approved_exact_set:
        return value
    return _surrogate_id(kind, value)


def _is_credential_key(key: str) -> bool:
    norm = key.strip().casefold().replace("-", "_")
    return norm in _EXACT_CREDENTIAL_KEYS or norm.endswith(_CREDENTIAL_KEY_SUFFIXES)


def _extract_scientific_config(value: Any) -> Any:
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
            if _is_credential_key(raw_key):
                continue
            cleaned[raw_key] = _extract_scientific_config(value[raw_key])
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_extract_scientific_config(item) for item in value]
    raise ScoringError(
        f"Unsupported configuration value type in inference_config: {type(value).__name__}"
    )


def _strict_canonical_json(value: Any) -> str:
    scientific = _extract_scientific_config(value)
    return json.dumps(
        scientific,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _config_reference(
    run_record: RunRecord,
    *,
    allowed_scenarios: frozenset[str] = _DEFAULT_ALLOWED_SCENARIOS,
    allowed_strata: frozenset[str] = _DEFAULT_ALLOWED_STRATA,
    approved_strata: frozenset[str] = frozenset(),
) -> str:
    cfg = run_record.config
    inf_digest = hashlib.sha256(
        _strict_canonical_json(cfg.inference_config).encode("utf-8")
    ).hexdigest()[:12]
    parts = [
        f"model={cfg.model_name}",
        f"rev={cfg.model_revision or 'none'}",
        f"prompt={cfg.prompt_version or 'none'}",
        f"split={cfg.split}",
        f"inf={inf_digest}",
    ]
    if cfg.sample_ids is not None:
        subset_digest = hashlib.sha256(
            _strict_canonical_json(sorted(cfg.sample_ids)).encode("utf-8")
        ).hexdigest()[:12]
        parts.append(f"subset={len(cfg.sample_ids)}:{subset_digest}")
    if cfg.scenario:
        safe_sc = _safe_metadata_tag(
            cfg.scenario,
            allowed=allowed_scenarios,
            approved_exact_set=frozenset(),
            kind="scenario",
        )
        parts.append(f"scenario={safe_sc}")
    if cfg.stratum:
        safe_st = _safe_metadata_tag(
            cfg.stratum,
            allowed=allowed_strata,
            approved_exact_set=approved_strata,
            kind="stratum",
        )
        parts.append(f"stratum={safe_st}")
    return ";".join(parts)


def _pred_relation_id(rel: MedicalRelation, index: int) -> str:
    return rel.id or f"relation_{index}"


def _validate_entity_alignment_integrity(
    *,
    sample_id: str,
    align_name: str,
    align: Any,
    gold_ent_ids: set[str],
    pred_ent_ids: set[str],
    require_complete_coverage: bool,
) -> None:
    """Enforce strict 1-to-1 cardinality, disjointness, membership, and coverage."""
    matched_gold: set[str] = set()
    matched_pred: set[str] = set()
    for pair in align.pairs:
        if pair.gold_id not in gold_ent_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name} references unknown Gold entity "
                f"{pair.gold_id!r}"
            )
        if pair.gold_id in matched_gold:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name} violates 1-to-1 cardinality on Gold entity "
                f"{pair.gold_id!r}"
            )
        matched_gold.add(pair.gold_id)

        safe_pid = _safe_pred_item_id(pair.prediction_id, kind="entity")
        if pair.prediction_id not in pred_ent_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name} references unknown prediction entity "
                f"{safe_pid!r}"
            )
        if pair.prediction_id in matched_pred:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name} violates 1-to-1 cardinality on prediction "
                f"entity {safe_pid!r}"
            )
        matched_pred.add(pair.prediction_id)

    unmatched_gold: set[str] = set()
    for gid in align.unmatched_gold_ids:
        if gid not in gold_ent_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name}.unmatched_gold_ids references unknown "
                f"Gold entity {gid!r}"
            )
        if gid in unmatched_gold:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name}.unmatched_gold_ids contains duplicate Gold "
                f"entity {gid!r}"
            )
        if gid in matched_gold:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name} has overlapping matched/unmatched Gold "
                f"entity {gid!r}"
            )
        unmatched_gold.add(gid)

    unmatched_pred: set[str] = set()
    for pid in align.unmatched_prediction_ids:
        safe_pid = _safe_pred_item_id(pid, kind="entity")
        if pid not in pred_ent_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name}.unmatched_prediction_ids references "
                f"unknown prediction entity {safe_pid!r}"
            )
        if pid in unmatched_pred:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name}.unmatched_prediction_ids contains "
                f"duplicate prediction entity {safe_pid!r}"
            )
        if pid in matched_pred:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name} has overlapping matched/unmatched prediction "
                f"entity {safe_pid!r}"
            )
        unmatched_pred.add(pid)

    if require_complete_coverage:
        if (matched_gold | unmatched_gold) != gold_ent_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name} does not partition all Gold entity IDs"
            )
        if (matched_pred | unmatched_pred) != pred_ent_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: {align_name} does not partition all prediction entity IDs"
            )


def _validate_relation_alignment_integrity(
    *,
    sample_id: str,
    rel_align: Any,
    gold_rel_ids: set[str],
    pred_rel_ids: set[str],
    require_complete_coverage: bool,
) -> None:
    """Enforce strict 1-to-1 relation alignment cardinality, disjointness, and coverage."""
    matched_gold: set[str] = set()
    matched_pred: set[str] = set()
    for gid, pid in rel_align.pairs:
        if gid not in gold_rel_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment references unknown Gold relation {gid!r}"
            )
        if gid in matched_gold:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment violates 1-to-1 cardinality on Gold "
                f"relation {gid!r}"
            )
        matched_gold.add(gid)

        safe_rid = _safe_pred_item_id(pid, kind="rel")
        if pid not in pred_rel_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment references unknown prediction "
                f"relation {safe_rid!r}"
            )
        if pid in matched_pred:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment violates 1-to-1 cardinality on "
                f"prediction relation {safe_rid!r}"
            )
        matched_pred.add(pid)

    unmatched_gold: set[str] = set()
    for gid in rel_align.unmatched_gold_ids:
        if gid not in gold_rel_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment.unmatched_gold_ids references unknown "
                f"Gold relation {gid!r}"
            )
        if gid in unmatched_gold:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment.unmatched_gold_ids contains duplicate "
                f"Gold relation {gid!r}"
            )
        if gid in matched_gold:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment has overlapping matched/unmatched "
                f"Gold relation {gid!r}"
            )
        unmatched_gold.add(gid)

    unmatched_pred: set[str] = set()
    for pid in rel_align.unmatched_prediction_ids:
        safe_rid = _safe_pred_item_id(pid, kind="rel")
        if pid not in pred_rel_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment.unmatched_prediction_ids references "
                f"unknown prediction relation {safe_rid!r}"
            )
        if pid in unmatched_pred:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment.unmatched_prediction_ids contains "
                f"duplicate prediction relation {safe_rid!r}"
            )
        if pid in matched_pred:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment has overlapping matched/unmatched "
                f"prediction relation {safe_rid!r}"
            )
        unmatched_pred.add(pid)

    if require_complete_coverage:
        if (matched_gold | unmatched_gold) != gold_rel_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment does not partition all Gold relation IDs"
            )
        if (matched_pred | unmatched_pred) != pred_rel_ids:
            raise ScoringError(
                f"Sample {sample_id!r}: relation_alignment does not partition all prediction "
                "relation IDs"
            )


def _validate_run_consistency(
    gold_dataset: GoldDataset,
    run_record: RunRecord,
) -> tuple[dict[str, GoldRecord], dict[str, NormalizedPredictionRecord], list[Any]]:
    """Validate identity, population, outcome, and alignment integrity before analysis."""
    cfg = run_record.config
    report = run_record.report
    approved_sample_ids = frozenset(rec.sample_id for rec in gold_dataset.records)

    if run_record.run_id != cfg.run_id:
        raise ScoringError(
            f"RunRecord.run_id ({run_record.run_id!r}) mismatches config.run_id ({cfg.run_id!r})"
        )
    if cfg.dataset_id != gold_dataset.dataset_id or report.dataset_id != gold_dataset.dataset_id:
        raise ScoringError(
            f"Run dataset_id ({cfg.dataset_id!r}/{report.dataset_id!r}) mismatches "
            f"Gold dataset_id {gold_dataset.dataset_id!r}"
        )
    if (
        cfg.dataset_version != gold_dataset.dataset_version
        or report.dataset_version != gold_dataset.dataset_version
    ):
        raise ScoringError(
            f"Run dataset_version ({cfg.dataset_version!r}/{report.dataset_version!r}) "
            f"mismatches Gold dataset_version {gold_dataset.dataset_version!r}"
        )
    if cfg.split != gold_dataset.split or report.split != gold_dataset.split:
        raise ScoringError(
            f"Run split ({cfg.split!r}/{report.split!r}) mismatches Gold split "
            f"{gold_dataset.split!r}"
        )
    if cfg.eligibility != gold_dataset.eligibility:
        raise ScoringError(
            f"Run eligibility {cfg.eligibility!r} mismatches Gold eligibility "
            f"{gold_dataset.eligibility!r}"
        )
    if report.total_expected != len(report.samples):
        raise ScoringError(
            f"EvaluationReport.total_expected ({report.total_expected}) does not match "
            f"len(report.samples) ({len(report.samples)})"
        )

    gold_by_sample = {rec.sample_id: rec for rec in gold_dataset.records}
    pred_by_sample: dict[str, NormalizedPredictionRecord] = {}
    for pred in run_record.predictions:
        safe_psid = _safe_sample_id(pred.sample_id, approved_sample_ids=approved_sample_ids)
        if pred.sample_id in pred_by_sample:
            raise ScoringError(f"Duplicate prediction record in RunRecord: {safe_psid!r}")
        pred_by_sample[pred.sample_id] = pred

    sample_evals_sorted = sorted(report.samples, key=lambda s: s.sample_id)
    seen_eval_ids: set[str] = set()
    for sample_eval in sample_evals_sorted:
        safe_esid = _safe_sample_id(sample_eval.sample_id, approved_sample_ids=approved_sample_ids)
        if sample_eval.sample_id in seen_eval_ids:
            raise ScoringError(f"Duplicate sample_id in EvaluationReport: {safe_esid!r}")
        seen_eval_ids.add(sample_eval.sample_id)
        if sample_eval.sample_id not in gold_by_sample:
            raise ScoringError(f"Evaluated sample_id {safe_esid!r} not found in GoldDataset")
        if sample_eval.sample_id not in pred_by_sample:
            raise ScoringError(
                f"Evaluated sample_id {safe_esid!r} missing in RunRecord.predictions"
            )

    if cfg.sample_ids is not None:
        if len(cfg.sample_ids) != len(set(cfg.sample_ids)):
            raise ScoringError("EvaluationRunConfig.sample_ids contains duplicate IDs")
        if set(cfg.sample_ids) != seen_eval_ids:
            raise ScoringError(
                "Evaluated samples in EvaluationReport do not match configured sample_ids subset"
            )

    unexpected_preds = sorted(set(pred_by_sample) - seen_eval_ids)
    if unexpected_preds:
        safe_unexpected = [
            _safe_sample_id(sid, approved_sample_ids=approved_sample_ids)
            for sid in unexpected_preds
        ]
        raise ScoringError(
            f"RunRecord.predictions contains unknown/unexpected sample_id(s): {safe_unexpected}"
        )

    operational_fail_outcomes = {
        PredictionOutcome.GENERATION_ERROR,
        PredictionOutcome.MISSING_PREDICTION,
        PredictionOutcome.MALFORMED_JSON,
        PredictionOutcome.SCHEMA_FAILURE,
    }

    for sample_eval in sample_evals_sorted:
        sid = sample_eval.sample_id
        gold_rec = gold_by_sample[sid]
        pred_rec = pred_by_sample[sid]

        if pred_rec.outcome is not sample_eval.outcome:
            raise ScoringError(
                f"Sample {sid!r}: prediction outcome {pred_rec.outcome!r} disagrees with "
                f"SampleEvaluation.outcome {sample_eval.outcome!r}"
            )
        if pred_rec.generation_success != sample_eval.generation_success:
            raise ScoringError(
                f"Sample {sid!r}: prediction generation_success disagrees with SampleEvaluation"
            )
        if pred_rec.parse_success != sample_eval.parse_success:
            raise ScoringError(
                f"Sample {sid!r}: prediction parse_success disagrees with SampleEvaluation"
            )
        if pred_rec.ontology_valid != sample_eval.ontology_valid:
            raise ScoringError(
                f"Sample {sid!r}: prediction ontology_valid disagrees with SampleEvaluation"
            )

        if sample_eval.outcome in operational_fail_outcomes:
            if pred_rec.normalized_graph is not None or sample_eval.parse_success:
                raise ScoringError(
                    f"Sample {sid!r}: operational failure {sample_eval.outcome!r} must not carry "
                    "parsed GraphIR or parse_success=True"
                )
            if sample_eval.score is not None:
                if sample_eval.score.sample_id != sid:
                    raise ScoringError(
                        f"Sample {sid!r}: GraphPairScore.sample_id does not match "
                        "SampleEvaluation.sample_id"
                    )
                if sample_eval.score.outcome is not sample_eval.outcome:
                    raise ScoringError(
                        f"Sample {sid!r}: GraphPairScore.outcome {sample_eval.score.outcome!r} "
                        f"disagrees with SampleEvaluation.outcome {sample_eval.outcome!r}"
                    )
            continue

        if sample_eval.score is not None:
            if sample_eval.score.sample_id != sid:
                raise ScoringError(
                    f"Sample {sid!r}: GraphPairScore.sample_id does not match "
                    "SampleEvaluation.sample_id"
                )
            if sample_eval.score.outcome is not sample_eval.outcome:
                raise ScoringError(
                    f"Sample {sid!r}: GraphPairScore.outcome {sample_eval.score.outcome!r} "
                    f"disagrees with SampleEvaluation.outcome {sample_eval.outcome!r}"
                )

        graph = pred_rec.normalized_graph
        gold_available = _is_gold_record_available(gold_rec)
        if graph is not None and gold_available and sample_eval.score is None:
            raise ScoringError(
                f"Sample {sid!r}: parsed GraphIR with available Gold lacks GraphPairScore"
            )

        if graph is not None and sample_eval.score is not None:
            pred_ent_ids: set[str] = set()
            for ent in graph.entities:
                if ent.id in pred_ent_ids:
                    safe_pid = _safe_pred_item_id(ent.id, kind="entity")
                    raise ScoringError(
                        f"Sample {sid!r}: duplicate predicted entity id {safe_pid!r}"
                    )
                pred_ent_ids.add(ent.id)

            pred_rel_ids: set[str] = set()
            for idx, rel in enumerate(graph.relations):
                rid = _pred_relation_id(rel, idx)
                if rid in pred_rel_ids:
                    safe_rid = _safe_pred_item_id(rid, kind="rel")
                    raise ScoringError(
                        f"Sample {sid!r}: duplicate prediction relation ID {safe_rid!r}"
                    )
                pred_rel_ids.add(rid)

            gold_ent_ids = {e.annotation_id for e in gold_rec.entities}
            gold_rel_ids = {r.annotation_id for r in gold_rec.relations}

            for align_name, align in (
                ("entity_alignment", sample_eval.score.entity_alignment),
                ("type_alignment", sample_eval.score.type_alignment),
                ("concept_alignment", sample_eval.score.concept_alignment),
            ):
                if align is None:
                    continue
                _validate_entity_alignment_integrity(
                    sample_id=sid,
                    align_name=align_name,
                    align=align,
                    gold_ent_ids=gold_ent_ids,
                    pred_ent_ids=pred_ent_ids,
                    require_complete_coverage=gold_available,
                )

            _validate_relation_alignment_integrity(
                sample_id=sid,
                rel_align=sample_eval.score.relation_alignment,
                gold_rel_ids=gold_rel_ids,
                pred_rel_ids=pred_rel_ids,
                require_complete_coverage=gold_available,
            )

    return gold_by_sample, pred_by_sample, sample_evals_sorted


class ErrorAnalyzer:
    """Deterministic R5-05-05 error classifier consuming GoldDataset and RunRecord."""

    def __init__(
        self,
        *,
        allowed_scenarios: Collection[str] | None = None,
        allowed_strata: Collection[str] | None = None,
    ) -> None:
        self._allowed_scenarios: frozenset[str] = (
            _DEFAULT_ALLOWED_SCENARIOS | frozenset(allowed_scenarios)
            if allowed_scenarios is not None
            else _DEFAULT_ALLOWED_SCENARIOS
        )
        self._allowed_strata: frozenset[str] = (
            _DEFAULT_ALLOWED_STRATA | frozenset(allowed_strata)
            if allowed_strata is not None
            else _DEFAULT_ALLOWED_STRATA
        )

    def analyze(
        self,
        gold_dataset: GoldDataset,
        run_record: RunRecord,
        *,
        record_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> ErrorAnalysisReport:
        """Classify discrepancies on an already-executed R5-05-04 RunRecord."""
        # 1. Enforce eligibility & validate Gold dataset against R5-05-03 contract
        enforce_gold_eligibility(
            gold_dataset.eligibility,
            gold_dataset.contract_id,
            gold_dataset.contract_version,
        )
        validation_result = validate_gold_dataset(gold_dataset)
        if not validation_result.is_valid:
            error_msgs = "; ".join(f"{e.code}: {e.message}" for e in validation_result.errors)
            raise ScoringError(f"Gold dataset contract validation failed: {error_msgs}")

        # 2. Validate RunRecord & EvaluationReport identity, outcomes, and alignments
        cfg = run_record.config
        gold_by_sample, pred_by_sample, sample_evals_sorted = _validate_run_consistency(
            gold_dataset, run_record
        )

        # 3. Deterministic per-sample classification
        approved_lineage_ids = frozenset(
            rec.lineage_parent_id for rec in gold_dataset.records if rec.lineage_parent_id
        )
        config_ref = _config_reference(
            run_record,
            allowed_scenarios=self._allowed_scenarios,
            allowed_strata=self._allowed_strata,
            approved_strata=approved_lineage_ids,
        )
        errors: list[DetailedErrorRecord] = []
        sample_summaries: list[SampleAnalysisSummary] = []
        unavailable_counts: Counter[ErrorCategory] = Counter()
        unavailable_samples: dict[ErrorCategory, set[str]] = defaultdict(set)
        unavailable_reasons: dict[ErrorCategory, str] = {}
        schema_limited_cats: set[ErrorCategory] = set()

        applicable_samples = 0
        unavailable_gold_samples = 0
        parsed_applicable_samples = 0
        operational_failure_samples = 0
        provenance_notes: list[str] = []
        has_reference_only_parsed = False

        id_disambiguator: Counter[tuple[str, str, str, str, str]] = Counter()

        def build_error(
            *,
            sample_id: str,
            gold_rec: GoldRecord,
            sample_scenario: str | None,
            sample_stratum: str | None,
            primary_category: ErrorCategory,
            reason_code: str,
            classification_reason: str,
            gold_annotation_id: str | None = None,
            prediction_item_id: str | None = None,
            gold_item_type: str | None = None,
            prediction_item_type: str | None = None,
            alignment_reference: str | None = None,
            affected_metrics: list[str] | None = None,
            secondary_categories: list[ErrorCategory] | None = None,
            diagnostic_tags: list[str] | None = None,
            discrepancy_evidence: dict[str, Any] | None = None,
            applicability_status: ApplicabilityState = ApplicabilityState.APPLICABLE,
            uncertainty_state: UncertaintyState = UncertaintyState.DETERMINED,
            verification_status: VerificationStatus = VerificationStatus.UNVERIFIED,
            is_confirmed_error: bool = True,
        ) -> DetailedErrorRecord:
            spec = ERROR_TAXONOMY_REGISTRY[primary_category]
            item_kind = "rel" if spec.granularity.value in {"relation", "context"} else "entity"
            safe_pred_id = _safe_pred_item_id(prediction_item_id, kind=item_kind)
            key = (
                sample_id,
                primary_category.value,
                reason_code,
                gold_annotation_id or "",
                safe_pred_id or "",
            )
            seq = id_disambiguator[key]
            id_disambiguator[key] += 1
            return DetailedErrorRecord(
                error_id=_stable_error_id(
                    run_id=run_record.run_id,
                    sample_id=sample_id,
                    category=primary_category,
                    reason_code=reason_code,
                    gold_id=gold_annotation_id,
                    pred_id=safe_pred_id,
                    seq=seq,
                ),
                primary_category=primary_category,
                secondary_categories=secondary_categories or [],
                diagnostic_tags=diagnostic_tags or [],
                granularity=spec.granularity,
                rule_id=spec.rule_id,
                rule_version=spec.rule_version,
                reason_code=reason_code,
                run_id=run_record.run_id,
                dataset_id=gold_dataset.dataset_id,
                dataset_version=gold_dataset.dataset_version,
                split=gold_dataset.split,
                eligibility=gold_dataset.eligibility,
                sample_id=sample_id,
                source_document_id=gold_rec.source_document_id,
                parent_lineage_id=gold_rec.lineage_parent_id,
                model_name=cfg.model_name,
                model_revision=cfg.model_revision,
                prompt_version=cfg.prompt_version,
                configuration_reference=config_ref,
                scenario=sample_scenario,
                stratum=sample_stratum,
                gold_annotation_id=gold_annotation_id,
                prediction_item_id=safe_pred_id,
                gold_item_type=gold_item_type,
                prediction_item_type=prediction_item_type,
                alignment_reference=alignment_reference,
                affected_metrics=(
                    affected_metrics if affected_metrics is not None else list(spec.related_metrics)
                ),
                discrepancy_evidence=discrepancy_evidence or {},
                applicability_status=applicability_status,
                classification_origin=ClassificationOrigin.AUTOMATIC_DETERMINISTIC,
                verification_status=verification_status,
                classification_reason=classification_reason,
                uncertainty_state=uncertainty_state,
                is_confirmed_error=is_confirmed_error,
            )

        for sample_eval in sample_evals_sorted:
            sample_id = sample_eval.sample_id
            gold_rec = gold_by_sample[sample_id]
            pred_rec = pred_by_sample[sample_id]
            ext_meta = (record_metadata or {}).get(sample_id, {})
            raw_scenario = (
                ext_meta.get("scenario")
                if isinstance(ext_meta.get("scenario"), str)
                else cfg.scenario
            )
            sample_scenario = _safe_metadata_tag(
                raw_scenario,
                allowed=self._allowed_scenarios,
                approved_exact_set=frozenset(),
                kind="scenario",
            )
            raw_stratum = (
                ext_meta.get("stratum") if isinstance(ext_meta.get("stratum"), str) else cfg.stratum
            ) or gold_rec.lineage_parent_id
            sample_stratum = _safe_metadata_tag(
                raw_stratum,
                allowed=self._allowed_strata,
                approved_exact_set=approved_lineage_ids,
                kind="stratum",
            )
            gold_available = _is_gold_record_available(gold_rec)
            if gold_available:
                applicable_samples += 1
            else:
                unavailable_gold_samples += 1

            sample_errors: list[DetailedErrorRecord] = []
            unverifiable_count = 0
            outcome = sample_eval.outcome

            sample_applicable_cats: set[ErrorCategory] = {
                ErrorCategory.FORMAT_SCHEMA_ERROR,
                ErrorCategory.GENERATION_FAILURE,
                ErrorCategory.MISSING_PREDICTION,
            }
            sample_unavailable_cats: set[ErrorCategory] = {
                ErrorCategory.UNCERTAINTY_ERROR,
                ErrorCategory.EXPERIENCER_ERROR,
                ErrorCategory.UNSUPPORTED_INFERENCE,
            }
            sample_not_applicable_cats: set[ErrorCategory] = set()
            sample_support_counts: dict[str, int] = {
                ErrorCategory.FORMAT_SCHEMA_ERROR.value: 1,
                ErrorCategory.GENERATION_FAILURE.value: 1,
                ErrorCategory.MISSING_PREDICTION.value: 1,
            }
            if sample_eval.parse_success:
                sample_applicable_cats.add(ErrorCategory.ONTOLOGY_CONSTRAINT_VIOLATION)
                sample_support_counts[ErrorCategory.ONTOLOGY_CONSTRAINT_VIOLATION.value] = 1

            confirmed_gold_ent_types: Counter[str] = Counter()
            observed_pred_ent_types: Counter[str] = Counter()
            confirmed_gold_rel_types: Counter[str] = Counter()
            observed_pred_rel_types: Counter[str] = Counter()

            if gold_available:
                for g_ent in gold_rec.entities:
                    if g_ent.annotation_status not in UNAVAILABLE_GOLD_STATUSES:
                        confirmed_gold_ent_types[g_ent.entity_type] += 1
                for g_rel in gold_rec.relations:
                    if g_rel.annotation_status not in UNAVAILABLE_GOLD_STATUSES:
                        confirmed_gold_rel_types[g_rel.relation_type] += 1

            # Operational failures (do NOT fabricate entity/relation semantic errors)
            if outcome in {
                PredictionOutcome.GENERATION_ERROR,
                PredictionOutcome.MISSING_PREDICTION,
                PredictionOutcome.MALFORMED_JSON,
                PredictionOutcome.SCHEMA_FAILURE,
            }:
                operational_failure_samples += 1
                if outcome is PredictionOutcome.GENERATION_ERROR:
                    cat = ErrorCategory.GENERATION_FAILURE
                    reason_code = "generation_error"
                    msg = "Model generation failed before producing parseable output."
                elif outcome is PredictionOutcome.MISSING_PREDICTION:
                    cat = ErrorCategory.MISSING_PREDICTION
                    reason_code = "missing_prediction"
                    msg = "Expected sample ID was omitted from evaluated predictions."
                elif outcome is PredictionOutcome.MALFORMED_JSON:
                    cat = ErrorCategory.FORMAT_SCHEMA_ERROR
                    reason_code = "malformed_json"
                    msg = "Model output could not be parsed as valid JSON."
                else:
                    cat = ErrorCategory.FORMAT_SCHEMA_ERROR
                    reason_code = "schema_failure"
                    msg = "Parsed JSON failed GraphIR schema validation."

                sample_errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=cat,
                        reason_code=reason_code,
                        classification_reason=msg,
                        discrepancy_evidence={
                            "outcome": outcome.value,
                            "generation_success": sample_eval.generation_success,
                            "parse_success": sample_eval.parse_success,
                            "gold_available_for_strict_penalty": gold_available,
                        },
                        affected_metrics=[
                            "generation_success_rate",
                            "parse_success_rate",
                            *(["macro_f1_strict_v1"] if gold_available else []),
                        ],
                    )
                )
            elif outcome is PredictionOutcome.ONTOLOGY_INVALID:
                operational_failure_samples += 1
                sample_errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=ErrorCategory.ONTOLOGY_CONSTRAINT_VIOLATION,
                        reason_code="ontology_invalid",
                        classification_reason=(
                            "Parsed GraphIR violated OntologyValidator constraints."
                        ),
                        discrepancy_evidence={
                            "outcome": outcome.value,
                            "parse_success": sample_eval.parse_success,
                            "ontology_valid": sample_eval.ontology_valid,
                        },
                    )
                )

            # Inspect semantic/context/grounding ONLY if parsed GraphIR & available Gold
            graph = pred_rec.normalized_graph
            graph_inspected = False
            provenance_checks_applicable = False
            gold_evidence_comparison_applicable = False
            if graph is not None and not gold_available:
                for cat in (
                    ErrorCategory.ENTITY_OMISSION,
                    ErrorCategory.RELATION_OMISSION,
                ):
                    unavailable_counts[cat] += 1
                    unavailable_samples[cat].add(sample_id)
                    unavailable_reasons[cat] = (
                        f"Gold record annotation_status={gold_rec.annotation_status!r} is "
                        "unavailable/unconfirmed."
                    )
                    sample_unavailable_cats.add(cat)
                unverifiable_count += 1
            elif graph is None and sample_eval.parse_success:
                has_reference_only_parsed = True
                unverifiable_count += 1
                for sem_cat in (
                    ErrorCategory.ENTITY_OMISSION,
                    ErrorCategory.ENTITY_HALLUCINATION,
                    ErrorCategory.RELATION_OMISSION,
                    ErrorCategory.RELATION_HALLUCINATION,
                ):
                    unavailable_counts[sem_cat] += 1
                    unavailable_samples[sem_cat].add(sample_id)
                    unavailable_reasons[sem_cat] = (
                        "Parsed prediction was supplied as reference-only (normalized_graph=None) "
                        "and was not dereferenced for semantic inspection."
                    )
                    sample_unavailable_cats.add(sem_cat)
            elif graph is not None and gold_available and sample_eval.score is not None:
                graph_inspected = True
                provenance_checks_applicable = True
                parsed_applicable_samples += 1
                if gold_rec.annotation_status == "complete":
                    for p_ent in graph.entities:
                        observed_pred_ent_types[_safe_entity_type(p_ent.type)] += 1
                    for p_rel in graph.relations:
                        observed_pred_rel_types[_safe_relation_type(p_rel.relation)] += 1

                # Establish category-specific support on this inspected sample
                confirmed_ents = [
                    e
                    for e in gold_rec.entities
                    if e.annotation_status not in UNAVAILABLE_GOLD_STATUSES
                ]
                confirmed_rels = [
                    r
                    for r in gold_rec.relations
                    if r.annotation_status not in UNAVAILABLE_GOLD_STATUSES
                ]
                confirmed_mapped = [
                    e
                    for e in confirmed_ents
                    if e.concept_mapping
                    and e.concept_mapping.status in {"mapped", "adjudicated"}
                    and _entity_concept(e) is not None
                ]
                neg_rels = [
                    r
                    for r in confirmed_rels
                    if r.context is not None and r.context.negation in {"negated", "affirmed"}
                ]
                neg_unavail = any(
                    r.context is not None and r.context.negation == "unavailable"
                    for r in confirmed_rels
                )
                temp_rels = [
                    r
                    for r in confirmed_rels
                    if r.context is not None
                    and r.context.temporality
                    not in {None, "unknown", "unavailable", "not_applicable"}
                ]
                temp_unavail = any(
                    r.context is not None and r.context.temporality == "unavailable"
                    for r in confirmed_rels
                )
                verified_ev_count = sum(
                    1
                    for ev in gold_rec.evidence
                    if ev.annotation_status not in UNAVAILABLE_GOLD_STATUSES
                    and ev.provenance is not None
                    and ev.provenance.review_status in {"approved", "adjudicated"}
                    and ev.provenance.adjudication_decision in {"accept", "modify"}
                )
                gold_evidence_comparison_applicable = verified_ev_count > 0

                if confirmed_ents:
                    for c_ent in (
                        ErrorCategory.ENTITY_OMISSION,
                        ErrorCategory.ENTITY_BOUNDARY_ERROR,
                        ErrorCategory.ENTITY_TYPE_ERROR,
                    ):
                        sample_applicable_cats.add(c_ent)
                        sample_support_counts[c_ent.value] = len(confirmed_ents)
                if gold_rec.annotation_status == "complete":
                    sample_applicable_cats.add(ErrorCategory.ENTITY_HALLUCINATION)
                    sample_support_counts[ErrorCategory.ENTITY_HALLUCINATION.value] = max(
                        1, len(graph.entities)
                    )
                    sample_applicable_cats.add(ErrorCategory.RELATION_HALLUCINATION)
                    sample_support_counts[ErrorCategory.RELATION_HALLUCINATION.value] = max(
                        1, len(graph.relations)
                    )
                else:
                    sample_unavailable_cats.add(ErrorCategory.ENTITY_HALLUCINATION)
                    sample_unavailable_cats.add(ErrorCategory.RELATION_HALLUCINATION)

                if confirmed_mapped:
                    sample_applicable_cats.add(ErrorCategory.ONTOLOGY_MAPPING_ERROR)
                    sample_support_counts[ErrorCategory.ONTOLOGY_MAPPING_ERROR.value] = len(
                        confirmed_mapped
                    )
                else:
                    sample_unavailable_cats.add(ErrorCategory.ONTOLOGY_MAPPING_ERROR)

                if confirmed_rels:
                    for c_rel in (
                        ErrorCategory.RELATION_OMISSION,
                        ErrorCategory.RELATION_TYPE_ERROR,
                        ErrorCategory.RELATION_DIRECTION_ERROR,
                    ):
                        sample_applicable_cats.add(c_rel)
                        sample_support_counts[c_rel.value] = len(confirmed_rels)

                if neg_rels:
                    sample_applicable_cats.add(ErrorCategory.NEGATION_ERROR)
                    sample_support_counts[ErrorCategory.NEGATION_ERROR.value] = len(neg_rels)
                elif neg_unavail:
                    sample_unavailable_cats.add(ErrorCategory.NEGATION_ERROR)
                    unavailable_counts[ErrorCategory.NEGATION_ERROR] += 1
                    unavailable_samples[ErrorCategory.NEGATION_ERROR].add(sample_id)
                    unavailable_reasons[ErrorCategory.NEGATION_ERROR] = (
                        "Gold relation negation context is marked unavailable."
                    )
                else:
                    sample_not_applicable_cats.add(ErrorCategory.NEGATION_ERROR)

                if temp_rels:
                    sample_applicable_cats.add(ErrorCategory.TEMPORALITY_ERROR)
                    sample_support_counts[ErrorCategory.TEMPORALITY_ERROR.value] = len(temp_rels)
                elif temp_unavail:
                    sample_unavailable_cats.add(ErrorCategory.TEMPORALITY_ERROR)
                    unavailable_counts[ErrorCategory.TEMPORALITY_ERROR] += 1
                    unavailable_samples[ErrorCategory.TEMPORALITY_ERROR].add(sample_id)
                    unavailable_reasons[ErrorCategory.TEMPORALITY_ERROR] = (
                        "Gold relation temporality context is marked unavailable."
                    )
                else:
                    sample_not_applicable_cats.add(ErrorCategory.TEMPORALITY_ERROR)

                if gold_evidence_comparison_applicable:
                    sample_applicable_cats.add(ErrorCategory.EVIDENCE_ERROR)
                    sample_support_counts[ErrorCategory.EVIDENCE_ERROR.value] = verified_ev_count
                else:
                    sample_unavailable_cats.add(ErrorCategory.EVIDENCE_ERROR)

                pair_score: GraphPairScore = sample_eval.score
                semantic_errors = self._classify_parsed_pair(
                    gold_rec=gold_rec,
                    graph=graph,
                    pair_score=pair_score,
                    sample_id=sample_id,
                    sample_scenario=sample_scenario,
                    sample_stratum=sample_stratum,
                    build_error=build_error,
                    unavailable_counts=unavailable_counts,
                    unavailable_samples=unavailable_samples,
                    unavailable_reasons=unavailable_reasons,
                    schema_limited_cats=schema_limited_cats,
                )
                prov_ev_count = sum(
                    1
                    for err in semantic_errors
                    if err.primary_category is ErrorCategory.EVIDENCE_ERROR
                    and err.reason_code
                    in {"contradictory_source_document", "out_of_bounds_source_span"}
                )
                if prov_ev_count > 0 and not gold_evidence_comparison_applicable:
                    sample_applicable_cats.add(ErrorCategory.EVIDENCE_ERROR)
                    sample_support_counts[ErrorCategory.EVIDENCE_ERROR.value] = prov_ev_count
                    unavailable_reasons[ErrorCategory.EVIDENCE_ERROR] = (
                        "Aligned-target Gold evidence annotations unavailable; unmatched "
                        "provenance-bounds violations remain evaluated independently."
                    )
                for err in semantic_errors:
                    if not err.is_confirmed_error:
                        unverifiable_count += 1
                    sample_errors.append(err)

                # Always record unsupported clinical context & manual-only dimensions explicitly
                for unsupported_cat in (
                    ErrorCategory.UNCERTAINTY_ERROR,
                    ErrorCategory.EXPERIENCER_ERROR,
                ):
                    unavailable_counts[unsupported_cat] += max(1, len(gold_rec.relations))
                    unavailable_samples[unsupported_cat].add(sample_id)
                    unavailable_reasons[unsupported_cat] = (
                        "Current production GraphIR schema does not expose typed certainty or "
                        "experiencer fields; not evaluable without fabricating predictions."
                    )
                    schema_limited_cats.add(unsupported_cat)

                unavailable_counts[ErrorCategory.UNSUPPORTED_INFERENCE] += max(
                    1, len(graph.entities)
                )
                unavailable_samples[ErrorCategory.UNSUPPORTED_INFERENCE].add(sample_id)
                unavailable_reasons[ErrorCategory.UNSUPPORTED_INFERENCE] = (
                    "Requires manual clinical verification; automatic Gold/provenance diffs "
                    "cannot confirm clinical unsupported inference."
                )

            errors.extend(sample_errors)
            observed_cats = sorted(
                {err.primary_category for err in sample_errors},
                key=lambda c: c.value,
            )
            confirmed_assigns = sum(
                1 + len(err.secondary_categories) for err in sample_errors if err.is_confirmed_error
            )
            unverified_assigns = sum(
                1 + len(err.secondary_categories)
                for err in sample_errors
                if not err.is_confirmed_error
            )
            assignment_count = confirmed_assigns + unverified_assigns
            confirmed_count = sum(1 for err in sample_errors if err.is_confirmed_error)
            unconfirmed_count = sum(1 for err in sample_errors if not err.is_confirmed_error)
            sample_summaries.append(
                SampleAnalysisSummary(
                    sample_id=sample_id,
                    source_document_id=gold_rec.source_document_id,
                    parent_lineage_id=gold_rec.lineage_parent_id,
                    outcome=outcome.value,
                    gold_available=gold_available,
                    graph_inspected=graph_inspected,
                    semantic_analysis_applicable=graph_inspected,
                    provenance_checks_applicable=provenance_checks_applicable,
                    gold_evidence_comparison_applicable=gold_evidence_comparison_applicable,
                    scenario=sample_scenario,
                    stratum=sample_stratum,
                    unique_incident_count=len(sample_errors),
                    confirmed_incident_count=confirmed_count,
                    unverifiable_incident_count=unconfirmed_count,
                    category_assignment_count=assignment_count,
                    confirmed_assignment_count=confirmed_assigns,
                    unverifiable_assignment_count=unverified_assigns,
                    categories_observed=observed_cats,
                    applicable_categories=sorted(sample_applicable_cats, key=lambda c: c.value),
                    unavailable_categories=sorted(sample_unavailable_cats, key=lambda c: c.value),
                    not_applicable_categories=sorted(
                        sample_not_applicable_cats, key=lambda c: c.value
                    ),
                    category_support_item_counts=dict(sorted(sample_support_counts.items())),
                    confirmed_gold_entity_type_counts=dict(
                        sorted(confirmed_gold_ent_types.items())
                    ),
                    observed_pred_entity_type_counts=dict(sorted(observed_pred_ent_types.items())),
                    confirmed_gold_relation_type_counts=dict(
                        sorted(confirmed_gold_rel_types.items())
                    ),
                    observed_pred_relation_type_counts=dict(
                        sorted(observed_pred_rel_types.items())
                    ),
                    has_operational_failure=any(
                        err.granularity.value == "operational" and err.is_confirmed_error
                        for err in sample_errors
                    ),
                    has_semantic_error=any(
                        err.granularity.value != "operational" and err.is_confirmed_error
                        for err in sample_errors
                    ),
                    unverifiable_item_count=unverifiable_count,
                )
            )

        if has_reference_only_parsed:
            provenance_notes.append(
                "One or more parsed samples carried normalized_reference without embedded "
                "normalized_graph and were not automatically dereferenced."
            )
        provenance_notes.append(
            "All automatic classifications carry verification_status='unverified' until "
            "independently adjudicated by a human reviewer."
        )

        unavailable_dimensions = [
            UnavailableDimensionSummary(
                category=cat,
                affected_sample_count=len(unavailable_samples[cat]),
                unavailable_item_count=unavailable_counts[cat],
                applicability_status=ApplicabilityState.NOT_EVALUABLE,
                reason=unavailable_reasons[cat],
                schema_limitation=(cat in schema_limited_cats),
            )
            for cat in sorted(unavailable_counts, key=lambda c: c.value)
        ]

        total_analyzed = len(sample_evals_sorted)
        samples_with_errors = sum(1 for s in sample_summaries if s.confirmed_incident_count > 0)
        confirmed_incidents_total = sum(1 for err in errors if err.is_confirmed_error)
        unverifiable_incidents_total = len(errors) - confirmed_incidents_total
        confirmed_assignments_total = sum(
            1 + len(err.secondary_categories) for err in errors if err.is_confirmed_error
        )
        unverifiable_assignments_total = sum(
            1 + len(err.secondary_categories) for err in errors if not err.is_confirmed_error
        )
        total_assignments = confirmed_assignments_total + unverifiable_assignments_total

        digest = hashlib.sha256(
            f"{run_record.run_id}|{gold_dataset.dataset_id}|{len(errors)}".encode("utf-8")
        ).hexdigest()[:12]

        report_scenario = _safe_metadata_tag(
            cfg.scenario,
            allowed=self._allowed_scenarios,
            approved_exact_set=frozenset(),
            kind="scenario",
        )
        report_stratum = _safe_metadata_tag(
            cfg.stratum,
            allowed=self._allowed_strata,
            approved_exact_set=approved_lineage_ids,
            kind="stratum",
        )

        return ErrorAnalysisReport(
            analysis_id=f"ea_{digest}",
            run_id=run_record.run_id,
            dataset_id=gold_dataset.dataset_id,
            dataset_version=gold_dataset.dataset_version,
            split=gold_dataset.split,
            eligibility=gold_dataset.eligibility,
            model_name=cfg.model_name,
            model_revision=cfg.model_revision,
            prompt_version=cfg.prompt_version,
            configuration_reference=config_ref,
            scenario=report_scenario,
            stratum=report_stratum,
            total_analyzed_samples=total_analyzed,
            applicable_samples=applicable_samples,
            unavailable_gold_samples=unavailable_gold_samples,
            parsed_applicable_samples=parsed_applicable_samples,
            operational_failure_samples=operational_failure_samples,
            samples_with_errors=samples_with_errors,
            unique_incident_count=len(errors),
            confirmed_incident_count=confirmed_incidents_total,
            unverifiable_incident_count=unverifiable_incidents_total,
            category_assignment_count=total_assignments,
            confirmed_assignment_count=confirmed_assignments_total,
            unverifiable_assignment_count=unverifiable_assignments_total,
            errors=errors,
            unavailable_dimensions=unavailable_dimensions,
            sample_summaries=sample_summaries,
            provenance_notes=provenance_notes,
        )

    def _classify_parsed_pair(
        self,
        *,
        gold_rec: GoldRecord,
        graph: GraphIR,
        pair_score: GraphPairScore,
        sample_id: str,
        sample_scenario: str | None,
        sample_stratum: str | None,
        build_error: Any,
        unavailable_counts: Counter[ErrorCategory],
        unavailable_samples: dict[ErrorCategory, set[str]],
        unavailable_reasons: dict[ErrorCategory, str],
        schema_limited_cats: set[ErrorCategory],
    ) -> list[DetailedErrorRecord]:
        del schema_limited_cats
        errors: list[DetailedErrorRecord] = []

        gold_entities = {e.annotation_id: e for e in gold_rec.entities}
        pred_entities = {e.id: e for e in graph.entities}
        approved_concepts = frozenset(
            c for c in (_entity_concept(e) for e in gold_rec.entities) if c is not None
        )
        struct_align = pair_score.entity_alignment
        type_align = pair_score.type_alignment
        concept_align = pair_score.concept_alignment
        rel_align = pair_score.relation_alignment

        explained_gold_entities: set[str] = set()
        explained_pred_entities: set[str] = set()

        # 1a. Entity type errors from accepted type-independent alignment (deduplicated!)
        for pair in sorted(type_align.pairs, key=lambda p: (p.gold_id, p.prediction_id)):
            if not pair.type_match:
                g_ent = gold_entities[pair.gold_id]
                p_ent = pred_entities[pair.prediction_id]
                if g_ent.annotation_status in UNAVAILABLE_GOLD_STATUSES:
                    continue
                explained_gold_entities.add(pair.gold_id)
                explained_pred_entities.add(pair.prediction_id)
                safe_p_type = _safe_entity_type(p_ent.type)
                errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=ErrorCategory.ENTITY_TYPE_ERROR,
                        reason_code="entity_type_mismatch",
                        classification_reason=(
                            f"Aligned entity pair disagrees on entity type: "
                            f"{g_ent.entity_type!r} vs {safe_p_type!r}."
                        ),
                        gold_annotation_id=pair.gold_id,
                        prediction_item_id=pair.prediction_id,
                        gold_item_type=g_ent.entity_type,
                        prediction_item_type=safe_p_type,
                        alignment_reference="type_alignment",
                        discrepancy_evidence={
                            "anchor_tier": pair.anchor_tier.name,
                            "gold_type": g_ent.entity_type,
                            "prediction_type": safe_p_type,
                            "gold_span": [g_ent.span.start, g_ent.span.end],
                            "prediction_span": list(_entity_span(p_ent))
                            if _entity_span(p_ent)
                            else None,
                            "scorer_entity_full_fp": 1,
                            "scorer_entity_full_fn": 1,
                        },
                    )
                )

        # 1b. Entity boundary errors on structurally aligned pairs with differing non-empty spans
        for pair in sorted(struct_align.pairs, key=lambda p: (p.gold_id, p.prediction_id)):
            g_ent = gold_entities[pair.gold_id]
            p_ent = pred_entities[pair.prediction_id]
            if g_ent.annotation_status in UNAVAILABLE_GOLD_STATUSES:
                continue
            g_span = (g_ent.span.start, g_ent.span.end)
            p_span = _entity_span(p_ent)
            if p_span is not None and g_span != p_span:
                explained_gold_entities.add(pair.gold_id)
                explained_pred_entities.add(pair.prediction_id)
                safe_p_type = _safe_entity_type(p_ent.type)
                errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=ErrorCategory.ENTITY_BOUNDARY_ERROR,
                        reason_code="span_offset_mismatch",
                        classification_reason=(
                            f"Aligned entity mention matches surface/canonical anchor but spans "
                            f"differ: {g_span} vs {p_span}."
                        ),
                        gold_annotation_id=pair.gold_id,
                        prediction_item_id=pair.prediction_id,
                        gold_item_type=g_ent.entity_type,
                        prediction_item_type=safe_p_type,
                        alignment_reference="entity_alignment",
                        discrepancy_evidence={
                            "anchor_tier": pair.anchor_tier.name,
                            "gold_span": list(g_span),
                            "prediction_span": list(p_span),
                        },
                    )
                )

        # 1c. Diagnostic-only 1-to-1 boundary overlap matching on remaining unmatched entities
        rem_unmatched_g = set(struct_align.unmatched_gold_ids) - explained_gold_entities
        rem_unmatched_p = set(struct_align.unmatched_prediction_ids) - explained_pred_entities
        rem_unmatched_g = {
            gid
            for gid in rem_unmatched_g
            if gold_entities[gid].annotation_status not in UNAVAILABLE_GOLD_STATUSES
        }
        diag_boundary = _diagnostic_boundary_pairs(
            gold_entities,
            pred_entities,
            rem_unmatched_g,
            rem_unmatched_p,
            source_document_id=gold_rec.source_document_id,
        )
        for gid, pid in diag_boundary:
            g_ent = gold_entities[gid]
            p_ent = pred_entities[pid]
            g_span = (g_ent.span.start, g_ent.span.end)
            p_span = _entity_span(p_ent)
            explained_gold_entities.add(gid)
            explained_pred_entities.add(pid)
            safe_p_type = _safe_entity_type(p_ent.type)
            errors.append(
                build_error(
                    sample_id=sample_id,
                    gold_rec=gold_rec,
                    sample_scenario=sample_scenario,
                    sample_stratum=sample_stratum,
                    primary_category=ErrorCategory.ENTITY_BOUNDARY_ERROR,
                    reason_code="diagnostic_partial_span_mismatch",
                    classification_reason=(
                        f"Diagnostic 1-to-1 boundary overlap for {g_ent.entity_type!r}: "
                        f"{g_span} vs {p_span}."
                    ),
                    gold_annotation_id=gid,
                    prediction_item_id=pid,
                    gold_item_type=g_ent.entity_type,
                    prediction_item_type=safe_p_type,
                    alignment_reference="diagnostic_boundary_overlap_v1",
                    discrepancy_evidence={
                        "gold_span": list(g_span),
                        "prediction_span": list(p_span) if p_span else None,
                    },
                )
            )

        # 1d. Remaining entity omissions
        for gid in sorted(set(struct_align.unmatched_gold_ids) - explained_gold_entities):
            g_ent = gold_entities[gid]
            if g_ent.annotation_status in UNAVAILABLE_GOLD_STATUSES:
                unavailable_counts[ErrorCategory.ENTITY_OMISSION] += 1
                unavailable_samples[ErrorCategory.ENTITY_OMISSION].add(sample_id)
                unavailable_reasons[ErrorCategory.ENTITY_OMISSION] = (
                    "Entity annotation status is unavailable/unconfirmed."
                )
                continue
            secondary: list[ErrorCategory] = []
            affected = ["entity_full_f1_v1", "entity_span_exact_f1_v1", "entity_exact_match"]
            if _entity_concept(g_ent) is not None:
                secondary.append(ErrorCategory.ONTOLOGY_MAPPING_ERROR)
                affected.append("concept_mapping_recall_v1")
            errors.append(
                build_error(
                    sample_id=sample_id,
                    gold_rec=gold_rec,
                    sample_scenario=sample_scenario,
                    sample_stratum=sample_stratum,
                    primary_category=ErrorCategory.ENTITY_OMISSION,
                    reason_code="missing_predicted_entity",
                    classification_reason=(
                        f"Confirmed Gold entity {gid!r} ({g_ent.entity_type}) omitted from "
                        "parsed prediction."
                    ),
                    gold_annotation_id=gid,
                    gold_item_type=g_ent.entity_type,
                    alignment_reference="entity_alignment",
                    secondary_categories=secondary,
                    affected_metrics=affected,
                    discrepancy_evidence={
                        "gold_span": [g_ent.span.start, g_ent.span.end],
                        "gold_concept_id": _entity_concept(g_ent),
                    },
                )
            )

        # 1e. Remaining unmatched predicted entities (provenance error / unverifiable / hallu)
        gold_has_concepts = any(_entity_concept(e) is not None for e in gold_rec.entities)
        source_text = gold_rec.source_document.source_text
        for pid in sorted(set(struct_align.unmatched_prediction_ids) - explained_pred_entities):
            p_ent = pred_entities[pid]
            p_span = _entity_span(p_ent)
            p_doc = p_ent.provenance.document_id if p_ent.provenance else None
            safe_p_type = _safe_entity_type(p_ent.type)
            safe_p_cid = _safe_concept_id(p_ent.concept_id, approved_concepts=approved_concepts)
            safe_pid = _safe_pred_item_id(pid, kind="entity")
            # Deterministic provenance rule: invalid document ID or out-of-bounds span establishes
            # a grounding discrepancy (EVIDENCE_ERROR), NEVER auto-confirmed clinical hallucination.
            invalid_doc = p_doc is not None and p_doc != gold_rec.source_document_id
            invalid_bounds = (
                source_text is not None
                and p_span is not None
                and (p_span[0] < 0 or p_span[1] > len(source_text) or p_span[0] >= p_span[1])
            )
            if invalid_doc or invalid_bounds:
                reason_code = (
                    "contradictory_source_document" if invalid_doc else "out_of_bounds_source_span"
                )
                safe_p_doc = _safe_exact_match(
                    p_doc,
                    approved_exact=gold_rec.source_document_id,
                    placeholder="<mismatched_document_id>",
                )
                errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=ErrorCategory.EVIDENCE_ERROR,
                        reason_code=reason_code,
                        classification_reason=(
                            "Predicted entity provenance violates source document identity or "
                            "span bounds (grounding discrepancy established; clinical inference "
                            "requires manual review)."
                        ),
                        prediction_item_id=pid,
                        prediction_item_type=safe_p_type,
                        alignment_reference="entity_alignment",
                        diagnostic_tags=["manual_review_candidate_unsupported_inference"],
                        discrepancy_evidence={
                            "expected_doc_id": gold_rec.source_document_id,
                            "prediction_doc_matches_expected": not invalid_doc,
                            "prediction_doc_id": safe_p_doc,
                            "prediction_span": list(p_span) if p_span else None,
                        },
                    )
                )
            elif gold_rec.annotation_status == "partial":
                errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=ErrorCategory.ENTITY_HALLUCINATION,
                        reason_code="unverifiable_partial_gold_scope",
                        classification_reason=(
                            "Unmatched predicted entity falls under partial Gold scope; cannot "
                            "confirm unsupported prediction."
                        ),
                        prediction_item_id=pid,
                        prediction_item_type=safe_p_type,
                        alignment_reference="entity_alignment",
                        applicability_status=ApplicabilityState.UNVERIFIABLE,
                        uncertainty_state=UncertaintyState.INSUFFICIENT_EVIDENCE,
                        verification_status=VerificationStatus.UNVERIFIABLE,
                        is_confirmed_error=False,
                        discrepancy_evidence={
                            "gold_annotation_status": gold_rec.annotation_status,
                            "prediction_span": list(p_span) if p_span else None,
                        },
                    )
                )
            else:
                secondary = []
                affected = ["entity_full_f1_v1"]
                if p_ent.concept_id and gold_has_concepts:
                    secondary.append(ErrorCategory.ONTOLOGY_MAPPING_ERROR)
                    affected.append("concept_mapping_precision_v1")
                errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=ErrorCategory.ENTITY_HALLUCINATION,
                        reason_code="unmatched_against_complete_gold",
                        classification_reason=(
                            f"Predicted entity {safe_pid!r} ({safe_p_type}) is unmatched against "
                            "complete Gold (provisional automatic label)."
                        ),
                        prediction_item_id=pid,
                        prediction_item_type=safe_p_type,
                        alignment_reference="entity_alignment",
                        secondary_categories=secondary,
                        affected_metrics=affected,
                        uncertainty_state=UncertaintyState.PROVISIONAL_UNVERIFIED,
                        verification_status=VerificationStatus.UNVERIFIED,
                        discrepancy_evidence={
                            "prediction_span": list(p_span) if p_span else None,
                            "prediction_concept_id": safe_p_cid,
                        },
                    )
                )

        # 2. Concept mapping errors on concept-independent aligned entities
        if concept_align is not None:
            for pair in sorted(concept_align.pairs, key=lambda p: (p.gold_id, p.prediction_id)):
                g_ent = gold_entities[pair.gold_id]
                p_ent = pred_entities[pair.prediction_id]
                if g_ent.concept_mapping and g_ent.concept_mapping.status in {
                    "uncertain",
                    "disputed",
                    "unavailable",
                }:
                    unavailable_counts[ErrorCategory.ONTOLOGY_MAPPING_ERROR] += 1
                    unavailable_samples[ErrorCategory.ONTOLOGY_MAPPING_ERROR].add(sample_id)
                    unavailable_reasons[ErrorCategory.ONTOLOGY_MAPPING_ERROR] = (
                        f"Gold concept status is {g_ent.concept_mapping.status!r} (unconfirmed)."
                    )
                    continue
                g_cid = _entity_concept(g_ent)
                if g_cid is None:
                    continue
                p_cid = p_ent.concept_id if p_ent.concept_id else None
                safe_p_type = _safe_entity_type(p_ent.type)
                if p_cid is None:
                    errors.append(
                        build_error(
                            sample_id=sample_id,
                            gold_rec=gold_rec,
                            sample_scenario=sample_scenario,
                            sample_stratum=sample_stratum,
                            primary_category=ErrorCategory.ONTOLOGY_MAPPING_ERROR,
                            reason_code="missing_predicted_concept_id",
                            classification_reason=(
                                f"Aligned entity lacks concept_id for confirmed Gold {g_cid!r}."
                            ),
                            gold_annotation_id=pair.gold_id,
                            prediction_item_id=pair.prediction_id,
                            gold_item_type=g_ent.entity_type,
                            prediction_item_type=safe_p_type,
                            alignment_reference="concept_alignment",
                            discrepancy_evidence={
                                "gold_concept_id": g_cid,
                                "prediction_concept_id": None,
                            },
                        )
                    )
                elif g_cid != p_cid:
                    safe_p_cid = _safe_concept_id(p_cid, approved_concepts=approved_concepts)
                    errors.append(
                        build_error(
                            sample_id=sample_id,
                            gold_rec=gold_rec,
                            sample_scenario=sample_scenario,
                            sample_stratum=sample_stratum,
                            primary_category=ErrorCategory.ONTOLOGY_MAPPING_ERROR,
                            reason_code="incorrect_exact_concept_id",
                            classification_reason=(
                                f"Aligned entity concept mismatch (case-sensitive): "
                                f"Gold {g_cid!r} != prediction {safe_p_cid!r}."
                            ),
                            gold_annotation_id=pair.gold_id,
                            prediction_item_id=pair.prediction_id,
                            gold_item_type=g_ent.entity_type,
                            prediction_item_type=safe_p_type,
                            alignment_reference="concept_alignment",
                            discrepancy_evidence={
                                "gold_concept_id": g_cid,
                                "prediction_concept_id": safe_p_cid,
                            },
                        )
                    )

        # 3. Relation classification (type error, reversed direction, duplicates, omission, hallu)
        gold_rels = {r.annotation_id: r for r in gold_rec.relations}
        pred_rels = {_pred_relation_id(r, idx): r for idx, r in enumerate(graph.relations)}
        inverse_ent = struct_align.prediction_to_gold

        matched_gold_rels = {g_id for g_id, _ in rel_align.pairs}
        matched_pred_rels = {p_id for _, p_id in rel_align.pairs}

        # Context errors on exact aligned relations
        for g_rel_id, p_rel_id in sorted(rel_align.pairs):
            g_rel = gold_rels[g_rel_id]
            p_rel = pred_rels[p_rel_id]
            safe_p_rel = _safe_relation_type(p_rel.relation)
            if g_rel.context is not None:
                if g_rel.context.negation in {"negated", "affirmed"}:
                    expected_neg = g_rel.context.negation == "negated"
                    if p_rel.negated != expected_neg:
                        errors.append(
                            build_error(
                                sample_id=sample_id,
                                gold_rec=gold_rec,
                                sample_scenario=sample_scenario,
                                sample_stratum=sample_stratum,
                                primary_category=ErrorCategory.NEGATION_ERROR,
                                reason_code="negation_polarity_mismatch",
                                classification_reason=(
                                    f"Aligned relation negation mismatch: Gold {expected_neg} "
                                    f"!= prediction {p_rel.negated}."
                                ),
                                gold_annotation_id=g_rel_id,
                                prediction_item_id=p_rel_id,
                                gold_item_type=g_rel.relation_type,
                                prediction_item_type=safe_p_rel,
                                alignment_reference="relation_alignment",
                                discrepancy_evidence={
                                    "gold_negated": expected_neg,
                                    "prediction_negated": p_rel.negated,
                                },
                            )
                        )
                if g_rel.context.temporality not in {
                    None,
                    "unknown",
                    "unavailable",
                    "not_applicable",
                }:
                    g_temp = normalize_text(g_rel.context.temporality)
                    p_temp_raw = normalize_text(p_rel.temporal) or "unknown"
                    if g_temp != p_temp_raw:
                        safe_p_temp = _safe_temporal_value(p_temp_raw)
                        is_canonical_temp = p_temp_raw in _CANONICAL_TEMPORAL_TOKENS
                        errors.append(
                            build_error(
                                sample_id=sample_id,
                                gold_rec=gold_rec,
                                sample_scenario=sample_scenario,
                                sample_stratum=sample_stratum,
                                primary_category=ErrorCategory.TEMPORALITY_ERROR,
                                reason_code="temporality_label_mismatch",
                                classification_reason=(
                                    f"Aligned relation temporality mismatch: Gold {g_temp!r} "
                                    f"!= prediction {safe_p_temp!r}."
                                ),
                                gold_annotation_id=g_rel_id,
                                prediction_item_id=p_rel_id,
                                gold_item_type=g_rel.relation_type,
                                prediction_item_type=safe_p_rel,
                                alignment_reference="relation_alignment",
                                discrepancy_evidence={
                                    "gold_temporal": g_temp,
                                    "prediction_temporal": safe_p_temp,
                                    "prediction_temporal_canonical": is_canonical_temp,
                                },
                            )
                        )

        rem_g_rels = {
            gid
            for gid in rel_align.unmatched_gold_ids
            if gid not in matched_gold_rels
            and gold_rels[gid].annotation_status not in UNAVAILABLE_GOLD_STATUSES
        }
        rem_p_rels = set(rel_align.unmatched_prediction_ids) - matched_pred_rels

        # Track seen triples for duplicate detection (deduplicate incident attribution)
        seen_pred_triples: set[tuple[str, str, str]] = {
            (pred_rels[pid].source, pred_rels[pid].relation, pred_rels[pid].target)
            for pid in matched_pred_rels
        }
        dup_pred_ids: set[str] = set()
        for pid in sorted(rem_p_rels):
            pr = pred_rels[pid]
            triple = (pr.source, pr.relation, pr.target)
            if triple in seen_pred_triples:
                dup_pred_ids.add(pid)
            else:
                seen_pred_triples.add(triple)

        explained_g_rels: set[str] = set()
        explained_p_rels: set[str] = set()

        # 3a. Same directed endpoints, wrong relation type (E08)
        for gid in sorted(rem_g_rels):
            g_rel = gold_rels[gid]
            for pid in sorted(rem_p_rels - dup_pred_ids - explained_p_rels):
                p_rel = pred_rels[pid]
                mapped_src = inverse_ent.get(p_rel.source)
                mapped_tgt = inverse_ent.get(p_rel.target)
                if (
                    mapped_src == g_rel.source_entity_id
                    and mapped_tgt == g_rel.target_entity_id
                    and p_rel.relation != g_rel.relation_type
                ):
                    explained_g_rels.add(gid)
                    explained_p_rels.add(pid)
                    safe_p_rel = _safe_relation_type(p_rel.relation)
                    errors.append(
                        build_error(
                            sample_id=sample_id,
                            gold_rec=gold_rec,
                            sample_scenario=sample_scenario,
                            sample_stratum=sample_stratum,
                            primary_category=ErrorCategory.RELATION_TYPE_ERROR,
                            reason_code="wrong_relation_type",
                            classification_reason=(
                                f"Aligned directed endpoints disagree on relation label: "
                                f"{g_rel.relation_type!r} vs {safe_p_rel!r}."
                            ),
                            gold_annotation_id=gid,
                            prediction_item_id=pid,
                            gold_item_type=g_rel.relation_type,
                            prediction_item_type=safe_p_rel,
                            alignment_reference="entity_alignment",
                            discrepancy_evidence={
                                "gold_relation": g_rel.relation_type,
                                "prediction_relation": safe_p_rel,
                                "source_gold_id": g_rel.source_entity_id,
                                "target_gold_id": g_rel.target_entity_id,
                            },
                        )
                    )
                    break

        # 3b. Reversed directed relation (E09)
        for gid in sorted(rem_g_rels - explained_g_rels):
            g_rel = gold_rels[gid]
            for pid in sorted(rem_p_rels - dup_pred_ids - explained_p_rels):
                p_rel = pred_rels[pid]
                mapped_src = inverse_ent.get(p_rel.source)
                mapped_tgt = inverse_ent.get(p_rel.target)
                if mapped_src == g_rel.target_entity_id and mapped_tgt == g_rel.source_entity_id:
                    explained_g_rels.add(gid)
                    explained_p_rels.add(pid)
                    safe_p_rel = _safe_relation_type(p_rel.relation)
                    secondary = (
                        [ErrorCategory.RELATION_TYPE_ERROR]
                        if p_rel.relation != g_rel.relation_type
                        else []
                    )
                    errors.append(
                        build_error(
                            sample_id=sample_id,
                            gold_rec=gold_rec,
                            sample_scenario=sample_scenario,
                            sample_stratum=sample_stratum,
                            primary_category=ErrorCategory.RELATION_DIRECTION_ERROR,
                            reason_code="reversed_direction",
                            classification_reason=(
                                f"Predicted relation reverses Gold direction "
                                f"({g_rel.source_entity_id} -> {g_rel.target_entity_id})."
                            ),
                            gold_annotation_id=gid,
                            prediction_item_id=pid,
                            gold_item_type=g_rel.relation_type,
                            prediction_item_type=safe_p_rel,
                            alignment_reference="entity_alignment",
                            secondary_categories=secondary,
                            discrepancy_evidence={
                                "gold_direction": [
                                    g_rel.source_entity_id,
                                    g_rel.relation_type,
                                    g_rel.target_entity_id,
                                ],
                                "prediction_mapped_direction": [
                                    mapped_src,
                                    safe_p_rel,
                                    mapped_tgt,
                                ],
                            },
                        )
                    )
                    break

        # 3c. Remaining unmatched Gold relations -> RELATION_OMISSION
        for gid in sorted(rem_g_rels - explained_g_rels):
            g_rel = gold_rels[gid]
            errors.append(
                build_error(
                    sample_id=sample_id,
                    gold_rec=gold_rec,
                    sample_scenario=sample_scenario,
                    sample_stratum=sample_stratum,
                    primary_category=ErrorCategory.RELATION_OMISSION,
                    reason_code="missing_predicted_relation",
                    classification_reason=(
                        f"Confirmed Gold relation {gid!r} ({g_rel.relation_type}) omitted."
                    ),
                    gold_annotation_id=gid,
                    gold_item_type=g_rel.relation_type,
                    alignment_reference="relation_alignment",
                    discrepancy_evidence={
                        "source_entity_id": g_rel.source_entity_id,
                        "target_entity_id": g_rel.target_entity_id,
                        "relation_type": g_rel.relation_type,
                    },
                )
            )

        # 3d. Remaining unmatched predicted relations (duplicates & hallucinations)
        for pid in sorted(rem_p_rels - explained_p_rels):
            p_rel = pred_rels[pid]
            is_dup = pid in dup_pred_ids
            safe_p_rel = _safe_relation_type(p_rel.relation)
            safe_p_src = _safe_pred_item_id(p_rel.source, kind="entity")
            safe_p_tgt = _safe_pred_item_id(p_rel.target, kind="entity")
            safe_pid = _safe_pred_item_id(pid, kind="rel")
            if gold_rec.annotation_status == "partial" and not is_dup:
                errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=ErrorCategory.RELATION_HALLUCINATION,
                        reason_code="unverifiable_partial_gold_scope",
                        classification_reason=(
                            "Unmatched predicted relation under partial Gold relation scope."
                        ),
                        prediction_item_id=pid,
                        prediction_item_type=safe_p_rel,
                        alignment_reference="relation_alignment",
                        applicability_status=ApplicabilityState.UNVERIFIABLE,
                        uncertainty_state=UncertaintyState.INSUFFICIENT_EVIDENCE,
                        verification_status=VerificationStatus.UNVERIFIABLE,
                        is_confirmed_error=False,
                    )
                )
            else:
                errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=ErrorCategory.RELATION_HALLUCINATION,
                        reason_code=(
                            "duplicate_predicted_relation"
                            if is_dup
                            else "unmatched_against_complete_gold"
                        ),
                        classification_reason=(
                            "Duplicate predicted relation triple."
                            if is_dup
                            else (
                                f"Predicted relation {safe_pid!r} ({safe_p_rel}) unmatched "
                                "against complete Gold."
                            )
                        ),
                        prediction_item_id=pid,
                        prediction_item_type=safe_p_rel,
                        alignment_reference="relation_alignment",
                        diagnostic_tags=["duplicate_relation"] if is_dup else [],
                        uncertainty_state=(
                            UncertaintyState.DETERMINED
                            if is_dup
                            else UncertaintyState.PROVISIONAL_UNVERIFIED
                        ),
                        discrepancy_evidence={
                            "source": safe_p_src,
                            "relation": safe_p_rel,
                            "target": safe_p_tgt,
                        },
                    )
                )

        # 4. Evidence grounding classification (approved/adjudicated Gold evidence only)
        verified_ev: list[EvidenceAnnotation] = [
            ev
            for ev in gold_rec.evidence
            if ev.annotation_status not in UNAVAILABLE_GOLD_STATUSES
            and ev.provenance is not None
            and ev.provenance.review_status in {"approved", "adjudicated"}
            and ev.provenance.adjudication_decision in {"accept", "modify"}
        ]
        if not verified_ev:
            unavailable_counts[ErrorCategory.EVIDENCE_ERROR] += 1
            unavailable_samples[ErrorCategory.EVIDENCE_ERROR].add(sample_id)
            unavailable_reasons[ErrorCategory.EVIDENCE_ERROR] = (
                "No approved/adjudicated Gold evidence annotations available for grounding."
            )
        else:
            ent_g2p = struct_align.gold_to_prediction
            rel_g2p = dict(rel_align.pairs)
            for ev in sorted(verified_ev, key=lambda item: item.evidence_id):
                if ev.entity_annotation_id:
                    pred_tid = ent_g2p.get(ev.entity_annotation_id)
                    if pred_tid is None:
                        continue  # Already captured by entity omission/type error
                    p_prov = pred_entities[pred_tid].provenance
                    item_type = gold_entities[ev.entity_annotation_id].entity_type
                elif ev.relation_annotation_id:
                    pred_tid = rel_g2p.get(ev.relation_annotation_id)
                    if pred_tid is None:
                        continue  # Already captured by relation omission/type/direction
                    p_prov = pred_rels[pred_tid].provenance
                    item_type = gold_rels[ev.relation_annotation_id].relation_type
                else:
                    continue

                g_span = (ev.span.start, ev.span.end)
                p_span = (
                    tuple(p_prov.text_span) if p_prov and p_prov.text_span is not None else None
                )
                p_doc = p_prov.document_id if p_prov else None
                p_sent = p_prov.sentence_id if p_prov else None

                if p_span is None:
                    reason_code = "missing_predicted_evidence_span"
                elif p_doc != ev.source_document_id:
                    reason_code = "incorrect_source_document"
                elif ev.sentence_id is not None and p_sent != ev.sentence_id:
                    reason_code = "incorrect_sentence_id"
                elif p_span != g_span:
                    reason_code = "incorrect_evidence_span"
                else:
                    continue

                safe_p_doc = _safe_exact_match(
                    p_doc,
                    approved_exact=ev.source_document_id,
                    placeholder="<mismatched_document_id>",
                )
                safe_p_sent = _safe_exact_match(
                    p_sent,
                    approved_exact=ev.sentence_id,
                    placeholder="<mismatched_sentence_id>",
                )

                errors.append(
                    build_error(
                        sample_id=sample_id,
                        gold_rec=gold_rec,
                        sample_scenario=sample_scenario,
                        sample_stratum=sample_stratum,
                        primary_category=ErrorCategory.EVIDENCE_ERROR,
                        reason_code=reason_code,
                        classification_reason=(
                            f"Aligned target grounding discrepancy ({reason_code}): "
                            f"Gold span={g_span}, doc={ev.source_document_id!r} vs "
                            f"prediction span={p_span}, doc={safe_p_doc!r}."
                        ),
                        gold_annotation_id=ev.evidence_id,
                        prediction_item_id=pred_tid,
                        gold_item_type=item_type,
                        alignment_reference="grounding_alignment",
                        discrepancy_evidence={
                            "gold_document_id": ev.source_document_id,
                            "prediction_document_id": safe_p_doc,
                            "gold_sentence_id": ev.sentence_id,
                            "prediction_sentence_id": safe_p_sent,
                            "gold_span": list(g_span),
                            "prediction_span": list(p_span) if p_span else None,
                        },
                    )
                )

        return errors


__all__ = ["ErrorAnalyzer"]
