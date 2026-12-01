"""Deterministic R5-05-05 multi-dimensional error aggregation and JSON/CSV exports."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.evaluation.error_taxonomy import (
    R5_ERROR_TAXONOMY_ID,
    R5_ERROR_TAXONOMY_VERSION,
    DetailedErrorRecord,
    ErrorAnalysisReport,
    ErrorCategory,
    UnavailableDimensionSummary,
    VerificationStatus,
)
from medtext2kg.evaluation.scoring import ENTITY_CATEGORIES, RELATION_CATEGORIES

_ENTITY_TYPE_HINT_CATEGORIES = frozenset(
    {
        ErrorCategory.ENTITY_OMISSION,
        ErrorCategory.ENTITY_HALLUCINATION,
        ErrorCategory.ENTITY_BOUNDARY_ERROR,
        ErrorCategory.ENTITY_TYPE_ERROR,
        ErrorCategory.ONTOLOGY_MAPPING_ERROR,
        ErrorCategory.EVIDENCE_ERROR,
        ErrorCategory.UNSUPPORTED_INFERENCE,
    }
)
_RELATION_TYPE_HINT_CATEGORIES = frozenset(
    {
        ErrorCategory.RELATION_OMISSION,
        ErrorCategory.RELATION_HALLUCINATION,
        ErrorCategory.RELATION_TYPE_ERROR,
        ErrorCategory.RELATION_DIRECTION_ERROR,
        ErrorCategory.NEGATION_ERROR,
        ErrorCategory.TEMPORALITY_ERROR,
        ErrorCategory.UNCERTAINTY_ERROR,
        ErrorCategory.EXPERIENCER_ERROR,
    }
)
_OPERATIONAL_CATEGORIES = frozenset(
    {
        ErrorCategory.FORMAT_SCHEMA_ERROR,
        ErrorCategory.GENERATION_FAILURE,
        ErrorCategory.MISSING_PREDICTION,
        ErrorCategory.ONTOLOGY_CONSTRAINT_VIOLATION,
    }
)
_KNOWN_ENTITY_TYPES = frozenset(ENTITY_CATEGORIES)
_KNOWN_RELATION_TYPES = frozenset(RELATION_CATEGORIES)


class AggregatedErrorGroup(BaseModel):
    """Aggregated error counts, incident densities, affected-sample rates, and denominators."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_dimension: str = Field(min_length=1)
    group_key: str = Field(min_length=1)
    evaluation_availability: Literal[
        "available", "unavailable", "manual_required", "partial", "not_applicable"
    ] = "available"
    limitation_note: str | None = None

    dataset_ids: list[str] = Field(default_factory=list)
    dataset_versions: list[str] = Field(default_factory=list)
    splits: list[str] = Field(default_factory=list)
    eligibilities: list[str] = Field(default_factory=list)
    configuration_references: list[str] = Field(default_factory=list)

    total_samples_denominator: int = Field(ge=0)
    applicable_samples_denominator: int = Field(ge=0)
    parsed_applicable_samples_denominator: int = Field(ge=0)
    support_samples_denominator: int | None = Field(default=None, ge=0)
    support_items_denominator: int | None = Field(default=None, ge=0)
    unavailable_sample_count: int = Field(ge=0)
    operational_failure_count: int = Field(ge=0)

    samples_with_errors_count: int = Field(ge=0)
    samples_with_semantic_errors_count: int = Field(ge=0)
    samples_with_unverifiable_candidates_count: int = Field(default=0, ge=0)

    unique_incident_count: int = Field(ge=0)
    confirmed_incident_count: int = Field(ge=0)
    unverifiable_incident_count: int = Field(ge=0)
    primary_incident_count: int = Field(ge=0)
    secondary_assignment_count: int = Field(ge=0)
    category_assignment_count: int = Field(ge=0)
    confirmed_assignment_count: int = Field(default=0, ge=0)
    unverifiable_assignment_count: int = Field(default=0, ge=0)

    automatic_unverified_count: int = Field(ge=0)
    human_verified_count: int = Field(ge=0)
    diagnostic_tag_count: int = Field(default=0, ge=0)

    category_counts: dict[str, int] = Field(default_factory=dict)
    primary_category_counts: dict[str, int] = Field(default_factory=dict)
    secondary_category_counts: dict[str, int] = Field(default_factory=dict)
    category_assignment_counts: dict[str, int] = Field(default_factory=dict)
    unverifiable_category_counts: dict[str, int] = Field(default_factory=dict)
    diagnostic_tag_counts: dict[str, int] = Field(default_factory=dict)
    category_affected_sample_counts: dict[str, int] = Field(default_factory=dict)
    category_assignment_affected_sample_counts: dict[str, int] = Field(default_factory=dict)

    error_rate_over_expected: float | None = Field(default=None, ge=0, le=1)
    semantic_error_rate_over_parsed_applicable: float | None = Field(default=None, ge=0, le=1)
    conditional_affected_sample_rate: float | None = Field(default=None, ge=0, le=1)
    verified_error_rate: float | None = Field(default=None, ge=0, le=1)

    incidents_per_expected_sample: float | None = Field(default=None, ge=0)
    incidents_per_applicable_sample: float | None = Field(default=None, ge=0)

    category_affected_sample_rates_over_expected: dict[str, float | None] = Field(
        default_factory=dict
    )
    category_affected_sample_rates_over_applicable: dict[str, float | None] = Field(
        default_factory=dict
    )
    category_incidents_per_expected_sample: dict[str, float | None] = Field(default_factory=dict)
    category_incidents_per_applicable_sample: dict[str, float | None] = Field(default_factory=dict)


class ErrorAggregationReport(BaseModel):
    """Multi-dimensional R5-05-05 error aggregation across one or more analysis runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    taxonomy_id: str = R5_ERROR_TAXONOMY_ID
    taxonomy_version: str = R5_ERROR_TAXONOMY_VERSION
    run_ids: list[str] = Field(default_factory=list)
    overall: AggregatedErrorGroup
    by_category: list[AggregatedErrorGroup] = Field(default_factory=list)
    by_entity_type: list[AggregatedErrorGroup] = Field(default_factory=list)
    by_relation_type: list[AggregatedErrorGroup] = Field(default_factory=list)
    by_scenario: list[AggregatedErrorGroup] = Field(default_factory=list)
    by_dataset: list[AggregatedErrorGroup] = Field(default_factory=list)
    by_model: list[AggregatedErrorGroup] = Field(default_factory=list)
    by_configuration: list[AggregatedErrorGroup] = Field(default_factory=list)
    by_stratum: list[AggregatedErrorGroup] = Field(default_factory=list)
    by_outcome: list[AggregatedErrorGroup] = Field(default_factory=list)
    by_verification_status: list[AggregatedErrorGroup] = Field(default_factory=list)
    unavailable_dimensions: list[UnavailableDimensionSummary] = Field(default_factory=list)
    comparability_warnings: list[str] = Field(default_factory=list)


def _safe_rate(num: int, denom: int | None) -> float | None:
    if denom is None or denom <= 0:
        return None
    return num / denom


def _build_group(
    *,
    dimension: str,
    key: str,
    sample_rows: list[tuple[ErrorAnalysisReport, str]],
    error_records: list[DetailedErrorRecord],
    evaluation_availability: Literal[
        "available", "unavailable", "manual_required", "partial", "not_applicable"
    ] = "available",
    limitation_note: str | None = None,
    support_samples_override: int | None = None,
    support_items_override: int | None = None,
    parsed_applicable_override: int | None = None,
    unavailable_samples_override: int | None = None,
    cond_denom_override: int | None = None,
    target_category: str | None = None,
) -> AggregatedErrorGroup:
    """Aggregate sample-level denominators, densities, and rates without conflating statuses."""
    summary_by_run_sample = {
        (rep.run_id, s.sample_id): s for rep, _ in sample_rows for s in rep.sample_summaries
    }
    report_by_run = {rep.run_id: rep for rep, _ in sample_rows}

    total_samples = len(sample_rows)
    applicable_samples = 0
    parsed_applicable = 0
    unavailable_samples = 0
    op_failure_samples = 0

    dataset_ids: set[str] = set()
    dataset_versions: set[str] = set()
    splits: set[str] = set()
    eligibilities: set[str] = set()
    config_refs: set[str] = set()

    for rep, sid in sample_rows:
        dataset_ids.add(rep.dataset_id)
        dataset_versions.add(rep.dataset_version)
        splits.add(rep.split)
        eligibilities.add(rep.eligibility)
        if rep.configuration_reference:
            config_refs.add(rep.configuration_reference)
        summary = summary_by_run_sample[(rep.run_id, sid)]
        if summary.gold_available:
            applicable_samples += 1
        else:
            unavailable_samples += 1
        if summary.semantic_analysis_applicable:
            parsed_applicable += 1
        if summary.has_operational_failure:
            op_failure_samples += 1

    if parsed_applicable_override is not None:
        parsed_applicable = parsed_applicable_override
    if unavailable_samples_override is not None:
        unavailable_samples = unavailable_samples_override

    samples_with_confirmed_errors: set[tuple[str, str]] = set()
    samples_with_confirmed_semantic_errors: set[tuple[str, str]] = set()
    samples_with_unverifiable_candidates: set[tuple[str, str]] = set()

    primary_cat_counts: Counter[str] = Counter()
    secondary_cat_counts: Counter[str] = Counter()
    cat_assign_counts: Counter[str] = Counter()
    unverifiable_cat_counts: Counter[str] = Counter()
    diag_tag_counts: Counter[str] = Counter()
    cat_primary_samples: dict[str, set[tuple[str, str]]] = defaultdict(set)
    cat_assign_samples: dict[str, set[tuple[str, str]]] = defaultdict(set)

    confirmed = 0
    unverifiable = 0
    auto_unverified = 0
    human_verified = 0
    primary_count_for_slice = 0
    secondary_count_for_slice = 0
    confirmed_assignments_for_slice = 0
    unverifiable_assignments_for_slice = 0
    diag_tag_total = 0

    for err in error_records:
        rep = report_by_run.get(err.run_id)
        if rep is not None:
            dataset_ids.add(rep.dataset_id)
            dataset_versions.add(rep.dataset_version)
            splits.add(rep.split)
            eligibilities.add(rep.eligibility)
            if rep.configuration_reference:
                config_refs.add(rep.configuration_reference)

        if err.verification_status is VerificationStatus.VERIFIED:
            human_verified += 1
        elif err.verification_status is VerificationStatus.UNVERIFIED:
            auto_unverified += 1

        for tag in err.diagnostic_tags:
            diag_tag_counts[tag] += 1
            diag_tag_total += 1

        primary_val = err.primary_category.value
        sec_vals = [sec.value for sec in err.secondary_categories]

        if not err.is_confirmed_error:
            unverifiable += 1
            if target_category is None:
                unverifiable_cat_counts[primary_val] += 1
                unverifiable_assignments_for_slice += 1
                for sec_val in sec_vals:
                    unverifiable_cat_counts[sec_val] += 1
                    unverifiable_assignments_for_slice += 1
            else:
                if primary_val == target_category:
                    unverifiable_cat_counts[target_category] += 1
                    unverifiable_assignments_for_slice += 1
                if target_category in sec_vals:
                    c_sec = sec_vals.count(target_category)
                    unverifiable_cat_counts[target_category] += c_sec
                    unverifiable_assignments_for_slice += c_sec
            samples_with_unverifiable_candidates.add((err.run_id, err.sample_id))
            continue

        # Confirmed discrepancy established against applicable evaluation evidence
        confirmed += 1
        samples_with_confirmed_errors.add((err.run_id, err.sample_id))
        if err.granularity.value != "operational":
            samples_with_confirmed_semantic_errors.add((err.run_id, err.sample_id))

        if target_category is None:
            primary_count_for_slice += 1
            primary_cat_counts[primary_val] += 1
            cat_assign_counts[primary_val] += 1
            cat_primary_samples[primary_val].add((err.run_id, err.sample_id))
            cat_assign_samples[primary_val].add((err.run_id, err.sample_id))
            confirmed_assignments_for_slice += 1
            for sec_val in sec_vals:
                secondary_count_for_slice += 1
                secondary_cat_counts[sec_val] += 1
                cat_assign_counts[sec_val] += 1
                cat_assign_samples[sec_val].add((err.run_id, err.sample_id))
                confirmed_assignments_for_slice += 1
        else:
            if primary_val == target_category:
                primary_count_for_slice += 1
                primary_cat_counts[target_category] += 1
                cat_assign_counts[target_category] += 1
                cat_primary_samples[target_category].add((err.run_id, err.sample_id))
                cat_assign_samples[target_category].add((err.run_id, err.sample_id))
                confirmed_assignments_for_slice += 1
            if target_category in sec_vals:
                count_sec = sec_vals.count(target_category)
                secondary_count_for_slice += count_sec
                secondary_cat_counts[target_category] += count_sec
                cat_assign_counts[target_category] += count_sec
                cat_assign_samples[target_category].add((err.run_id, err.sample_id))
                confirmed_assignments_for_slice += count_sec

    total_assignments_for_slice = (
        confirmed_assignments_for_slice + unverifiable_assignments_for_slice
    )
    unique_count = len(error_records)
    if cond_denom_override is not None:
        cond_denom: int | None = cond_denom_override
    elif support_samples_override is not None:
        cond_denom = support_samples_override
    elif target_category in _OPERATIONAL_CATEGORIES:
        cond_denom = (
            parsed_applicable
            if target_category == ErrorCategory.ONTOLOGY_CONSTRAINT_VIOLATION.value
            else total_samples
        )
    else:
        cond_denom = (
            parsed_applicable
            if evaluation_availability not in {"unavailable", "manual_required", "not_applicable"}
            else None
        )

    # Rate denominator for category-level applicable calculations
    cat_app_denom: int | None = cond_denom if target_category is not None else parsed_applicable
    if target_category is not None and support_samples_override is not None:
        cat_app_denom = cond_denom
    elif evaluation_availability in {"unavailable", "manual_required", "not_applicable"}:
        cat_app_denom = None

    cat_sample_rates_expected = {
        cat: _safe_rate(len(cat_primary_samples[cat]), total_samples)
        for cat in sorted(primary_cat_counts)
    }
    cat_sample_rates_applicable = {
        cat: _safe_rate(len(cat_primary_samples[cat]), cat_app_denom)
        for cat in sorted(primary_cat_counts)
    }
    cat_density_expected = {
        cat: _safe_rate(count, total_samples) for cat, count in sorted(primary_cat_counts.items())
    }
    cat_density_applicable = {
        cat: _safe_rate(count, cat_app_denom) for cat, count in sorted(primary_cat_counts.items())
    }

    if evaluation_availability in {"unavailable", "manual_required", "not_applicable"}:
        error_rate_expected = None
        semantic_rate_parsed = None
        cond_sample_rate = None
        inc_per_expected = None
        inc_per_applicable = None
    else:
        error_rate_expected = _safe_rate(len(samples_with_confirmed_errors), total_samples)
        semantic_rate_parsed = _safe_rate(
            len(samples_with_confirmed_semantic_errors), parsed_applicable
        )
        cond_sample_rate = _safe_rate(len(samples_with_confirmed_errors), cond_denom)
        inc_per_expected = _safe_rate(confirmed, total_samples)
        inc_per_applicable = _safe_rate(confirmed, cond_denom)

    return AggregatedErrorGroup(
        group_dimension=dimension,
        group_key=key,
        evaluation_availability=evaluation_availability,
        limitation_note=limitation_note,
        dataset_ids=sorted(dataset_ids),
        dataset_versions=sorted(dataset_versions),
        splits=sorted(splits),
        eligibilities=sorted(eligibilities),
        configuration_references=sorted(config_refs),
        total_samples_denominator=total_samples,
        applicable_samples_denominator=applicable_samples,
        parsed_applicable_samples_denominator=parsed_applicable,
        support_samples_denominator=support_samples_override,
        support_items_denominator=support_items_override,
        unavailable_sample_count=unavailable_samples,
        operational_failure_count=op_failure_samples,
        samples_with_errors_count=len(samples_with_confirmed_errors),
        samples_with_semantic_errors_count=len(samples_with_confirmed_semantic_errors),
        samples_with_unverifiable_candidates_count=len(samples_with_unverifiable_candidates),
        unique_incident_count=unique_count,
        confirmed_incident_count=confirmed,
        unverifiable_incident_count=unverifiable,
        primary_incident_count=primary_count_for_slice,
        secondary_assignment_count=secondary_count_for_slice,
        category_assignment_count=total_assignments_for_slice,
        confirmed_assignment_count=confirmed_assignments_for_slice,
        unverifiable_assignment_count=unverifiable_assignments_for_slice,
        automatic_unverified_count=auto_unverified,
        human_verified_count=human_verified,
        diagnostic_tag_count=diag_tag_total,
        category_counts=dict(sorted(primary_cat_counts.items())),
        primary_category_counts=dict(sorted(primary_cat_counts.items())),
        secondary_category_counts=dict(sorted(secondary_cat_counts.items())),
        category_assignment_counts=dict(sorted(cat_assign_counts.items())),
        unverifiable_category_counts=dict(sorted(unverifiable_cat_counts.items())),
        diagnostic_tag_counts=dict(sorted(diag_tag_counts.items())),
        category_affected_sample_counts={
            cat: len(sids) for cat, sids in sorted(cat_primary_samples.items())
        },
        category_assignment_affected_sample_counts={
            cat: len(sids) for cat, sids in sorted(cat_assign_samples.items())
        },
        error_rate_over_expected=error_rate_expected,
        semantic_error_rate_over_parsed_applicable=semantic_rate_parsed,
        conditional_affected_sample_rate=cond_sample_rate,
        verified_error_rate=_safe_rate(human_verified, unique_count),
        incidents_per_expected_sample=inc_per_expected,
        incidents_per_applicable_sample=inc_per_applicable,
        category_affected_sample_rates_over_expected=cat_sample_rates_expected,
        category_affected_sample_rates_over_applicable=cat_sample_rates_applicable,
        category_incidents_per_expected_sample=cat_density_expected,
        category_incidents_per_applicable_sample=cat_density_applicable,
    )


def _entity_types_for_error(err: DetailedErrorRecord) -> list[str]:
    if err.primary_category not in _ENTITY_TYPE_HINT_CATEGORIES:
        return []
    found: set[str] = set()
    if err.gold_item_type and err.gold_item_type in _KNOWN_ENTITY_TYPES:
        found.add(err.gold_item_type)
    if err.prediction_item_type and err.prediction_item_type in _KNOWN_ENTITY_TYPES:
        found.add(err.prediction_item_type)
    if not found and err.gold_item_type:
        found.add(err.gold_item_type)
    if not found and err.prediction_item_type:
        found.add(err.prediction_item_type)
    return sorted(found)


def _relation_types_for_error(err: DetailedErrorRecord) -> list[str]:
    if err.primary_category not in _RELATION_TYPE_HINT_CATEGORIES:
        return []
    found: set[str] = set()
    if err.gold_item_type:
        found.add(err.gold_item_type)
    if err.prediction_item_type:
        found.add(err.prediction_item_type)
    return sorted(found)


def aggregate_error_analyses(
    reports: ErrorAnalysisReport | Sequence[ErrorAnalysisReport],
) -> ErrorAggregationReport:
    """Aggregate one or more ErrorAnalysisReports across all required dimensions."""
    report_list = [reports] if isinstance(reports, ErrorAnalysisReport) else list(reports)
    if not report_list:
        raise ValueError("aggregate_error_analyses requires at least one ErrorAnalysisReport")

    run_ids = [r.run_id for r in report_list]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Duplicate run_id passed to aggregate_error_analyses")

    summary_map = {
        (rep.run_id, s.sample_id): s for rep in report_list for s in rep.sample_summaries
    }
    all_sample_rows: list[tuple[ErrorAnalysisReport, str]] = [
        (rep, s.sample_id) for rep in report_list for s in rep.sample_summaries
    ]
    all_errors: list[DetailedErrorRecord] = [err for rep in report_list for err in rep.errors]

    # Check scientific comparability across runs
    comparability_warnings: list[str] = []
    if len(report_list) > 1:
        ds_pairs = {(r.dataset_id, r.dataset_version, r.split, r.eligibility) for r in report_list}
        if len(ds_pairs) > 1:
            comparability_warnings.append(
                "Analyzed runs span multiple dataset versions, splits, or eligibilities; "
                "cross-model aggregates are descriptive only and not directly comparable."
            )
        sample_sets = {tuple(sorted(s.sample_id for s in r.sample_summaries)) for r in report_list}
        if len(sample_sets) > 1:
            comparability_warnings.append(
                "Analyzed runs evaluate different sample subsets; ensure common population "
                "alignment before cross-model comparisons."
            )

    overall = _build_group(
        dimension="overall",
        key="all",
        sample_rows=all_sample_rows,
        error_records=all_errors,
    )

    def build_slice(
        dimension: str,
        sample_key_fn: Any,
        err_key_fn: Any,
    ) -> list[AggregatedErrorGroup]:
        samples_by_key: dict[str, list[tuple[ErrorAnalysisReport, str]]] = defaultdict(list)
        errors_by_key: dict[str, list[DetailedErrorRecord]] = defaultdict(list)
        for rep in report_list:
            rep_smap = {s.sample_id: s for s in rep.sample_summaries}
            for s in rep.sample_summaries:
                k = sample_key_fn(rep, s)
                samples_by_key[k].append((rep, s.sample_id))
            for err in rep.errors:
                k = err_key_fn(rep, rep_smap[err.sample_id], err)
                errors_by_key[k].append(err)
        all_keys = sorted(set(samples_by_key) | set(errors_by_key))
        return [
            _build_group(
                dimension=dimension,
                key=k,
                sample_rows=samples_by_key.get(k, []),
                error_records=errors_by_key.get(k, []),
            )
            for k in all_keys
        ]

    # by_category: include all primary, secondary, supported (even 0-error), and unavailable cats
    unavail_reason_by_cat: dict[str, str] = {}
    unavail_schema_by_cat: dict[str, bool] = {}
    for rep in report_list:
        for item in rep.unavailable_dimensions:
            unavail_reason_by_cat.setdefault(item.category.value, item.reason)
            unavail_schema_by_cat[item.category.value] = (
                unavail_schema_by_cat.get(item.category.value, False) or item.schema_limitation
            )

    errs_by_cat: dict[str, list[DetailedErrorRecord]] = defaultdict(list)
    seen_err_cat: set[tuple[str, str, str]] = set()
    for err in all_errors:
        linked = [err.primary_category.value, *(s.value for s in err.secondary_categories)]
        for cval in linked:
            token = (err.run_id, err.error_id, cval)
            if token not in seen_err_cat:
                seen_err_cat.add(token)
                errs_by_cat[cval].append(err)

    supported_cats = {
        c.value
        for rep in report_list
        for s in rep.sample_summaries
        for c in s.applicable_categories
    }
    unavailable_cats = {
        c.value
        for rep in report_list
        for s in rep.sample_summaries
        for c in s.unavailable_categories
    }
    not_applicable_cats = {
        c.value
        for rep in report_list
        for s in rep.sample_summaries
        for c in s.not_applicable_categories
    }
    all_cat_keys = sorted(
        set(errs_by_cat)
        | supported_cats
        | unavailable_cats
        | not_applicable_cats
        | set(unavail_reason_by_cat)
    )

    by_category: list[AggregatedErrorGroup] = []
    for cat_val in all_cat_keys:
        cat_enum = ErrorCategory(cat_val)
        app_rows = [
            (rep, sid)
            for rep, sid in all_sample_rows
            if cat_enum in summary_map[(rep.run_id, sid)].applicable_categories
        ]
        unavail_rows = [
            (rep, sid)
            for rep, sid in all_sample_rows
            if cat_enum in summary_map[(rep.run_id, sid)].unavailable_categories
        ]
        support_items = sum(
            summary_map[(rep.run_id, sid)].category_support_item_counts.get(cat_val, 0)
            for rep, sid in app_rows
        )
        cat_errs = errs_by_cat.get(cat_val, [])

        availability: Literal[
            "available", "unavailable", "manual_required", "partial", "not_applicable"
        ]
        support_s_denom: int | None
        support_i_denom: int | None
        parsed_cat_denom: int
        lim_note: str | None = None

        if cat_enum in {ErrorCategory.UNCERTAINTY_ERROR, ErrorCategory.EXPERIENCER_ERROR}:
            availability = "unavailable"
            support_s_denom = None
            support_i_denom = None
            parsed_cat_denom = 0
            lim_note = unavail_reason_by_cat.get(
                cat_val,
                "Current production GraphIR schema lacks typed certainty/experiencer fields.",
            )
        elif cat_enum is ErrorCategory.UNSUPPORTED_INFERENCE:
            availability = "manual_required"
            support_s_denom = None
            support_i_denom = None
            parsed_cat_denom = 0
            lim_note = unavail_reason_by_cat.get(
                cat_val,
                "Requires manual clinical verification; cannot be confirmed automatically.",
            )
        elif not app_rows and not unavail_rows and cat_val in not_applicable_cats:
            availability = "not_applicable"
            support_s_denom = 0
            support_i_denom = 0
            parsed_cat_denom = 0
            lim_note = (
                "No confirmed Gold annotations supported this category in the analyzed population."
            )
        elif not app_rows:
            availability = "unavailable"
            support_s_denom = None if unavail_rows else 0
            support_i_denom = None if unavail_rows else 0
            parsed_cat_denom = 0
            lim_note = unavail_reason_by_cat.get(
                cat_val,
                "Category had no applicable evaluation support in the analyzed population.",
            )
        else:
            availability = "partial" if unavail_rows else "available"
            support_s_denom = len(app_rows)
            support_i_denom = support_items
            if cat_enum in _OPERATIONAL_CATEGORIES:
                parsed_cat_denom = len(app_rows)
            else:
                parsed_cat_denom = sum(
                    1
                    for rep, sid in app_rows
                    if summary_map[(rep.run_id, sid)].semantic_analysis_applicable
                )
            if unavail_rows and cat_val in unavail_reason_by_cat:
                lim_note = unavail_reason_by_cat[cat_val]

        by_category.append(
            _build_group(
                dimension="category",
                key=cat_val,
                sample_rows=all_sample_rows,
                error_records=cat_errs,
                evaluation_availability=availability,
                limitation_note=lim_note,
                support_samples_override=support_s_denom,
                support_items_override=support_i_denom,
                parsed_applicable_override=parsed_cat_denom,
                unavailable_samples_override=len(unavail_rows),
                target_category=cat_val,
            )
        )

    # by_entity_type: conditional entity populations including correct & zero-error samples
    errs_by_etype: dict[str, list[DetailedErrorRecord]] = defaultdict(list)
    for err in all_errors:
        for etype in _entity_types_for_error(err):
            errs_by_etype[etype].append(err)
    observed_etypes = {
        et
        for rep in report_list
        for s in rep.sample_summaries
        for et in (
            set(s.confirmed_gold_entity_type_counts) | set(s.observed_pred_entity_type_counts)
        )
    }
    all_etype_keys = sorted(set(errs_by_etype) | observed_etypes)
    by_entity_type: list[AggregatedErrorGroup] = []
    for etype in all_etype_keys:
        type_rows = [
            (rep, sid)
            for rep, sid in all_sample_rows
            if etype in summary_map[(rep.run_id, sid)].confirmed_gold_entity_type_counts
            or etype in summary_map[(rep.run_id, sid)].observed_pred_entity_type_counts
        ]
        gold_item_support = sum(
            summary_map[(rep.run_id, sid)].confirmed_gold_entity_type_counts.get(etype, 0)
            for rep, sid in all_sample_rows
        )
        parsed_type_denom = sum(
            1
            for rep, sid in type_rows
            if summary_map[(rep.run_id, sid)].semantic_analysis_applicable
        )
        has_gold_or_inspected = bool(type_rows)
        if parsed_type_denom <= 0:
            etype_avail: Literal[
                "available", "unavailable", "manual_required", "partial", "not_applicable"
            ] = "unavailable"
            etype_note: str | None = (
                "No semantically inspected samples supported confirmed evaluation for this "
                "entity type (operational failures or partial/unverifiable Gold scope only)."
            )
        elif len(type_rows) > parsed_type_denom:
            etype_avail = "partial"
            etype_note = (
                "Some Gold-supporting samples lacked semantic graph inspection (e.g., operational "
                "failure or reference-only); conditional rates use parsed-applicable support."
            )
        else:
            etype_avail = "available"
            etype_note = None
        by_entity_type.append(
            _build_group(
                dimension="entity_type",
                key=etype,
                sample_rows=all_sample_rows,
                error_records=errs_by_etype.get(etype, []),
                evaluation_availability=etype_avail,
                limitation_note=etype_note,
                support_samples_override=len(type_rows) if has_gold_or_inspected else None,
                support_items_override=gold_item_support if has_gold_or_inspected else None,
                parsed_applicable_override=parsed_type_denom,
                cond_denom_override=parsed_type_denom if parsed_type_denom > 0 else None,
            )
        )

    # by_relation_type: conditional relation populations including correct & zero-error samples
    errs_by_rtype: dict[str, list[DetailedErrorRecord]] = defaultdict(list)
    for err in all_errors:
        for rtype in _relation_types_for_error(err):
            errs_by_rtype[rtype].append(err)
    observed_rtypes = {
        rt
        for rep in report_list
        for s in rep.sample_summaries
        for rt in (
            set(s.confirmed_gold_relation_type_counts) | set(s.observed_pred_relation_type_counts)
        )
    }
    all_rtype_keys = sorted(set(errs_by_rtype) | observed_rtypes)
    by_relation_type: list[AggregatedErrorGroup] = []
    for rtype in all_rtype_keys:
        rel_rows = [
            (rep, sid)
            for rep, sid in all_sample_rows
            if rtype in summary_map[(rep.run_id, sid)].confirmed_gold_relation_type_counts
            or rtype in summary_map[(rep.run_id, sid)].observed_pred_relation_type_counts
        ]
        gold_rel_support = sum(
            summary_map[(rep.run_id, sid)].confirmed_gold_relation_type_counts.get(rtype, 0)
            for rep, sid in all_sample_rows
        )
        parsed_rel_denom = sum(
            1
            for rep, sid in rel_rows
            if summary_map[(rep.run_id, sid)].semantic_analysis_applicable
        )
        has_rel_support = bool(rel_rows)
        if parsed_rel_denom <= 0:
            rtype_avail: Literal[
                "available", "unavailable", "manual_required", "partial", "not_applicable"
            ] = "unavailable"
            rtype_note: str | None = (
                "No semantically inspected samples supported confirmed evaluation for this "
                "relation type."
            )
        elif len(rel_rows) > parsed_rel_denom:
            rtype_avail = "partial"
            rtype_note = (
                "Some Gold-supporting samples lacked semantic graph inspection; conditional "
                "rates use parsed-applicable support."
            )
        else:
            rtype_avail = "available"
            rtype_note = None
        by_relation_type.append(
            _build_group(
                dimension="relation_type",
                key=rtype,
                sample_rows=all_sample_rows,
                error_records=errs_by_rtype.get(rtype, []),
                evaluation_availability=rtype_avail,
                limitation_note=rtype_note,
                support_samples_override=len(rel_rows) if has_rel_support else None,
                support_items_override=gold_rel_support if has_rel_support else None,
                parsed_applicable_override=parsed_rel_denom,
                cond_denom_override=parsed_rel_denom if parsed_rel_denom > 0 else None,
            )
        )

    by_scenario = build_slice(
        "scenario",
        lambda rep, s: s.scenario or rep.scenario or "unspecified",
        lambda rep, s, err: err.scenario or s.scenario or rep.scenario or "unspecified",
    )
    by_dataset = build_slice(
        "dataset",
        lambda rep, _s: f"{rep.dataset_id}@{rep.dataset_version}({rep.split},{rep.eligibility})",
        lambda rep, _s, err: (
            f"{err.dataset_id}@{err.dataset_version}({err.split},{err.eligibility})"
        ),
    )
    by_model = build_slice(
        "model",
        lambda rep, _s: f"{rep.model_name}@{rep.model_revision or 'unspecified'}",
        lambda rep, _s, err: f"{err.model_name}@{err.model_revision or 'unspecified'}",
    )
    by_configuration = build_slice(
        "configuration",
        lambda rep, _s: rep.configuration_reference or "unspecified",
        lambda rep, _s, err: err.configuration_reference or "unspecified",
    )
    by_stratum = build_slice(
        "stratum",
        lambda rep, s: s.stratum or rep.stratum or "unspecified",
        lambda rep, s, err: err.stratum or s.stratum or rep.stratum or "unspecified",
    )
    by_outcome = build_slice(
        "outcome",
        lambda _rep, s: s.outcome,
        lambda _rep, s, _err: s.outcome,
    )

    errs_by_verif: dict[str, list[DetailedErrorRecord]] = defaultdict(list)
    for err in all_errors:
        errs_by_verif[err.verification_status.value].append(err)
    by_verification_status = [
        _build_group(
            dimension="verification_status",
            key=status,
            sample_rows=all_sample_rows,
            error_records=errs_by_verif[status],
        )
        for status in sorted(errs_by_verif)
    ]

    # Merge unavailable dimension summaries across reports
    unavail_agg: dict[ErrorCategory, dict[str, Any]] = {}
    for rep in report_list:
        for item in rep.unavailable_dimensions:
            entry = unavail_agg.setdefault(
                item.category,
                {
                    "affected_sample_count": 0,
                    "unavailable_item_count": 0,
                    "applicability_status": item.applicability_status,
                    "reason": item.reason,
                    "schema_limitation": item.schema_limitation,
                },
            )
            entry["affected_sample_count"] += item.affected_sample_count
            entry["unavailable_item_count"] += item.unavailable_item_count
            entry["schema_limitation"] = entry["schema_limitation"] or item.schema_limitation

    unavailable_dimensions = [
        UnavailableDimensionSummary(
            category=cat,
            affected_sample_count=data["affected_sample_count"],
            unavailable_item_count=data["unavailable_item_count"],
            applicability_status=data["applicability_status"],
            reason=data["reason"],
            schema_limitation=data["schema_limitation"],
        )
        for cat, data in sorted(unavail_agg.items(), key=lambda kv: kv[0].value)
    ]

    return ErrorAggregationReport(
        run_ids=run_ids,
        overall=overall,
        by_category=by_category,
        by_entity_type=by_entity_type,
        by_relation_type=by_relation_type,
        by_scenario=by_scenario,
        by_dataset=by_dataset,
        by_model=by_model,
        by_configuration=by_configuration,
        by_stratum=by_stratum,
        by_outcome=by_outcome,
        by_verification_status=by_verification_status,
        unavailable_dimensions=unavailable_dimensions,
        comparability_warnings=comparability_warnings,
    )


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value)


DETAILED_ERROR_CSV_COLUMNS: tuple[str, ...] = (
    "error_id",
    "taxonomy_id",
    "taxonomy_version",
    "run_id",
    "dataset_id",
    "dataset_version",
    "split",
    "eligibility",
    "model_name",
    "model_revision",
    "prompt_version",
    "configuration_reference",
    "scenario",
    "stratum",
    "sample_id",
    "source_document_id",
    "parent_lineage_id",
    "primary_category",
    "secondary_categories",
    "diagnostic_tags",
    "granularity",
    "rule_id",
    "rule_version",
    "reason_code",
    "gold_annotation_id",
    "prediction_item_id",
    "gold_item_type",
    "prediction_item_type",
    "alignment_reference",
    "affected_metrics",
    "discrepancy_evidence",
    "applicability_status",
    "classification_origin",
    "verification_status",
    "uncertainty_state",
    "is_confirmed_error",
    "classification_reason",
)

AGGREGATED_ERROR_CSV_COLUMNS: tuple[str, ...] = (
    "taxonomy_id",
    "taxonomy_version",
    "run_ids",
    "group_dimension",
    "group_key",
    "evaluation_availability",
    "limitation_note",
    "dataset_ids",
    "dataset_versions",
    "splits",
    "eligibilities",
    "configuration_references",
    "total_samples_denominator",
    "applicable_samples_denominator",
    "parsed_applicable_samples_denominator",
    "support_samples_denominator",
    "support_items_denominator",
    "unavailable_sample_count",
    "operational_failure_count",
    "samples_with_errors_count",
    "samples_with_semantic_errors_count",
    "samples_with_unverifiable_candidates_count",
    "unique_incident_count",
    "confirmed_incident_count",
    "unverifiable_incident_count",
    "primary_incident_count",
    "secondary_assignment_count",
    "category_assignment_count",
    "confirmed_assignment_count",
    "unverifiable_assignment_count",
    "automatic_unverified_count",
    "human_verified_count",
    "diagnostic_tag_count",
    "comparability_warnings",
    "error_rate_over_expected",
    "semantic_error_rate_over_parsed_applicable",
    "conditional_affected_sample_rate",
    "verified_error_rate",
    "incidents_per_expected_sample",
    "incidents_per_applicable_sample",
    "category_counts",
    "primary_category_counts",
    "secondary_category_counts",
    "category_assignment_counts",
    "unverifiable_category_counts",
    "diagnostic_tag_counts",
    "category_affected_sample_counts",
    "category_assignment_affected_sample_counts",
    "category_affected_sample_rates_over_expected",
    "category_affected_sample_rates_over_applicable",
    "category_incidents_per_expected_sample",
    "category_incidents_per_applicable_sample",
)

UNAVAILABLE_DIMENSION_CSV_COLUMNS: tuple[str, ...] = (
    "taxonomy_id",
    "taxonomy_version",
    "run_ids",
    "dataset_ids",
    "configuration_references",
    "category",
    "applicability_status",
    "affected_sample_count",
    "unavailable_item_count",
    "schema_limitation",
    "reason",
)


def _unavailable_context(
    report: ErrorAnalysisReport | ErrorAggregationReport,
) -> tuple[list[str], list[str], list[str]]:
    if isinstance(report, ErrorAnalysisReport):
        return (
            [report.run_id],
            [f"{report.dataset_id}@{report.dataset_version}({report.split},{report.eligibility})"],
            [report.configuration_reference] if report.configuration_reference else [],
        )
    return (
        list(report.run_ids),
        list(report.overall.dataset_ids),
        list(report.overall.configuration_references),
    )


def export_error_analysis_json(report: ErrorAnalysisReport, output_path: Path) -> Path:
    """Export structured ErrorAnalysisReport as deterministic UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output_path


def export_error_analysis_csv(report: ErrorAnalysisReport, output_path: Path) -> Path:
    """Export detailed error cases as deterministic UTF-8 CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_errors = sorted(
        report.errors,
        key=lambda e: (e.run_id, e.sample_id, e.primary_category.value, e.error_id),
    )
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAILED_ERROR_CSV_COLUMNS)
        writer.writeheader()
        for err in sorted_errors:
            raw = err.model_dump(mode="json")
            writer.writerow({col: _csv_cell(raw.get(col)) for col in DETAILED_ERROR_CSV_COLUMNS})
    return output_path


def export_error_aggregation_json(report: ErrorAggregationReport, output_path: Path) -> Path:
    """Export aggregated error statistics as deterministic UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output_path


def export_error_aggregation_csv(report: ErrorAggregationReport, output_path: Path) -> Path:
    """Export all aggregated error slices as deterministic UTF-8 CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    groups: list[AggregatedErrorGroup] = [
        report.overall,
        *report.by_category,
        *report.by_entity_type,
        *report.by_relation_type,
        *report.by_scenario,
        *report.by_dataset,
        *report.by_model,
        *report.by_configuration,
        *report.by_stratum,
        *report.by_outcome,
        *report.by_verification_status,
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AGGREGATED_ERROR_CSV_COLUMNS)
        writer.writeheader()
        for grp in groups:
            raw = grp.model_dump(mode="json")
            row = {col: _csv_cell(raw.get(col)) for col in AGGREGATED_ERROR_CSV_COLUMNS}
            row["taxonomy_id"] = report.taxonomy_id
            row["taxonomy_version"] = report.taxonomy_version
            row["run_ids"] = _csv_cell(report.run_ids)
            row["comparability_warnings"] = _csv_cell(report.comparability_warnings)
            writer.writerow(row)
    return output_path


def export_unavailable_dimensions_json(
    report: ErrorAnalysisReport | ErrorAggregationReport,
    output_path: Path,
) -> Path:
    """Export applicability and unavailable-dimension summary with run/config identity."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ids, dataset_ids, config_refs = _unavailable_context(report)
    payload = {
        "taxonomy_id": report.taxonomy_id,
        "taxonomy_version": report.taxonomy_version,
        "run_ids": run_ids,
        "dataset_ids": dataset_ids,
        "configuration_references": config_refs,
        "unavailable_dimensions": [
            item.model_dump(mode="json") for item in report.unavailable_dimensions
        ],
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def export_unavailable_dimensions_csv(
    report: ErrorAnalysisReport | ErrorAggregationReport,
    output_path: Path,
) -> Path:
    """Export applicability and unavailable-dimension summary as UTF-8 CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ids, dataset_ids, config_refs = _unavailable_context(report)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=UNAVAILABLE_DIMENSION_CSV_COLUMNS)
        writer.writeheader()
        for item in sorted(report.unavailable_dimensions, key=lambda d: d.category.value):
            raw = item.model_dump(mode="json")
            row = {col: _csv_cell(raw.get(col)) for col in UNAVAILABLE_DIMENSION_CSV_COLUMNS}
            row["taxonomy_id"] = report.taxonomy_id
            row["taxonomy_version"] = report.taxonomy_version
            row["run_ids"] = _csv_cell(run_ids)
            row["dataset_ids"] = _csv_cell(dataset_ids)
            row["configuration_references"] = _csv_cell(config_refs)
            writer.writerow(row)
    return output_path


def export_error_analysis_bundle(
    analysis: ErrorAnalysisReport,
    output_dir: Path,
    *,
    aggregation: ErrorAggregationReport | None = None,
) -> dict[str, Path]:
    """Write standardized JSON and CSV exports for analysis, aggregation, and availability."""
    agg = aggregation or aggregate_error_analyses(analysis)
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "detailed_errors_json": export_error_analysis_json(
            analysis, output_dir / "detailed_errors.json"
        ),
        "detailed_errors_csv": export_error_analysis_csv(
            analysis, output_dir / "detailed_errors.csv"
        ),
        "aggregated_errors_json": export_error_aggregation_json(
            agg, output_dir / "aggregated_errors.json"
        ),
        "aggregated_errors_csv": export_error_aggregation_csv(
            agg, output_dir / "aggregated_errors.csv"
        ),
        "unavailable_dimensions_json": export_unavailable_dimensions_json(
            agg, output_dir / "unavailable_dimensions.json"
        ),
        "unavailable_dimensions_csv": export_unavailable_dimensions_csv(
            agg, output_dir / "unavailable_dimensions.csv"
        ),
    }


__all__ = [
    "AGGREGATED_ERROR_CSV_COLUMNS",
    "AggregatedErrorGroup",
    "DETAILED_ERROR_CSV_COLUMNS",
    "ErrorAggregationReport",
    "UNAVAILABLE_DIMENSION_CSV_COLUMNS",
    "aggregate_error_analyses",
    "export_error_aggregation_csv",
    "export_error_aggregation_json",
    "export_error_analysis_bundle",
    "export_error_analysis_csv",
    "export_error_analysis_json",
    "export_unavailable_dimensions_csv",
    "export_unavailable_dimensions_json",
]
