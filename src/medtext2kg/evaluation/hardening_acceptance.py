"""Requirement-specific acceptance gates for R5-SCI-05C hardening.

The gate engine is intentionally independent from the existing R5-05
integration acceptance result.  One shared regression flag cannot satisfy
fourteen requirements with different evidence obligations.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AcceptanceState(StrEnum):
    PASS = "PASS"
    PARTIAL = "PARTIAL"
    FAIL = "FAIL"
    BLOCKED = "BLOCKED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class CriterionResult(BaseModel):
    """Evidence-backed result for one mandatory or optional criterion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    mandatory: bool = True
    status: AcceptanceState
    evidence_paths: tuple[str, ...] = ()
    artifact_hashes: tuple[str, ...] = ()
    relevant_tests: tuple[str, ...] = ()
    independent_verification: AcceptanceState = AcceptanceState.BLOCKED
    limitations: tuple[str, ...] = ()
    owner_action: str | None = None
    not_applicable_justification: str | None = None


class RequirementAcceptance(BaseModel):
    """One independently derived requirement verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: str = Field(min_length=1)
    requirement_description: str = Field(min_length=1)
    historical_verdict: str | None = None
    criteria: tuple[CriterionResult, ...] = ()
    overall_verdict: AcceptanceState
    verdict_derivation: str = Field(min_length=1)
    scientific_limitation: str = Field(min_length=1)
    owner_action_required: str | None = None

    @model_validator(mode="after")
    def require_criteria(self) -> "RequirementAcceptance":
        if not self.criteria:
            raise ValueError("each requirement must have at least one criterion")
        return self


class RequirementAcceptanceMatrix(BaseModel):
    """All fourteen historical and hardened requirement entries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    requirements: tuple[RequirementAcceptance, ...] = ()
    overall_technical_verdict: AcceptanceState
    scientific_acceptance_boundary: str = Field(min_length=1)

    @model_validator(mode="after")
    def require_unique_requirements(self) -> "RequirementAcceptanceMatrix":
        ids = [item.requirement_id for item in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("requirement IDs must be unique")
        return self


def derive_requirement_verdict(criteria: Iterable[CriterionResult]) -> AcceptanceState:
    """Derive one gate without interpreting missing evidence as PASS."""

    rows = tuple(criteria)
    if not rows:
        return AcceptanceState.BLOCKED
    malformed = [
        row.criterion_id
        for row in rows
        if row.status is AcceptanceState.PASS and not row.evidence_paths
    ]
    unjustified_na = [
        row.criterion_id
        for row in rows
        if row.status is AcceptanceState.NOT_APPLICABLE and not row.not_applicable_justification
    ]
    if malformed or unjustified_na:
        return AcceptanceState.BLOCKED
    mandatory = [row for row in rows if row.mandatory]
    if any(row.status is AcceptanceState.FAIL for row in mandatory):
        return AcceptanceState.FAIL
    if any(row.status is AcceptanceState.BLOCKED for row in mandatory):
        return AcceptanceState.BLOCKED
    if any(row.status is AcceptanceState.PARTIAL for row in mandatory):
        return AcceptanceState.PARTIAL
    if all(
        row.status in {AcceptanceState.PASS, AcceptanceState.NOT_APPLICABLE} for row in mandatory
    ):
        if any(
            row.status not in {AcceptanceState.PASS, AcceptanceState.NOT_APPLICABLE} for row in rows
        ):
            return AcceptanceState.PARTIAL
        if all(row.status is AcceptanceState.NOT_APPLICABLE for row in mandatory):
            return AcceptanceState.NOT_APPLICABLE
        return AcceptanceState.PASS
    return AcceptanceState.BLOCKED


def evaluate_requirement(
    requirement_id: str,
    requirement_description: str,
    criteria: Iterable[CriterionResult],
    *,
    historical_verdict: str | None = None,
    scientific_limitation: str,
    owner_action_required: str | None = None,
) -> RequirementAcceptance:
    """Build a traceable requirement entry from criterion-specific evidence."""

    rows = tuple(criteria)
    verdict = derive_requirement_verdict(rows)
    reasons: list[str] = []
    if not rows:
        reasons.append("no criteria were supplied")
    missing = [row.criterion_id for row in rows if row.status is AcceptanceState.BLOCKED]
    failed = [row.criterion_id for row in rows if row.status is AcceptanceState.FAIL]
    if missing:
        reasons.append(f"blocked criteria: {','.join(missing)}")
    if failed:
        reasons.append(f"failed criteria: {','.join(failed)}")
    if not reasons:
        reasons.append("all mandatory criteria have their declared evidence state")
    return RequirementAcceptance(
        requirement_id=requirement_id,
        requirement_description=requirement_description,
        historical_verdict=historical_verdict,
        criteria=rows,
        overall_verdict=verdict,
        verdict_derivation="; ".join(reasons),
        scientific_limitation=scientific_limitation,
        owner_action_required=owner_action_required,
    )


def evaluate_matrix(requirements: Iterable[RequirementAcceptance]) -> RequirementAcceptanceMatrix:
    """Derive the aggregate technical state without hiding individual gates."""

    rows = tuple(requirements)
    statuses = [row.overall_verdict for row in rows]
    if not rows:
        overall = AcceptanceState.BLOCKED
    elif AcceptanceState.FAIL in statuses:
        overall = AcceptanceState.FAIL
    elif AcceptanceState.BLOCKED in statuses:
        overall = AcceptanceState.BLOCKED
    elif AcceptanceState.PARTIAL in statuses:
        overall = AcceptanceState.PARTIAL
    elif all(status is AcceptanceState.NOT_APPLICABLE for status in statuses):
        overall = AcceptanceState.NOT_APPLICABLE
    elif all(status is AcceptanceState.PASS for status in statuses):
        overall = AcceptanceState.PASS
    else:
        overall = AcceptanceState.PARTIAL
    return RequirementAcceptanceMatrix(
        requirements=rows,
        overall_technical_verdict=overall,
        scientific_acceptance_boundary=(
            "Technical gate results do not grant scientific acceptance, clinical validity, "
            "prospective contract approval, calibration permission, or SCI-05D authorization."
        ),
    )


def acceptance_engine_negative_controls() -> dict[str, bool]:
    """Exercise fail-closed gate behavior with tiny, deterministic controls."""

    passing = CriterionResult(
        criterion_id="pass",
        description="verified artifact",
        status=AcceptanceState.PASS,
        evidence_paths=("artifact.json",),
        independent_verification=AcceptanceState.PASS,
    )
    missing = passing.model_copy(update={"evidence_paths": ()})
    blocked = passing.model_copy(update={"status": AcceptanceState.BLOCKED})
    unrelated_failure = passing.model_copy(
        update={"criterion_id": "unrelated", "status": AcceptanceState.FAIL}
    )
    return {
        "missing_evidence_is_not_pass": derive_requirement_verdict((missing,))
        is AcceptanceState.BLOCKED,
        "required_blocked_criterion_propagates": derive_requirement_verdict((blocked,))
        is AcceptanceState.BLOCKED,
        "one_requirement_can_pass_while_another_fails": (
            derive_requirement_verdict((passing,)) is AcceptanceState.PASS
            and derive_requirement_verdict((unrelated_failure,)) is AcceptanceState.FAIL
        ),
        "unjustified_not_applicable_is_not_pass": (
            derive_requirement_verdict(
                (passing.model_copy(update={"status": AcceptanceState.NOT_APPLICABLE}),)
            )
            is AcceptanceState.BLOCKED
        ),
    }


__all__ = [
    "AcceptanceState",
    "CriterionResult",
    "RequirementAcceptance",
    "RequirementAcceptanceMatrix",
    "acceptance_engine_negative_controls",
    "derive_requirement_verdict",
    "evaluate_matrix",
    "evaluate_requirement",
]
