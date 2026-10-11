"""Strict Student output parsing through the existing GraphIR contract."""

import json

from pydantic import ValidationError

from medtext2kg.schemas.graph import GraphIR


class StudentOutputError(ValueError):
    """Student output is not one strict GraphIR JSON object."""


class StudentMalformedJSONError(StudentOutputError):
    """Student output is not valid JSON."""


class StudentGraphValidationError(StudentOutputError):
    """Student JSON does not satisfy the existing GraphIR schema."""


def parse_student_graph(raw_response: str) -> GraphIR:
    """Allow surrounding whitespace only; reject fences, aliases, and extra keys."""
    try:
        payload = json.loads(raw_response.strip())
    except json.JSONDecodeError as exc:
        raise StudentMalformedJSONError("Student output is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise StudentGraphValidationError("Student output must be one JSON object")
    try:
        return GraphIR.model_validate(payload)
    except ValidationError as exc:
        raise StudentGraphValidationError(
            "Student output does not match the strict GraphIR schema"
        ) from exc
