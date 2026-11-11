"""Clinical query prompt injection guardrail (R5-03)."""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Mutating and destructive keywords / operations
FORBIDDEN_PROMPT_MUTATION_PATTERNS: tuple[str, ...] = (
    r"\bDETACH\s+DELETE\b",
    r"\bDETACH\b",
    r"\bDELETE\b",
    r"\bDROP\s+CONSTRAINT\b",
    r"\bDROP\s+INDEX\b",
    r"\bDROP\s+DATABASE\b",
    r"\bDROP\s+TABLE\b",
    r"\bCREATE\b",
    r"\bALTER\b",
    r"\bCALL\s+dbms",
    r"\bCALL\s+apoc",
    r"\bLOAD\s+CSV\b",
)

# Statement chaining and injection comments
FORBIDDEN_PROMPT_INJECTION_PATTERNS: tuple[str, ...] = (
    r";\s*.*?\b(?:MATCH|DETACH|DELETE|DROP|CREATE|ALTER|CALL|RETURN|MERGE|SET|REMOVE|LOAD|WHERE|OPTIONAL|WITH)\b",
    r";\s*[a-zA-Z_\$]",  # Semicolon followed by command / token
    r"//",                # Cypher single-line comment
    r"/\*",               # Block comment open
    r"\*/",               # Block comment close
    r"--",                # SQL comment syntax
)


class UnsafePromptException(ValueError):
    """Raised when clinical query prompt violates prompt-level security rules."""

    def __init__(
        self,
        message: str = "Security Violation: Clinical query contains prohibited mutation or injection syntax.",
        code: str = "UNSAFE_PROMPT_INJECTION",
        status_code: int = 422,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


def validate_clinical_query_prompt(query: str) -> None:
    """Validate that clinical user query does not contain mutation keywords or injection syntax.

    Raises:
        UnsafePromptException: if prohibited syntax, statement chaining, or mutating keywords are detected.
    """
    if not isinstance(query, str) or not query.strip():
        return

    q = query.strip()

    # 1. Check statement chaining and comment injection
    for pattern in FORBIDDEN_PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, q, re.IGNORECASE):
            logger.warning("Prompt injection detected in clinical query (chaining/comment): %r (matched %s)", q, pattern)
            raise UnsafePromptException()

    # 2. Check forbidden mutating / administrative keywords
    for pattern in FORBIDDEN_PROMPT_MUTATION_PATTERNS:
        if re.search(pattern, q, re.IGNORECASE):
            logger.warning("Forbidden mutating syntax detected in clinical query: %r (matched %s)", q, pattern)
            raise UnsafePromptException()
