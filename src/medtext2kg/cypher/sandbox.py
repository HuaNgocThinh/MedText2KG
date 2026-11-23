"""Safe Cypher Sandbox & AST Validator for clinical Text2Cypher execution (R5-03)."""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Disallowed mutating keywords (Zero Mutation Guarantee)
FORBIDDEN_MUTATION_KEYWORDS: tuple[str, ...] = (
    "CREATE",
    "MERGE",
    "SET",
    "DELETE",
    "DETACH",
    "REMOVE",
    "DROP",
    "ALTER",
)

# Forbidden procedures and file imports (Resource / Security boundary)
FORBIDDEN_SYSTEM_PATTERNS: tuple[str, ...] = (
    r"\bCALL\s+dbms",
    r"\bCALL\s+apoc",
    r"\bCALL\s+db\.",
    r"\bLOAD\s+CSV\b",
    r"\bCALL\s+[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+",
)

# Injection and chaining vectors
INJECTION_PATTERNS: tuple[str, ...] = (
    r"//",  # Single-line comment
    r"/\*",  # Block comment open
    r"\*/",  # Block comment close
    r"--",  # SQL/Alternative comment
    r";",  # Statement termination / chaining
)


class UnsafeCypherException(ValueError):
    """Raised when a Cypher query violates safe read-only sandbox or tenant boundaries."""

    def __init__(
        self,
        message: str,
        code: str = "UNSAFE_CYPHER",
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class SafeCypherValidator:
    """Validate read-only Cypher, limits, and tenant isolation."""

    MAX_LIMIT = 100
    DEFAULT_LIMIT = 50

    @classmethod
    def validate_and_sanitize(
        cls,
        query: str,
        tenant_id: str,
        parameters: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Validate safety, inject tenant boundaries, enforce LIMIT, and bind parameters.

        Raises:
            UnsafeCypherException: If the query contains unsafe operations or injection.
        """
        if not isinstance(query, str) or not query.strip():
            raise UnsafeCypherException("Query string must not be empty", code="EMPTY_QUERY")

        clean_tenant = tenant_id.strip() if isinstance(tenant_id, str) else ""
        if not clean_tenant:
            raise UnsafeCypherException(
                "tenant_id must be provided for guarded Cypher execution",
                code="MISSING_TENANT_ID",
            )

        sanitized_query = query.strip()

        # 1. Check for injection tricks (comments, semicolons outside string literals)
        cls._check_injection_patterns(sanitized_query)

        # 2. Check for forbidden system calls and file imports
        cls._check_system_patterns(sanitized_query)

        # 3. Check for forbidden mutating keywords
        cls._check_mutation_keywords(sanitized_query)

        # 4. Enforce read-only semantics (must have MATCH or RETURN)
        if not re.search(r"\b(MATCH|OPTIONAL\s+MATCH|RETURN)\b", sanitized_query, re.IGNORECASE):
            raise UnsafeCypherException(
                "Query must be a read-only MATCH or RETURN statement",
                code="INVALID_READ_QUERY",
            )

        # 5. Inject tenant filter for matched nodes
        sanitized_query = cls._inject_tenant_isolation(sanitized_query, clean_tenant)

        # 6. Enforce LIMIT guardrail
        sanitized_query = cls._enforce_limit(sanitized_query)

        # 7. Prepare parameters
        final_params = dict(parameters or {})
        final_params["tenant_id"] = clean_tenant

        logger.debug("Cypher query safely validated and sanitized for tenant %s", clean_tenant)
        return sanitized_query, final_params

    @staticmethod
    def _strip_string_literals(query: str) -> str:
        """Strip contents of single and double quoted string literals to avoid false positives."""
        return re.sub(r"'[^']*'|\"[^\"]*\"", "''", query)

    @classmethod
    def _check_injection_patterns(cls, query: str) -> None:
        code_without_strings = cls._strip_string_literals(query)
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, code_without_strings):
                raise UnsafeCypherException(
                    f"Cypher comment trick or statement chaining detected: {pattern}",
                    code="INJECTION_DETECTED",
                )

    @classmethod
    def _check_mutation_keywords(cls, query: str) -> None:
        for kw in FORBIDDEN_MUTATION_KEYWORDS:
            if re.search(rf"\b{kw}\b", query, re.IGNORECASE):
                raise UnsafeCypherException(
                    f"Forbidden mutating keyword detected: '{kw}' is not allowed in "
                    "read-only sandbox",
                    code="MUTATING_KEYWORD_FORBIDDEN",
                )

    @classmethod
    def _check_system_patterns(cls, query: str) -> None:
        for pattern in FORBIDDEN_SYSTEM_PATTERNS:
            if re.search(pattern, query, re.IGNORECASE):
                raise UnsafeCypherException(
                    "Forbidden system procedure execution or file loading detected",
                    code="SYSTEM_OPERATION_FORBIDDEN",
                )

    @classmethod
    def _inject_tenant_isolation(cls, query: str, tenant_id: str) -> str:
        """Inject tenant_id predicates for all node variables identified in MATCH clauses."""
        node_var_pattern = re.compile(
            r"\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*(?::[a-zA-Z0-9_]+|\s*\{|\s*\))"
        )
        # Split into MATCH / OPTIONAL MATCH segments
        parts = re.split(r"(?=\b(?:OPTIONAL\s+)?MATCH\b)", query, flags=re.IGNORECASE)
        if not parts:
            return query

        scoped_variables: set[str] = set()
        new_parts: list[str] = []

        for part in parts:
            if not re.match(r"^\s*(?:OPTIONAL\s+)?MATCH\b", part, re.IGNORECASE):
                new_parts.append(part)
                continue

            # Extract variables in this pattern before WHERE or RETURN or WITH
            pattern_header_match = re.search(
                r"\b(WHERE|RETURN|WITH|ORDER\s+BY|SKIP|LIMIT)\b", part, re.IGNORECASE
            )
            pattern_text = part[: pattern_header_match.start()] if pattern_header_match else part
            vars_in_pattern = set(node_var_pattern.findall(pattern_text))

            vars_to_scope = [v for v in sorted(vars_in_pattern) if v not in scoped_variables]

            if not vars_to_scope:
                new_parts.append(part)
                continue

            predicate = " AND ".join(f"{v}.tenant_id = $tenant_id" for v in vars_to_scope)
            scoped_variables.update(vars_to_scope)

            # Check if this part has a WHERE
            where_match = re.search(r"\bWHERE\b", part, re.IGNORECASE)
            if where_match:
                where_pos = where_match.end()
                follow = re.search(
                    r"\b(RETURN|WITH|ORDER\s+BY|SKIP|LIMIT)\b", part[where_pos:], re.IGNORECASE
                )
                if follow:
                    where_clause = part[where_pos : where_pos + follow.start()]
                    follow_clause = part[where_pos + follow.start() :]
                    modified_part = (
                        f"{part[:where_pos]} ({predicate}) AND ({where_clause.strip()})\n"
                        f"{follow_clause}"
                    )
                else:
                    where_clause = part[where_pos:]
                    modified_part = (
                        f"{part[:where_pos]} ({predicate}) AND ({where_clause.strip()})\n"
                    )
            else:
                # Insert WHERE before RETURN/WITH/ORDER BY/SKIP/LIMIT when present.
                follow_match = re.search(
                    r"\b(RETURN|WITH|ORDER\s+BY|SKIP|LIMIT)\b", part, re.IGNORECASE
                )
                if follow_match:
                    ins_pos = follow_match.start()
                    modified_part = f"{part[:ins_pos].rstrip()} WHERE {predicate}\n{part[ins_pos:]}"
                else:
                    modified_part = f"{part.rstrip()}\nWHERE {predicate}\n"

            new_parts.append(modified_part)

        return "".join(new_parts)

    @classmethod
    def _enforce_limit(cls, query: str) -> str:
        """Enforce resource guardrail: ensure LIMIT exists and is between 1 and 100."""
        limit_match = re.search(r"\bLIMIT\s+(\d+)\b", query, re.IGNORECASE)
        if limit_match:
            val = int(limit_match.group(1))
            if val > cls.MAX_LIMIT:
                return (
                    query[: limit_match.start()]
                    + f"LIMIT {cls.MAX_LIMIT}"
                    + query[limit_match.end() :]
                )
            elif val <= 0:
                return (
                    query[: limit_match.start()]
                    + f"LIMIT {cls.DEFAULT_LIMIT}"
                    + query[limit_match.end() :]
                )
            return query
        else:
            return f"{query.rstrip()}\nLIMIT {cls.DEFAULT_LIMIT}"
