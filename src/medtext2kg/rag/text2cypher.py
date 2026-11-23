"""Clinical Text2Cypher Engine with ontology schema context and self-correction (R5-03)."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from medtext2kg.cypher.sandbox import SafeCypherValidator, UnsafeCypherException
from medtext2kg.rag.prompt_guard import validate_clinical_query_prompt

logger = logging.getLogger(__name__)

TECHNICAL_STOPWORDS: tuple[str, ...] = (
    r"\bin\s+the\s+knowledge\s+graph\b",
    r"\bin\s+knowledge\s+graph\b",
    r"\bfrom\s+the\s+knowledge\s+graph\b",
    r"\bfrom\s+knowledge\s+graph\b",
    r"\bin\s+the\s+graph\b",
    r"\bfrom\s+the\s+graph\b",
    r"\bin\s+the\s+database\b",
    r"\bin\s+database\b",
    r"\bfrom\s+the\s+database\b",
    r"\bin\s+neo4j\b",
    r"\bfrom\s+neo4j\b",
    r"\bin\s+clinical\s+records\b",
    r"\bfrom\s+clinical\s+records\b",
    r"\bin\s+the\s+system\b",
    r"\bfrom\s+the\s+system\b",
    r"\bknowledge\s+graph\b",
    r"\bthe\s+graph\b",
)


def clean_technical_stopwords(text: str) -> str:
    """Strip technical boilerplate phrases ('in the knowledge graph', 'in neo4j', etc.)."""
    cleaned = text
    for pattern in TECHNICAL_STOPWORDS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Normalize space before punctuation
    cleaned = re.sub(r"\s+([?.!,;])", r"\1", cleaned)
    return cleaned


CLINICAL_ONTOLOGY_SCHEMA: dict[str, Any] = {
    "node_labels": [
        "Disease",
        "Symptom",
        "Drug",
        "Procedure",
        "Patient",
        "Document",
    ],
    "edge_types": [
        "HAS_SYMPTOM",
        "TREATED_WITH",
        "CONTRAINDICATED_WITH",
        "DIAGNOSED_WITH",
        "MENTIONS",
    ],
    "properties": [
        "name",
        "canonical_code",
        "canonical_id",
        "tenant_id",
        "confidence",
        "confidence_score",
        "review_status",
    ],
}


class ClinicalText2CypherEngine:
    """Translates natural language clinical questions into valid, tenant-safe Cypher queries."""

    def __init__(
        self,
        llm_generator: Callable[[str], str] | None = None,
        validator: type[SafeCypherValidator] = SafeCypherValidator,
    ) -> None:
        self.llm_generator = llm_generator
        self.validator = validator
        self.schema = CLINICAL_ONTOLOGY_SCHEMA

    def build_prompt(self, question: str, error_feedback: str | None = None) -> str:
        """Construct the ontology-aware prompt and optional error feedback."""
        prompt = (
            "You are an expert Clinical Text-to-Cypher translator for MedText2KG.\n"
            "Translate the following clinical query into a read-only Neo4j Cypher "
            "MATCH statement.\n\n"
            f"Node Labels: {', '.join(self.schema['node_labels'])}\n"
            f"Relationship Types: {', '.join(self.schema['edge_types'])}\n"
            f"Allowed Properties: {', '.join(self.schema['properties'])}\n\n"
            "Strict Rules:\n"
            "1. ONLY read-only MATCH or OPTIONAL MATCH statements. Never CREATE, "
            "MERGE, SET, or DELETE.\n"
            "2. Always return the relevant nodes and relationships.\n"
            "3. Do not include semicolons or comments.\n"
        )
        if error_feedback:
            prompt += (
                f"\nPrevious attempt failed with error:\n{error_feedback}\n"
                "Please correct this issue.\n"
            )

        prompt += f"\nClinical Question: {question}\nCypher Query:"
        return prompt

    def translate_to_cypher(
        self,
        question: str,
        tenant_id: str,
        max_retries: int = 2,
    ) -> tuple[str, dict[str, Any]]:
        """Translate a clinical question to safe, tenant-isolated Cypher with self-correction.

        Returns:
            Tuple of (sanitized_cypher, query_parameters)

        Raises:
            UnsafeCypherException: If query generation fails safety constraints after max_retries.
        """
        if not isinstance(question, str) or not question.strip():
            raise UnsafeCypherException("Question string must not be empty", code="EMPTY_QUESTION")

        # Guard against prompt-level injection attacks (e.g. DETACH DELETE, semicolon chaining)
        validate_clinical_query_prompt(question)

        attempt = 0
        error_feedback: str | None = None
        last_exception: Exception | None = None

        while attempt <= max_retries:
            try:
                raw_cypher, params = self._generate_raw_cypher(
                    question, error_feedback=error_feedback
                )
                sanitized_cypher, final_params = self.validator.validate_and_sanitize(
                    raw_cypher,
                    tenant_id=tenant_id,
                    parameters=params,
                )
                logger.info(
                    "Successfully translated clinical query to Cypher (attempt %d)", attempt + 1
                )
                return sanitized_cypher, final_params
            except UnsafeCypherException as exc:
                last_exception = exc
                error_feedback = f"{exc.message} (code: {exc.code})"
                attempt += 1
                logger.warning(
                    "ClinicalText2CypherEngine attempt %d failed safety validation: %s. "
                    "Retrying...",
                    attempt,
                    exc,
                )

        raise last_exception or UnsafeCypherException(
            "Exceeded maximum retries generating safe Cypher",
            code="TEXT2CYPHER_MAX_RETRIES_EXCEEDED",
        )

    def generate_fallback_query(
        self,
        entity_name: str,
        tenant_id: str,
    ) -> tuple[str, dict[str, Any]]:
        """Generate an entity-centered neighborhood fallback query (1-2 hop) scoped to tenant."""
        raw_cypher = (
            "MATCH (center) "
            "WHERE NOT center:QuarantineEntity "
            "  AND coalesce(center.review_status, 'AUTO_APPROVED') IN $approved_statuses "
            "  AND ("
            "toLower(coalesce(center.mention, center.canonical_name, center.name, "
            "center.concept_name, center.raw_mention, center.provenance_span, "
            "center.canonical_id, center.id, '')) CONTAINS toLower($entity_name) "
            "OR toLower($entity_name) CONTAINS "
            "toLower(coalesce(center.mention, center.canonical_name, center.name, "
            "center.concept_name, center.raw_mention, center.provenance_span, "
            "center.canonical_id, center.id, ''))) "
            "OPTIONAL MATCH (center)-[r]-(neighbor) "
            "WHERE NOT neighbor:QuarantineEntity "
            "  AND coalesce(neighbor.review_status, 'AUTO_APPROVED') IN $approved_statuses "
            "  AND coalesce(r.review_status, 'AUTO_APPROVED') IN $approved_statuses "
            "RETURN center, r, neighbor"
        )
        return self.validator.validate_and_sanitize(
            raw_cypher,
            tenant_id=tenant_id,
            parameters={
                "entity_name": entity_name,
                "approved_statuses": [
                    "AUTO_APPROVED",
                    "VERIFIED_WITH_WARNING",
                    "MANUAL_APPROVED",
                ],
            },
        )

    def _generate_raw_cypher(
        self,
        question: str,
        error_feedback: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Generate raw Cypher using the LLM or deterministic clinical semantics."""
        if self.llm_generator is not None:
            prompt = self.build_prompt(question, error_feedback)
            raw = self.llm_generator(prompt)
            # Clean markdown code blocks if present
            raw = re.sub(r"^```(?:cypher)?\s*", "", raw.strip(), flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw.strip())
            return raw.strip(), {}

        return self._semantic_parse_clinical_query(question)

    @staticmethod
    def _semantic_parse_clinical_query(question: str) -> tuple[str, dict[str, Any]]:
        """Convert common clinical questions into deterministic Cypher."""
        q = clean_technical_stopwords(question)
        lowered = q.lower()

        # 1. Contraindication queries, e.g. medications contraindicated with a disease.
        if "contraindicated" in lowered or "contraindication" in lowered:
            disease_match = re.search(
                r"(?:contraindicated\s+with|contraindications\s+for)\s+"
                r"([a-zA-Z0-9\s\-]+?)(?:\?|$|\.|\,)",
                q,
                re.IGNORECASE,
            )
            disease_name = disease_match.group(1).strip() if disease_match else q
            cypher = (
                "MATCH (d) "
                "WHERE (d:Disease OR coalesce(d.type, d.label, '') = 'Disease') "
                "  AND (toLower(coalesce(d.mention, d.canonical_name, d.name, d.concept_name, "
                "d.raw_mention, d.provenance_span, d.canonical_id, d.id, '')) "
                "CONTAINS toLower($entity_name) "
                "   OR toLower($entity_name) CONTAINS toLower(coalesce(d.mention, "
                "d.canonical_name, d.name, d.concept_name, d.raw_mention, "
                "d.provenance_span, d.canonical_id, d.id, ''))) "
                "OPTIONAL MATCH (d)-[r:CONTRAINDICATED_WITH]-(dr) WHERE "
                "(dr:Drug OR coalesce(dr.type, dr.label, '') = 'Drug') "
                "RETURN d, r, dr"
            )
            return cypher, {"entity_name": disease_name}

        # 2. Symptoms of disease and related manifestations.
        if any(term in lowered for term in ("symptom", "symptoms", "signs", "manifestations")):
            disease_match = re.search(
                r"(?:associated\s+with|symptoms\s+(?:of|for|with)|"
                r"manifestations\s+of|signs\s+of)\s+"
                r"([a-zA-Z0-9\s\-]+?)(?:\?|$|\.|\,)",
                q,
                re.IGNORECASE,
            )
            disease_name = disease_match.group(1).strip() if disease_match else q
            cypher = (
                "MATCH (d) "
                "WHERE (d:Disease OR coalesce(d.type, d.label, '') = 'Disease') "
                "  AND (toLower(coalesce(d.mention, d.canonical_name, d.name, d.concept_name, "
                "d.raw_mention, d.provenance_span, d.canonical_id, d.id, '')) "
                "CONTAINS toLower($entity_name) "
                "   OR toLower($entity_name) CONTAINS toLower(coalesce(d.mention, "
                "d.canonical_name, d.name, d.concept_name, d.raw_mention, "
                "d.provenance_span, d.canonical_id, d.id, ''))) "
                "OPTIONAL MATCH (d)-[r:HAS_SYMPTOM]-(s) WHERE "
                "(s:Symptom OR coalesce(s.type, s.label, '') = 'Symptom') "
                "OPTIONAL MATCH (d)-[r1]-(intermediate)-[r2:HAS_SYMPTOM]-(s2) "
                "WHERE (s2:Symptom OR coalesce(s2.type, s2.label, '') = 'Symptom') "
                "RETURN d, r, s, r1, intermediate, r2, s2"
            )
            return cypher, {"entity_name": disease_name}

        # 3. Treatment/medication queries for a disease.
        if any(
            term in lowered
            for term in (
                "treatment",
                "treatments",
                "treated with",
                "medication",
                "drugs",
                "therapy",
            )
        ):
            disease_match = re.search(
                r"(?:for|treated\s+with|therapy\s+for)\s+([a-zA-Z0-9\s\-]+?)(?:\?|$|\.|\,)",
                q,
                re.IGNORECASE,
            )
            disease_name = disease_match.group(1).strip() if disease_match else q
            cypher = (
                "MATCH (d) "
                "WHERE (d:Disease OR coalesce(d.type, d.label, '') = 'Disease') "
                "  AND (toLower(coalesce(d.mention, d.canonical_name, d.name, d.concept_name, "
                "d.raw_mention, d.provenance_span, d.canonical_id, d.id, '')) "
                "CONTAINS toLower($entity_name) "
                "   OR toLower($entity_name) CONTAINS toLower(coalesce(d.mention, "
                "d.canonical_name, d.name, d.concept_name, d.raw_mention, "
                "d.provenance_span, d.canonical_id, d.id, ''))) "
                "OPTIONAL MATCH (d)-[r:TREATED_WITH|TREATS]-(dr) WHERE "
                "(dr:Drug OR coalesce(dr.type, dr.label, '') = 'Drug') "
                "OPTIONAL MATCH (d)-[r1]-(intermediate)-[r2:TAKES|TREATS|TREATED_WITH]-(dr2) "
                "WHERE (dr2:Drug OR coalesce(dr2.type, dr2.label, '') = 'Drug') "
                "RETURN d, r, dr, r1, intermediate, r2, dr2"
            )
            return cypher, {"entity_name": disease_name}

        # 4. Patient diagnosis queries.
        if "patient" in lowered or "patients" in lowered:
            disease_match = re.search(
                r"(?:diagnosed\s+with|having|with)\s+"
                r"([a-zA-Z0-9\s\-]+?)(?:\s+having|\s+with|\?|$|\.|\,)",
                q,
                re.IGNORECASE,
            )
            disease_name = disease_match.group(1).strip() if disease_match else q
            cypher = (
                "MATCH (p) WHERE (p:Patient OR coalesce(p.type, p.label, '') = 'Patient') "
                "MATCH (p)-[r:DIAGNOSED_WITH|HAS_DISEASE]-(d) "
                "WHERE (d:Disease OR coalesce(d.type, d.label, '') = 'Disease') "
                "  AND (toLower(coalesce(d.mention, d.canonical_name, d.name, d.concept_name, "
                "d.raw_mention, d.provenance_span, d.canonical_id, d.id, '')) "
                "CONTAINS toLower($entity_name) "
                "   OR toLower($entity_name) CONTAINS toLower(coalesce(d.mention, "
                "d.canonical_name, d.name, d.concept_name, d.raw_mention, "
                "d.provenance_span, d.canonical_id, d.id, ''))) "
                "RETURN p, r, d"
            )
            return cypher, {"entity_name": disease_name}

        # 5. Document queries: e.g. "Find documents mentioning Asthma"
        if "document" in lowered or "documents" in lowered or "mentioning" in lowered:
            entity_match = re.search(
                r"(?:mentioning|mention|about)\s+([a-zA-Z0-9\s\-]+?)(?:\?|$|\.|\,)",
                q,
                re.IGNORECASE,
            )
            entity_name = entity_match.group(1).strip() if entity_match else q
            cypher = (
                "MATCH (doc:Document)-[r:MENTIONS]-(e) "
                "WHERE (toLower(coalesce(e.mention, e.canonical_name, e.name, e.concept_name, "
                "e.raw_mention, e.provenance_span, e.canonical_id, e.id, '')) "
                "CONTAINS toLower($entity_name) "
                "   OR toLower($entity_name) CONTAINS toLower(coalesce(e.mention, "
                "e.canonical_name, e.name, e.concept_name, e.raw_mention, "
                "e.provenance_span, e.canonical_id, e.id, ''))) "
                "RETURN doc, r, e"
            )
            return cypher, {"entity_name": entity_name}

        # 6. Overview and informational queries.
        tell_match = re.search(
            r"(?:tell\s+me\s+about|information\s+(?:on|about)|describe|"
            r"overview\s+of|details\s+(?:on|about)|what\s+is|show\s+me|"
            r"show|find)\s+([a-zA-Z0-9\s\-]+?)(?:\?|$|\.|\,)",
            q,
            re.IGNORECASE,
        )
        if tell_match:
            entity_name = tell_match.group(1).strip()
            if entity_name:
                cypher = (
                    "MATCH (e) "
                    "WHERE (toLower(coalesce(e.mention, e.canonical_name, e.name, e.concept_name, "
                    "e.raw_mention, e.provenance_span, e.canonical_id, e.id, '')) "
                    "CONTAINS toLower($entity_name) "
                    "   OR toLower($entity_name) CONTAINS toLower(coalesce(e.mention, "
                    "e.canonical_name, e.name, e.concept_name, e.raw_mention, "
                    "e.provenance_span, e.canonical_id, e.id, ''))) "
                    "OPTIONAL MATCH (e)-[r]-(target) "
                    "RETURN e, r, target"
                )
                return cypher, {"entity_name": entity_name}

        # 7. Fallback generic entity graph search:
        # Extract last capitalized or alphanumeric concept from question
        words = [
            w
            for w in re.findall(r"[A-Za-z0-9\-]+", q)
            if len(w) > 2
            and w.lower()
            not in {
                "what",
                "which",
                "find",
                "show",
                "tell",
                "does",
                "have",
                "with",
                "from",
                "are",
                "the",
                "about",
                "for",
                "and",
                "graph",
                "database",
                "knowledge",
                "records",
                "system",
                "neo4j",
            }
        ]
        concept = " ".join(words[-2:]) if len(words) >= 2 else (words[0] if words else q)
        cypher = (
            "MATCH (e) "
            "WHERE (toLower(coalesce(e.mention, e.canonical_name, e.name, e.concept_name, "
            "e.raw_mention, e.provenance_span, e.canonical_id, e.id, '')) "
            "CONTAINS toLower($entity_name) "
            "   OR toLower($entity_name) CONTAINS toLower(coalesce(e.mention, "
            "e.canonical_name, e.name, e.concept_name, e.raw_mention, "
            "e.provenance_span, e.canonical_id, e.id, ''))) "
            "OPTIONAL MATCH (e)-[r]-(target) "
            "RETURN e, r, target"
        )
        return cypher, {"entity_name": concept}
