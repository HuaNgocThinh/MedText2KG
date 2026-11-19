"""Conservative lexical GraphRAG diagnostics, not a clinical semantic judge."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TriadMetricResult:
    context_precision: float
    faithfulness: float
    answer_relevance: float
    triad_score: float
    grounded_claims: list[str] = field(default_factory=list)
    hallucinated_claims: list[str] = field(default_factory=list)
    evidence_triplets: list[dict[str, str]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


class ClinicalRAGTriadEvaluator:
    NEGATION_TERMS = {"no", "not", "without", "absent", "denies", "none", "neither", "never"}
    STOP_WORDS = {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "and",
        "or",
        "but",
        "if",
        "because",
        "as",
        "what",
        "which",
        "this",
        "that",
        "these",
        "those",
        "then",
        "so",
        "than",
        "too",
        "very",
        "can",
        "will",
        "just",
        "should",
        "now",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "out",
        "off",
        "over",
        "under",
        "again",
        "further",
        "patient",
        "patients",
        "disease",
        "condition",
        "clinical",
        "symptom",
        "symptoms",
    }
    REQUEST_WORDS = {"tell", "show", "find", "list", "describe", "give", "who", "how"}
    RELATION_PHRASES = {
        "HAS_DISEASE": "diagnosed with",
        "HAS_SYMPTOM": "presents with",
        "TAKES": "takes",
        "TREATS": "treats",
        "TREATED_WITH": "treated with",
        "MENTIONS": "mentions",
    }
    PREDICATE_PATTERNS = {
        "HAS_DISEASE": r"\b(?:has|diagnosed with|suffers from)\b",
        "HAS_SYMPTOM": r"\b(?:has|presents with|exhibits|symptoms include)\b",
        "TAKES": r"\b(?:takes|taking|prescribed|receives)\b",
        "TREATS": r"\b(?:treats|treated with|treatment for)\b",
        "TREATED_WITH": r"\b(?:treated with|treatment for)\b",
    }

    def evaluate(
        self,
        query: str,
        retrieved_nodes: list[dict[str, Any]],
        retrieved_edges: list[dict[str, Any]],
        generated_answer: str,
        ground_truth_triplets: list[list[str]] | None = None,
    ) -> TriadMetricResult:
        evidence = self._extract_evidence_triplets(retrieved_nodes, retrieved_edges)
        context = self.evaluate_context_precision(query, evidence, ground_truth_triplets)
        faithfulness, grounded, hallucinated = self.evaluate_faithfulness(
            generated_answer, evidence
        )
        relevance = self.evaluate_answer_relevance(query, generated_answer)
        return TriadMetricResult(
            context_precision=round(context, 4),
            faithfulness=round(faithfulness, 4),
            answer_relevance=round(relevance, 4),
            triad_score=round(0.5 * faithfulness + 0.25 * context + 0.25 * relevance, 4),
            grounded_claims=grounded,
            hallucinated_claims=hallucinated,
            evidence_triplets=evidence,
            details={
                "total_claims": len(grounded) + len(hallucinated),
                "grounded_count": len(grounded),
                "hallucinated_count": len(hallucinated),
                "evidence_count": len(evidence),
                "method": "conservative_lexical",
                "weights": {
                    "faithfulness": 0.5,
                    "context_precision": 0.25,
                    "answer_relevance": 0.25,
                },
            },
        )

    def _extract_evidence_triplets(
        self, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        names = {
            str(node.get("id", "")): str(
                node.get("name")
                or node.get("mention")
                or node.get("canonical_concept")
                or node.get("label")
                or node.get("id", "")
            )
            for node in nodes
        }
        triplets = []
        seen = set()
        for edge in edges:
            source = str(edge.get("source", ""))
            target = str(edge.get("target", ""))
            predicate = str(
                edge.get("relation_type") or edge.get("type") or edge.get("label") or ""
            )
            item = (
                names.get(source, "").strip(),
                predicate.strip(),
                names.get(target, "").strip(),
            )
            if all(item) and item not in seen:
                seen.add(item)
                triplets.append(dict(zip(("subject", "predicate", "object"), item, strict=True)))
        return triplets

    @classmethod
    def _terms(cls, text: str) -> set[str]:
        return set(re.findall(r"\b\w{3,}\b", text.casefold())) - cls.STOP_WORDS

    @staticmethod
    def _contains(text: str, concept: str) -> bool:
        return bool(concept and re.search(r"(?<!\w)" + re.escape(concept) + r"(?!\w)", text))

    def evaluate_context_precision(
        self,
        query: str,
        evidence_triplets: list[dict[str, str]],
        ground_truth_triplets: list[list[str]] | None = None,
    ) -> float:
        if not evidence_triplets:
            return 0.0
        if ground_truth_triplets is not None:
            references = {
                tuple(str(value).strip().casefold() for value in item)
                for item in ground_truth_triplets
                if len(item) == 3
            }
            relevant = sum(
                tuple(t[key].strip().casefold() for key in ("subject", "predicate", "object"))
                in references
                for t in evidence_triplets
            )
        else:
            terms = self._terms(query)
            relevant = sum(
                bool(terms & self._terms(" ".join(t.values()))) for t in evidence_triplets
            )
        return round(relevant / len(evidence_triplets), 4)

    def evaluate_faithfulness(
        self, answer: str, evidence_triplets: list[dict[str, str]]
    ) -> tuple[float, list[str], list[str]]:
        claims = [claim.strip() for claim in re.split(r"[.!?\n;]+", answer) if claim.strip()]
        grounded, hallucinated = [], []
        for claim in claims:
            lower = claim.casefold()
            negative = bool(set(re.findall(r"\b\w+\b", lower)) & self.NEGATION_TERMS)
            supported = False
            for triple in evidence_triplets:
                subject, obj = triple["subject"].casefold(), triple["object"].casefold()
                predicate = triple["predicate"].upper()
                if not self._contains(lower, subject) or not self._contains(lower, obj):
                    continue
                if negative != predicate.startswith("NEGATED_"):
                    continue
                pattern = self.PREDICATE_PATTERNS.get(predicate.removeprefix("NEGATED_"))
                if not self._contains(lower, predicate.casefold()) and not (
                    pattern and re.search(pattern, lower)
                ):
                    continue
                numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", lower))
                if numbers - set(re.findall(r"\b\d+(?:\.\d+)?\b", " ".join(triple.values()))):
                    continue
                if re.search(
                    r"\b(?:causes|cures|prevents|fatal|always|guaranteed)\b", lower
                ) and not (self._contains(lower, predicate.casefold())):
                    continue
                remaining = (
                    lower.replace(subject, "").replace(obj, "").replace(predicate.casefold(), "")
                )
                if pattern:
                    remaining = re.sub(pattern, "", remaining)
                if self._terms(remaining) - self.NEGATION_TERMS:
                    continue
                supported = True
                break
            (grounded if supported else hallucinated).append(claim)
        total = len(grounded) + len(hallucinated)
        return round(len(grounded) / total, 4) if total else 0.0, grounded, hallucinated

    @staticmethod
    def _stem(term: str) -> str:
        for suffix in ("ing", "ed", "es", "s"):
            if term.endswith(suffix) and len(term) - len(suffix) >= 4:
                return term[: -len(suffix)]
        return term

    def _verbalize_relations(self, text: str) -> str:
        relations = "|".join(sorted(self.RELATION_PHRASES, key=len, reverse=True))
        return re.sub(
            rf"\b({relations})\b", lambda m: f" {self.RELATION_PHRASES[m.group(1)]} ", text
        )

    def evaluate_answer_relevance(self, query: str, answer: str) -> float:
        terms = {self._stem(term) for term in self._terms(query) - self.REQUEST_WORDS}
        if not terms or not answer.strip():
            return 0.0
        answer_terms = {self._stem(term) for term in self._terms(self._verbalize_relations(answer))}
        return round(len(terms & answer_terms) / len(terms), 4)
