# R6 Synthetic Annotation Guideline v1 — DRAFT

**Status:** Draft for owner review. Not approved for scientific annotation.
**Guideline version:** `r6_synthetic_annotation_guideline_v1_draft`.
**Dataset scope:** Synthetic-only development and future owner-approved R6 populations.
**Ontology:** `r3_ontology_v1` v3.0.0.
**No real patient data is permitted.** Synthetic patient identifiers refer only to fictional scenario identities.

## 1. Blind independent annotation

Each annotator receives only the source document, document/source checksum, blank annotation fields, and this guideline version. Do not expose scenario specifications, candidate references, expected graphs, Teacher/Student outputs, or other annotators' initial annotations. Each annotator submits independently under a pseudonymous reviewer ID. Do not invent names, qualifications, timestamps, or signatures. If a reviewer cannot support an annotation from the source, mark it unknown/unavailable or leave the relevant annotation absent according to the approved scope.

Candidate references are generated for pipeline demonstrations only. They are stored separately and must never be copied into an initial annotation. Synthetic fixtures remain ineligible for scientific scoring even if the annotation form is completed.

## 2. Source text and spans

Annotate the exact supplied Unicode source string. Offsets are zero-based, half-open Unicode code-point spans `[start, end)`. A mention and evidence string must equal the exact substring at its offsets. Do not normalize or repair source text before recording offsets. Record each distinct supported mention separately when required; do not merge spans or infer coreference beyond what is clear in the text.

## 3. Allowed entities

Use only `Patient`, `Disease`, `Drug`, `Symptom`, and `Test` from R3 v3.0.0. A Patient node is allowed only for the explicitly identified fictional scenario patient or an identity actually supplied by an authorized source. Never create a patient ID from a public article, pronoun, or annotator assumption. Do not force genes, procedures, devices, or broad “therapy” concepts into Drug or another type without an approved mapping rule.

## 4. Allowed directed relations

Use only these source→target pairs: `HAS_DISEASE` Patient→Disease; `HAS_SYMPTOM` Patient→Symptom; `TAKES` Patient→Drug; `TREATS` Drug→Disease; `UNDERWENT_TEST` Patient→Test; `INDICATES` Test→Disease. Record only text-supported relations. A medicine mention does not prove treatment; a test mention does not prove an indication; a symptom does not prove a disease; family history does not establish a patient relation. Do not reverse endpoints. Do not add a relationship from medical knowledge.

## 5. Negation, time, certainty, and experiencer

Record `negated` only when the text explicitly negates the finding/relation. Record supported temporal values without converting vague wording to dates. Preserve the distinction between negative, uncertain, historical, and current. Use the evaluation-only Gold context fields for assertion, negation, certainty, temporality, and experiencer when these are supported; use explicit unknown/unavailable states otherwise. Do not encode family conditions as the synthetic patient's diagnoses. A conflict remains disputed until an independent adjudicator resolves it.

## 6. Evidence, missing information, and unsupported content

Every scored entity and relation needs an exact evidence span in its source document. Do not create evidence by heuristic search or background knowledge. Absence of an annotation is negative only if the approved annotation scope is exhaustive for that category/pair. Keep unsupported concepts and unsupported relation candidates visible as out of scope; do not silently discard them or convert them to negatives. Candidate-reference or prediction failures do not change the Gold denominator.

## 7. Review and adjudication

Two independent initial annotations are compared only after both are submitted. Preserve both originals. Mark disagreements `DISPUTED`; an authorized adjudicator records a real pseudonymous reviewer ID, timestamp, guideline version, accept/modify/reject decision, and rationale reference. No AI-generated comparison or self-review counts as human review. Only an owner-approved annotation policy plus independent, complete, reviewed/adjudicated provenance can make a non-fixture record eligible Gold. Rejected, pending, disputed, unavailable, and fixture records are never eligible Gold.

This draft does not establish reviewer qualification, owner approval, annotation agreement, or scientific acceptance.
