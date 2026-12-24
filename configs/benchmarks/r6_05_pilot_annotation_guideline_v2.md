# R6-05 Synthetic Pilot Annotation Guideline v2

**Status:** Approved for preparation; annotation population and human Gold are not yet created.  
**Protocol:** r6_05_pilot_protocol_v3  
**Scope:** Fresh synthetic development/pilot material under R3 ontology v3.0.0.  
**No real patient information is permitted.**

## 1. Blind independent review

Each initial annotator receives only the synthetic source document, its document ID and checksum, the blank annotation form, and this guideline version. Hide condition labels, retrieved context, candidate references, model predictions, and other annotators' submissions.

Two annotators complete the form independently. Preserve both original submissions. A separate adjudicator resolves disagreements only after both submissions are complete and records a pseudonymous reviewer ID, timestamp, guideline version, decision (accept, modify, or reject), and rationale. AI review or self-review does not count as human annotation or adjudication.

Record reviewer qualifications and training accurately. Do not claim specialist or expert validation unless the reviewers' qualifications support that claim.

## 2. Source text and evidence

Annotate the exact Unicode source string. Entity and relation spans use zero-based, half-open Unicode code-point offsets [start, end). The recorded evidence must equal the exact substring at those offsets. Do not normalize, rewrite, or repair the text before recording offsets.

Every scored entity and relation needs an evidence span. Do not add facts from medical knowledge. Mark ambiguous, unsupported, or insufficient-evidence cases explicitly; do not guess. Absence is a negative only when the approved annotation scope is exhaustive for that category.

## 3. Concept mapping is deferred

R6-05 does not ask annotators to normalize entity mentions to terminology concepts. For each annotated entity, set:

```json
"concept_mapping": {
  "status": "not_assessed",
  "concept_id": null,
  "ontology_id": null,
  "ontology_version": null,
  "provenance": null
}
```

`not_assessed` means concept mapping was not performed within R6-05. It does not mean that no suitable concept exists. Do not guess a concept, search for a concept ID, or use `no_mapping` to mean that mapping was not assessed. Concept-mapping accuracy is not an R6-05 outcome.

## 4. Allowed entities

Use only:

- Patient
- Disease
- Drug
- Symptom
- Test

Represent a fictional Patient only when the document explicitly identifies the scenario patient. Do not infer patient identity from an author, pronoun, or annotator assumption. Do not force procedures, devices, genes, or broad therapy concepts into an unsupported entity type.

## 5. Allowed directed relations

Record only text-supported edges with the specified direction:

| Relation | Source → target |
| --- | --- |
| HAS_DISEASE | Patient → Disease |
| HAS_SYMPTOM | Patient → Symptom |
| TAKES | Patient → Drug |
| TREATS | Drug → Disease |
| UNDERWENT_TEST | Patient → Test |
| INDICATES | Test → Disease |

Do not reverse endpoints. A medicine mention alone does not prove TAKES or TREATS; a test mention alone does not prove UNDERWENT_TEST or INDICATES; a symptom does not prove a disease. Family history is not a fact about the fictional patient unless the source explicitly makes that relation.

## 6. Negation and context

Record negation only when explicit. Keep negative, uncertain, historical, and current statements distinct. Preserve temporal wording without converting vague text into a date. Use context fields only when the source supports them; use the contract's unknown/unavailable state where appropriate. Do not treat missing evidence as a negative assertion.

## 7. Adjudication and Gold eligibility

Keep initial annotations separate from adjudicated output. Only a fresh, non-fixture source unit with two complete independent annotations, evidence-linked decisions, and separate adjudication may be considered for Gold eligibility. It must also pass the Gold contract and full-schema validation.

The 20 R6-02 development fixtures and their machine-generated candidate references remain ineligible for scientific scoring, even if someone annotates them. No human-reviewed or adjudicated Gold is claimed by this guideline. R6-05 material must use fresh scenario families and pass the approved leakage audit before annotation begins.
