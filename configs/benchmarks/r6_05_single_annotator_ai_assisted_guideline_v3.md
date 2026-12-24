# R6-05B Single-Annotator AI-Assisted Guideline v3

**Status:** Approved workflow version; no annotator has been assigned and no annotation has been created.
**Protocol:** `r6_05_single_annotator_ai_assisted_protocol_v4`
**Scope:** Synthetic-only, descriptive pilot under R3 ontology v3.0.0.
**No real patient information is permitted.**

## 1. Roles and limits

One human annotator is responsible for every document-level decision and for signing off on every document, entity, relation, and evidence item. AI may propose annotation content to help that person. AI output is never accepted automatically. The human must inspect the source and make the final decision.

This workflow does not provide independent double annotation, a separate adjudicator, inter-annotator agreement, expert validation, or eligible Gold. AI is not a second annotator, adjudicator, or human reviewer. Report any resulting reference only as a **synthetic-only, descriptive, single-annotator AI-assisted human-reviewed reference**. Do not generalize it to a clinical population.

## 2. Blinding and AI inputs

The human and any AI proposal tool may receive only the exact synthetic source document, R3 ontology v3.0.0, this guideline, the protocol, and the bound AI proposal prompt template. Never provide Teacher or Student predictions, candidate references, retrieved context, condition labels, or other model-generated evaluation outputs.

AI may propose entities, directed relations, and evidence spans from the supplied source. It must not infer unstated diagnoses, invent entities or relations, or add knowledge from outside the permitted inputs. The human must accept, edit, or reject every proposal and record that decision. A rejected proposal must not appear in the final annotation. Accepted or edited final items remain the human annotator's responsibility.

For each document, record the AI tool, model, and version. Use the literal value `unknown` for any value that is not known. Bind the exact prompt template with its SHA-256 checksum. Record a decision for each proposal using `accept`, `edit`, or `reject`, together with a proposal checksum and, when accepted or edited, the final annotation ID.

## 3. Human sign-off and provenance

Use the owner-assigned annotator ID; do not invent or prefill one. Preserve the submission's original bytes. For each document, record the human sign-off timestamp and exact source SHA-256. List every entity, relation, and evidence ID covered by that sign-off. Each final annotation's provenance must identify the human annotator, timestamp, and guideline version. Do not record AI as a human annotator or reviewer.

Gold contract v2 fields remain unchanged. Keep its review and adjudication fields unreviewed when no separate reviewer/adjudicator exists. Store this workflow's human sign-off and AI proposal decisions in the R6-specific submission envelope. Do not claim adjudication or Gold eligibility.

## 4. Source text, entities, and evidence

Annotate the exact Unicode source string. Entity and evidence spans use zero-based, half-open Unicode code-point offsets `[start, end)`. Evidence text must equal the exact substring at those offsets. Do not normalize, rewrite, or repair text before calculating offsets.

Every entity and relation needs exact source evidence. Do not add facts from medical knowledge. Mark ambiguous or insufficient evidence without guessing. Use only these entity types: Patient, Disease, Drug, Symptom, and Test.

## 5. Allowed directed relations

| Relation | Source → target |
| --- | --- |
| HAS_DISEASE | Patient → Disease |
| HAS_SYMPTOM | Patient → Symptom |
| TAKES | Patient → Drug |
| TREATS | Drug → Disease |
| UNDERWENT_TEST | Patient → Test |
| INDICATES | Test → Disease |

Do not reverse endpoints. A medicine mention alone does not establish TAKES or TREATS. A test mention alone does not establish UNDERWENT_TEST or INDICATES. A symptom does not establish a disease. Family history is not a fact about the fictional patient unless the source explicitly supports the relation.

## 6. Negation, context, and concept mapping

Record negation only when explicit. Keep negative, uncertain, historical, and current statements distinct. Preserve temporal wording without converting vague text into a date. Missing evidence is not a negative assertion.

Concept mapping is deferred. For every entity use:

```json
{
  "status": "not_assessed",
  "concept_id": null,
  "ontology_id": null,
  "ontology_version": null,
  "provenance": null
}
```

`not_assessed` means mapping was not performed; it does not mean that no matching concept exists. Do not search for, infer, or guess a concept ID. Concept-mapping accuracy is not an outcome.

## 7. Reporting and eligibility

Keep the source population synthetic-only and the pilot descriptive. This workflow does not establish independent annotations, adjudication, inter-annotator agreement, expert validation, or eligible Gold. Do not use this workflow's output to claim clinical-population generalizability or to change R5 scoring or authorization. R7 remains sealed.
