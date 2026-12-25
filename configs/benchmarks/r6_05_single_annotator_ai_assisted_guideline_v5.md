# R6-05C Single-Annotator AI-Assisted Pilot Guideline v5

**Status:** Approved for the synthetic annotation pilot; no submission or annotation has been recorded.  
**Protocol:** `r6_05_single_annotator_ai_assisted_protocol_v6`  
**Annotator ID:** `HuaNgocThinh` (`self_declared`; identity is not cryptographically authenticated).  
**Scope:** Existing 104 synthetic source documents only; descriptive pilot under R3 ontology v3.0.0.  
**No real patient information is permitted.**

## 1. Pilot scope and roles

One human annotator owns every final document, entity, relation, evidence, and proposal decision. AI may suggest entities, directed relations, and evidence. AI output is never automatically accepted and AI is not a second annotator, adjudicator, or human reviewer.

This pilot applies only to the 104 source documents in artifact v7. Do not add, rewrite, normalize, or replace source documents. Keep the 52 scenario-family and 52 authoring-template lineage fields internal; do not copy them into annotation packets or submissions.

Use the stable annotator ID `HuaNgocThinh`. Record `self_attested: true`, `attested_at`, and `attestation_type: "self_declared"` only when the human has reviewed and signed the final record. This self-declared ID and attestation do not authenticate identity cryptographically and are not a digital signature.

## 2. AI proposal assistance

AI proposal assistance is permitted for the synthetic source text using the approved prompt template v2 and the supplied renderer. The request may contain only the exact source text, R3 ontology v3.0.0, this guideline, and the bound prompt template.

Never provide Teacher or Student predictions, candidate references or graphs, retrieved context, condition labels, evaluation output, evaluator results, API credentials, or provider transport headers to the AI. The renderer does not take these as inputs. Do not use AI output without a human decision for each proposal.

Preserve the exact UTF-8 request bytes and AI response bytes in the external submission as base64. Intake code computes SHA-256 from those saved bytes. Retain each proposal payload and its intake-computed R6-05B canonical JSON v1 checksum. Do not ask the AI to produce a checksum or a human decision. Use the literal `unknown` for AI tool, model, or version metadata that is not known.

For every proposal, the human records one decision:

- `accept`: the referenced final annotation must match the normalized proposal payload.
- `edit`: the referenced final annotation must exist and differ from the proposal payload.
- `reject`: no final annotation ID may be referenced.

The human may inspect and change any proposal. Keep the final annotation separate from the raw proposal payload so the decision and edits remain traceable.

## 3. Human annotation and evidence

Annotate the exact Unicode source string. Entity and evidence spans use zero-based, half-open Unicode code-point offsets `[start, end)`. Evidence text must equal the source substring at those offsets. Do not normalize, rewrite, or repair text before calculating offsets.

Every entity and relation needs exact source evidence. Do not infer diagnoses, invent entities or relations, or add facts from medical knowledge. Keep patient facts distinct from family history. Preserve explicit negation and temporal context.

Use only Patient, Disease, Drug, Symptom, and Test, plus these directed relations:

| Relation | Source → target |
| --- | --- |
| HAS_DISEASE | Patient → Disease |
| HAS_SYMPTOM | Patient → Symptom |
| TAKES | Patient → Drug |
| TREATS | Drug → Disease |
| UNDERWENT_TEST | Patient → Test |
| INDICATES | Test → Disease |

Do not reverse endpoints. A medicine mention alone does not establish TAKES or TREATS. A test mention alone does not establish UNDERWENT_TEST or INDICATES. A symptom does not establish a disease.

## 4. Concept mapping and eligibility

Concept mapping is deferred. Every entity uses `status: "not_assessed"` with `concept_id`, `ontology_id`, `ontology_version`, and mapping provenance set to null. Do not search for, infer, or guess a concept ID. This status does not assert that no matching concept exists.

Do not mark records adjudicated or eligible Gold. Gold contract v1/v2 and R5 scoring/authorization are unchanged. This pilot does not establish independent double annotation, adjudication, inter-annotator agreement, expert validation, AI quality, or clinical population generalizability.

## 5. Model and R7 limits

This protocol opens only human annotation and AI proposal assistance for the existing synthetic texts. Project Teacher/Student inference, training, GPU execution, calibration, ablation, evaluator replay, and R7 access remain prohibited. R7 remains sealed.

Describe any resulting reference only as a **synthetic-only, descriptive, single-annotator AI-assisted human-reviewed reference**.
