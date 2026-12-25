# R6-05B Single-Annotator AI-Assisted Guideline v4

**Status:** Approved workflow version; no annotator has been assigned and no annotation has been created.
**Protocol:** `r6_05_single_annotator_ai_assisted_protocol_v5`
**Scope:** Synthetic-only, descriptive pilot under R3 ontology v3.0.0.
**No real patient information is permitted.**

## 1. Roles and inputs

One human annotator owns every final document, entity, relation, and evidence decision. AI may propose annotations but never accepts or signs off on its own output. AI is not a second annotator, adjudicator, or human reviewer.

The request sent to AI must contain only the exact synthetic source, R3 ontology v3.0.0, this guideline, and the bound prompt template. The request must not contain Teacher or Student predictions, candidate references, retrieved context, condition labels, or evaluation output. Do not include provider headers, API keys, or transport credentials in provenance.

Use the supplied request renderer so the saved request bytes match the permitted prompt inputs. Preserve those exact UTF-8 request bytes and the exact UTF-8 AI response bytes in the single submission as base64. The intake computes SHA-256 from the bytes decoded from those saved fields. Do not ask the AI to produce any checksum.

## 2. Proposal payloads and decisions

The AI response is strict UTF-8 JSON with exactly one top-level field, `proposals`. Each proposal has `proposal_id`, `annotation_kind` (`entity`, `relation`, or `evidence`), and `proposal_payload`. The AI must not emit checksums or human decisions.

The submission stores each exact proposal payload and a checksum calculated by intake code using **R6-05B canonical JSON v1**:

```python
json.dumps(
    proposal_payload,
    ensure_ascii=False,
    sort_keys=True,
    separators=(",", ":"),
    allow_nan=False,
).encode("utf-8")
```

There is no trailing newline in these canonical bytes. The intake recalculates this checksum and confirms that proposal IDs, kinds, and payloads exactly match the raw response. A mismatch rejects the submission.

The human records exactly one decision for every proposal:

- `accept`: the referenced final annotation must match the normalized proposal payload.
- `edit`: the referenced final annotation must exist and differ from the proposed payload.
- `reject`: no final annotation ID may be referenced.

AI proposals do not carry human provenance. Final annotation records must identify the human annotator and remain non-adjudicated under Gold contract v2.

## 3. Human self-attestation

For each document, use the owner-assigned annotator ID and record `self_attested: true`, `attested_at`, and `attestation_type: "self_declared"`. Bind the attestation to the exact source checksum and list every final entity, relation, and evidence ID. Each final record retains human annotation provenance and guideline v4.

This is a self-declared attestation only. It does **not** authenticate identity cryptographically and is not a digital signature. No signature service is part of this workflow. Do not record a separate reviewer or adjudicator when none exists.

Record the AI tool, model, and version. Use the literal `unknown` when any value is not known. Never guess or invent provider metadata.

## 4. Source text and annotation

Annotate the exact Unicode source string. Entity and evidence spans use zero-based, half-open Unicode code-point offsets `[start, end)`. Evidence text must equal the exact source substring at those offsets. Do not normalize, rewrite, or repair text before calculating offsets.

Every entity and relation needs exact source evidence. Do not add facts from medical knowledge. Use only Patient, Disease, Drug, Symptom, and Test.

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

## 6. Context and concept mapping

Record negation only when explicit. Keep negative, uncertain, historical, and current statements distinct. Preserve temporal wording without converting vague text into a date. Missing evidence is not a negative assertion.

Concept mapping is deferred. Every entity uses `status: "not_assessed"` with `concept_id`, `ontology_id`, `ontology_version`, and mapping provenance set to null. This means mapping was not performed; it does not mean that no matching concept exists. Do not search for, infer, or guess a concept ID.

## 7. Reporting and eligibility

Describe any resulting reference only as **synthetic-only, descriptive, single-annotator AI-assisted human-reviewed reference**. This workflow does not establish independent double annotation, adjudication, inter-annotator agreement, expert validation, clinical population generalizability, AI quality, or eligible Gold. R5 scoring and authorization are unchanged. R7 remains sealed.
