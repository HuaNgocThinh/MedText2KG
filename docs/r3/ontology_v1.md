# R3 Ontology v1

## Motivation

The R2 ontology covers patients, diseases, drugs, symptoms, and four relations. That
scope supported the frozen R2 evaluation, but it cannot test extraction of diagnostic
tests or explicit test-to-disease evidence. R3 adds the smallest new schema needed for
those robustness and generalization cases while retaining every R2 type and endpoint.
The extension does not imply that R2 models are invalid or that unstated clinical facts
may be inferred.

## Ontology Identity

| Field | Value |
| --- | --- |
| `ontology_id` | `r3_ontology_v1` |
| `schema_version` | `1` |
| Configuration | `configs/ontology/r3_ontology_v1.yaml` |

R3 is selected explicitly with `load_r3_ontology()`. The existing `load_ontology()`
continues to load `configs/ontology.yaml` as the R2-compatible default. A missing or
invalid R3 file raises `R3OntologyLoadError`; it never falls back to R2.

## Entity Types

| Entity type | Description | Status |
| --- | --- | --- |
| `Patient` | Patient whose text-supported facts are represented | R2 preserved |
| `Disease` | Explicit disease or diagnosis mention | R2 preserved |
| `Drug` | Explicit medication or drug mention | R2 preserved |
| `Symptom` | Explicit symptom or clinical finding | R2 preserved |
| `Test` | Explicit diagnostic or clinical test | Added in R3 |

Entity names are stable identifiers. Arbitrary entity types are forbidden. `Procedure`
and `AnatomicalSite` are deferred because the current deterministic ontology represents
one endpoint signature per relation name; adding `Procedure TREATS Disease` alongside
`Drug TREATS Disease` would require a separately designed relation-overloading contract.

## Relation Types

| Relation | Source | Target | Description |
| --- | --- | --- | --- |
| `HAS_DISEASE` | `Patient` | `Disease` | Patient has the explicitly stated disease |
| `HAS_SYMPTOM` | `Patient` | `Symptom` | Patient has the explicitly stated symptom |
| `TAKES` | `Patient` | `Drug` | Patient explicitly takes the drug |
| `TREATS` | `Drug` | `Disease` | Text explicitly links the drug to treatment |
| `UNDERWENT_TEST` | `Patient` | `Test` | Patient explicitly underwent the test |
| `INDICATES` | `Test` | `Disease` | Text explicitly states that the test indicates the disease |

## Endpoint Constraints

Relations are directed and accept exactly the source and target types in the table.
`OntologyValidator` checks graph-local entity references, relation names, source domains,
target ranges, properties, and duplicate entity IDs deterministically. For example,
`Patient INDICATES Disease` fails because `INDICATES` requires a `Test` source. Unknown
entities and relations fail closed, and validation errors include expected and actual
endpoint types where available.

## Gold GraphIR Rules

Gold GraphIR contains only entities and relations supported by the input text. General
medical knowledge is not evidence. In particular:

- Do not infer `TREATS` because a drug is commonly used for a disease.
- Do not infer `INDICATES` from a test result unless the text explicitly links the test
  to the disease.
- Do not convert negated findings into positive facts.
- Do not convert a historical diagnosis into a current diagnosis.
- Do not convert a suspected or uncertain diagnosis into a confirmed diagnosis.
- Conflicting statements require case-specific Gold adjudication.
- Every meaning-altering R3-01 perturbation receives its own validated Gold GraphIR and
  never blindly inherits its parent's Gold.

These requirements are encoded in the typed `gold_graph_ir_policy` configuration. The
ontology validator enforces graph structure; future dataset construction remains
responsible for checking each Gold graph against its source text.

## Negation / Historical / Uncertainty Handling

A negated finding may be represented as a relation with `negated: true` when the
benchmark example intentionally tests negation. It must never be scored as the equivalent
positive relation. Explicit temporal wording may be preserved in GraphIR temporal
metadata, but a historical diagnosis is not automatically a current `HAS_DISEASE` fact.
When the schema cannot faithfully represent uncertainty, the uncertain diagnosis is
omitted from confirmed positive Gold rather than guessed. Conflicting text is escalated
to benchmark-specific adjudication rather than resolved by inheritance or heuristics.

## Examples

Valid text-supported patterns:

```text
"The patient has hypertension."
Patient -[HAS_DISEASE]-> Disease(Hypertension)

"The patient reports cough."
Patient -[HAS_SYMPTOM]-> Symptom(Cough)

"The patient takes amlodipine."
Patient -[TAKES]-> Drug(Amlodipine)

"Amlodipine treats hypertension."
Drug(Amlodipine) -[TREATS]-> Disease(Hypertension)

"The patient underwent a chest X-ray."
Patient -[UNDERWENT_TEST]-> Test(Chest X-ray)

"The chest X-ray indicates pneumonia."
Test(Chest X-ray) -[INDICATES]-> Disease(Pneumonia)
```

Invalid endpoint direction:

```text
Disease -[HAS_SYMPTOM]-> Patient
```

Negated finding:

```text
"The patient denies cough."
Patient -[HAS_SYMPTOM {negated: true}]-> Symptom(Cough)
```

This is negation metadata, not a positive cough fact.

Historical diagnosis:

```text
"The patient had pneumonia five years ago."
```

Do not create an unqualified current `Patient HAS_DISEASE Pneumonia` relation. Any Gold
relation must retain the explicit historical temporal context under benchmark rules.

Uncertain diagnosis:

```text
"Pneumonia is suspected but not confirmed."
```

Do not create a confirmed positive `HAS_DISEASE` relation.

## Backward Compatibility

All four R2 entities and all four R2 relations retain their original names, endpoint
directions, and property contracts in R3. The R2 YAML, default loader, validator behavior,
prompt builders, inference paths, training configuration, evaluation protocol, and frozen
hashes are unchanged. Callers opt into R3 by passing `load_r3_ontology()` to the existing
`OntologyValidator`.

## Non-Goals

R3-02 does not create the final R3 dataset, add arbitrary ontology semantics, run Teacher
generation, train models, run inference, unseal the final test split, or perform final
evaluation. It does not modify frozen R2 artifacts.
