# R3 Hard Benchmark Design

## 1. Motivation

The frozen Release 2 evaluation reported 100% semantic exact match for models A, B,
and C. That result establishes performance on the frozen R2 test protocol, but the
uniform score also shows a ceiling effect: the benchmark cannot distinguish their
robustness under harder inputs. It does not establish that the three models are
universally equivalent. Release 3 therefore introduces controlled surface, context,
clinical-semantic, complexity, and terminology challenges while retaining deterministic
evaluation contracts.

## 2. Objectives

R3-01 defines a versioned difficulty taxonomy, immutable sample metadata, deterministic
composition checks, split-level leakage safeguards, and a sealed-test policy. These
contracts are the foundation for later dataset construction and evaluation. They do not
generate benchmark samples or decide clinical Gold.

## 3. Benchmark Identity

| Field | Frozen value |
| --- | --- |
| `benchmark_id` | `r3_hard_benchmark_v1` |
| `schema_version` | `1` |
| Difficulty taxonomy | `r3_difficulty_v1` |
| Deterministic seed | `42` |

The typed loader rejects a configuration that changes any of these values, omits a
required tag, or changes canonical tag order.

## 4. Difficulty Taxonomy

| Tag | Group | Description | Semantic-preserving? | Example pattern |
| --- | --- | --- | --- | --- |
| `clean` | baseline | Unperturbed in-domain example | Yes | The patient has hypertension. |
| `paraphrased` | surface form | Equivalent wording with a new surface form | Yes | Hypertension was documented for the patient. |
| `typo` | surface form | Character-level noise in a mention | Yes | The patient reports a headeche. |
| `abbreviation` | surface form | A concept appears as an abbreviation | Yes | The patient has HTN. |
| `negation` | clinical semantics | A statement explicitly denies a fact | No | The patient denies chest pain. |
| `uncertainty` | clinical semantics | A statement is suspected or hedged | No | Pneumonia is suspected but not confirmed. |
| `irrelevant_context` | context | Unrelated context surrounds unchanged facts | Yes | Scheduling text precedes an explicit diagnosis. |
| `long_context` | context | Facts occur in a substantially longer note | Yes | One explicit diagnosis appears in a long narrative. |
| `multi_symptom` | complexity | Multiple symptom facts are explicit | No | The patient reports cough, fever, and fatigue. |
| `multi_disease` | complexity | Multiple disease facts are explicit | No | The patient has hypertension and influenza. |
| `historical_context` | clinical semantics | Past conditions must be separated from current facts | No | The patient had pneumonia five years ago. |
| `conflicting_information` | clinical semantics | Explicit statements are in tension | No | Fever is recorded and later denied. |
| `implicit_relation` | clinical semantics | A relation is indirect but text-supported | No | Amlodipine was prescribed for hypertension. |
| `ood_terminology` | distribution shift | Unfamiliar wording maps to an existing in-scope concept | Yes | An unfamiliar synonym denotes an existing ontology concept. |

The taxonomy describes difficulty only. It does not authorize inventing medical facts or
extending the ontology. `multi_symptom` and `multi_disease` are conservatively classified
as meaning-altering because their additional explicit facts require newly adjudicated
Gold.

## 5. Meaning-Preserving vs Meaning-Altering Cases

Meaning-preserving transformations include paraphrasing, unambiguous typos,
abbreviations, irrelevant or longer context, and sentence reordering when all supported
facts retain the same meaning. These cases may inherit parent Gold only after the
preservation condition has been checked.

Negation, uncertainty, historical context, conflicting information, implicit relations,
and added multi-fact complexity can change which entities, relations, properties, or
temporal qualifiers are correct. Every meaning-altering case requires its own correct
Gold GraphIR and must never blindly inherit the parent sample Gold GraphIR. The metadata
validator requires `semantic_preservation: altered` whenever any selected tag is
meaning-altering.

## 6. Sample Metadata Contract

`BenchmarkSampleMetadata` records the benchmark identity, canonical difficulty tags,
source and parent IDs, the primary perturbation type, a perturbation seed, typed
provenance, and the semantic-preservation classification. Unknown fields fail closed.
In particular, the metadata schema has no fields for Gold GraphIR, hidden diagnosis,
Teacher output or metadata, semantic diffs, treatment plans, evaluation labels, split
internals, or retrieval metadata.

Metadata and model input use separate types. `BenchmarkModelInput` accepts only clinical
`text`, and its constructor does not accept benchmark metadata. Prompt builders therefore
cannot render metadata automatically; an explicit future data-layer decision would be
required to change this boundary.

## 7. Difficulty Composition Rules

Tags are unique and serialized in canonical taxonomy order. Duplicate and unknown tags
are rejected rather than silently repaired. `clean` must be the only tag on a clean
sample. Combinations such as `typo + abbreviation`,
`long_context + irrelevant_context`, `multi_symptom + negation`, and
`historical_context + multi_disease` are valid when their semantic classification is
correct. If any component is meaning-altering, the composed profile is `altered`.

These rules validate metadata composition. They do not attempt clinical reasoning.

## 8. Split Policy

Train, validation, and test assignment must occur at the semantic-group level. All
variants of a canonical or parent sample stay in one split. Exact text and semantic
template fingerprints cannot cross splits. Trivial paraphrases must share a semantic
group or template identifier before assignment, so they remain isolated together.
R3-01 intentionally defines no final split counts.

## 9. Leakage Prevention

The deterministic split validator rejects cross-split reuse of exact-text SHA-256 values,
semantic group IDs, semantic template IDs, and source/parent lineage IDs. It also rejects
duplicate sample IDs. Hashing operates on explicitly supplied synthetic or future sample
text and never scans datasets.

Model-visible input excludes Gold GraphIR, hidden metadata, Teacher targets, evaluation
state, treatment plans, and retrieval metadata. The contract prohibits test-derived model
selection, hyperparameter tuning, prompt changes, output repair, and retraining. Expensive
embedding-based leakage detection is outside R3-01; future generators must assign stable
semantic group and template IDs to paraphrase families.

## 10. Test Sealing Policy

The R3 test split remains sealed until final evaluation. Inspection before final
evaluation is forbidden. Test observations cannot drive model selection, hyperparameter
tuning, prompt modification, output repair, or retraining. R3-01 tests use only small
synthetic records and do not open, read, or hash the real sealed test split.

## 11. Reproducibility

The benchmark identity, schema version, taxonomy version, and seed are frozen in code and
YAML. Pydantic models are immutable and reject extra fields. Tag order follows the single
canonical taxonomy order, JSON round trips preserve that order, and text fingerprints use
SHA-256 over exact UTF-8 bytes. The configuration contains policies rather than premature
dataset counts.

## 12. Planned Release 3 Pipeline

```text
R3-01 Hard Benchmark Design
→ R3-02 Extended Ontology & Gold GraphIR
→ R3-03 Hard / Noisy / Adversarial Dataset
→ R3-04 OOD & Domain-Shift Evaluation
→ R3-05 Retrieval Robustness & Ontology Ablation
→ R3-06 Robust Student Training / KD Extension
→ R3-07 Error Analysis & Failure Taxonomy
→ R3-08 Final Evaluation & Release Report
```

Each stage must consume the prior stage's frozen, versioned contracts. Later stages must
not weaken the split or test-sealing policies defined here.

## 13. Non-Goals

R3-01 does not generate the final R3 dataset, extend the ontology implementation, create
OOD test data, run Teacher generation, train Student models, run inference, unseal the
test split, perform final evaluation, or modify frozen R2 artifacts or behavior.
