# R3-06 Robust Student Training Mixture Freeze

## Scope

This note freezes the canonical training mixture used by R3-06.

It does not mark R3-06 model training as complete.

## Identity

- mixture_id: `r3_robust_mixture_v1`
- schema_version: `1`
- seed: `42`
- record_count: `6352`
- source_split: `train`

## Frozen Input Sources

### R3-03 Hard Dataset

- dataset: `r3_hard_dataset_v1`
- split: `train`
- SHA-256: `615863cf16cbcb66e3c33a8277f687db975998353737fb478aab620f4885cc6a`

### R3-04 OOD Dataset

- dataset: `r3_ood_evaluation_v1`
- split: `train`
- SHA-256: `39b2be5f50b04c76eec465eb72006158b520e12eeb2de02594a92d35e7bf4264`

### Frozen Retrieval Index

- SHA-256: `cb48203601790b8d5a9541d741c5ae54b37db8b03f5414e6c2b465ad37f14dfe`

## Mixture Configuration

- config SHA-256: `a098ec006122d7759791421337f2454d0a0ca49611935065577d58117e1ca9fe`
- ordered sample ID SHA-256: `bf097af8a4d0693fa72203b40d925d2e63d8722b7922289b104128a12a88f85e`

Requested family ratios:

- base_clean: `0.25`
- hard_noisy: `0.25`
- lexical_ood: `0.20`
- domain_shift: `0.30`

## Canonical Family Counts

- base_clean: `1588`
- hard_noisy: `1588`
- lexical_ood: `1270`
- domain_shift: `1906`
- total: `6352`

Realized ratios:

- base_clean: `0.25`
- hard_noisy: `0.25`
- lexical_ood: `0.19993702770780855`
- domain_shift: `0.3000629722921914`

The small deviation from the requested 20/30 split is caused only by deterministic integer allocation.

## Difficulty Distribution

- clean: `1588`
- abbreviation: `70`
- conflicting_information: `70`
- historical_context: `69`
- implicit_relation: `174`
- irrelevant_context: `174`
- long_context: `174`
- multi_disease: `174`
- multi_symptom: `174`
- negation: `174`
- paraphrased: `174`
- typo: `92`
- uncertainty: `69`

## OOD Distribution

- lexical_ood: `1270`
- clinical_note: `382`
- formal_medical_statement: `381`
- patient_narrative: `381`
- telegraphic_note: `381`
- triage_note: `381`

## Data Integrity

- Gold GraphIR valid: `6352/6352`
- ontology valid: `6352/6352`
- duplicate sample IDs: `0`
- prohibited duplicate source lineage: `0`
- missing text: `0`
- missing Gold GraphIR: `0`
- ontology-invalid records: `0`
- model-visible metadata leakage: `0`
- split violations: `0`
- validation contamination: `0`
- test contamination: `0`
- ratio violations: `0`
- build audit: `PASS`
- independent audit: `PASS`

## Retrieval Coverage Policy

The frozen index vocabulary remains unchanged.

Known R3 ontology symbols outside the frozen retrieval index are preserved in Gold GraphIR and handled by explicit coverage metadata rather than by rebuilding the index.

The missing-context policy is:

`preserve_gold_with_available_index_schema`

## Canonical Artifact SHA-256

- `train.jsonl`: `b6ec9ba07122bca7040dddb10c7498bcc607ab21282069fa67594fb2b086a16a`
- `train_manifest.json`: `1e3b3120406d3fcca6b01b0e5c89f179ec3be353aaf7deefa39c2d340566e85b`
- `train_audit.json`: `364f4adef6f649aed203d589275dead70991500f1574a5ce46053603c9ccbc5b`

## Deterministic Rebuild

The canonical mixture was rebuilt independently under `/tmp/r3_robust_mixture_repro`.

All three canonical artifacts matched byte-for-byte:

- `train.jsonl`: PASS
- `train_manifest.json`: PASS
- `train_audit.json`: PASS
- mismatches: `0`

`R3-06 ROBUST MIXTURE DETERMINISTIC REBUILD: PASS`

## Training Interpretation

R3-06 does not perform a new Teacher inference or Knowledge Distillation pass.

The frozen R2 KD Students provide the parent initialization. R3-06 performs controlled robust continuation using validated Gold GraphIR.

Required continuations:

- R2 text-only KD Student -> R3 robust text-only continuation
- R2 ontology-aware KD Student -> R3 robust ontology-aware continuation

Both continuations use this exact frozen mixture.

## Test Sealing

The final test split remains sealed.

No validation or test records are part of this training mixture.

## Freeze Status

The canonical R3-06 robust training mixture is frozen.

Changes to input identities, sampling policy, family ratios, Gold-target formatting, ordering, retrieval identity, or audit rules require a new mixture version.
