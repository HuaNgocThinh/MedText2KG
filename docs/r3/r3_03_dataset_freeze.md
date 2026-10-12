# R3-03 Hard Dataset Freeze

## Dataset Identity

- dataset_id: `r3_hard_dataset_v1`
- benchmark_id: `r3_hard_benchmark_v1`
- ontology_id: `r3_ontology_v1`
- schema_version: `1`
- seed: `42`

## Canonical Record Counts

- Train records: `16231`
- Validation records: `2168`

## Gold GraphIR Validity

- Train: `16231 / 16231`
- Validation: `2168 / 2168`

## Generation Applicability

Generation failures represent deterministic operator applicability failures, not invalid dataset records.

- Train generation failures: `4413`
- Validation generation failures: `536`

All emitted records passed the hard dataset audit.

## Frozen SHA-256

### Train

- `train.jsonl`
  `615863cf16cbcb66e3c33a8277f687db975998353737fb478aab620f4885cc6a`

- `train_manifest.json`
  `665cbd60a065a084127209b425da7c84b7fbc2b1e538ed1e6c7e892c0c284887`

- `train_audit.json`
  `e8d8d19c3fe21534b09cc793a17c5b2c32e9468a8406e5ea41213cdab6a4c914`

### Validation

- `validation.jsonl`
  `b8499a8cb900c02d40a37523947f3d6a5bf5596df771aea5d6333489a5f5f2dd`

- `validation_manifest.json`
  `359bb5d57a53c1b0a243a8c9cbcd5b4a3e59c23539eb84de8e84cc5460084368`

- `validation_audit.json`
  `7e1451003f83d680563e376938535c125086dfb4cea4b5d58f391fd084c6691f`

## Cross-Split Audit

The canonical train and validation artifacts were checked for:

- sample ID overlap
- parent sample overlap
- semantic group overlap
- semantic template overlap
- exact text hash overlap

All counts were `0`.

Result:

`R3 TRAIN/VALIDATION CROSS-SPLIT AUDIT: PASS`

## Deterministic Rebuild

The complete train and validation datasets were rebuilt independently under `/tmp`.

All six rebuilt SHA-256 values matched the canonical artifacts exactly.

Result:

`R3 HARD DATASET REPRODUCIBILITY: PASS`

## Audit Summary

### Train

- total records: `16231`
- unique sample IDs: `16231`
- duplicate sample IDs: `0`
- Gold GraphIR valid: `16231`
- malformed records: `0`
- parent lineage leakage: `0`
- semantic group leakage: `0`
- semantic template leakage: `0`
- unknown difficulty tags: `0`
- audit valid: `true`

### Validation

- total records: `2168`
- unique sample IDs: `2168`
- duplicate sample IDs: `0`
- Gold GraphIR valid: `2168`
- malformed records: `0`
- parent lineage leakage: `0`
- semantic group leakage: `0`
- semantic template leakage: `0`
- unknown difficulty tags: `0`
- audit valid: `true`

## Test Split Policy

The canonical test split remains sealed.

R3-03 did not:

- read test content
- count test rows
- hash the test file
- generate perturbations from test data
- train on test-derived information
- perform model selection using test data

Test access remains reserved for the frozen R3 final evaluation protocol.

## Freeze Status

`r3_hard_dataset_v1` train and validation artifacts are frozen for downstream Release 3 work.

Downstream stages should treat these identities and SHA-256 values as immutable unless a new explicit dataset version is created.
