# R3-04 OOD & Domain-Shift Evaluation Freeze

## Dataset Identity

- dataset_id: `r3_ood_evaluation_v1`
- benchmark_id: `r3_hard_benchmark_v1`
- ontology_id: `r3_ontology_v1`
- schema_version: `1`
- seed: `42`
- terminology_version: `r3_ood_terminology_v1`
- domain_shift_version: `r3_domain_shift_v1`

## Canonical Record Counts

### Train

- total records: `45340`
- lexical OOD: `5785`
- domain/style shift: `39555`

### Validation

- total records: `5866`
- lexical OOD: `521`
- domain/style shift: `5345`

## Domain Style Coverage

### Train

- clinical_note: `7911`
- formal_medical_statement: `7911`
- patient_narrative: `7911`
- telegraphic_note: `7911`
- triage_note: `7911`

### Validation

- clinical_note: `1069`
- formal_medical_statement: `1069`
- patient_narrative: `1069`
- telegraphic_note: `1069`
- triage_note: `1069`

## Terminology Coverage

Canonical output contains the following applied mappings:

### Train

- fever -> pyrexia: `1579`
- runny nose -> rhinorrhea: `2170`
- shortness of breath -> dyspnea: `2036`

### Validation

- fever -> pyrexia: `247`
- runny nose -> rhinorrhea: `191`
- shortness of breath -> dyspnea: `83`

Controlled mappings defined but not activated in the canonical corpus are not treated as failures.

## Gold and Ontology Validation

### Train

- Gold GraphIR valid: `45340 / 45340`
- semantic preservation violations: `0`
- ontology invalid: `0`
- malformed: `0`
- unknown mappings: `0`

### Validation

- Gold GraphIR valid: `5866 / 5866`
- semantic preservation violations: `0`
- ontology invalid: `0`
- malformed: `0`
- unknown mappings: `0`

## Generation Applicability

Generation failures represent deterministic applicability failures rather than invalid emitted records.

- train generation failures: `10446`
- validation generation failures: `1647`

## Frozen SHA-256

### Train

- `train.jsonl`
  `39b2be5f50b04c76eec465eb72006158b520e12eeb2de02594a92d35e7bf4264`

- `train_manifest.json`
  `345b79908d806b3fea6817cbbf469396627ea8021c74249d4ff11a25b84734d2`

- `train_audit.json`
  `0453d13994214364237aba4397c6157e5d7343641cfe3e9c5b7a5177a1dce5d2`

### Validation

- `validation.jsonl`
  `d4f90c2369225c6bac4d391a96b18ae237b408a793bcd1fdc7a998edfd999108`

- `validation_manifest.json`
  `900fdb63c35ca84b0603092c60752cb95188a2a162cc766bb2859e37c3deb54d`

- `validation_audit.json`
  `982ad28a571a896d4effaa266a98ad1385570566fb7411c4a14f1c7ca759619a`

## Cross-Split Audit

Train and validation were checked for:

- sample ID overlap
- parent sample overlap
- semantic group overlap
- semantic template overlap
- exact normalized text overlap

All overlap counts were `0`.

Result:

`R3-04 TRAIN/VALIDATION CROSS-SPLIT AUDIT: PASS`

## Deterministic Rebuild

The full train and validation datasets were rebuilt independently under `/tmp`.

All six rebuilt SHA-256 values matched the canonical artifacts exactly.

Result:

`R3-04 OOD DATASET REPRODUCIBILITY: PASS`

## Test Split Policy

The final test split remains sealed.

R3-04 did not inspect, count, hash, transform, or generate OOD artifacts from the test split.

No test bypass exists in the R3-04 build CLI.

## Freeze Status

`r3_ood_evaluation_v1` train and validation artifacts are frozen for downstream Release 3 work.

Any change to generation rules, terminology mappings, source policy, or canonical output must create a new explicit dataset version.
