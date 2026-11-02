# R3 OOD & Domain-Shift Evaluation v1

## Motivation

R3-04 measures robustness when ontology-supported facts are expressed with unfamiliar terminology or clinical writing styles. It creates interpretable shifts rather than arbitrary text corruption.

## Scientific Objective

The evaluation asks whether Text-to-Graph generation preserves the same GraphIR when the language distribution changes. R3-04 performs dataset construction and audit only; it runs no model.

## OOD Definitions

### Lexical OOD

Lexical OOD replaces one entity-grounded phrase with an allowlisted equivalent while retaining the exact Gold graph.

### Domain / Style Shift

Domain shift renders every Gold relation in patient narrative, clinical note, triage note, telegraphic note, and formal medical statement styles.

### Ontology OOD

Entities or relations outside `r3_ontology_v1` are unsupported and fail closed. R3-04 never expands the ontology.

## Dataset Identity

The identity is `r3_ood_evaluation_v1`, benchmark `r3_hard_benchmark_v1`, ontology `r3_ontology_v1`, schema `1`, and seed `42`.

## Source Eligibility Policy

Only frozen R3-03 train and validation records marked `semantic_preservation=preserved` are eligible. Records with malformed metadata, invalid Gold, meaning-altering semantics, or unrepresented uncertainty/history markers are rejected. Negated relations remain eligible because their polarity is represented explicitly.

## Controlled Terminology Mapping

`r3_ood_terminology_v1` contains manually curated, versioned mappings. A mapping applies only when its source or canonical concept is grounded in a matching Gold entity type. No external synonym service, web API, or LLM is used.

## Ambiguity Policy

Terms such as `cold`, `pressure`, `attack`, `sugar`, and `stroke-like` fail closed without a narrow context rule. Unknown mapping IDs are audit errors.

## Domain Shift Operators

`r3_domain_shift_v1` supports `patient_narrative`, `clinical_note`, `triage_note`, `telegraphic_note`, and `formal_medical_statement`. Renderers emit only facts represented by Gold relations and reject graphs that cannot be rendered safely.

## Negation Preservation

Every relation template has separate positive and negative wording. A relation with `negated=true` is never rendered as positive.

## Gold Graph Preservation

Output Gold is a deep copy of source Gold. Canonical, order-insensitive entity and relation content must be equivalent. Entity types, concept IDs, endpoints, relation types, properties, temporal values, and negation are compared.

## Ontology Validation

Both source and emitted Gold pass the authoritative R3 ontology validator. Ontology-invalid sources and outputs are rejected.

## Split Policy

Variants inherit the parent train or validation split. Splitting never occurs after generation.

## Leakage Policy

The audit rejects duplicate IDs and variants, normalized text across splits, and parent, semantic-group, or semantic-template lineage across splits.

## Test Sealing

The CLI accepts train and validation only. A `test` request is rejected before config loading, path resolution, hashing, or reading. There is no bypass. Test data cannot be used for inspection, model selection, tuning, retraining, terminology mining, or generation.

## Determinism

Sample IDs, per-operator seeds, mapping order, rendering, output order, canonical JSON, hashes, manifest, and audit output are deterministic.

## Manifest

The manifest records all identities and versions, source/config hashes, operator versions, ordered-ID and output hashes, counts, failures, terminology coverage, style coverage, and audit result. It contains no timestamp.

## Build Procedure

```bash
uv run python scripts/build_r3_ood_dataset.py \
  --config configs/benchmarks/r3_ood_evaluation_v1.yaml \
  --input data/processed/r3_hard_dataset_v1/train.jsonl \
  --split train \
  --limit 10 \
  --output /tmp/r3_ood_train.jsonl \
  --manifest-output /tmp/r3_ood_train_manifest.json \
  --audit-output /tmp/r3_ood_train_audit.json
```

## Audit Procedure

```bash
uv run python scripts/audit_r3_ood_dataset.py \
  --input /tmp/r3_ood_train.jsonl \
  --split train \
  --output /tmp/r3_ood_train_audit_check.json
```

The audit exits nonzero when a hard invariant is violated.

## Limitations

The controlled terminology catalog is deliberately small. Domain rendering covers only R3 ontology relations and rejects semantics that cannot be represented safely.

## Non-Goals

R3-04 performs no training, GPU/CUDA work, inference, final-test generation, ontology expansion, model selection, hyperparameter tuning, or final statistical comparison.
