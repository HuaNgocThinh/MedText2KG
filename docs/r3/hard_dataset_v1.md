# R3 Hard Dataset v1

## Motivation

R2 reached a ceiling on its frozen evaluation. R3-03 provides controlled hard, noisy,
and adversarial examples that can expose robustness differences without introducing
meaningless random corruption. Every transformation remains readable, clinically
interpretable, traceable to a source sample, and paired with ontology-valid Gold GraphIR.

## Dataset Identity

| Field | Value |
| --- | --- |
| `dataset_id` | `r3_hard_dataset_v1` |
| `benchmark_id` | `r3_hard_benchmark_v1` |
| `ontology_id` | `r3_ontology_v1` |
| `schema_version` | `1` |
| `seed` | `42` |

These identities appear in the YAML config, every generated record, and the manifest.

## Source Policy

R3-03 consumes canonical `DatasetSample` JSONL with an existing Gold GraphIR and a split
assigned before perturbation. Local generation accepts train and validation sources. It
does not inspect, count, hash, sample, or derive transformations from a sealed test source
by default. Unit tests use only in-memory synthetic fixtures.

## Difficulty Mix

The default build enables `clean`, `paraphrased`, `typo`, `abbreviation`, `negation`,
`uncertainty`, `irrelevant_context`, `long_context`, `multi_symptom`, `multi_disease`,
`historical_context`, `conflicting_information`, and `implicit_relation`, with one
deterministic variant per applicable operator and parent. `ood_terminology` has a
versioned fail-closed operator contract but final OOD generation belongs to R3-04.
No final dataset counts are frozen in R3-03.

## Perturbation Operators

Operators use local templates, allowlists, and controlled clinical concept pools. No LLM
or network service participates. Typo changes one eligible term using a plausible
misspelling map. Abbreviation uses an explicit unambiguous dictionary. Paraphrase uses a
small phrase-rewrite table. Context operators add plausible nonclinical sentences.
Clinical-semantic operators construct new text and Gold together. An inapplicable
operator records a deterministic generation failure and emits no sample.

## Meaning-Preserving Operators

`clean`, `paraphrased`, `typo`, `abbreviation`, `irrelevant_context`, and `long_context`
must produce Gold exactly equal to the parent's Gold. The builder rejects the result if
an operator changes that graph. Provenance records `gold_strategy: reused` even though
records receive independent serialized copies.

## Meaning-Altering Operators

`negation`, `uncertainty`, `historical_context`, `multi_symptom`, `multi_disease`,
`conflicting_information`, and `implicit_relation` must execute explicit Gold
transformation logic. The builder rejects any meaning-altering result equal to parent
Gold and requires `gold_strategy: transformed`. Implicit wording remains explicitly
supportive of the relation while its Gold is reconstructed for the generated document.

## Gold GraphIR Construction

Every source and generated Gold graph is validated by `OntologyValidator` using
`r3_ontology_v1`. Negation changes an eligible relation to `negated: true`. Uncertain or
historical diseases lose their positive current `HAS_DISEASE` relation because GraphIR
has no confirmed uncertainty state. Multi-fact operators add only named concepts from
versioned controlled pools and state those facts in text. Conflict adjudication treats an
initial diagnosis as suspected and retains only the explicitly confirmed final disease
as the patient's current disease. Drug treatment and test indication relations are never
added from external medical knowledge.

## Split Policy

The parent split is inherited by every variant. Generation never randomly re-splits
expanded data. All variants share deterministic semantic group and template IDs derived
from the parent, so the complete lineage remains in one split. A source record whose
stored split disagrees with the requested build split is rejected.

## Leakage Prevention

The audit fails closed on duplicate sample IDs, normalized-text duplicates across
splits, semantic group leakage, semantic template leakage, parent/source lineage leakage,
duplicate generated variants, malformed records, unknown tags, and ontology-invalid
Gold. Split checks use explicit identifiers and SHA-256 rather than embeddings. Metadata,
Gold, source IDs, and audit state remain outside model-visible input.

## Provenance

Each record stores the source and parent IDs, source dataset, operator and operator
version, deterministic perturbation seed, variant index, Gold strategy, and exact named
transformations. Generated IDs follow:

```text
r3:<parent-sample-id>:<difficulty-tag>:<zero-padded-variant-index>
```

The same identity, seed, source, config, and code version produce the same record order
and bytes.

## Determinism

Source samples and generated records are sorted by stable IDs. Perturbation seeds derive
from SHA-256 of the global seed, parent ID, tag, and variant index. JSON keys are sorted,
UTF-8 output uses one record per line, dictionaries and counts are sorted, and the
manifest contains no creation timestamp. Atomic writes use a temporary file, `fsync`, and
`os.replace`.

## Test Sealing

Both CLIs require a declared split. A `test` request without explicit authorization is
rejected immediately after argument parsing, before the input path is opened, hashed, or
checked. R3-03 does not generate the final test set and does not authorize model
selection, tuning, retraining, or prompt changes from test observations.

## Build Procedure

Build a small train dry run:

```bash
uv run python scripts/build_r3_hard_dataset.py \
  --config configs/benchmarks/r3_hard_dataset_v1.yaml \
  --input path/to/train.jsonl \
  --split train \
  --limit 10 \
  --output path/to/r3-train.jsonl \
  --manifest-output path/to/r3-train-manifest.json \
  --audit-output path/to/r3-train-audit.json
```

Existing outputs are not overwritten unless `--overwrite` is supplied. The builder
hashes the non-test input before and after reading and aborts if it changes.

## Audit Procedure

Audit a generated train file:

```bash
uv run python scripts/audit_r3_hard_dataset.py \
  --input path/to/r3-train.jsonl \
  --split train \
  --output path/to/r3-train-audit.json
```

The command prints deterministic JSON and exits nonzero for any hard invariant failure.
It reports totals, unique and duplicate IDs, split and difficulty counts, semantic
preservation counts, valid Gold count, leakage counts, unknown tags, malformed records,
duplicate variants, and structured issues.

## Known Limitations

Controlled lexical maps intentionally have narrow coverage; unsupported source wording
causes a recorded failure rather than unsafe rewriting. Uncertainty and historical status
are represented by removing confirmed positive patient-disease relations because the
current GraphIR lacks dedicated modality fields. The controlled symptom and disease
pools are small and intended only for deterministic benchmark construction. Final OOD
terminology and domain-shift evaluation are deferred to R3-04.

## Non-Goals

R3-03 does not create a full production dataset during local implementation, generate
random unreadable text, run Teacher generation, use an LLM, run retrieval ablations,
train models, run inference, perform final evaluation, unseal a real test split, or modify
frozen R2 artifacts. OOD evaluation belongs to R3-04 and training belongs to R3-06.
