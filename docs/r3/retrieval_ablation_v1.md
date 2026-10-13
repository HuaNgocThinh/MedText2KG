# R3 Retrieval Robustness & Ontology Ablation v1

## Motivation

R3-05 measures ontology retrieval robustness across clean, noisy, lexical-OOD, and clinical-style-shifted text. It isolates retrieval components without changing production retrieval defaults.

## Scientific Questions

The evaluation asks how retrieval changes under R3 difficulty and OOD groups, whether ontology-aware retrieval is more robust than weaker controls, and which retrieval component contributes to candidate coverage.

## Evaluation Identity

- evaluation: `r3_retrieval_ablation_v1`
- benchmark: `r3_hard_benchmark_v1`
- ontology: `r3_ontology_v1`
- schema: `1`
- seed: `42`

## Frozen Inputs

Only frozen R3-03 and R3-04 train/validation JSONL artifacts are accepted. Their SHA-256 values are pinned in configuration and checked before records are read.

## Retrieval Conditions

- `full_ontology_retrieval`: existing `OntologyRetriever.retrieve` behavior, including relation-endpoint completion and configured fallback. Here, “full” means all behavior available from the frozen retrieval bundle; it does not mean complete coverage of every symbol in `r3_ontology_v1`.
- `entity_only_retrieval`: raw vector entity candidates; relations disabled.
- `relation_only_retrieval`: raw vector relation candidates; entities disabled.
- `no_reranking`: raw entity and relation rankings without ontology-aware endpoint/fallback post-processing.
- `lexical_only`: deterministic token-overlap baseline with name-based tie breaking and no embeddings.
- `no_retrieval`: empty-candidate control.

Conditions are immutable evaluation strategies. They do not monkey-patch global retrieval behavior.

## Gold Target Definition

Gold targets come only from Gold GraphIR. Entity targets are unique ontology entity types represented by Gold entities. Relation targets are unique Gold relation types. Text does not add targets. This schema-level definition matches the existing retrieval index, which retrieves ontology types and relations rather than instance concept names.

Negated relations remain valid relation targets because negation changes assertion polarity, not the ontology relation type being retrieved.

## Metrics

Entity and relation raw metrics include Hit@1, Hit@3, Hit@5, and reciprocal rank of the first relevant candidate. With multiple targets, a hit means any target is present. Raw metrics use every sample; a task with no index-covered Gold target receives zero rather than false success.

Coverage-conditioned Hit@K and MRR use only the intersection of Gold targets and the frozen index vocabulary. They are `null` per task when that intersection is empty, and aggregate denominators include only samples with at least one covered target. Joint success remains a raw metric requiring both an entity and relation hit at the same `k`.

`retrieval_runtime_failure_count` records execution failures only. Uncovered ontology targets are reported separately and never classified as runtime failures.

## Difficulty Analysis

R3-03 results group by all supplied difficulty tags, as well as source, split, and condition.

## OOD Analysis

R3-04 results group by `lexical_ood`, `patient_narrative`, `clinical_note`, `triage_note`, `telegraphic_note`, and `formal_medical_statement` through their recorded shift type.

## Index Identity

The frozen bundle is `data/processed/ontology_index`, identity `cb48203601790b8d5a9541d741c5ae54b37db8b03f5414e6c2b465ad37f14dfe`. Each of its five files is independently hashed. Metadata must report `sentence-transformers/all-MiniLM-L6-v2`, dimension 384, four entity documents, and four relation documents.

The bundle predates the R3 `Test`, `UNDERWENT_TEST`, and `INDICATES` additions. Those Gold targets may miss; this is a measured frozen-index limitation. R3-05 does not rebuild or expand the index.

## Frozen Index Coverage

Repository code constructs each entity retrieval document with `name=definition.name`, and the stored index metadata confirms that candidates represent ontology **entity types**, not instance-level concepts such as Pneumonia or Aspirin. Gold entity targets therefore use `MedicalEntity.type`; Gold relation targets use `MedicalRelation.relation`.

The frozen entity vocabulary is `Disease`, `Drug`, `Patient`, and `Symptom`. The frozen relation vocabulary is `HAS_DISEASE`, `HAS_SYMPTOM`, `TAKES`, and `TREATS`. Inspection of the stored document metadata confirms that `Test`, `UNDERWENT_TEST`, and `INDICATES` are absent.

Every result records Gold target totals, covered target totals, coverage rates, uncovered flags, and the stable list of uncovered targets. Aggregates report target coverage overall and by source, split, condition, difficulty, and OOD shift. The manifest records both frozen vocabularies and covered/uncovered target counts.

Raw metrics describe end-to-end behavior with the frozen bundle. Coverage-conditioned metrics describe ranking quality where retrieval is possible. An index coverage gap is a frozen-resource limitation, not a retrieval algorithm runtime failure.

## Determinism

Input order, candidate order, lexical tie breaking, target extraction, metric computation, JSON encoding, manifests, and aggregate reports are deterministic. Latency is optional metadata and excluded from deterministic output identity; the canonical CLI leaves it unset.

## Test Sealing

Only `train` and `validation` are accepted. `test` is rejected before config, source, hash, stat, or index access. No bypass exists.

## CLI Usage

```bash
uv run --extra retrieval python scripts/evaluate_r3_retrieval.py \
  --config configs/retrieval/r3_retrieval_ablation_v1.yaml \
  --input data/processed/r3_hard_dataset_v1/validation.jsonl \
  --split validation \
  --source-dataset r3_hard_dataset_v1 \
  --condition full_ontology_retrieval \
  --limit 10 \
  --output /tmp/r3_retrieval.jsonl \
  --manifest-output /tmp/r3_retrieval_manifest.json

uv run python scripts/aggregate_r3_retrieval.py \
  --inputs /tmp/r3_retrieval.jsonl \
  --output /tmp/r3_retrieval_summary.json
```

## Output Layout

Canonical runs may write one deterministic JSONL and manifest per source, split, and condition under `data/evaluation/r3_retrieval_ablation_v1/<source>/<split>/`. The aggregate JSON contains overall, per-condition, per-source, per-split, per-difficulty, and per-shift summaries.

## Limitations

The frozen index contains at most four candidates per kind and omits three R3 ontology symbols, so Hit@5 can equal Hit@3 or candidate coverage can saturate below five. `no_reranking` specifically removes the existing ontology endpoint/fallback post-processing; the current production retriever has no separate learned reranker.

## Non-Goals

R3-05 performs no training, LLM inference, student update, final-test access, statistical superiority testing, ontology mutation, or index rebuilding. Formal paired statistical analysis belongs to R3-08.
