# R3-05 Retrieval Robustness & Ontology Ablation Freeze

## Evaluation Identity

- evaluation_id: `r3_retrieval_ablation_v1`
- benchmark_id: `r3_hard_benchmark_v1`
- ontology_id: `r3_ontology_v1`
- schema_version: `1`
- seed: `42`

## Canonical Validation Scope

- R3-03 hard validation: `2168` samples
- R3-04 OOD validation: `5866` samples
- retrieval conditions: `6`
- total sample-condition evaluations: `48204`
- final test split: `SEALED`

## Retrieval Conditions

- `full_ontology_retrieval`
- `entity_only_retrieval`
- `relation_only_retrieval`
- `no_reranking`
- `lexical_only`
- `no_retrieval`

## Frozen Retrieval Index

- bundle SHA-256: `cb48203601790b8d5a9541d741c5ae54b37db8b03f5414e6c2b465ad37f14dfe`
- embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- embedding dimension: `384`

### Entity Vocabulary

- `Patient`
- `Disease`
- `Drug`
- `Symptom`

### Relation Vocabulary

- `HAS_DISEASE`
- `HAS_SYMPTOM`
- `TAKES`
- `TREATS`

### Known R3 Ontology Symbols Outside Frozen Index

- `Test`
- `UNDERWENT_TEST`
- `INDICATES`

These are index-coverage limitations, not retrieval runtime failures.

All Gold retrieval targets encountered in the canonical R3-05 validation evaluation were covered by the frozen index.

## Canonical Condition-Level Results

### full_ontology_retrieval

- entity Hit@1: `0.9995021160069704`
- entity Hit@3: `1.0`
- entity Hit@5: `1.0`
- entity MRR: `0.9997510580034852`
- relation Hit@1: `0.9826985312422205`
- relation Hit@3: `1.0`
- relation Hit@5: `1.0`
- relation MRR: `0.9913492656211103`
- joint success@1: `0.9823251182474484`

### no_reranking

The canonical metrics are identical to `full_ontology_retrieval`.

R3-05 therefore provides no measured improvement attributable to reranking on this benchmark. No superiority claim is made.

### lexical_only

- entity Hit@1: `0.6008215085884989`
- entity Hit@3: `0.6008215085884989`
- entity MRR: `0.6008215085884989`
- relation Hit@1: `0.6722678615882499`
- relation Hit@3: `0.733881005725666`
- relation MRR: `0.7030744336569579`
- joint success@1: `0.5392083644510829`

### entity_only_retrieval

- entity Hit@1: `0.9995021160069704`
- relation Hit@1: `0.0`
- joint success@1: `0.0`

### relation_only_retrieval

- entity Hit@1: `0.0`
- relation Hit@1: `0.9826985312422205`
- joint success@1: `0.0`

### no_retrieval

- entity Hit@1: `0.0`
- relation Hit@1: `0.0`
- joint success@1: `0.0`

## Coverage and Runtime Integrity

- sample count: `48204`
- sample coverage: `1.0`
- entity target coverage: `1.0`
- relation target coverage: `1.0`
- uncovered entity targets: `0`
- uncovered relation targets: `0`
- retrieval runtime failures: `0`

Raw metrics and index-coverage-conditioned metrics are both retained.

## Source-Level Observation

### R3-03 Hard Validation

- sample-condition records: `13008`
- entity Hit@1 across all six conditions: `0.6666666666666666`
- relation Hit@1 across all six conditions: `0.6212330873308733`

### R3-04 OOD Validation

- sample-condition records: `35196`
- entity Hit@1 across all six conditions: `0.575207409932947`
- relation Hit@1 across all six conditions: `0.5968007728150926`

These source-level values aggregate all six ablation conditions and must not be interpreted as full-system performance.

## Deterministic Rebuild

- files checked: `25`
- mismatches: `0`

`R3-05 DETERMINISTIC REBUILD: PASS`

## Aggregate Artifact

- file: `validation_aggregate.json`
- SHA-256: `223c318ebfdcb1c5a0e47d04421a80b44a607ece72156d3608262d0a4907294e`

## Canonical Artifact SHA-256

```text
a98cd1a1dc4cd61804ae80086bdf6843a31fabab7334d1886377469fd6331f78  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/entity_only_retrieval_manifest.json
036d55f3c867921a9c77a94a4c11f16d1cc088743e759cf3143e0394035f3a9c  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/entity_only_retrieval.jsonl
2f3dc4261c09e2566ca416363e1e5c96785527d495e716e81d5fdf0b52138799  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/full_ontology_retrieval_manifest.json
bf9ee60ea4c1674e58fc52efdabfc2bf6789bb57038b240ad8a5a73d6b7ec9af  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/full_ontology_retrieval.jsonl
43cd2afa3e0f7f34dd5bd761b73c34908d11d7101c9f80f2314e598ec58acec8  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/lexical_only_manifest.json
e53981fd7da5394f3097f301ea999488fd1cff7ed1d109411e8ff9122f27b689  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/lexical_only.jsonl
d96839a7d2640c2e324c7e2e959542d537d6438bc06e527a086fc6764058612f  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/no_reranking_manifest.json
57c6120dd2b6f297274c9b9724e4cf8f11c22ae02c547840a9507e4bebfb2751  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/no_reranking.jsonl
de9923709d44d84e5d6c394eb7f0ac6ccdb4f754b9380111210db5e400248161  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/no_retrieval_manifest.json
c06420cd2f7cd70fcdfb64d01e73ae112982b34528bfc70b1abba05d1fd462c5  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/no_retrieval.jsonl
0154ce45f2eac4ba26e9a21c6aa17a6e82bee3007fcecd907994a3aefa3e1877  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/relation_only_retrieval_manifest.json
806373322bbac4186b01bde32345925e26d76c086410d6907582a47bb389434e  data/evaluation/r3_retrieval_ablation_v1/r3_hard_dataset_v1/validation/relation_only_retrieval.jsonl
e5a6efb7480fde6c0fb367d0a2f0b7446636af0968fadbb01b7c19a017342790  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/entity_only_retrieval_manifest.json
377cda79df9af840c08440f24f6b95270ecffd4030cfd424d5999642ca699d17  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/entity_only_retrieval.jsonl
67dc1da942bb1489ecb7b8eaf3e1729d62085c0faf3caeb8992e5f90bdb4b743  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/full_ontology_retrieval_manifest.json
eb25dfc7ce7429f60b9e26f21af655102ae42f13cded70be750dd1fe185fd3f6  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/full_ontology_retrieval.jsonl
e2bc1b10f6c22fe38616aa1af83a4acb1e76f904ade5a8b6beb29873fd400dde  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/lexical_only_manifest.json
19c2fb1a71bce0b9e6cc552b6eba2d4576465baf4a6b6dfe7a2dd7405c600ccf  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/lexical_only.jsonl
2078dfa636280f75af3093fb74e806f4a85f20031e9d5d451078f6c2e22b35fa  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/no_reranking_manifest.json
afc5f9662683bc389d98ff21060cb76fe67c63995d48b690200c75b9a61a3512  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/no_reranking.jsonl
cb6c9a0dea6ed5111324dab537b361dcf2c4aa9bec8bbc9a4a396835fe6fea61  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/no_retrieval_manifest.json
92b01121bb2be4c16832e1d4c9e9b30d98e1a65d257745259f79feb33e221ac7  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/no_retrieval.jsonl
d08d7bebf1da2dc3439ece03d1036e56db86688c87f475173c1b1de90c840fea  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/relation_only_retrieval_manifest.json
44e8321c9f1245c7e36a9497a63a80b0846e82049cd3dae05e0f561520b25fe0  data/evaluation/r3_retrieval_ablation_v1/r3_ood_evaluation_v1/validation/relation_only_retrieval.jsonl
223c318ebfdcb1c5a0e47d04421a80b44a607ece72156d3608262d0a4907294e  data/evaluation/r3_retrieval_ablation_v1/validation_aggregate.json
```

## Scientific Interpretation Policy

- `full_ontology_retrieval` and `no_reranking` are empirically tied on canonical validation.
- This does not prove reranking is generally ineffective.
- `lexical_only` degrades substantially relative to ontology/vector retrieval.
- `entity_only_retrieval` and `relation_only_retrieval` isolate their respective components.
- `no_retrieval` is the zero-output control.
- No formal statistical superiority claim is made in R3-05.
- Formal statistical analysis is reserved for R3-08.

## Test Sealing

The final benchmark test split remains sealed.

R3-05 did not inspect, retrieve over, tune against, or perform model selection using final test data.

## Freeze Status

The canonical R3-05 validation evaluation is frozen.

Changes to retrieval conditions, target extraction, index identity, ranking behavior, metric definitions, or source validation artifacts require a new evaluation version.
