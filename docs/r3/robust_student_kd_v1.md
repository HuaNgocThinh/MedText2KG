# R3 Robust Student KD v1

## Motivation

R3-06 tests whether a controlled robust training mixture improves Student
robustness on hard/noisy text and lexical or style shift while preserving the
validated GraphIR contract. This is a training design, not a result claim;
statistical superiority is deferred until R3-08.

## Scientific Questions

The preregistered comparison is `robust_text_only_kd` versus
`robust_ontology_aware_kd`. Both regimes use the same Qwen3-1.7B base model,
tokenizer, mixture, seed, optimization budget, LoRA setup, and checkpoint
cadence. The intended input difference is only whether the existing R2 ontology
schema context is rendered in the model input. The inherited initialization is
also deliberately different: text-only continues from the frozen R2-08
text-only adapter, while ontology-aware continues from the frozen R2-07
ontology-aware adapter.

## Frozen Inputs and Source Verification

Training reads only the frozen `train.jsonl` artifacts from R3-03 and R3-04.
Their SHA-256 values are declared in
`configs/student/r3_robust_mixture_v1.yaml` and are checked before any source
records are parsed. Validation and the sealed final test split are rejected.
The source artifacts and the R3-05 retrieval index are read-only.

## Training Regimes

R3-06 is a robust continuation of the two frozen R2 students, rather than a
new teacher-distillation pass. The configs declare and the training manifest
records these parent identities:

| R3 run | Parent release identity | Parent training identity | Adapter-model SHA-256 |
| --- | --- | --- | --- |
| `r3_robust_text_only_kd_v1` | `r2_08_text_only_kd_frozen_adapter` | `r2_08_qwen3_1_7b_text_only_kd_v1` | `099041fbd77bc5c42289991f4117483750743e9738f4aacb54b6465159b9117b` |
| `r3_robust_ontology_aware_kd_v1` | `r2_07_ontology_aware_kd_frozen_adapter` | `r2_07_qwen3_1_7b_ontology_kd_v1` | `a0f32bccd240eb1e0ba45087ec19dffaa2ed5e7048bd06d32e4a308d8f136ded` |

These values are taken from the repository-authoritative R2 final evaluation
protocol. A dry run validates the declaration and verifies a local adapter if
present; it can report a deliberately unavailable large artifact. Full
training requires the declared adapter, verifies its adapter-model SHA and
base-model metadata, and then loads that adapter as the trainable PEFT module.
There is no raw-base fallback. R2 directories are read-only and R3 output
directories are rejected if they point at an R2 artifact.

`r3_robust_text_only_kd_v1` uses `student_kd_text_only_v1` and exposes only the
medical text plus the deterministic Gold GraphIR target. It does not expose
retrieval candidates, source IDs, difficulty tags, shift labels, dataset IDs,
or evaluation metrics.

`r3_robust_ontology_aware_kd_v1` uses the existing `student_kd_v1` prompt
contract. It renders the frozen index schema context with the R2 formatter;
that context is schema guidance and never factual evidence. Missing R3 symbols
are preserved in Gold and are recorded as coverage metadata rather than being
invented or treated as retrieval runtime failures.

## Robust Mixture and Ratios

The mixture identity is `r3_robust_mixture_v1`, seed `42`, with the requested
family balance:

```text
base_clean   25%
hard_noisy   25%
lexical_ood  20%
domain_shift 30%
```

`base_clean` is the clean subset of R3-03. `hard_noisy` contains the remaining
R3-03 difficulty tags and keeps their tags in audit provenance. The two OOD
families come from R3-04 `shift_family`. Distinct perturbations may share a
parent lineage by design; exact duplicate IDs or exact duplicate lineage/text
rows are rejected.

The builder uses stable source-ID ordering and largest-remainder allocation.
The frozen source capacities are 1,588 clean, 14,643 hard/noisy, 5,785
lexical-OOD, and 39,555 domain-shift records. Under the requested 25/25/20/30
ratios, clean is the limiting family and the largest feasible full mixture is
6,352 records. Its deterministic counts are 1,588 / 1,588 / 1,270 / 1,906
(base-clean / hard-noisy / lexical-OOD / domain-shift). A smoke build may
request a smaller limit.

## Gold Target Policy

Gold GraphIR is authoritative after Pydantic and R3 ontology validation. No
Cypher, Teacher output, validation prediction, or inferred medical fact is used
as a target. Model-visible targets set `document_id` and audit metadata to
null/empty, rebase graph IDs to local deterministic IDs, and preserve the
validated entities, relations, negation, temporal fields, and properties.

## Frozen Retrieval Limitation

The frozen index contains entity types `Patient`, `Disease`, `Drug`, and
`Symptom`, and relations `HAS_DISEASE`, `HAS_SYMPTOM`, `TAKES`, and `TREATS`.
R3 `Test`, `UNDERWENT_TEST`, and `INDICATES` are outside that bundle. Gold
targets remain unchanged in training records; covered and uncovered targets are
reported explicitly. The index is never rebuilt or expanded by R3-06.

## Fair Comparison Contract

Both configs explicitly freeze Qwen3-1.7B, its tokenizer, seed 42, sequence
length 1152, LoRA rank 16, alpha 32, dropout 0.05, all seven R2 target
modules, `paged_adamw_8bit`, learning rate `2e-4`, weight decay `0.01`, linear
scheduling, warmup 0.05, batch size 2, accumulation 8, three epochs, automatic
precision policy, gradient checkpointing, and save cadence every 10 steps. Both
use `save_total_limit=3`, so checkpoint retention is bounded identically.

## Checkpoint Safety and Resume

Outputs are isolated at:

```text
artifacts/student/r3_robust_text_only_kd_v1/
artifacts/student/r3_robust_ontology_aware_kd_v1/
```

An existing non-empty output directory fails unless `--resume` is supplied.
Resume is accepted only when the training ID, config hash, mixture hash, model,
tokenizer, prompt, target contract, seed, parent adapter identity, validation
policy, and checkpoint policy match the prior run manifest. R2 paths are never
reused or overwritten.

## Training Manifest and Audit

The mixture manifest records source identities and hashes, config hash, requested
and realized ratios, difficulty and shift distributions, Gold/ontology-valid
counts, duplicate count, ordered-ID hash, output hash, and audit status. A run
manifest records config/mixture/source hashes, model and tokenizer identity,
prompt and target contracts, parent R2 identity, ontology/index identity where
applicable, seed, LoRA and optimizer settings, training budget, validation and
checkpoint policies, runtime metadata, and checkpoint identity. Runtime
timestamps are excluded from deterministic identity hashes.

## Validation Policy

Checkpoint selection is reserved for a predetermined validation objective. Both
configs allow only `data/processed/disease_diagnosis/validation.jsonl`, evaluate
at every saved checkpoint (every 10 steps), maximize
`semantic_exact_match_rate`, then break ties by higher `ontology_valid_rate`
and finally by the lower checkpoint step. The sealed test split is excluded
from selection, tuning, training, and checkpoint metadata. No new Teacher
inference or Teacher corpus is introduced; validated Gold GraphIR is the R3
robust continuation target. The typed `select_validation_checkpoint` helper
implements this ordering and rejects measurements outside the declared
validation datasets or any test path.

## Kaggle Execution

Use GPU 0 only and restore the project environment on Kaggle:

```bash
cd /kaggle/working/MedText2KG
export CUDA_VISIBLE_DEVICES=0
export UV_LINK_MODE=copy
uv sync --extra retrieval --extra student
uv pip install --python .venv/bin/python wrapt
```

Before a full run, copy the two frozen R2 adapter directories to the paths in
the R3 configs (or pass `--parent-adapter-path` with an equivalent verified
copy). The runner checks `adapter_model.safetensors` against the SHA above and
fails before model loading if the parent is missing or differs.

After the mixture has been audited, the two run identities are:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --extra retrieval --extra student python -u \
  scripts/train_r3_robust_student.py \
  --config configs/student/r3_robust_text_only_kd_v1.yaml \
  --train-data data/student/r3_robust_mixture_v1/train.jsonl \
  --mixture-config configs/student/r3_robust_mixture_v1.yaml \
  --output-dir artifacts/student/r3_robust_text_only_kd_v1

CUDA_VISIBLE_DEVICES=0 uv run --extra retrieval --extra student python -u \
  scripts/train_r3_robust_student.py \
  --config configs/student/r3_robust_ontology_aware_kd_v1.yaml \
  --train-data data/student/r3_robust_mixture_v1/train.jsonl \
  --mixture-config configs/student/r3_robust_mixture_v1.yaml \
  --output-dir artifacts/student/r3_robust_ontology_aware_kd_v1
```

The local script supports `--dry-run`, which validates data, prompts, parent
identity declarations, validation policy, and output safety without loading
model weights. Full optimization is not run locally as part of R3-06
implementation.

## Reproducibility, Test Sealing, and Limitations

The builder is deterministic and atomically writes JSONL, manifest, and audit
outputs. There is no final test use, no Cypher training target, no ontology
mutation, no R2 checkpoint overwrite, and no claim of superiority before R3-08.
The MVP still depends on the frozen four-entity/four-relation retrieval index;
the R3 test symbols listed above require a later explicitly versioned index.

## Non-Goals

R3-06 does not add Student training architecture, Teacher generation, index
expansion, UMLS/SNOMED, frontend work, or final-test evaluation.
