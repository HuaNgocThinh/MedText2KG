# Release 2 Final Report

## 1. Executive Summary

Release 2 completes the MedText2KG Teacher–Student research pipeline from
deterministic dataset preparation through frozen final evaluation. The release
produced a reproducible Teacher distillation dataset, a Direct SFT baseline, an
ontology-aware response-level knowledge distillation model, and a text-only
response-level knowledge distillation ablation. It retained the Release 1 trust
boundary: model output must parse as Medical GraphIR and pass deterministic
ontology validation before the deterministic persistence layer can act on it.

The frozen test protocol evaluated Direct SFT (Model A), text-only
response-level knowledge distillation (Model B), and ontology-aware
response-level knowledge distillation (Model C) on the same 204 ordered test
samples. All three models achieved 204/204 semantic exact matches, together
with perfect generation, parsing, ontology validity, entity exact match, and
relation exact match. The current frozen test set therefore exhibits a ceiling
effect and does not discriminate among A, B, and C. These results do not
establish an advantage for ontology-aware conditioning over either comparison
model.

## 2. Release 2 Objectives

Release 2 had six research and engineering objectives:

1. Build reproducible distillation data from a fixed medical text dataset.
2. Preserve deterministic GraphIR parsing, ontology validation, and persistence
   boundaries while adding learned extraction models.
3. Compare a Direct SFT baseline with response-level knowledge distillation.
4. Isolate the association of ontology-aware conditioning through a text-only
   response-level knowledge distillation ablation with the same target source.
5. Keep the test split sealed until prompts, adapters, generation settings,
   metrics, and analysis procedures were frozen.
6. Produce auditable artifacts with stable identities, manifests, checkpoints,
   and SHA-256 digests.

Release 2 uses response- or sequence-level targets. It does not use Teacher
logits, hidden states, or token distributions and is not logit-level knowledge
distillation.

## 3. System Architecture

The Release 2 research path is:

```text
Medical text
  -> deterministic preprocessing and split assignment
  -> ontology schema retrieval where required
  -> Teacher or Student LLM
  -> Medical GraphIR JSON
  -> strict Pydantic parsing
  -> OntologyValidator
  -> deterministic, parameterized persistence layer
  -> medical knowledge graph
```

Teacher generation produces response-level training targets. Student A sees
medical text; Student B sees medical text with the accepted Teacher target used
only as the training response; Student C sees medical text plus retrieved
ontology schema context. Retrieval is guidance about the allowed schema and is
not evidence that a medical fact is true.

The following invariants remain in force:

- An LLM never produces production Cypher directly.
- Medical GraphIR is the typed boundary between probabilistic extraction and
  deterministic application logic.
- `OntologyValidator` is authoritative for allowed types, relation signatures,
  properties, and references.
- Invalid GraphIR cannot proceed to persistence.
- Cypher labels and relation types come from fixed allowlists, while values use
  parameters rather than raw string interpolation.
- Test labels cannot influence prompt selection, model selection, training, or
  output repair.

The Release 2 ontology remains the Release 1 MVP:

| Kind | Allowed schema |
| --- | --- |
| Entity | `Patient` |
| Entity | `Disease` |
| Entity | `Drug` |
| Entity | `Symptom` |
| Relation | `Patient -[HAS_DISEASE]-> Disease` |
| Relation | `Patient -[HAS_SYMPTOM]-> Symptom` |
| Relation | `Patient -[TAKES]-> Drug` |
| Relation | `Drug -[TREATS]-> Disease` |

## 4. Release 2 Work Breakdown

### R2-01 Dataset

**Objective.** Establish a deterministic, typed dataset foundation for medical
text-to-graph research.

**Implementation.** `DiseaseDiagnosisAdapter` converts each source row into a
canonical `DatasetSample`, deterministic medical text, and deterministic Gold
GraphIR. Gold graphs contain a `Patient`, the three stated symptoms, and a
`Disease` plus `HAS_DISEASE` only when the diagnosis is not `Healthy`.
Treatment-plan categories and vital signs remain source metadata. They are not
promoted to medical facts or `Drug` nodes.

**Important artifacts and identities.** The curated source manifest records
2,000 synthetic rows, source SHA-256
`38b432e553a79a8e9601ab14dc80347d23136aacc15577389689447423a060d4`,
five diagnosis labels, and no missing values or duplicate patient IDs.

**Outcome.** The complete source was represented as typed, validated examples
without Teacher generation, retrieval, training, or database operations.

### R2-02 Cleaning and Splitting

**Objective.** Create deterministic held-out splits without semantic-group
leakage.

**Implementation.** Cleaning is limited to stable text normalization. A
semantic signature combines the diagnosis with the sorted symptom set.
Group-aware approximate stratification assigns an entire signature group to
one split, using seed 42 and deterministic SHA-256 tie-breaking. Records are
retained; grouping controls assignment rather than deduplication.

**Important artifacts and identities.** The frozen split contains 1,588 train,
208 validation, and 204 test records across 171 semantic groups. The final
test identity records an ordered-ID digest of
`119e3f5cd5d235c3f4448e3759e8688fbb7af076d15886618846d944017c46db`
and a dataset digest of
`52fb96b8090bcfd9743bc295ce2971b35bfdeb082f2193211da7a49148d26089`.

**Outcome.** Split IDs are exclusive and complete, Gold GraphIR is unchanged,
and no semantic group crosses split boundaries. The test split remained sealed
until the frozen R2-08 evaluation.

### R2-03 Ontology Retrieval

**Objective.** Retrieve compact ontology schema guidance from medical text
without generating medical facts.

**Implementation.** The retriever embeds text with
`sentence-transformers/all-MiniLM-L6-v2`, normalizes 384-dimensional vectors,
and queries separate FAISS `IndexFlatIP` entity and relation indexes. Entity and
relation Top-K are both 3. Relation endpoints are completed, and `Patient` is
the configured fallback entity.

**Important artifacts and identities.** The frozen index is identified by five
digests:

| File | SHA-256 |
| --- | --- |
| `metadata.json` | `5451a5e739672755127e940274fd4d16591d0b87aa63dd2a97be473b7b3ead59` |
| `entities.faiss` | `5854b3630b34d4cb36e5df56f3175ab479c2d9b90ed07ce3c61a3414778169fb` |
| `entities.json` | `52c3fb96a4fbb287c61e1d007bb79de3d19269396aef3bd95ffa2d266c26c244` |
| `relations.faiss` | `cdd2b8e67aadd9f0586f4024a9f44b336718e4ccb9c9235aa2767909ce10b073` |
| `relations.json` | `7ac0482da03f0d7594d3cf23b39805c40b86ffddf4ad002a76acdcdd7282b550` |

**Outcome.** Retrieval returns structured schema candidates only. It does not
create diagnoses, entities, relations, GraphIR, or database commands.

### R2-04 Teacher Distillation

**Objective.** Generate durable Teacher responses for the training split using
medical text and ontology schema guidance.

**Implementation.** The provider-neutral Teacher receives only the medical
text and retrieved `OntologyContext`. The `teacher_distillation_v2` contract
requests GraphIR-compatible structured JSON. Responses pass through the strict
GraphIR parser and deterministic ontology validator. Atomic checkpoints,
resume, bounded retries, request pacing, HTTP 429/503 policies, a consecutive
429 circuit breaker, and an optional provider-attempt budget support long
Free-Tier generation runs without silently losing completed records.

**Important artifacts and identities.** The frozen `teacher_records.jsonl`
digest is
`602e72a75a866ab71fd5e41dd1c13b9b722b9e36662afe9ea5a3871f9782def3`.
The frozen manifest records 1,588 `teacher_distillation_v2` responses from
OpenAI-compatible Gemini endpoints and ontology version `1.0.0`.

**Outcome.** Every training ID received an auditable Teacher record with safe
provider metadata. The generation stage did not use Gold GraphIR as an input
or repair oracle.

### R2-05 Validation, Repair, and Filtering

**Objective.** Produce a deterministic accepted training set and explicit
rejection evidence.

**Implementation.** Teacher outputs are parsed, ontology-validated, and
compared with Gold GraphIR using normalized exact entity and directed-relation
semantics. Optional repair is restricted to parse and ontology failures,
excludes Gold feedback, is disabled by default, and is bounded when enabled.
Schema-valid semantic mismatches are rejected rather than repaired from Gold.

**Important artifacts and identities.** The frozen artifacts are:

| Artifact | SHA-256 |
| --- | --- |
| `accepted.jsonl` | `2b8af6c592ee2fd1ccfff09e43d8d3d3e0df2c65cf06fb6fcbb1ff8cd6c1ab10` |
| `filtering_statistics.json` | `924546bfeeb4217e3cf0da85da133c4b2ef4409e6578abb08632689433f8e28a` |

**Outcome.** All 1,588 records were accepted with exact entities, relations,
and semantics. There were no rejected records, semantic mismatches, or repair
attempts. The accepted `final_teacher_output`, with `document_id` sanitized to
`null` for Student datasets, became the response-level knowledge distillation
target.

### R2-06 Student Direct SFT

**Objective.** Establish zero-shot behavior and a Direct SFT baseline on the
frozen accepted Teacher responses.

**Implementation.** `Qwen/Qwen3-1.7B` was trained with the immutable
`student_sft_v1` text-only prompt, assistant-only loss masking, QLoRA, and
single-device deterministic inference. Validation uses the strict GraphIR
parser, `OntologyValidator`, and exact semantic comparator.

**Important artifacts and identities.** The derived SFT dataset SHA-256 is
`c5506daf4cb9770f2a6012b18f4cfd354d4240ce99c18c198712a167f9bbe3e8`.
The frozen Model A adapter digests are:

- `adapter_config.json`:
  `65c4b1da6cec6cf8645a52abe2aefe4c8cc3394e003f6d15dd065cc2c56ec0eb`
- `adapter_model.safetensors`:
  `520146af0f59e6a6c668956c802c4819babcd0340a46d180c700a031279e560b`

**Outcome.** Zero-shot generation completed for 208/208 validation samples,
but the model returned a top-level JSON array, so strict parsing accepted
0/208. After Direct SFT, all 208 validation outputs generated, parsed, passed
ontology validation, and matched exact entities, relations, and full semantics.

### R2-07 Ontology-Aware Response-Level KD

**Objective.** Train a Student from accepted Teacher responses while exposing
retrieved ontology schema context alongside the medical text.

**Implementation.** `student_kd_v1` uses medical text plus a deterministic
`OntologyContext`. The context is retrieved only from the text and is explicitly
schema guidance. Targets use `assistant_target_only_v1` masking and the
`supervise_assistant_suffix` structural policy. Hidden labels, Gold, sample IDs,
Teacher diagnostics, and retrieval scores are excluded from model-visible
input.

**Important artifacts and identities.** The 1,588-record dataset SHA-256 is
`656da837aa7b768714ac67e2ad1f7ce94bb0160bbaabad287bbb2644cc4dbce2`.
The immutable system prompt SHA-256 is
`1068d29250adb5934521a159efc86ac1bf0f29f840755711e7d299486701e32e`.
The frozen Model C adapter digests are:

- `adapter_config.json`:
  `aba4c4130b7c0f83ca26fc288ccee592b99379807e19270f73a9cb1aed92b87a`
- `adapter_model.safetensors`:
  `a0f32bccd240eb1e0ba45087ec19dffaa2ed5e7048bd06d32e4a308d8f136ded`

**Outcome.** Full preprocessing found a maximum sequence length of 1,003 with
zero truncation, zero empty supervision, and zero malformed labels. The leakage
audit compared 45,463 hidden values: 7,008 overlaps were supported by the
medical text, 4,489 were schema or instruction coincidences, and zero were
unexpected metadata-only leaks. No assistant target was copied into the user
input, and all 1,588 records matched the exact input contract. Model C achieved
208/208 semantic exact matches on validation.

### R2-08 Final Evaluation and Ablation

**Objective.** Freeze the A/B/C comparison, train the text-only
response-level knowledge distillation ablation, unseal the test split only for
the final run, and perform paired statistical analysis.

**Implementation.** Model B removes ontology context while preserving the
accepted Teacher response target and ordered training IDs. The final protocol
freezes A/B/C adapter identities, prompts, inputs, generation, parsing,
validation, metrics, ordered test access, resume rules, and exact McNemar
analysis. Test access requires `--allow-test` and the exact protocol ID.

**Important artifacts and identities.** The Model B dataset SHA-256 is
`8a9d110fb63044fa54cfb34349e20001c6a07c6909dcac7d0d2740bb6cee0560`,
and its ordered training-ID digest is
`ccabc1e3226abfa1d67e5e424a59d297a5db3a03c83bf371a94d2731708f69f8`.
The frozen Model B adapter digests are:

- `adapter_config.json`:
  `e994bacad858cf1b2bdb0416eeaf953d1dbc8f6f11f32799d89618be29813673`
- `adapter_model.safetensors`:
  `099041fbd77bc5c42289991f4117483750743e9738f4aacb54b6465159b9117b`

**Outcome.** Model B achieved 208/208 semantic exact matches on validation.
The frozen final test and paired analysis completed for all three models. Every
model was correct on every one of the 204 test samples under every reported
metric, leaving no discordant pairs for the paired comparisons.

## 5. Dataset and Split Protocol

The Disease Diagnosis Dataset is a 2,000-row synthetic dataset with five
source diagnosis labels:

| Diagnosis | Source records |
| --- | ---: |
| Healthy | 1,167 |
| Bronchitis | 334 |
| Flu | 292 |
| Cold | 163 |
| Pneumonia | 44 |
| **Total** | **2,000** |

Every source row contains three distinct symptoms. Gold GraphIR contains one
`Patient`, the stated `Symptom` nodes and `HAS_SYMPTOM` relations, and a
`Disease` plus `HAS_DISEASE` for non-Healthy diagnoses. `Healthy` remains a
source label and is not represented as a Disease. Generic treatment-plan
categories are not explicit medications, so the Gold graphs contain no `Drug`,
`TAKES`, or `TREATS` elements.

The split protocol uses diagnosis plus normalized sorted symptoms as the
semantic-group signature. Entire groups remain within one split:

| Split | Samples |
| --- | ---: |
| Train | 1,588 |
| Validation | 208 |
| Test | 204 |
| **Total** | **2,000** |

There are 171 semantic groups and no semantic leakage across splits. The test
split remained sealed through dataset construction, Teacher generation,
filtering, training, validation, prompt freeze, adapter freeze, and protocol
freeze. It was unsealed only for the R2-08 final evaluation.

The frozen test identity is:

| Field | Value |
| --- | --- |
| Sample count | `204` |
| Ordered sample IDs SHA-256 | `119e3f5cd5d235c3f4448e3759e8688fbb7af076d15886618846d944017c46db` |
| Test dataset SHA-256 | `52fb96b8090bcfd9743bc295ce2971b35bfdeb082f2193211da7a49148d26089` |

## 6. Teacher Distillation and Filtering

Teacher target production uses only the training split. The Teacher receives
the medical text and an ontology context retrieved from that text. It does not
receive Gold GraphIR, hidden diagnosis fields, source metadata, validation
labels, or test labels. Retrieval candidates limit the response schema but do
not assert medical facts.

The generation layer records every terminal outcome, checkpoints atomically,
and preserves resume and bounded-retry provenance. The deterministic quality
gate then applies strict parsing, ontology validation, and normalized exact
semantic comparison. In the frozen run all 1,588 Teacher records were already
valid and exact; optional repair was not invoked.

| Frozen artifact | SHA-256 |
| --- | --- |
| `teacher_records.jsonl` | `602e72a75a866ab71fd5e41dd1c13b9b722b9e36662afe9ea5a3871f9782def3` |
| `accepted.jsonl` | `2b8af6c592ee2fd1ccfff09e43d8d3d3e0df2c65cf06fb6fcbb1ff8cd6c1ab10` |
| `filtering_statistics.json` | `924546bfeeb4217e3cf0da85da133c4b2ef4409e6578abb08632689433f8e28a` |

The accepted `final_teacher_output` is the response-level knowledge
distillation target for Models B and C. Dataset preparation sanitizes
`document_id` to `null`, because a source trace ID is not inferable from the
medical text. Deterministic GraphIR validation remains authoritative before and
after this transformation.

## 7. Ontology Retrieval

R2-03 uses `sentence-transformers/all-MiniLM-L6-v2` with 384-dimensional,
L2-normalized embeddings. Entity and relation documents are indexed separately
and queried with cosine similarity through normalized inner product. The
retriever selects entity Top-K 3 and relation Top-K 3, adds relation endpoints,
and includes `Patient` as a fallback core entity.

The index contains four entity documents and four relation documents. Its
frozen identities are:

| File | SHA-256 |
| --- | --- |
| `metadata.json` | `5451a5e739672755127e940274fd4d16591d0b87aa63dd2a97be473b7b3ead59` |
| `entities.faiss` | `5854b3630b34d4cb36e5df56f3175ab479c2d9b90ed07ce3c61a3414778169fb` |
| `entities.json` | `52c3fb96a4fbb287c61e1d007bb79de3d19269396aef3bd95ffa2d266c26c244` |
| `relations.faiss` | `cdd2b8e67aadd9f0586f4024a9f44b336718e4ccb9c9235aa2767909ce10b073` |
| `relations.json` | `7ac0482da03f0d7594d3cf23b39805c40b86ffddf4ad002a76acdcdd7282b550` |

Ontology context is schema guidance only. It is not medical factual evidence,
does not alter Gold GraphIR, and cannot bypass the deterministic validator.

## 8. Student Model Configurations

| Label | Model | Prompt | Model-visible input | Training target |
| --- | --- | --- | --- | --- |
| A | Direct SFT baseline | `student_sft_v1` | Medical text only | Frozen R2-06 Direct SFT target contract |
| B | Text-only response-level KD | `student_kd_text_only_v1` | Medical text only | Accepted Teacher final output, `document_id=null` |
| C | Ontology-aware response-level KD | `student_kd_v1` | Medical text plus `OntologyContext` | Accepted Teacher final output, `document_id=null` |

All three conditions use the same base model and frozen generation policy:

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen3-1.7B` |
| Runtime GPU | Tesla T4 |
| Runtime dtype | `float16` |
| Seed | `42` |
| Thinking | Disabled |
| Sampling | Disabled (`do_sample=false`) |
| Maximum new tokens | `1536` |
| Parser | Strict GraphIR parser |
| Output repair | Disabled |

Models B and C use response-level knowledge distillation. They do not use
Teacher logits or intermediate representations.

## 9. R2-06 Direct SFT

The Direct SFT dataset contains 1,588 records and has SHA-256
`c5506daf4cb9770f2a6012b18f4cfd354d4240ce99c18c198712a167f9bbe3e8`.
Training used the following frozen settings:

| Setting | Value |
| --- | --- |
| Maximum sequence length | 1,152 |
| Epochs | 3 |
| Learning rate | `2e-4` |
| Weight decay | `0.01` |
| Warmup ratio | `0.05` |
| Per-device batch size | 2 |
| Gradient accumulation | 8 |
| Gradient checkpointing | Enabled |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA targets | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Quantization | QLoRA, NF4 4-bit, double quantization |
| T4 compute dtype | `float16` |

The zero-shot model generated 208/208 validation responses, but none passed the
strict parser because the response was a top-level JSON array rather than one
GraphIR object. This establishes the importance of measuring schema compliance
rather than generation completion alone.

| Validation metric | Zero-shot | Post-SFT Model A |
| --- | ---: | ---: |
| Generation success | 208/208 | 208/208 |
| Strict parse success | 0/208 | 208/208 |
| Ontology valid | 0/208 | 208/208 |
| Entity exact match | 0/208 | 208/208 |
| Relation exact match | 0/208 | 208/208 |
| Semantic exact match | 0/208 | 208/208 |

The frozen Model A adapter identities are:

- `adapter_config.json`:
  `65c4b1da6cec6cf8645a52abe2aefe4c8cc3394e003f6d15dd065cc2c56ec0eb`
- `adapter_model.safetensors`:
  `520146af0f59e6a6c668956c802c4819babcd0340a46d180c700a031279e560b`

## 10. R2-07 Ontology-Aware KD

The ontology-aware dataset and prompt contract are:

| Field | Frozen value |
| --- | --- |
| Dataset version | `student_kd_v1` |
| Dataset SHA-256 | `656da837aa7b768714ac67e2ad1f7ce94bb0160bbaabad287bbb2644cc4dbce2` |
| Prompt version | `student_kd_v1` |
| Prompt SHA-256 | `1068d29250adb5934521a159efc86ac1bf0f29f840755711e7d299486701e32e` |
| Input | Medical text plus `OntologyContext` |
| Training target | `accepted_teacher_final_output_document_id_null` |
| Masking | `assistant_target_only_v1` |
| Structural policy | `supervise_assistant_suffix` |
| Maximum sequence length | 1,152 |

The full preprocessing audit reported 1,588 samples, a maximum sequence length
of 1,003, zero truncation, zero empty supervision, and zero malformed labels.
The leakage audit reported:

| Audit measure | Count |
| --- | ---: |
| Hidden values compared | 45,463 |
| Text-supported overlaps | 7,008 |
| Schema or instruction coincidences | 4,489 |
| Unexpected metadata-only leaks | 0 |
| Assistant target copied into user input | 0 |
| Exact input-contract matches | 1,588 |

The frozen Model C adapter identities are:

- `adapter_config.json`:
  `aba4c4130b7c0f83ca26fc288ccee592b99379807e19270f73a9cb1aed92b87a`
- `adapter_model.safetensors`:
  `a0f32bccd240eb1e0ba45087ec19dffaa2ed5e7048bd06d32e4a308d8f136ded`

Model C achieved 208/208 semantic exact matches on validation.

## 11. R2-08 Text-Only KD Ablation

Model B removes ontology context while retaining the same accepted Teacher
target source used by Model C. Its frozen dataset and training record are:

| Field | Frozen value |
| --- | --- |
| Dataset version | `student_kd_text_only_v1` |
| Dataset SHA-256 | `8a9d110fb63044fa54cfb34349e20001c6a07c6909dcac7d0d2740bb6cee0560` |
| Ordered sample IDs SHA-256 | `ccabc1e3226abfa1d67e5e424a59d297a5db3a03c83bf371a94d2731708f69f8` |
| Prompt version | `student_kd_text_only_v1` |
| Input | Medical text only |
| Target | `accepted_teacher_final_output_document_id_null` |
| Samples | 1,588 |
| Maximum sequence length | 813 |
| Mean supervised tokens | 373.2695 |
| Mean supervised fraction | 0.689559 |
| Truncated / empty supervision / malformed | 0 / 0 / 0 |
| Epochs | 3 |
| Global step | 300 |
| Expected optimizer steps | 300 |
| Training loss | 0.02111721024014211 |
| Training runtime | 3,344.6302 seconds |

The frozen Model B adapter identities are:

- `adapter_config.json`:
  `e994bacad858cf1b2bdb0416eeaf953d1dbc8f6f11f32799d89618be29813673`
- `adapter_model.safetensors`:
  `099041fbd77bc5c42289991f4117483750743e9738f4aacb54b6465159b9117b`

Model B achieved 208/208 semantic exact matches on validation.

## 12. Frozen Final Evaluation Protocol

Protocol `r2_08_final_evaluation_v1` freezes the three conditions before final
test access:

- A: Direct SFT baseline.
- B: text-only response-level knowledge distillation.
- C: ontology-aware response-level knowledge distillation.

The test guard requires both `--allow-test` and the exact protocol ID before the
test path can be opened or hashed. The protocol forbids prompt changes,
hyperparameter tuning, model selection, retraining from test observations, and
output repair after unsealing.

Every run verifies the two adapter hashes before generation. Model C also
verifies all five ontology-index hashes. A, B, and C must use the identical
canonical ordered test IDs; duplicate, missing, unknown, reordered, or
count-mismatched predictions fail closed. Predictions are checkpointed
atomically after every sample. Resume validates the frozen identity, preserves
completed predictions as terminal, and generates only the remaining canonical
suffix.

The frozen metrics are generation success, strict parse success, ontology
validity, entity exact match, relation exact match, and semantic exact match.
The five paired signals exclude generation success and include parse success,
ontology validity, entity exact match, relation exact match, and semantic exact
match.

## 13. Final Test Results

All three models were evaluated on the same 204-sample frozen test set:

| Model | Generation | Parse | Ontology valid | Entity exact | Relation exact | Semantic exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A — Direct SFT | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) |
| B — Text-only response-level KD | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) |
| C — Ontology-aware response-level KD | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) | 204/204 (1.0; 100%) |

These results establish perfect performance under the current frozen test
protocol. They also show that the benchmark is saturated for this comparison.

## 14. Paired Analysis and McNemar Test

The paired analysis uses each sample as its own control. For each comparison,
the right-minus-left absolute accuracy delta is reported. The exact two-sided
McNemar test uses the discordant cells; when their sum is zero, the implemented
exact binomial calculation returns `p=1.0`.

| Comparison | Metric | n | Both correct | Left only | Right only | Both wrong | Discordant | Accuracy delta | Exact p-value |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A vs B | Parse success | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| A vs B | Ontology valid | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| A vs B | Entity exact match | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| A vs B | Relation exact match | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| A vs B | Semantic exact match | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| B vs C | Parse success | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| B vs C | Ontology valid | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| B vs C | Entity exact match | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| B vs C | Relation exact match | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| B vs C | Semantic exact match | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| A vs C | Parse success | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| A vs C | Ontology valid | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| A vs C | Entity exact match | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| A vs C | Relation exact match | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |
| A vs C | Semantic exact match | 204 | 204 | 0 | 0 | 0 | 0 | 0.0 | 1.0 |

No discordant pairs exist. The observed test outputs provide no empirical
evidence of a difference among A, B, and C on this benchmark. This result does
not demonstrate that the approaches are universally equivalent.

## 15. Final Artifact Integrity

The frozen final-run integrity record identifies the following artifacts:

| Model | Artifact | SHA-256 |
| --- | --- | --- |
| A | Manifest | `5df3c1fcec3201f8466da5b3f287d023fe5c9705272a5080809d6a1d8f17361c` |
| A | Metrics | `bb1aacee6c0f33a416e5f3d41478c6c86638024dafcc79c3fbc5394821e5e016` |
| A | Predictions | `30a1ef74ef9cdf54cfa0cfc822a7853004d8cb3b02e60670804737abefae7ece` |
| B | Manifest | `ac439d9bb5b9401936f2e50571b0583c1b224dd7c12fc7836bdf78401b366145` |
| B | Metrics | `bb1aacee6c0f33a416e5f3d41478c6c86638024dafcc79c3fbc5394821e5e016` |
| B | Predictions | `deaad53bb35ace4c473ecf7274bfeca50019297fc6e516ea3267b10ad4f7b94f` |
| C | Manifest | `5476ec88f994920fad07124f75a1bc8c51b0a2844a14cb09956d60c6f8ba9bbf` |
| C | Metrics | `bb1aacee6c0f33a416e5f3d41478c6c86638024dafcc79c3fbc5394821e5e016` |
| C | Predictions | `c2244bb941341ddd508fb129253ff84d180a67e9deef5866ab7a2de4081e3363` |

`final_comparison.json` has SHA-256
`5f98f3b8617a1a0ef02b858362131af1739d6e6f9c334c4337b3d1f5be0258dd`.

The backup bundle is `r2_08_final_test_bundle.zip`, with SHA-256
`7424c45255494da012564d5dfa58ffb6c3e5972db5fe9dc35b4b5761b791cafb`.
The identical metrics digest for A, B, and C is consistent with the identical
perfect metric payloads; prediction and manifest digests remain model-specific.

## 16. Reproducibility and Safety Guarantees

Release 2 records or enforces the following controls:

- deterministic dataset adaptation and group-aware splitting with seed 42;
- no semantic-group leakage across train, validation, and test;
- frozen Teacher, accepted, Student dataset, adapter, retrieval-index, test,
  prediction, metric, comparison, and bundle identities;
- immutable versioned prompts and explicit model-visible input contracts;
- strict GraphIR parsing with no permissive cleanup;
- deterministic ontology validation as the acceptance authority;
- no output repair during final evaluation;
- no test-driven prompt modification, tuning, model selection, or retraining;
- adapter SHA-256 verification before final generation;
- all five ontology-index SHA-256 checks for Model C;
- atomic per-sample checkpoints and fail-closed resume compatibility;
- a test split sealed until the frozen final protocol was ready;
- identical ordered final-test IDs across A, B, and C;
- exact runtime provenance, including Tesla T4, `float16`, deterministic
  generation settings, and seed 42.

These controls make the recorded experiment auditable. They do not imply that
all GPU kernels or external provider services are bitwise deterministic across
hardware, software versions, or time; manifests preserve the resolved runtime
information needed to interpret such variation.

## 17. Scientific Interpretation

All three models achieved perfect performance on the current frozen test set.
Response-level knowledge distillation produced no measurable test improvement
over the Direct SFT baseline. Ontology-aware conditioning produced no
measurable test improvement over text-only response-level knowledge
distillation. Every paired comparison has zero discordant samples, zero
absolute accuracy delta, and an exact two-sided McNemar p-value of 1.0.

The result is dominated by a ceiling effect. It supports the limited statement
that A, B, and C are indistinguishable under the present dataset, metrics, and
frozen evaluation protocol. It does not support a causal ordering or universal
equivalence among the training approaches.

Ontology-aware conditioning may still provide architectural value, schema
control, sample-efficiency effects, or robustness benefits that this dataset
does not measure. The current benchmark is insufficient to determine whether
those benefits occur.

## 18. Limitations

- **Synthetic source data.** The benchmark contains simulated patient records
  and does not represent the variability of real clinical narratives.
- **Limited ontology scope.** The ontology contains only `Patient`, `Disease`,
  `Drug`, and `Symptom`, with four directed relation types.
- **Five diagnosis classes.** The source task covers only Healthy, Bronchitis,
  Flu, Cold, and Pneumonia.
- **No Drug Gold entities.** Generic treatment categories are not medication
  names, so `Drug`, `TAKES`, and `TREATS` are absent from Gold graphs.
- **High redundancy and an easy mapping.** Each row follows a deterministic
  template with three symptoms and a diagnosis-driven graph construction rule.
- **Ceiling effect.** All three final models score 100% on every reported test
  metric, preventing discrimination among them.
- **Exact-match saturation.** Exact entity, relation, and semantic metrics are
  appropriate for the controlled schema but cannot expose differences once all
  outputs match.
- **Limited ontology-aware evaluation.** The benchmark does not require broad
  ontology search or contain unsupported entity/relation distractors sufficient
  to stress ontology-aware conditioning.
- **No out-of-domain Release 2 test.** Evaluation remains within the same
  synthetic dataset family and template distribution.
- **No adversarial or noisy clinical text evaluation.** Misspellings,
  abbreviations, long notes, contradictory evidence, section structure, and
  domain shift are not systematically tested.
- **One base-model family.** All A/B/C conditions use `Qwen/Qwen3-1.7B`, so the
  result does not establish transfer across model families or scales.
- **Response-level knowledge distillation only.** Release 2 does not evaluate
  logit-level, feature-level, or intermediate-state distillation.

## 19. Release 2 Completion Status

- [x] R2-01 Dataset
- [x] R2-02 Cleaning and Splitting
- [x] R2-03 Ontology Retrieval
- [x] R2-04 Teacher Distillation
- [x] R2-05 Validation / Filtering
- [x] R2-06 Direct SFT
- [x] R2-07 Ontology-Aware KD
- [x] R2-08 Final Evaluation / Ablation
- [x] Frozen final test
- [x] Paired McNemar analysis
- [x] Artifact integrity bundle

Release 2 is complete and ready for tag `v0.2.0` after this report is reviewed
and committed.
