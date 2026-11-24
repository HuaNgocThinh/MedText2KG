# MedText2KG

MedText2KG converts clinical text into a small, ontology-constrained medical
knowledge graph. Release 1 uses a Teacher LLM only for fact extraction. Every
output then crosses typed, deterministic boundaries before it can become a
database command.

Release 1 supports:

- a YAML medical ontology;
- a Pydantic Graph Intermediate Representation (GraphIR);
- deterministic ontology validation;
- deterministic, parameterized Cypher generation;
- optional persistence through the official Neo4j Python driver;
- a provider-neutral Teacher interface with an OpenAI-compatible HTTP provider;
- FastAPI endpoints for extraction and end-to-end processing.

The package and API version for this release is **1.0.0**. The implementation
report and release checklist are in [RELEASE_1.md](RELEASE_1.md).

Release 2 work is intentionally incremental. R2-01 through R2-05 add the
dataset foundation, leakage-safe splits, ontology retrieval, and Teacher
distillation dataset generation and deterministic filtering without changing
the Release 1 runtime pipeline or ontology.

- [Release 2 Final Report](docs/releases/R2_FINAL_REPORT.md)
- [R3 Hard Benchmark Design](docs/r3/benchmark_design.md)
- [R3 Hard Dataset v1](docs/r3/hard_dataset_v1.md)
- [R3 OOD & Domain-Shift Evaluation v1](docs/r3/ood_evaluation_v1.md)
- [R3 Retrieval Robustness & Ontology Ablation v1](docs/r3/retrieval_ablation_v1.md)

## Release 1 architecture

```mermaid
flowchart LR
    A[Medical text] --> B[Teacher LLM]
    B -->|JSON only| C[Pydantic GraphIR]
    C --> D[OntologyValidator]
    D -->|invalid| X[Structured validation error]
    D -->|valid| E[CypherGenerator]
    E --> F{persist?}
    F -->|false| G[Return GraphIR, validation, and Cypher]
    F -->|true| H[GraphRepository]
    H --> I[Neo4jClient]
    I --> J[(Neo4j)]
```

`POST /api/v1/extract` stops after GraphIR validation.
`POST /api/v1/process` continues through deterministic Cypher generation and
persists only when `persist=true`.

The production path is:

```text
Teacher -> JSON -> GraphIR -> OntologyValidator -> CypherGenerator -> Neo4j
```

There is no Teacher-to-Neo4j route. The Teacher is explicitly forbidden from
returning Cypher, and Teacher output containing a Cypher key is rejected. The
LLM never generates production Cypher.

GraphIR is the trust boundary between probabilistic extraction and database
operations. It can be parsed with Pydantic and checked deterministically against
the ontology before any command is generated. Cypher labels, identity fields,
and relationship types come from fixed application allowlists. All entity and
relationship values use Cypher parameters.

## Repository layout

```text
configs/
  app.yaml                 Application metadata
  ontology.yaml            Release 1 ontology
  ontology_retrieval.yaml  R2-03 retrieval descriptions and Top-K settings
  teacher.yaml             Non-secret Teacher defaults
scripts/
  build_ontology_index.py  Build local entity and relation FAISS indexes
  demo_graph_insert.py     Deterministic GraphIR/Cypher/persistence demo
  demo_teacher_extraction.py
  filter_distillation_dataset.py
  generate_distillation_dataset.py
  retrieve_ontology.py     Retrieve structured ontology candidates
src/medtext2kg/
  api/                     FastAPI request models and routes
  cypher/                  Deterministic Cypher generator
  distillation/            R2-04 generation and R2-05 deterministic filtering
  graph/                   Neo4j client and graph repository
  llm/                     Teacher abstraction, prompt, and provider
  ontology/                Typed ontology models and YAML loader
  retrieval/               Ontology documents, embeddings, FAISS, retrieval
  schemas/                 GraphIR Pydantic models
  services/                Extraction and full Text2KG orchestration
  validation/              Deterministic ontology validator
tests/
  integration/             Optional live-Neo4j tests
  ...                      Unit and mocked end-to-end tests
```

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Docker with Docker Compose for optional Neo4j persistence
- an OpenAI-compatible Chat Completions endpoint for live Teacher extraction

Sentence Transformers and FAISS are optional and only required for the R2-03
ontology retrieval commands.

Neo4j is not required for validation, Cypher generation, mocked API tests, or
`persist=false` requests.

## Setup with uv

Install the locked dependencies:

```bash
uv sync
```

Install the optional local retrieval stack when needed:

```bash
uv sync --extra retrieval
```

Create a local environment file:

```bash
cp .env.example .env
```

Edit `.env` with local credentials. The file is ignored by Git. Do not put
secrets in YAML configuration or source code.

## Environment variables

| Variable | Required | Default/example | Purpose |
| --- | --- | --- | --- |
| `APP_ENV` | No | `development` | Application environment label |
| `NEO4J_URI` | For persistence | `bolt://localhost:7687` | Neo4j Bolt URI |
| `NEO4J_USERNAME` | For persistence | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | For persistence | No default | Neo4j password |
| `NEO4J_HTTP_PORT` | No | `7474` | Host port used by Docker Compose |
| `NEO4J_BOLT_PORT` | No | `7687` | Host port used by Docker Compose |
| `TEACHER_PROVIDER` | For extraction | `openai_compatible` | Teacher provider adapter |
| `TEACHER_BASE_URL` | For extraction | `https://api.openai.com/v1` in `.env.example` | API base URL |
| `TEACHER_API_KEY` | For extraction | No default | Provider API key |
| `TEACHER_MODEL` | For extraction | `gpt-4o-mini` | Provider model identifier |
| `TEACHER_TIMEOUT` | No | `60` | HTTP timeout in seconds; must be positive |

Secrets use Pydantic `SecretStr` in application settings and are never
included in API responses or Teacher metadata. The currently implemented
provider name is `openai_compatible`.

## Start Neo4j

Set `NEO4J_PASSWORD` in `.env`, then run:

```bash
docker compose up -d
docker compose ps
```

Neo4j Browser is available at <http://localhost:7474> and Bolt at
`bolt://localhost:7687` with the default port settings. Data is stored in the
named Docker volume `medtext2kg_neo4j_data`.

Stop the container without deleting its data:

```bash
docker compose down
```

## Explicit Neo4j schema bootstrap

Application startup, readiness checks, and business requests are read-only with
respect to the database schema. Schema creation is an explicit operator step;
it never performs legacy tenant backfills or drops an existing constraint.

Inspect the current database without changing it:

```bash
uv run python scripts/bootstrap_neo4j_schema.py --json
```

After reviewing the plan, explicitly apply the versioned `r5-04-v1` schema to
an empty disposable database:

```bash
uv run python scripts/bootstrap_neo4j_schema.py --apply --json
```

The apply operation is idempotent when the required constraints and indexes
already exist. A missing or semantically incorrect constraint, including a
legacy `Document.id` uniqueness constraint under an unexpected name, or a
non-empty database with missing required constraints fails closed. Existing
legacy data must be migrated by a separately approved operation; this
repository does not migrate it automatically. The JSON plan reports
`schema_ready` separately from `can_apply`; it includes semantic validation of
the required uniqueness constraints and performance indexes. `/health/ready`
uses the same read-only contract, so missing or incompatible indexes are not
reported as operationally ready. `schema_version` is the expected contract
version (`r5-04-v1`), not a persisted migration record.

The startup sequence is therefore:

```text
Disposable Neo4j -> bootstrap_neo4j_schema.py --apply -> API startup
                   readiness (read-only verification) -> business requests
```

For a reproducible isolated browser acceptance run, the runner provisions its
own Neo4j and Redis containers with unique ownership labels, loopback-only
published ports, and temporary `/data` storage. It refuses externally supplied
service URLs, occupied ports, and pre-existing containers; it removes only
containers whose ownership labels it verifies:

```bash
uv run bash scripts/run_r5_04_e2e_isolated.sh
```

Before provisioning, the runner resolves the effective Docker context and
rejects `DOCKER_HOST`/contexts that resolve to TCP, SSH, or other remote
endpoints. The manifest records the accepted local Unix-socket context and the
dirty-worktree source hash used for the run. Credentials, `.env` files,
checkpoints, and generated artifacts are excluded from that hash.

Optional `R5_E2E_NEO4J_PORT`, `R5_E2E_REDIS_PORT`, `R5_E2E_API_PORT`, and
`R5_E2E_FRONTEND_PORT` overrides are checked for conflicts before any container
is created. The runner rebuilds the frontend with the matching backend URL,
sets `DEMO_MODE=true` (mock inference), disables Playwright server reuse, and
stores a commit/dirty-worktree manifest plus the JSON report under
`artifacts/r5-04-e2e/<commit-sha>/`.

### Reproducible R5 acceptance

The complete non-sealed R5 workflow is archive-first and runs from a separate
temporary source tree. It verifies the archive against an independent Git
repository before installing the frozen Python and frontend lockfiles. Pytest,
Ruff, npm, and TypeScript caches are redirected outside the verified tree;
TypeScript is always run with incremental output disabled. The existing
isolated runner owns disposable Neo4j/Redis services, runs the eligible backend
integration tier, and executes the Playwright suite. Provenance is checked a
second time after the workflow and the temporary source is removed.

```bash
uv run python scripts/run_r5_acceptance.py \
  --source-archive /path/to/medtext2kg.tar.gz \
  --source-archive-sha256 <64-lowercase-hex> \
  --source-commit-sha <40-lowercase-hex> \
  --source-repository /path/to/independent/git/clone
```

The command never authorizes or opens the sealed evaluation split and records
`test_split_accessed: false` in both JSON and Markdown reports under
`artifacts/r5-acceptance/`. An artifact-backed preflight that still has
owner-required metadata in the historical v1 contract (the ontology index's
immutable model revision and approved restore source) is reported as
`R5_BLOCKED_BY_ARTIFACT_PROVENANCE`; it is not silently waived. The frontend
lockfile currently requires Node `>=22.12.0` through its Playwright dependency.
Use `--artifact-contract configs/artifacts/r5_artifact_contract_v2.yaml` with an
explicit, externally verified `--artifact-root` to select the pinned v2 index;
the default remains the historical v1 contract. Use `--dry-run` to inspect the
command plan without starting services.

## Teacher configuration

The Teacher uses a provider-neutral `LLMProvider` interface. The Release 1
adapter calls an OpenAI-compatible `/chat/completions` endpoint with JSON mode
through `httpx`; business services do not import a vendor SDK.

The versioned prompt, `medtext2kg-teacher-v1`, is built from the loaded
ontology. It requires the model to:

- extract only explicit facts;
- use only supported entity and relationship types;
- preserve negation and explicit temporal text;
- keep family history separate from patient facts;
- use graph-local entity IDs in relationships;
- avoid inferred diagnoses and invented concepts;
- return one JSON object without Markdown, explanations, database commands, or
  Cypher.

For example, “The patient denies chest pain” produces a negated
`HAS_SYMPTOM` relation. “The patient takes metformin” must not create a
Diabetes entity or `HAS_DISEASE` relation.

`configs/teacher.yaml` contains non-secret generation defaults. Provider
address, model, timeout, and API key come from environment-backed settings.

## Start the API

```bash
uv run uvicorn medtext2kg.api.main:app --reload
```

The OpenAPI UI is available at <http://127.0.0.1:8000/docs>.

### Health

```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "service": "medtext2kg"
}
```

### Extract and validate

```bash
curl -X POST http://127.0.0.1:8000/api/v1/extract \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "The patient has hypertension and takes amlodipine. The patient denies chest pain.",
    "document_id": "example-001"
  }'
```

A successful response contains `graph`, `validation`, and
`teacher_metadata`. It does not generate or execute Cypher.

### Process without persistence

```bash
curl -X POST http://127.0.0.1:8000/api/v1/process \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "The patient has hypertension and takes amlodipine.",
    "document_id": "example-002",
    "persist": false
  }'
```

The response contains `graph`, `validation`, generated `cypher`,
`persistence: null`, and `teacher_metadata`. Each Cypher item contains query
text and a separate parameter object.

To persist an ontology-valid result, start Neo4j and send the same request with
`"persist": true`. The response then includes a structured persistence result.
An invalid graph never triggers a Neo4j write.

Blank text and unknown request fields receive HTTP 422. Teacher timeout maps to
504; provider, malformed-output, and invalid-output failures map to 502.
Missing persistence configuration and unavailable Neo4j map to 503. Error
responses never include API keys.

## Example GraphIR

Relationships reference graph-local entity IDs. Display names are never used as
relation endpoints.

```json
{
  "document_id": "example-001",
  "entities": [
    {
      "id": "patient_1",
      "type": "Patient",
      "properties": {
        "patient_id": "P001"
      }
    },
    {
      "id": "disease_1",
      "type": "Disease",
      "surface_form": "hypertension",
      "canonical_name": "Hypertension",
      "properties": {}
    },
    {
      "id": "drug_1",
      "type": "Drug",
      "surface_form": "amlodipine",
      "canonical_name": "Amlodipine",
      "properties": {}
    },
    {
      "id": "symptom_1",
      "type": "Symptom",
      "surface_form": "chest pain",
      "canonical_name": "Chest Pain",
      "properties": {}
    }
  ],
  "relations": [
    {
      "source": "patient_1",
      "relation": "HAS_DISEASE",
      "target": "disease_1",
      "properties": {},
      "negated": false
    },
    {
      "source": "patient_1",
      "relation": "TAKES",
      "target": "drug_1",
      "properties": {
        "dose": 5,
        "unit": "mg",
        "frequency": "daily"
      },
      "negated": false
    },
    {
      "source": "patient_1",
      "relation": "HAS_SYMPTOM",
      "target": "symptom_1",
      "properties": {},
      "negated": true
    },
    {
      "source": "drug_1",
      "relation": "TREATS",
      "target": "disease_1",
      "properties": {},
      "negated": false
    }
  ],
  "metadata": {
    "source": "README example"
  }
}
```

GraphIR supports optional entity and relationship confidence in the inclusive
range `0..1`. Provenance may contain `document_id`, `sentence_id`, a
zero-based half-open `text_span`, and `source_text`.

## Current ontology

The typed ontology is loaded from `configs/ontology.yaml`.

| Entity | Ontology properties |
| --- | --- |
| `Patient` | `patient_id: string` |
| `Disease` | `name: string`; optional `concept_id`, `surface_form` |
| `Drug` | `name: string`; optional `concept_id`, `surface_form` |
| `Symptom` | `name: string`; optional `concept_id`, `surface_form` |

`canonical_name`, `concept_id`, and `surface_form` are dedicated GraphIR
fields. The generator also accepts the ontology property form in
`entity.properties`, mapping `name` to the stored `canonical_name`.

| Domain | Relationship | Range |
| --- | --- | --- |
| `Patient` | `HAS_DISEASE` | `Disease` |
| `Patient` | `HAS_SYMPTOM` | `Symptom` |
| `Patient` | `TAKES` | `Drug` |
| `Drug` | `TREATS` | `Disease` |

All relationships support optional `confidence`, `temporal`, and
`provenance`, plus `negated` with a default of `false`. `TAKES` also
supports optional `dose`, `unit`, and `frequency`.

Neo4j node identity is centralized:

| Node type | Identity |
| --- | --- |
| `Patient` | `patient_id` |
| `Disease` | `concept_id`, otherwise `canonical_name` |
| `Drug` | `concept_id`, otherwise `canonical_name` |
| `Symptom` | `concept_id`, otherwise `canonical_name` |

The validator reports all independently detectable errors in stable order. It
checks unsupported entity and relationship types, duplicate entity IDs, missing
relationship endpoints, invalid domain/range, unknown properties, and invalid
property datatypes.

## Demonstrations

Run live Teacher extraction without database persistence:

```bash
uv run python scripts/demo_teacher_extraction.py
```

Inspect deterministic validation, Cypher, and parameters without writing:

```bash
uv run python scripts/demo_graph_insert.py
```

Persist the manual example after Neo4j is running:

```bash
uv run python scripts/demo_graph_insert.py --persist
```

## Testing

Run lint and the complete test suite:

```bash
uv run ruff check .
uv run pytest
```

Run formatting verification:

```bash
uv run ruff format --check .
```

Run only unit and mocked end-to-end tests:

```bash
uv run pytest -m "not integration"
```

Run the live Neo4j integration tests:

```bash
uv run pytest -m integration
```

Integration tests use the `integration` marker. They connect through the same
environment settings as the application and skip cleanly when Neo4j is not
available.

## Known limitations

- The ontology contains only `Patient`, `Disease`, `Drug`, and `Symptom`.
- There is no UMLS integration.
- There is no SNOMED CT integration.
- Ontology retrieval currently covers only the four Release 1 entity and four
  relation schema definitions.
- R2-06 provides the direct Student SFT baseline; ontology-aware distillation is deferred
  to R2-07.
- There is no frontend.
- Release 1 implements one OpenAI-compatible Teacher provider.
- There is no automated repair loop for rejected Teacher output.
- Cardinality constraints are not modeled.
- Neo4j writes use deterministic statements in stable order, but one whole
  GraphIR is not wrapped in a single graph-wide transaction.

## Release 2 R2-01: dataset foundation

R2-01 prepares the synthetic Disease Diagnosis Dataset for later research. It
uses no Teacher LLM, Student model, retrieval system, or database:

```text
Disease Diagnosis CSV
        |
        v
DiseaseDiagnosisAdapter
        |
        +--------------------------+
        |                          |
        v                          v
deterministic medical text    deterministic Gold GraphIR
        |                          |
        +-------------+------------+
                      |
                      v
                 DatasetSample
                      |
                      v
                    JSONL
```

The canonical `DatasetSample` reuses the Release 1 `GraphIR` and
`ValidationResult` models. Its `teacher_output` stays null during R2-01. Gold
graphs contain only the existing `Patient`, `Symptom`, and, when applicable,
`Disease` entity types.

The source mapping is fixed:

| CSV source | Canonical output |
| --- | --- |
| `Patient_ID` | `Patient.properties.patient_id` |
| `Symptom_1..3` | `Symptom` and `Patient-[HAS_SYMPTOM]->Symptom` |
| non-Healthy `Diagnosis` | `Disease` and `Patient-[HAS_DISEASE]->Disease` |
| `Diagnosis=Healthy` | source label only; no Disease or `HAS_DISEASE` |
| `Treatment_Plan` | `source_metadata.treatment_plan` only |
| demographics, vital signs, severity | stable `source_metadata` fields only |

Generic treatment descriptions such as “Medication and rest” are not Drug
names. This adapter never creates `Drug`, `TAKES`, or `TREATS`. It also does
not reinterpret or medically correct vital signs.

The raw file at
`data/raw/disease_diagnosis/disease_diagnosis.csv` is immutable and excluded
from Git. The curated manifest at
`data/manifests/disease_diagnosis_dataset.yaml` is intended to be committed.
The manifest loader validates its required structure but never rewrites it.

Run a 20-row smoke conversion:

```bash
uv run python scripts/prepare_dataset.py \
  --adapter disease_diagnosis \
  --input data/raw/disease_diagnosis/disease_diagnosis.csv \
  --output data/processed/disease_diagnosis/smoke.jsonl \
  --limit 20
```

Run the complete 2,000-row conversion:

```bash
uv run python scripts/prepare_dataset.py \
  --adapter disease_diagnosis \
  --input data/raw/disease_diagnosis/disease_diagnosis.csv \
  --output data/processed/disease_diagnosis/canonical.jsonl
```

The command creates the output directory, skips invalid source rows while
reporting their row and field, and prints counts for total, valid, invalid,
Healthy, and disease rows. Every output line is one validated `DatasetSample`
JSON object. R2-01 itself stops before dataset splitting. Balancing,
record-removing deduplication, augmentation, retrieval, training, and
evaluation remain outside R2-01 and R2-02.

## Release 2 R2-02: leakage-safe dataset split

R2-02 consumes the immutable canonical JSONL created by R2-01:

```text
canonical.jsonl
      |
      v
minimal whitespace cleaning
      |
      v
diagnosis + sorted symptoms semantic signature
      |
      v
exact semantic groups
      |
      v
group-aware approximate stratification
      |
      +--> train.jsonl
      +--> validation.jsonl
      +--> test.jsonl
      +--> split_statistics.json
```

The semantic signature normalizes Unicode, whitespace, and casing for
comparison only. For example, Flu with Fever, Cough, and Fatigue becomes
`flu|cough|fatigue|fever` regardless of symptom ordering. `Healthy` remains a
source label in signatures while its Gold GraphIR remains disease-free.

Row-level random splitting is unsafe because two patients with equivalent
diagnosis and symptom content could appear in both training and evaluation
data. R2-02 keeps every exact semantic group in one split. It retains every
patient in duplicate groups; grouping controls assignment and does not remove
records.

Groups are assigned independently within each diagnosis. Larger groups are
handled first, and deterministic SHA-256 keys based on the configured seed
resolve ties. The greedy assignment minimizes deviation from the requested
ratio for that diagnosis. Ratios can differ from exactly 80/10/10 when a group
cannot be divided; preventing semantic leakage has priority.

Run the fixed Release 2 split policy:

```bash
uv run python scripts/split_dataset.py \
  --input data/processed/disease_diagnosis/canonical.jsonl \
  --output-dir data/processed/disease_diagnosis \
  --train-ratio 0.8 \
  --validation-ratio 0.1 \
  --test-ratio 0.1 \
  --seed 42
```

The command validates every `DatasetSample`, writes copies with the appropriate
`split` value, verifies ID exclusivity, completeness, unchanged Gold GraphIR,
and zero semantic-group leakage, then records dataset, group, split, and
diagnosis statistics. It hashes the canonical input before and after the run to
ensure the source file was not overwritten. R2-02 does not perform fuzzy or
embedding-based deduplication, balancing, augmentation, or model training.

## Release 2 R2-03: ontology retrieval

R2-03 adds retrieval of ontology schema candidates without generating medical
facts:

```text
Medical text
    |
    v
Sentence Transformer
    |
    v
normalized embedding
    |
    v
separate FAISS entity and relation indexes
    |
    v
structured OntologyContext
```

The fixed descriptions in `configs/ontology_retrieval.yaml` produce four entity
documents and four relation documents. Entity and relation Top-K searches are
independent. Embeddings are L2-normalized and searched with FAISS
`IndexFlatIP`, so inner product is cosine similarity.

Retrieval returns schema candidates such as `Patient`, `Symptom`, and
`HAS_SYMPTOM`. It does not create GraphIR entities, patient facts, diagnoses, or
relationships. For example, retrieval for “The patient takes metformin” may
return Disease or TREATS as additional schema candidates, but it never creates
Diabetes or a patient-disease fact.

Relation endpoint completion is mandatory. If `TAKES` is retrieved, `Patient`
and `Drug` are included even when either entity falls outside the entity Top-K.
Items added this way have `inclusion_reason: relation_endpoint`; configured
fallback items use `inclusion_reason: fallback`. Names are deduplicated in the
final context.

Build the local indexes after installing the optional dependencies:

```bash
uv run --extra retrieval python scripts/build_ontology_index.py \
  --config configs/ontology_retrieval.yaml \
  --output-dir data/processed/ontology_index
```

This creates `entities.faiss`, `relations.faiss`, their JSON document metadata,
and `metadata.json`. The generated directory is covered by the existing
`/data/processed/**` Git ignore rule.

The versioned R5 v2 build uses `configs/ontology_retrieval_v2.yaml`, pins the
embedding snapshot in that file, and writes model, tokenizer, dependency,
ontology/config, builder, and restore-source provenance into its metadata. It
is stored separately at `data/processed/ontology_index_v2`; the historical v1
index and its R3 results remain unchanged. The Student model remains
`Qwen/Qwen3-1.7B`.

Run a retrieval smoke test:

```bash
uv run --extra retrieval python scripts/retrieve_ontology.py \
  --index-dir data/processed/ontology_index \
  --text "The patient reports cough and fever."
```

Other development cases are:

```bash
uv run --extra retrieval python scripts/retrieve_ontology.py \
  --index-dir data/processed/ontology_index \
  --text "The patient has been diagnosed with flu."

uv run --extra retrieval python scripts/retrieve_ontology.py \
  --index-dir data/processed/ontology_index \
  --text "The patient takes amlodipine."

uv run --extra retrieval python scripts/retrieve_ontology.py \
  --index-dir data/processed/ontology_index \
  --text "Amlodipine treats hypertension."
```

The default model is `sentence-transformers/all-MiniLM-L6-v2`, with entity and
relation Top-K both set to 3. Unit tests inject deterministic embeddings and a
test vector backend, so the normal suite requires no model download, network,
GPU, or retrieval extra. R2-03 retrieves on demand and does not modify the
R2-01 canonical dataset or R2-02 split files.

## Release 2 R2-04: Teacher distillation dataset generation

R2-04 builds durable Teacher records from the training split only:

```text
train.jsonl
    |
    v
R2-03 ontology retrieval
    |
    v
structured OntologyContext (schema candidates only)
    |
    v
existing provider-neutral Teacher
    |
    v
existing GraphIR parser
    |
    v
existing OntologyValidator
    |
    v
teacher_records.jsonl + generation_statistics.json
```

The active `teacher_distillation_v2` prompt and preserved v1 prompt are in
`src/medtext2kg/distillation/prompts.py`. The Teacher receives exactly the
sample's medical `text` and the structured `OntologyContext`. It never receives
`gold_graph`, `source_metadata`, diagnosis labels hidden outside the text, or
validation/test ground truth. Retrieved types and relations restrict the
schema; they are not evidence that a medical fact exists.

V2 sends the JSON Schema generated by the existing Pydantic `GraphIR` model
through the provider-neutral completion request when structured output is
requested. Providers still have the prompt-based JSON-object fallback. Every
response is parsed and validated against `GraphIR`; unsupported aliases are not
translated into schema fields.

Every result is saved, including `valid`, `ontology_invalid`, `parse_error`,
and `provider_error`. Retrieval failures are also preserved as
`retrieval_error`. Parsed GraphIR is checked by the existing deterministic
ontology validator. R2-04 does not repair invalid output and does not compare
gold and Teacher graphs as an acceptance filter; those checks belong to R2-05.

Records are checkpointed incrementally with one active JSON object per
`sample_id`. Each update is written to a temporary file, flushed, and atomically
replaced, so interruption preserves the preceding checkpoint. `--resume` skips
IDs already present. With `--resume --retry-failed`, only `provider_error`
records are regenerated and atomically replaced; `parse_error` and
`ontology_invalid` are not retried or repaired. Provider transport retries are
bounded and record the total attempt count. HTTP 429 retries honor the
provider's `Retry-After` header when present; otherwise they use exponential
backoff capped at 60 seconds. Safe error metadata includes the HTTP status,
request ID, allowlisted response error fields, and applied retry delays. API
keys and authorization headers are never written to the records.

HTTP 503 has a separate Free Tier policy: at most one immediate retry by
default, after a 10-second delay plus bounded jitter. If that retry also ends
in 503, the generator checkpoints the `provider_error` record and continues to
the next sample. HTTP 503 responses do not increment the consecutive-429
circuit breaker.

Provider pacing is disabled by default, preserving the original behavior.
`--request-interval-seconds` enforces a minimum interval between the start
times of every provider request, including retry attempts. A value of `6`
targets about 10 requests per minute and leaves margin below a 15 RPM quota.
After 10 consecutive samples still end in HTTP 429 after their bounded retries,
the default circuit breaker stops the run. The final failed record and
`generation_statistics.json` are atomically checkpointed first, and the
statistics report `stopped_early`, `stop_reason`, and the consecutive failure
count. The threshold can be changed with `--consecutive-429-threshold`.
`--max-provider-attempts` optionally caps every actual provider call in the
current run, including retries. Reaching the cap checkpoints completed records
and statistics with `stop_reason: provider_attempt_budget`, then exits cleanly.
Statistics also report `provider_attempt_count`, `retry_attempt_count`, and
HTTP error response counts in `http_status_counts`.

Teacher credentials remain in the environment variables documented above.
Generation can incur provider charges, so start with the five-sample smoke run
and increase the limit deliberately:

```bash
uv run --extra retrieval python scripts/generate_distillation_dataset.py \
  --input data/processed/disease_diagnosis/train.jsonl \
  --output data/distillation/disease_diagnosis/teacher_records.jsonl \
  --retrieval-index data/processed/ontology_index \
  --limit 5 \
  --request-interval-seconds 6 \
  --max-provider-attempts 450
```

Resume a larger prefix without regenerating the first five IDs:

```bash
uv run --extra retrieval python scripts/generate_distillation_dataset.py \
  --input data/processed/disease_diagnosis/train.jsonl \
  --output data/distillation/disease_diagnosis/teacher_records.jsonl \
  --retrieval-index data/processed/ontology_index \
  --limit 20 \
  --resume \
  --request-interval-seconds 6 \
  --max-provider-attempts 450
```

Retry only recorded provider failures:

```bash
uv run --extra retrieval python scripts/generate_distillation_dataset.py \
  --input data/processed/disease_diagnosis/train.jsonl \
  --output data/distillation/disease_diagnosis/teacher_records.jsonl \
  --retrieval-index data/processed/ontology_index \
  --limit 20 \
  --resume \
  --retry-failed \
  --request-interval-seconds 6 \
  --max-provider-attempts 450
```

Generated records are ignored by Git. Inspect the first five complete JSONL
records and the current statistics with:

```bash
head -n 5 data/distillation/disease_diagnosis/teacher_records.jsonl
cat data/distillation/disease_diagnosis/generation_statistics.json
```

## Release 2 R2-05: distillation quality gate

R2-05 creates the accepted training candidates and an auditable rejection set:

```text
teacher_records.jsonl
        |
        v
deterministic record and ontology checks
        |
        v
semantic Gold comparison
        |
   +----+------------------+
   |                       |
 exact match       structural/ontology invalid
   |                       |
   v                       v
accepted.jsonl       optional Repair Teacher
                           |
                           v
                    parse + revalidate
                           |
                           v
                    semantic comparison
                           |
                      +----+----+
                      |         |
                  accepted   rejected
```

The semantic comparison is deterministic. Patient identities and patient IDs
are normalized to `__PATIENT__`. Other entities use their type and normalized
`surface_form`, then `canonical_name`, `properties["name"]`, and `concept_id`,
without relying on GraphIR-local IDs. `surface_form` has priority because it
preserves the text-grounded extraction identity when `canonical_name` contains
a normalized synonym. Whitespace is collapsed and names are case-folded.
Relations are exact triples of normalized source entity, relation type, and
normalized target entity. Entity and relation order do not affect the result.
R2-05 does not declare synonyms and does not use fuzzy matching, embeddings, or
an LLM judge.

Gold GraphIR is an evaluation oracle used only for comparison, statistics, and
the final accept/reject decision. It is never included in a repair request.
Gold-derived missing or extra entities and relations are retained only in the
output diagnostics. A schema-valid and ontology-valid semantic mismatch is
rejected; it is never repaired with Gold feedback.

Repair uses `teacher_repair_v1` and is eligible only for `parse_error` and
`ontology_invalid` records. The Repair Teacher receives the original medical
text, retrieved ontology context, previous Teacher output, and deterministic
schema or ontology errors. Every repaired output passes the existing GraphIR
parser and `OntologyValidator` before semantic comparison. Repair is disabled
by default and bounded to two attempts, preventing unexpected API charges and
infinite loops. Provider and retrieval errors remain rejected for the R2-04
retry workflow.

Run the deterministic quality gate without Teacher credentials or API calls:

```bash
uv run --extra retrieval python scripts/filter_distillation_dataset.py \
  --input data/distillation/disease_diagnosis/teacher_records.jsonl \
  --accepted-output data/distillation/disease_diagnosis/accepted.jsonl \
  --rejected-output data/distillation/disease_diagnosis/rejected.jsonl \
  --statistics-output data/distillation/disease_diagnosis/filtering_statistics.json
```

Enable bounded repair deliberately when invalid candidates exist:

```bash
uv run --extra retrieval python scripts/filter_distillation_dataset.py \
  --input data/distillation/disease_diagnosis/teacher_records.jsonl \
  --accepted-output data/distillation/disease_diagnosis/accepted.jsonl \
  --rejected-output data/distillation/disease_diagnosis/rejected.jsonl \
  --statistics-output data/distillation/disease_diagnosis/filtering_statistics.json \
  --enable-repair \
  --max-repair-attempts 2
```

Every input record appears exactly once in `accepted.jsonl` or `rejected.jsonl`.
Accepted records retain the final Teacher GraphIR, semantic comparison, original
status, repair history, ontology context, Gold graph, and generation metadata.
Rejected records retain an explicit reason and the available safe diagnostics.
`filtering_statistics.json` reports original status counts, exact entity,
relation, and full semantic match counts, semantic mismatches, repair
candidates, attempted generations, successes, failures, acceptance rate, and
rejection-reason totals. These generated files remain covered by the
`/data/distillation/**` Git ignore rule.

## Release 2 R2-06: Student zero-shot baseline and direct SFT

R2-06 compares the same `Qwen/Qwen3-1.7B` checkpoint before and after direct
supervised fine-tuning on the frozen R2-05 Teacher outputs. Both conditions use
the immutable `student_sft_v1` prompt, deterministic generation, the strict
GraphIR parser, `OntologyValidator`, and the R2-05 exact semantic comparator.
The only post-SFT model difference is the saved R2-06 adapter.

The frozen accepted dataset contains 1,588 train records and has SHA-256
`2b8af6c592ee2fd1ccfff09e43d8d3d3e0df2c65cf06fb6fcbb1ff8cd6c1ab10`.
Preparation validates this checksum against
`data/manifests/disease_diagnosis_distillation_v1.yaml` and fails closed on a
mismatch. It joins accepted records to the authoritative train split by ID and
uses train-file order. Validation and test IDs must be disjoint from all SFT
IDs.

The Student receives `DatasetSample.text` as its entire user message. R2-06
does not render ontology retrieval context, source metadata, Gold GraphIR,
Teacher metadata, semantic comparison results, IDs, or hidden source labels.
The static system prompt describes the four Release 1 entity types, the four
allowed relation signatures, and the exact GraphIR field contract. Those
constraints define the output schema and never provide source facts.

Each assistant target comes only from `final_teacher_output`. Dataset
construction sets `document_id` to `null` because the source ID cannot be
inferred from medical text, and sets `metadata` to `{}` to remove provenance.
Entities and relations remain unchanged. The generated JSONL retains
`sample_id` only as non-rendered trace metadata and is ignored by Git.

Prepare or audit the dataset locally without model dependencies:

```bash
uv run python scripts/prepare_student_sft_dataset.py \
  --train data/processed/disease_diagnosis/train.jsonl \
  --accepted data/distillation/disease_diagnosis/accepted.jsonl \
  --freeze-manifest data/manifests/disease_diagnosis_distillation_v1.yaml \
  --output data/student/disease_diagnosis/student_sft_v1/train.jsonl \
  --manifest-output data/student/disease_diagnosis/student_sft_v1/manifest.json

uv run python scripts/prepare_student_sft_dataset.py --verify-only
```

The derived dataset contains 1,588 records. For the frozen v1 inputs its
deterministic SHA-256 is
`c5506daf4cb9770f2a6012b18f4cfd354d4240ce99c18c198712a167f9bbe3e8`.
The audit parses and ontology-validates every target, requires all 1,588
targets to have a null document ID and empty metadata, and verifies zero
validation or test ID overlap.

Install optional Student dependencies and analyze lengths using the exact Qwen
chat template used for training:

```bash
uv sync --extra student

uv run --extra student python scripts/analyze_student_dataset.py \
  --dataset data/student/disease_diagnosis/student_sft_v1/train.jsonl \
  --manifest data/student/disease_diagnosis/student_sft_v1/manifest.json \
  --model Qwen/Qwen3-1.7B \
  --output data/student/disease_diagnosis/student_sft_v1/token_lengths.json
```

The report includes full-sequence, prompt, and assistant-target min, mean,
median, p90, p95, p99, maximum, and counts above 512, 768, 1024, 1536, and
2048 tokens. Training fails when any sequence exceeds the configured length;
assistant targets are never silently truncated.

Run the required zero-shot validation baseline before evaluating an adapter:

```bash
uv run --extra student python scripts/run_student_inference.py \
  --model Qwen/Qwen3-1.7B \
  --split validation \
  --output data/student/experiments/r2_06/zero_shot_validation_predictions.jsonl \
  --manifest-output data/student/experiments/r2_06/zero_shot_experiment_manifest.json

uv run python scripts/evaluate_student_predictions.py \
  --predictions data/student/experiments/r2_06/zero_shot_validation_predictions.jsonl \
  --split validation \
  --output data/student/experiments/r2_06/zero_shot_validation_metrics.json
```

Long validation runs checkpoint the complete prediction JSONL atomically after
every sample. If a Kaggle notebook or session stops, rerun the same command with
`--resume`:

```bash
uv run --extra student python scripts/run_student_inference.py \
  --model Qwen/Qwen3-1.7B \
  --split validation \
  --max-new-tokens 1536 \
  --output data/student/experiments/r2_06/zero_shot_validation_predictions.jsonl \
  --manifest-output data/student/experiments/r2_06/zero_shot_experiment_manifest.json \
  --resume
```

Resume validates the existing JSONL and experiment manifest, skips every
checkpointed `sample_id`, and processes only the remaining samples. All recorded
statuses count as complete, including `parse_error`, `ontology_invalid`, and
`generation_error`; resume is operational recovery and does not retry, repair,
or reinterpret model-quality failures. Duplicate, malformed, unknown-sample, or
configuration-incompatible checkpoints fail closed. Compatibility covers model
and resolved revision, adapter path, prompt and split, deterministic generation
settings, seed, dataset hash, and output destination. Snapshots always follow
canonical validation order and use a same-directory temporary file with flush,
`fsync`, and atomic replacement.

The same `--resume` behavior applies to post-SFT adapter validation. After a
completed Kaggle run, persist the prediction JSONL and experiment manifest with
Kaggle **Save Version** or publish them as a Kaggle dataset; notebook-local files
can otherwise disappear when the Draft Session resets.

R2-06 inference and evaluation accept the validation split only. The test split
remains sealed for R2-08. Metrics are deterministic counts and rates for
generation success, parse success, ontology validity, exact entities, exact
relations, and exact graph semantics. Evaluation uses no LLM judge, embeddings,
or fuzzy matching.

Both zero-shot and post-SFT inference use `max_new_tokens=1536`. Qwen3-1.7B is
placed entirely on one device for R2-06: CPU uses FP32, CUDA device 0 uses BF16
only when the GPU has native BF16 execution, and other CUDA GPUs use FP16. A
Tesla T4 is SM75 and therefore uses FP16 even when PyTorch reports emulated BF16
support. The model is never automatically sharded across two visible T4 GPUs.

This placement policy follows the five-sample Kaggle measurements: automatic
BF16 with two T4 GPUs took 4m36.758s, automatic BF16 on one T4 took 3m45.459s,
and FP16 on one T4 took 2m41.061s. These timings are operational evidence for
device placement and dtype selection; they are not model-quality metrics.

The tracked experiment config is
`configs/experiments/student_sft_qwen3_1_7b_v1.yaml`. It uses seed 42, three
epochs, maximum sequence length 1152, gradient checkpointing, and PEFT LoRA
with rank 16, alpha 32, dropout 0.05, and these validated Qwen modules:
`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and
`down_proj`. The default is NF4 double-quantized 4-bit QLoRA. CUDA devices use
BF16 only with native hardware support and FP16 otherwise, including Kaggle T4
and P100. CPU uses FP32. The 1152-token limit covers the observed maximum of
1089 across all 1,588 frozen SFT records; three records exceeded 1024. A
configured QLoRA run fails with an actionable error when CUDA or bitsandbytes
is missing; it never silently changes to another experiment type. Set
`quantization.enabled: false` explicitly for non-quantized LoRA.

The full training run saves a native Hugging Face Trainer checkpoint every 10
optimizer steps and retains the three newest complete checkpoints. An optimizer
step happens after eight configured gradient-accumulation micro-batches, so
`save_steps: 10` does not mean every 10 individual micro-batches. Each resumable
checkpoint under `<output-dir>/checkpoints/checkpoint-N/` contains the PEFT
adapter weights and config, Trainer state, optimizer and scheduler state, RNG
state, training arguments, and FP16 scaler state when the runtime uses FP16. A
final adapter directory by itself is not treated as a training checkpoint.

Training loss covers assistant tokens only. System, user, and padding labels
are `-100`; the prompt token sequence must be an exact prefix of the full chat
sequence. The default output saves the PEFT adapter and tokenizer metadata,
without merging it into the base checkpoint.

For a long Kaggle run, set **Persistence = Files only** and write under
`/kaggle/working/`. Start the full run with one intentionally visible GPU and
unbuffered output:

```bash
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

time uv run --extra student python -u \
  scripts/train_student_sft.py \
  --config configs/experiments/student_sft_qwen3_1_7b_v1.yaml \
  --output-dir /kaggle/working/r2_06_training/sft_full
```

After an ordinary Kaggle session restart, restore the persisted Files output
and rerun against the same directory with `--resume`:

```bash
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

time uv run --extra student python -u \
  scripts/train_student_sft.py \
  --config configs/experiments/student_sft_qwen3_1_7b_v1.yaml \
  --output-dir /kaggle/working/r2_06_training/sft_full \
  --resume
```

Resume checks the atomic `training_run_manifest.json`, ignores any newest
checkpoint that was only partly written, selects the latest complete checkpoint
by numeric global step, and delegates model, optimizer, scheduler, scaler, RNG,
epoch, and data-position restoration to `Trainer.train(resume_from_checkpoint=...)`.
It fails closed if the dataset, model/revisions, prompt, seed, selected sample
count, sequence length, training settings, LoRA/QLoRA settings, runtime dtype,
config hash, or output identity differs. If no prior files exist, `--resume`
reports that it is starting fresh. A non-empty prior run with missing, malformed,
or wholly incomplete state is never silently restarted from step zero.

List persisted checkpoint directories and inspect a chosen Trainer global step
without loading model or optimizer files:

```bash
find /kaggle/working/r2_06_training/sft_full/checkpoints \
  -maxdepth 1 \
  -type d \
  -name 'checkpoint-*' \
  -print

python -c 'import json,sys; print(json.load(open(sys.argv[1]))["global_step"])' \
  /kaggle/working/r2_06_training/sft_full/checkpoints/checkpoint-20/trainer_state.json
```

Replace `checkpoint-20` with the checkpoint being inspected. Files-only
persistence protects `/kaggle/working` files across ordinary session restarts,
but it is not an absolute storage guarantee. Export or download the final
adapter, statistics, resolved config, and experiment manifests after training.

Follow the staged Kaggle GPU workflow:

1. Prepare and audit the frozen dataset locally.
2. Upload the repository and generated Student JSONL/manifest to Kaggle.
3. Run the 10-record smoke test and verify model/tokenizer load, 4-bit setup,
   attached LoRA modules, a finite training loss, and saved adapter.
4. Run the 100-record smoke test and verify completion, adapter reload, and
   strict GraphIR parsing from adapter inference.
5. Run the full frozen 1,588-record configuration only after both smoke tests.

```bash
python scripts/train_student_sft.py \
  --config configs/experiments/student_sft_qwen3_1_7b_v1.yaml \
  --max-train-samples 10 \
  --output-dir outputs/r2_06/smoke_10

python scripts/train_student_sft.py \
  --config configs/experiments/student_sft_qwen3_1_7b_v1.yaml \
  --max-train-samples 100 \
  --output-dir outputs/r2_06/smoke_100

python scripts/train_student_sft.py \
  --config configs/experiments/student_sft_qwen3_1_7b_v1.yaml \
  --output-dir outputs/r2_06/qwen3_1_7b_sft_v1
```

Run post-SFT validation with the same base checkpoint and prompt:

```bash
uv run --extra student python scripts/run_student_inference.py \
  --model Qwen/Qwen3-1.7B \
  --adapter outputs/r2_06/qwen3_1_7b_sft_v1/adapter \
  --split validation \
  --output data/student/experiments/r2_06/sft_validation_predictions.jsonl \
  --manifest-output data/student/experiments/r2_06/sft_experiment_manifest.json

uv run python scripts/evaluate_student_predictions.py \
  --predictions data/student/experiments/r2_06/sft_validation_predictions.jsonl \
  --split validation \
  --output data/student/experiments/r2_06/sft_validation_metrics.json
```

Generated Student datasets, token reports, predictions, metrics, model
checkpoints, adapters, logs, and experiment manifests live under
`data/student/` or `outputs/` and remain ignored by Git. Seeds cover Python,
NumPy, PyTorch, and CUDA. Exact GPU training bits can still vary across
hardware and kernels, so the manifests record software, hardware, revisions,
settings, hashes, and the exact ordered sample IDs used.

## Release 2 R2-07: ontology-aware Student KD foundation

R2-07 keeps the R2-06 text-only experiment frozen and introduces the immutable
`student_kd_v1` contract. Its Student input is the medical text plus an
`OntologyContext` retrieved only from that same text. The context contains
deterministically ordered entity types and directed relation signatures; it is
schema guidance and is never medical evidence. Retrieval scores and retrieval
metadata are excluded from the rendered prompt.

The assistant target is the R2-05 accepted Teacher `final_teacher_output`.
Preparation sets only `document_id` to `null`; entities, relations, properties,
provenance, confidence values, and graph metadata remain unchanged. Gold
GraphIR, source metadata, sample IDs, patient identifiers, hidden labels,
Teacher metadata, semantic comparisons, and validation details are never
rendered into the Student input. The builder reads the train split only and
fails closed on duplicate or unknown IDs, malformed targets, text mismatch,
non-train records, or retrieval failure. The validation and test splits are not
inputs to KD dataset preparation, and the test split remains sealed for R2-08.

Prepare a ten-record CPU smoke dataset with the existing R2-03 index:

```bash
uv run --extra retrieval --extra student python \
  scripts/prepare_student_kd_dataset.py \
  --limit 10
```

The defaults write
`data/student/disease_diagnosis/student_kd_v1/train.jsonl` and
`data/student/disease_diagnosis/student_kd_v1/manifest.json`. The manifest
records source, retrieval configuration, and index checksums; counts; the
planned model and seed; formatter versions; target sanitization; and the output
SHA-256. Generated Student data remains ignored by Git.

The planned fair comparison uses `Qwen/Qwen3-1.7B`, seed 42, and the same
training, LoRA, QLoRA, checkpoint, and resume settings as R2-06. These settings
are tracked in
`configs/experiments/student_kd_qwen3_1_7b_v1.yaml`. No R2-07 training has been
run.

```bash
uv run --extra student python scripts/analyze_student_kd_dataset.py \
  --dataset data/student/disease_diagnosis/student_kd_v1/train.jsonl \
  --manifest data/student/disease_diagnosis/student_kd_v1/manifest.json \
  --output data/student/disease_diagnosis/student_kd_v1/token_length_statistics.json
```

R2-07-02 generated and audited all 1,588 train records using the real R2-03
SentenceTransformer and FAISS index. The resulting deterministic JSONL has
SHA-256
`656da837aa7b768714ac67e2ad1f7ce94bb0160bbaabad287bbb2644cc4dbce2`;
a second full build was byte-identical. Every record matched its accepted
Teacher target after only `document_id` sanitization, parsed as GraphIR, passed
ontology validation, and passed the metadata leakage audit.

Real `Qwen/Qwen3-1.7B` tokenizer analysis with the training chat template and
`enable_thinking=False` measured 677 minimum, 729.47 mean, 691 median, 790.65
p95, 822 p99, and 1003 maximum full-sequence tokens. No sequence exceeded 1024
or any higher audited threshold. The measured result supports keeping
`max_seq_length: 1152`; targets require no truncation and the config remains
unchanged. Sequence-length risk relative to the completed R2-06 experiment is
low, but the R2-07 QLoRA path must still pass a single-T4 smoke10 before
smoke100 or full training.

### R2-07-03 ontology-aware KD training path

R2-07 training has a dedicated entry point and never changes the frozen R2-06
path. It reads only the canonical `student_kd_v1` train JSONL and verifies its
SHA-256 before loading the model. The tokenizer renders the system and user
messages with `add_generation_prompt=True` and the complete conversation with
`add_generation_prompt=False`, both with `enable_thinking=False`. Training is
allowed only when the first token sequence is an exact prefix of the second.

Labels for the complete system, medical text, ontology context, and assistant
opening header are `-100`. The entire assistant suffix is supervised, including
the GraphIR JSON and the tokenizer's closing/end control token. This is the same
assistant-suffix policy as R2-06. Batch padding labels are also `-100`. An empty
assistant suffix, malformed labels, a non-null target `document_id`, an
overlength sequence, or any silent truncation fails the run.

The CPU-only preprocessing audit loads the tokenizer but no model weights:

```bash
uv run --extra student python scripts/audit_student_kd_preprocessing.py \
  --local-files-only \
  --output data/student/disease_diagnosis/student_kd_v1/preprocessing_audit.json
```

The completed 1,588-record audit found zero truncated, zero zero-supervision,
and zero malformed-label records. Maximum sequence length was 1,003. Supervised
token counts were 327 minimum, 373.27 mean, and 640 maximum; supervised
fractions were 0.48105 minimum, 0.50968 mean, and 0.63809 maximum. The safe
artifact contains aggregate data and the first ten sample IDs/counts, without
medical text or target JSON.

The R2-07 loader requires one visible CUDA device, uses `device_map={"": 0}`
and a concrete runtime dtype, and keeps 4-bit NF4 double quantization. It reuses
the native-BF16 hardware helper, so a Tesla T4 resolves to FP16 even when a
PyTorch build reports emulated BF16 support. All seven configured LoRA module
suffixes must match before Trainer creation. The manifest records those match
counts plus trainable and total parameter counts.

For a fresh Kaggle environment, use this bootstrap cell. It removes only the
reconstructable virtual environment, not data, artifacts, or training outputs:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/MedText2KG
export UV_LINK_MODE=copy
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

rm -rf .venv
uv sync --extra student
uv pip install --python .venv/bin/python wrapt
```

Run the first deterministic ten records on a single Kaggle T4 with:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/MedText2KG
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

time uv run --extra student python -u scripts/train_student_kd.py \
  --config configs/experiments/student_kd_qwen3_1_7b_v1.yaml \
  --output-dir /kaggle/working/r2_07_training/smoke10 \
  --max-train-samples 10
```

Ten samples produce five dataloader batches per epoch. With accumulation 8,
Trainer performs one optimizer update per epoch and three updates over three
epochs. Therefore smoke10 cannot reach the unchanged save interval of 10 and
cannot produce `checkpoint-10`. It validates the full training/adapter path,
while real checkpoint restoration is deferred to the later smoke100 gate.

Inspect smoke10 without printing training examples:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/MedText2KG
OUT=/kaggle/working/r2_07_training/smoke10
test -s "$OUT/adapter/adapter_config.json"
test -s "$OUT/adapter/adapter_model.safetensors"
test -s "$OUT/training_statistics.json"
test -s "$OUT/experiment_manifest.json"
test -s "$OUT/training_run_manifest.json"
find "$OUT/checkpoints" -maxdepth 1 -type d -name 'checkpoint-*' -print 2>/dev/null || true
uv run --extra student python - "$OUT" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
stats = json.loads((root / "training_statistics.json").read_text())
run = json.loads((root / "training_run_manifest.json").read_text())
final = json.loads((root / "experiment_manifest.json").read_text())
print(json.dumps({
    "global_step": stats["global_step"],
    "expected_optimizer_steps": stats["expected_optimizer_steps"],
    "epoch": stats["epoch"],
    "train_loss": stats["train_loss"],
    "dtype": final["dtype"],
    "dataset_sha256": run["dataset_sha256"],
    "max_train_samples": run["max_train_samples"],
    "max_seq_length": run["max_seq_length"],
    "masking_policy": run["masking_policy"],
    "target_only_supervision": run["target_only_supervision"],
    "truncation_count": run["preprocessing"]["truncation_count"],
}, indent=2, sort_keys=True))
PY
du -sh "$OUT"
```

Do not pass `--resume` to smoke10 after it completes because no checkpoint can
exist. Once smoke100 is authorized and has written a complete checkpoint, its
native Trainer resume command will be:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/MedText2KG
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

time uv run --extra student python -u scripts/train_student_kd.py \
  --config configs/experiments/student_kd_qwen3_1_7b_v1.yaml \
  --output-dir /kaggle/working/r2_07_training/smoke100 \
  --max-train-samples 100 \
  --resume
```

Resume compares the dataset/config hashes, ordered sample digest, maximum sample
limit, model and tokenizer/chat-template identity, prompt/masking policy,
training and LoRA/QLoRA settings, dtype, checkpoint policy, and resolved output
directory. It then calls `trainer.train(resume_from_checkpoint=...)` without
disabling Trainer's deterministic data skipping.

### R2-07-04 ontology-aware validation inference

R2-07 inference has a dedicated validation-only entry point. For each canonical
sample it passes exactly `sample.text` to the frozen R2-03 retriever, then calls
`build_student_kd_messages(sample.text, ontology_context)`. The existing
`student_kd_v1` renderer supplies medical text plus schema guidance; retrieval
scores and trace metadata are not rendered. Gold, source metadata, sample ID,
Teacher output, semantic comparisons, and evaluation results never enter the
model prompt. The sample ID remains prediction trace metadata only.

The Qwen chat template receives the two system/user messages with
`add_generation_prompt=True` and `enable_thinking=False`. Generation is frozen
at `do_sample=False` and `max_new_tokens=1536`, without temperature, top-p, or
top-k settings. Output must pass the existing strict Student GraphIR parser as
exactly one JSON object. Arrays, Markdown fences, surrounding prose, reasoning,
aliases, and malformed GraphIR are recorded as `parse_error`; no repair or
normalization is attempted.

The inference manifest records the validation SHA, ordered sample digest,
prompt and ontology-rendering versions, retrieval-config SHA, all five R2-03
index checksums, model/tokenizer revision, adapter config/weight checksums,
runtime dtype, and generation settings. These values participate in resume
compatibility. Every completed status, including `parse_error`, is atomically
checkpointed and skipped on resume.

The local CPU-only prompt audit uses real SentenceTransformer/FAISS retrieval
without loading Qwen weights:

```bash
uv run --extra retrieval --extra student python \
  scripts/audit_student_kd_inference_inputs.py --limit 5
```

It verified the first five canonical validation IDs as
`disease_diagnosis:2`, `disease_diagnosis:7`, `disease_diagnosis:20`,
`disease_diagnosis:24`, and `disease_diagnosis:41`. All five retrievals and
prompt constructions succeeded with no duplicate or sample-ID leakage.

Run smoke100-adapter inference on those five samples in Kaggle:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/MedText2KG
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

uv run --extra retrieval --extra student python -u \
  scripts/run_student_kd_inference.py \
  --model Qwen/Qwen3-1.7B \
  --adapter /kaggle/working/r2_07_training/smoke100/adapter \
  --split validation \
  --limit 5 \
  --max-new-tokens 1536 \
  --output data/student/experiments/r2_07/smoke100_validation5_predictions.jsonl \
  --manifest-output data/student/experiments/r2_07/smoke100_validation5_manifest.json
```

The first run must not use `--resume`. Inspect trace IDs, statuses, and actual
output token counts without printing clinical text or raw model output:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/MedText2KG
PRED=data/student/experiments/r2_07/smoke100_validation5_predictions.jsonl

uv run --extra retrieval --extra student python - "$PRED" <<'PY'
from collections import Counter
import sys

from medtext2kg.student.evaluation import load_predictions_jsonl

rows = list(load_predictions_jsonl(sys.argv[1]))
ids = [row.sample_id for row in rows]
counts = Counter(ids)
tokens = [row.output_token_count for row in rows if row.output_token_count is not None]
print({
    "records": len(rows),
    "unique_ids": len(counts),
    "duplicates": sum(count - 1 for count in counts.values() if count > 1),
    "statuses": dict(sorted(Counter(row.status.value for row in rows).items())),
    "min_output_tokens": min(tokens) if tokens else None,
    "max_output_tokens": max(tokens) if tokens else None,
    "output_tokens_gte_1536": sum(count >= 1536 for count in tokens),
    "sample_ids": ids,
})
PY
```

Create an exact byte-preserving five-row evaluator dataset and use the existing
validation evaluator only after generation finishes:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/MedText2KG

uv run --extra student python scripts/create_validation_subset.py \
  --input data/processed/disease_diagnosis/validation.jsonl \
  --output /kaggle/working/r2_07_validation5.jsonl \
  --limit 5

uv run --extra student python scripts/evaluate_student_predictions.py \
  --split validation \
  --dataset /kaggle/working/r2_07_validation5.jsonl \
  --predictions data/student/experiments/r2_07/smoke100_validation5_predictions.jsonl \
  --output data/student/experiments/r2_07/smoke100_validation5_metrics.json
```

If inference is interrupted, rerun the identical inference command with
`--resume`. The validation5 sanity run does not establish final model quality;
full 208-sample validation and the sealed test split remain outside R2-07-04.

## Release 2 R2-08-01: frozen final evaluation and text-only KD ablation

R2-08 freezes this three-model comparison before the test split is unsealed:

| Label | Model | Model-visible input | Training target |
| --- | --- | --- | --- |
| A | Direct SFT | medical text | frozen R2-06 target contract |
| B | Text-only response-level KD | medical text | exact accepted Teacher target used by R2-07 |
| C | Ontology-aware response-level KD | medical text plus retrieved OntologyContext | exact accepted Teacher target used by R2-07 |

R2-07 and model B use response-level distillation. They do not use Teacher
logits, hidden states, or token distributions. A vs B estimates the contribution
associated with response-level KD targets, B vs C estimates the contribution
associated with ontology-aware conditioning, and A vs C compares the frozen
Direct SFT baseline with the full method. These are controlled comparisons and
do not establish causal isolation beyond the frozen design.

The immutable `student_kd_text_only_v1` prompt preserves the strict GraphIR
JSON contract while rendering `DatasetSample.text` as the complete user
message. It does not render OntologyContext, sample IDs, source metadata, Gold,
Teacher metadata, retrieval results, or semantic diffs. The derived dataset
preserves all 1,588 R2-07 IDs in the same order and preserves every assistant
target byte for byte; only the ontology-context input is removed. Its source
R2-07 SHA-256 is
`656da837aa7b768714ac67e2ad1f7ce94bb0160bbaabad287bbb2644cc4dbce2`.

The full real-tokenizer audit found sequence lengths min 487, mean 539.691,
p50 501, p95 600.65, p99 632, and max 813. No record exceeds 1,024 or 1,152
tokens. Truncation, zero-supervision, and malformed-label counts are all zero,
so `max_seq_length=1152` remains frozen. The optimization objective remains
`assistant_target_only_v1`: system/user/generation-marker tokens are masked,
and the same assistant suffix policy as R2-07 is supervised.

The machine-readable protocol is
`configs/experiments/r2_08_final_evaluation_v1.yaml`. It freezes model and
adapter identities where known, prompt versions, deterministic generation
(`enable_thinking=false`, `do_sample=false`, `max_new_tokens=1536`), strict
parsing, no repair, ontology validation, the existing exact semantic comparator,
the five R2-03 index checksums, resume behavior, and these metrics:
generation success, parse success, ontology validity, entity exact match,
relation exact match, and semantic exact match.

Test loading is default-closed in code. It requires both `allow_test=True` and
the exact frozen protocol ID `r2_08_final_evaluation_v1` before the requested
data path is read. Test results cannot be used for model selection,
hyperparameter tuning, prompt modification, retraining, or output repair. The
test split remains sealed until this protocol is reviewed. R2-08-01 does not
open, count, hash, inspect, or run inference on it.

Paired utilities join models by `sample_id` and report both-correct,
first-wrong/second-correct (`n01`), first-correct/second-wrong (`n10`), and
both-wrong counts for parse success, ontology validity, entity EM, relation EM,
and semantic EM. They include absolute accuracy difference and a dependency-free
two-sided exact binomial McNemar p-value. Error analysis reuses exact semantic
diffs and categorizes missing/extra entities, wrong entity types,
missing/extra relations, wrong relation types, wrong endpoints, parse failures,
ontology-invalid output, and semantic mismatches. No final test result is
claimed here.

Run the next-stage dataset creation and real-tokenizer audit:

```bash
uv run --extra retrieval --extra student python \
  scripts/prepare_student_kd_text_only_dataset.py

uv run --extra retrieval --extra student python \
  scripts/audit_student_kd_text_only.py
```

Run smoke10 on one visible Kaggle GPU; the expected optimizer-step count is 3:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --extra student python -u \
  scripts/train_student_kd_text_only.py \
  --config configs/experiments/student_kd_text_only_qwen3_1_7b_v1.yaml \
  --output-dir /kaggle/working/r2_08_text_only_kd/smoke10 \
  --max-train-samples 10
```

Run smoke100; the expected optimizer-step count is 21:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --extra student python -u \
  scripts/train_student_kd_text_only.py \
  --config configs/experiments/student_kd_text_only_qwen3_1_7b_v1.yaml \
  --output-dir /kaggle/working/r2_08_text_only_kd/smoke100 \
  --max-train-samples 100
```

Run the full 1,588-record ablation; the expected optimizer-step count is 300:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --extra student python -u \
  scripts/train_student_kd_text_only.py \
  --config configs/experiments/student_kd_text_only_qwen3_1_7b_v1.yaml \
  --output-dir /kaggle/working/r2_08_text_only_kd/full1588
```

These commands stop before final test access. Test-opening commands remain
blocked until R2-08-01 is reviewed and the protocol freeze is accepted.

### R2-08-02 Model B validation inference

Model B now has a validation-only inference path:

```text
DatasetSample.text
    -> student_kd_text_only_v1
    -> Qwen chat template
    -> Qwen/Qwen3-1.7B + frozen text-only KD adapter
    -> deterministic generation
    -> strict GraphIR parser
    -> OntologyValidator
    -> atomic StudentPrediction checkpoint
```

The prompt builder receives exactly `sample.text`; Model B does not instantiate
an ontology retriever or record ontology-index identity. Generation is frozen at
`enable_thinking=false`, `do_sample=false`, and `max_new_tokens=1536`, with no
sampling-only arguments and no repair path. The adapter loader fails closed
unless `adapter_config.json` and `adapter_model.safetensors` match the frozen
Model B SHA-256 values recorded in the final protocol.

The inference manifest records experiment, base-model and resolved revision,
tokenizer revision and chat-template hash, adapter hashes, validation-dataset
hash, ordered selected-ID digest, runtime dtype, prompt/formatter versions,
generation settings, output path, and progress. Every completed status is an
atomic checkpoint and is skipped on resume. Duplicate or unknown persisted IDs
and incompatible resume identities fail closed.

The CLI accepts validation only and rejects the canonical sealed `test.jsonl`
path before reading it:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --extra student python -u \
  scripts/run_student_kd_text_only_inference.py \
  --model Qwen/Qwen3-1.7B \
  --adapter /kaggle/working/r2_08_text_only_kd/full1588/adapter \
  --split validation \
  --limit 5 \
  --max-new-tokens 1536 \
  --output data/student/experiments/r2_08/model_b_validation5_predictions.jsonl \
  --manifest-output data/student/experiments/r2_08/model_b_validation5_manifest.json
```

This validation run is intended for Kaggle. Local development uses fake model,
tokenizer, PEFT, and CUDA objects and does not load Qwen weights or run inference.

### R3-06 robust Student knowledge distillation

The R3 robust Student mixture and its matched text-only and ontology-aware
training contracts are documented in [docs/r3/robust_student_kd_v1.md](docs/r3/robust_student_kd_v1.md).
The deterministic builder uses only verified R3-03/R3-04 train artifacts;
`--dry-run` validates prompts, Gold GraphIR targets, provenance, parent identity
declarations, and checkpoint safety without loading model weights. Full runs
continue from the frozen R2 parent adapter declared in each config and fail
closed if it is unavailable or has the wrong SHA.

### R2-08-03 final test orchestration and paired analysis

The final runner keeps the canonical test split sealed by default. Both `run`
and `analyze` require `--allow-test` plus the exact protocol ID
`r2_08_final_evaluation_v1` before the test path is opened or hashed. The three
existing validation engines remain validation-only; an authorized adapter gives
each engine a minimal sample containing only the canonical trace ID and medical
text. Gold GraphIR and source metadata never enter inference, and each engine
continues to call its existing frozen prompt builder, strict parser, and
ontology validator without repair.

Run A, B, and C separately so each model has independent atomic checkpoints and
resume state. Replace only the three adapter locations with the mounted frozen
artifacts whose hashes appear in the protocol:

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

uv run --extra retrieval --extra student python -u \
  scripts/run_r2_08_final_test.py run \
  --allow-test \
  --protocol-id r2_08_final_evaluation_v1 \
  --model-label A \
  --adapter /kaggle/input/r2-08-frozen-models/model_a_adapter

uv run --extra retrieval --extra student python -u \
  scripts/run_r2_08_final_test.py run \
  --allow-test \
  --protocol-id r2_08_final_evaluation_v1 \
  --model-label B \
  --adapter /kaggle/input/r2-08-frozen-models/model_b_adapter

uv run --extra retrieval --extra student python -u \
  scripts/run_r2_08_final_test.py run \
  --allow-test \
  --protocol-id r2_08_final_evaluation_v1 \
  --model-label C \
  --adapter /kaggle/input/r2-08-frozen-models/model_c_adapter \
  --retrieval-config configs/ontology_retrieval.yaml \
  --ontology-index data/processed/ontology_index
```

The default input is `data/processed/disease_diagnosis/test.jsonl`; the default
output directory is `data/student/experiments/r2_08/final_test`. A pre-existing
prediction, manifest, or metrics artifact is never reset implicitly. Resume an
interrupted model by rerunning its identical command with `--resume`. Resume
compatibility covers protocol, adapter, prompt/input contract, generation
settings, tokenizer/model identity, dataset hash and ordered-ID digest, runtime
dtype, paths, seed, and the frozen ontology index for C. Every prior terminal
status, including parse and ontology failures, is preserved.

After all three runs finish, compute aligned metrics and paired statistics:

```bash
uv run --extra retrieval --extra student python -u \
  scripts/run_r2_08_final_test.py analyze \
  --allow-test \
  --protocol-id r2_08_final_evaluation_v1
```

Analysis requires each prediction file to contain every canonical test ID
exactly once and in canonical order, and requires A/B/C order to match. It
writes per-model metrics plus `final_comparison.json`. For A vs B, B vs C, and
A vs C, the summary contains paired results for parse success, ontology
validity, entity exact match, relation exact match, and semantic exact match.
Each result contains the 2x2 paired contingency, right-minus-left absolute
accuracy delta, and dependency-free exact two-sided McNemar p-value. Zero
discordant pairs produce `p=1.0`; equal perfect models do not receive an
invented significance claim.

Finally, hash the ten generated model/comparison artifacts without reopening
the test dataset:

```bash
uv run --extra retrieval --extra student python -u \
  scripts/run_r2_08_final_test.py integrity
```

This writes `artifact_integrity.json`. Test metrics remain final reporting only:
the protocol forbids model selection, prompt changes, hyperparameter tuning,
retraining, and output repair based on test observations.

## Artifact contract and acceptance tiers

Research artifacts are not committed to Git. Their required paths, verified
hashes, record counts, index metadata, provenance, and access restrictions are
listed in [`configs/artifacts/r5_artifact_contract_v1.yaml`](configs/artifacts/r5_artifact_contract_v1.yaml).
The contract is descriptive only: the preflight command never downloads,
rebuilds, or mutates an artifact.

Run the read-only preflight before artifact-backed tests:

```bash
uv run python scripts/preflight_artifacts.py \
  --contract configs/artifacts/r5_artifact_contract_v1.yaml \
  --tier artifact_backed
```

The command returns deterministic JSON for the selected tier and a non-zero
exit status for missing, changed, incomplete, or unauthorized artifacts.
Sealed held-out data is never opened unless the operator selects
`sealed_final_evaluation` and explicitly supplies `--allow-sealed-test`; the
current contract intentionally leaves its restore source and checksum as
owner-required fields. `hermetic` selects no artifact files, so it cannot be
blocked by unavailable sealed data.

The test ownership is explicit:

- `hermetic`: tracked source and synthetic fixtures only;
- `artifact`: generated or frozen research artifacts after preflight;
- `sealed`: explicit held-out evaluation authorization;
- `integration`: disposable Neo4j/Redis only.

The read-only collection inventory records every test's markers, service
fixtures, selected acceptance commands, and sealed authorization requirement:

```bash
uv run python scripts/pytest_tier_inventory.py tests \
  --output /tmp/medtext2kg-pytest-tier-inventory.json
```

Pytest skips tests marked `sealed` by default before fixtures can open a
held-out file. Running that tier requires an explicit owner-authorized flag:
`uv run pytest tests -m sealed --allow-sealed-test`.

For a clean-source browser run, extract the archive into its own temporary
directory, install the locked frontend dependencies there with
`npm --prefix frontend ci`, and run the isolated runner. The runner rejects a
symlinked `frontend/node_modules`. A source archive without `.git` must be
invoked with `--source-archive`, `--source-archive-sha256`,
`--source-commit-sha`, and `--source-repository`. The runner compares the
archive tree with the claimed commit in that independent repository and checks
the extracted source before recording
`provenance.source=verified_archive_git_bound`. An injected SHA is never
described as recovered Git history.

For artifact-backed acceptance, provide an explicitly authorized artifact root
that is outside both the repository and the extracted source tree:

```bash
uv run python scripts/run_r5_acceptance.py \
  --source-archive /path/to/medtext2kg.tar \
  --source-archive-sha256 <archive-sha256> \
  --source-commit-sha <commit-sha> \
  --source-repository /path/to/independent/clone \
  --artifact-root /path/to/verified/artifact-root
```

The harness runs contract preflight against that root before copying only the
selected, declared files into an isolated temporary snapshot. It verifies
SHA-256 values and permissions before tests, verifies them again afterward,
and rejects shared storage or symlinks. It never copies from the current
worktree, stages sealed test data, or trusts unlisted files. Missing or
invalid files and unresolved owner metadata are reported as separate
artifact-provenance blockers. The lockfile requires
Node `>=22.12.0`; acceptance records the actual Node/npm versions. In addition
to import checks, it executes the real FAISS and PyTorch nodes
`tests/test_ontology_index.py::test_real_faiss_backend_build_search_save_and_reload_when_installed`
and `tests/test_student_kd_training.py::test_padding_labels_are_always_ignored`.
