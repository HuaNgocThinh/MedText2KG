# MedText2KG

**Medical Ontology-Aware Text-to-Knowledge-Graph using Teacher–Student LLM**

---

## Project Goal

The primary goal of MedText2KG is to convert unstructured medical and clinical text into an ontology-valid, clinically grounded medical knowledge graph stored in Neo4j.

---

## Current Release

**Release 1** (Bootstrap & Deterministic Knowledge Graph Pipeline Foundation).

> [!NOTE]
> Release 1 focuses strictly on Teacher LLM extraction, intermediate representation (IR), ontology validation, deterministic Cypher query generation, and Neo4j ingestion.

---

## Release 1 Pipeline

```text
Medical Text
    ↓
Teacher LLM (Provider-Agnostic Extraction)
    ↓
Medical Graph IR (Pydantic Intermediate Representation)
    ↓
Ontology Validator (Schema & Constraint Check)
    ↓
Cypher Generator (Deterministic Cypher Statement Builder)
    ↓
Neo4j Knowledge Graph
```

---

## Planned Architecture (Release 2+)

* **Student LLM & Distillation**: Student model fine-tuning, QLoRA, and knowledge distillation from Teacher LLM are scheduled for **Release 2** and are intentionally not part of Release 1.
* **Extended Medical Ontologies**: Future releases will incorporate UMLS, SNOMED-CT, and vector-based ontology retrieval (Ontology RAG / FAISS).
* **Frontend**: Streamlit or web exploration interfaces will be introduced in subsequent phases.

---

## Repository Structure

```text
medtext2kg/
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
├── .env.example
├── docker-compose.yml
├── configs/
│   ├── app.yaml
│   ├── ontology.yaml
│   └── teacher.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   ├── synthetic/
│   ├── distillation/
│   └── evaluation/
├── src/
│   └── medtext2kg/
│       ├── __init__.py
│       ├── config.py
│       ├── schemas/
│       ├── preprocessing/
│       ├── ontology/
│       ├── llm/
│       ├── validation/
│       ├── cypher/
│       ├── graph/
│       └── api/
│           ├── __init__.py
│           └── main.py
├── scripts/
└── tests/
    ├── __init__.py
    ├── test_health.py
    └── test_config.py
```

---

## Local Setup

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- Docker and Docker Compose (for Neo4j)

### 1. Install Dependencies

```bash
uv sync
```

### 2. Environment Configuration

Copy the example environment file and adjust variables as needed:

```bash
cp .env.example .env
```

### 3. Start Neo4j Database

```bash
docker compose up -d
```

Neo4j Browser will be accessible at: `http://localhost:7474`
Bolt port: `bolt://localhost:7687`

### 4. Run Tests

```bash
uv run pytest
```

### 5. Run Linter & Formatter Check

```bash
uv run ruff check .
```

### 6. Run FastAPI Application

```bash
uv run uvicorn medtext2kg.api.main:app --reload
```

Health check endpoint:
```bash
curl http://localhost:8000/health
```
Response:
```json
{
  "status": "ok",
  "service": "medtext2kg"
}
```

## Medical Ontology MVP

The current implementation provides the Release 1 ontology, Graph IR, deterministic
ontology validation, parameterized Cypher generation, graph persistence, and the first
provider-neutral Teacher LLM extraction path.

`configs/ontology.yaml` defines exactly four entity types: `Patient`, `Disease`,
`Drug`, and `Symptom`. The supported directed relationships are:

| Relation | Domain | Range |
| --- | --- | --- |
| HAS_DISEASE | Patient | Disease |
| HAS_SYMPTOM | Patient | Symptom |
| TAKES | Patient | Drug |
| TREATS | Drug | Disease |

Patients require a string `patient_id`. Diseases, drugs, and symptoms require a
string `name`, with optional string `concept_id` and `surface_form`. Relationships
support optional `confidence` (float), `temporal` (string), and `provenance` (object),
plus boolean `negated`, defaulting to false. `TAKES` also permits optional `dose`
(number), `unit` (string), and `frequency` (string). Cardinality is not constrained.

```python
from medtext2kg.ontology.loader import load_ontology

ontology = load_ontology()  # Or supply a YAML file path.
for relation in ontology.relation_types:
    print(relation.name, relation.domain, relation.range)
```

The loader returns an `Ontology` containing typed entity, relation, and property
definitions. Invalid YAML, unknown fields, invalid property types/defaults,
duplicate definition names, and unknown domain/range types raise `OntologyLoadError`
with the configuration path and validation details. Explicit relative paths resolve
from the working directory; the default path locates the repository configuration.
`load_ontology_config()` also returns this typed object.

## Graph Intermediate Representation

`GraphIR`, `MedicalEntity`, `MedicalRelation`, and `Provenance` are Pydantic models
in `src/medtext2kg/schemas/`. Relations reference graph-local entity IDs through
`source` and `target`. Display names belong in `canonical_name` and `surface_form`.
Duplicate entity IDs and references to missing entities are rejected.

```python
from medtext2kg.schemas.graph import GraphIR

payload = {
    "document_id": "doc_1",
    "entities": [
        {"id": "patient_1", "type": "Patient", "properties": {"patient_id": "P001"}},
        {"id": "disease_1", "type": "Disease", "canonical_name": "Hypertension",
         "surface_form": "high blood pressure"},
    ],
    "relations": [
        {"source": "patient_1", "relation": "HAS_DISEASE", "target": "disease_1"},
    ],
    "metadata": {},
}
graph = GraphIR.model_validate(payload)
encoded = graph.model_dump_json(indent=2, exclude_none=True)
assert GraphIR.model_validate_json(encoded) == graph
```

Confidence on entities and relations must be a finite number between 0 and 1.
Provenance optionally holds `document_id`, `sentence_id` (string IDs), `text_span`
(a start/end pair of zero-based, half-open character offsets), and `source_text`.
Entity and relation `properties`, and graph `metadata`, hold JSON-compatible values.
Each field has an independent collection default.

The ontology's `name` corresponds to an entity's `canonical_name`; `concept_id` and
`surface_form` have dedicated entity fields. Relation confidence, negation,
temporality, and provenance also have dedicated fields; dosage attributes belong in
relation `properties`. Producers should use those dedicated fields for shared
attributes. Ontology-specific entity/relation types, properties, property datatypes,
and domain/range checks are enforced by the ontology validator. Pydantic handles local
structure and confidence constraints; cross-record checks happen in the validator so it
can collect all repairable errors in one result.

The Teacher LLM produces Graph IR rather than raw Cypher because **Graph IR can be
validated deterministically before generating database commands**. This keeps
extraction independent of database syntax and provides a structured boundary for
ontology validation and deterministic command generation.

`tests/conftest.py` provides three synthetic graph examples: a patient with
hypertension, a patient taking amlodipine, and amlodipine treating hypertension.

## Deterministic Ontology Validation

`OntologyValidator` checks a parsed `GraphIR` entirely in memory. It does not call an
LLM, a database, or any external service. A validation result contains a stable list of
structured errors with rule codes and enough entity, relation, property, expected-type,
and actual-type context for a future repair component.

```python
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.validation.ontology_validator import OntologyValidator

validator = OntologyValidator(load_ontology())
result = validator.validate(graph)
if not result.is_valid:
    for error in result.errors:
        print(error.code, error.message, error.details)
```

Validation covers allowed entity and relation types, duplicate entity IDs, missing
relation endpoints, relation domain/range, supported properties, and property datatypes.
Negation is relation metadata, so `negated=true` does not invalidate an otherwise valid
relation.

## Deterministic Cypher Generation

`CypherGenerator` validates Graph IR and emits node statements followed by relationship
statements in input order. It never calls an LLM or database. Patient nodes use
`patient_id` as identity. Disease, Drug, and Symptom nodes prefer `concept_id` and fall
back to `canonical_name`.

```python
from medtext2kg.cypher.generator import CypherGenerator

statements = CypherGenerator().generate(graph)
for statement in statements:
    driver_session.run(statement.query, statement.parameters)
```

Only the four Release 1 relationship types can enter query syntax. All identity values,
names, entity properties, relationship metadata, and `TAKES` dosage fields are passed as
Cypher parameters. The LLM produces Graph IR and never produces production Cypher.

## Local Neo4j Infrastructure

Docker Compose runs the official Neo4j Community image with Browser on port `7474`, Bolt
on port `7687`, and persistent data in the named volume `medtext2kg_neo4j_data`. Copy
`.env.example` to `.env` and choose a local password before starting the service. The
ignored `.env` file supplies credentials without committing them.

`Neo4jClient` uses the official synchronous Python driver. It creates one reusable,
thread-safe driver and a short-lived session for each managed read or write transaction.

```python
from medtext2kg.graph.client import Neo4jClient

with Neo4jClient.from_settings() as client:
    client.verify_connectivity()
    rows = client.execute_read(
        "MATCH (d:Disease {concept_id: $concept_id}) RETURN d",
        {"concept_id": "D001"},
    )
```

`execute_read()` and `execute_write()` return materialized records as dictionaries.
`close()` is idempotent, and operations after closing fail immediately.

## Graph Persistence

`GraphRepository` is the only application path from Graph IR to Neo4j. It validates the
whole graph first, generates every parameterized Cypher statement before the first write,
then executes those statements through `Neo4jClient`. Invalid graphs return a structured
result containing all validation errors and never reach either generation or database
write operations.

```python
from medtext2kg.graph.client import Neo4jClient
from medtext2kg.graph.repository import GraphRepository

with Neo4jClient.from_settings() as client:
    result = GraphRepository(client).persist(graph)
```

The manual example prints its validation result, generated Cypher, and parameters without
connecting to Neo4j:

```bash
uv run python scripts/demo_graph_insert.py
```

After configuring `.env` and starting Neo4j, pass `--persist` to write the same example:

```bash
uv run python scripts/demo_graph_insert.py --persist
```

Live database coverage uses the `integration` pytest marker. It skips cleanly when Neo4j
cannot be reached and can be selected explicitly with `uv run pytest -m integration`.

## Teacher LLM Extraction

`TeacherLLM` depends on the provider-neutral `LLMProvider` interface. The first provider
uses plain HTTP against an OpenAI-compatible Chat Completions endpoint, so application
business logic does not depend on a vendor SDK. Configure it through `.env`:

```dotenv
TEACHER_PROVIDER=openai_compatible
TEACHER_BASE_URL=https://api.openai.com/v1
TEACHER_API_KEY=replace-with-your-key
TEACHER_MODEL=gpt-4o-mini
TEACHER_TIMEOUT=60
```

The API key is represented as a masked `SecretStr`, is never included in provider errors,
and must remain in the ignored `.env` file. Build a teacher from environment settings and
extract Graph IR as follows:

```python
from medtext2kg.llm.teacher import create_teacher

with create_teacher() as teacher:
    graph = teacher.extract(
        "The patient denies chest pain.",
        document_id="document-1",
    )
```

Prompt version `medtext2kg-teacher-v1` contains the Release 1 ontology and conservative
medical extraction rules. It preserves explicit negation and temporal context, excludes
unsupported family-history facts, and forbids inferred diagnoses, invented entities,
invented relationships, commentary, and Cypher. Provider JSON is parsed into `GraphIR`
before it can enter deterministic validation or persistence. Unit tests use mocked HTTP
and provider responses; they require no paid or live model API.

## Validated Medical Extraction Service

`MedicalExtractionService` is the application boundary for the complete extraction path.
It calls the configured Teacher, parses its JSON into Pydantic `GraphIR`, and runs the
deterministic `OntologyValidator`. A successful result contains `graph`, `validation`,
and `teacher_metadata`. Metadata is limited to the provider, model, prompt version,
finish reason, and latency; generated reasoning is neither requested nor retained.

```python
from medtext2kg.services.extraction import create_extraction_service

with create_extraction_service() as service:
    result = service.extract(
        "The patient denies chest pain.",
        document_id="document-1",
    )

assert result.validation.is_valid
print(result.graph.model_dump_json(indent=2))
```

Known failures raise `ExtractionServiceError` with a serializable `ExtractionFailure`.
Its stable codes distinguish provider errors, timeouts, malformed JSON, invalid Graph IR,
forbidden Cypher output, and ontology violations. The original exception remains attached
as the exception cause, while provider response bodies and secrets are excluded. Parsed
but ontology-invalid graphs include the complete deterministic validation result for a
future repair workflow.

Run the manual extraction demo after configuring the Teacher environment variables:

```bash
uv run python scripts/demo_teacher_extraction.py
uv run python scripts/demo_teacher_extraction.py \
  --text "The patient takes amlodipine." \
  --document-id document-2
```

The demo prints Graph IR, validation, and Teacher metadata. It does not import Neo4j,
generate Cypher, or persist data.

## Release 1 Text-to-KG Service

`Text2KGService` is the Release 1 application orchestrator. It composes the existing
medical extraction service, ontology validator, deterministic Cypher generator, and
graph repository. A dry run returns Graph IR, validation, parameterized Cypher, and
Teacher metadata without creating a Neo4j client or performing a write:

```python
from medtext2kg.services.text2kg import create_text2kg_service

with create_text2kg_service() as service:
    result = service.process("The patient takes amlodipine.")

assert result.validation.is_valid
assert result.persistence is None
```

Persistence is enabled only when a `Neo4jClient` is explicitly supplied and
`persist=True` is requested:

```python
from medtext2kg.graph.client import Neo4jClient
from medtext2kg.services.text2kg import create_text2kg_service

with Neo4jClient.from_settings() as client:
    with create_text2kg_service(neo4j_client=client) as service:
        result = service.process(
            "Patient P001 takes amlodipine.",
            persist=True,
            document_id="document-3",
        )
```

The persisted route is always `Teacher → GraphIR → OntologyValidator →
CypherGenerator → GraphRepository → Neo4j`. The orchestrator never accepts Teacher
Cypher and never passes Teacher output directly to the database. `GraphRepository`
revalidates the Graph IR and completes deterministic generation before its first write.

## Release 1 API

Run the FastAPI application with:

```bash
uv run uvicorn medtext2kg.api.main:app --reload
```

The API exposes these Release 1 endpoints:

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Reports service availability. |
| `POST /api/v1/extract` | Runs Teacher extraction, Graph IR parsing, and ontology validation. |
| `POST /api/v1/process` | Adds deterministic Cypher generation and optional persistence. |

Extract and validate medical text:

```bash
curl -X POST http://localhost:8000/api/v1/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"The patient denies chest pain."}'
```

Generate Cypher without connecting to Neo4j:

```bash
curl -X POST http://localhost:8000/api/v1/process \
  -H 'Content-Type: application/json' \
  -d '{"text":"The patient has hypertension and takes amlodipine.","persist":false}'
```

Set `persist` to `true` to create a request-scoped Neo4j client and route the validated
Graph IR through `GraphRepository`. Empty or whitespace-only text and non-boolean
`persist` values receive HTTP 422. Provider failures receive HTTP 502 and provider
timeouts receive HTTP 504. Error responses use sanitized structured failures and never
include the configured API key.

API E2E tests inject a mocked Teacher while exercising real Pydantic parsing, ontology
validation, and Cypher generation. The optional live Neo4j API test has the `integration`
marker and skips when Neo4j is unavailable.
