# MedText2KG Release 1

Release 1 establishes a complete, reviewable path from clinical text to an
optional Neo4j write. The LLM is limited to extracting a typed intermediate
representation. Validation, Cypher generation, and persistence remain
deterministic application responsibilities.

Package version: **1.0.0**  
Teacher prompt version: **medtext2kg-teacher-v1**  
Ontology version: **1.0.0**

## Delivered architecture

```mermaid
flowchart TD
    API[FastAPI /api/v1] --> SVC[Text2KGService]
    SVC --> EXT[MedicalExtractionService]
    EXT --> TEACHER[TeacherLLM]
    TEACHER --> PROVIDER[OpenAI-compatible provider]
    TEACHER --> GRAPH[Pydantic GraphIR]
    GRAPH --> VALIDATOR[OntologyValidator]
    VALIDATOR -->|invalid| ERROR[Structured rejection]
    VALIDATOR -->|valid| GENERATOR[CypherGenerator]
    GENERATOR --> DRY[Parameterized Cypher response]
    GENERATOR --> REPOSITORY[GraphRepository]
    REPOSITORY --> CLIENT[Reusable Neo4jClient]
    CLIENT --> NEO4J[(Neo4j)]
```

The only production database path is:

```text
Teacher JSON
  -> Pydantic GraphIR
  -> deterministic ontology validation
  -> deterministic Cypher generation
  -> GraphRepository
  -> Neo4jClient
```

Teacher output cannot bypass GraphIR or the validator. It cannot reach Neo4j
directly, and it cannot supply production Cypher.

## Work completed from project start

### Project foundation

- [x] Created the Python package structure under `src/medtext2kg`.
- [x] Added `uv` dependency management and a reproducible lock file.
- [x] Added Pydantic environment settings and YAML configuration loaders.
- [x] Added Ruff and Pytest configuration.
- [x] Added Docker Compose support for a local Neo4j 5 Community instance.

### Medical ontology and GraphIR

- [x] Added the typed Release 1 ontology in `configs/ontology.yaml`.
- [x] Added typed ontology models for properties, entities, relationships, and
  the ontology root.
- [x] Added clear YAML loading and malformed-configuration errors.
- [x] Added Pydantic models for `MedicalEntity`, `MedicalRelation`,
  `Provenance`, and `GraphIR`.
- [x] Enforced strict graph-local string IDs for relationship endpoints.
- [x] Enforced confidence values in the inclusive range `0..1`.
- [x] Added JSON serialization and example graph fixtures.

Release 1 ontology constraints:

| Source | Relationship | Target |
| --- | --- | --- |
| `Patient` | `HAS_DISEASE` | `Disease` |
| `Patient` | `HAS_SYMPTOM` | `Symptom` |
| `Patient` | `TAKES` | `Drug` |
| `Drug` | `TREATS` | `Disease` |

### Deterministic ontology validation

- [x] Added `ValidationSeverity`, `ValidationError`, and `ValidationResult`.
- [x] Rejected unsupported entity and relationship types.
- [x] Detected duplicate entity IDs.
- [x] Detected missing relationship source and target IDs.
- [x] Validated relationship domain and range.
- [x] Detected unknown entity and relationship properties.
- [x] Validated ontology property datatypes.
- [x] Preserved valid negated relationships.
- [x] Collected multiple repair-oriented errors in deterministic order.
- [x] Kept validation independent of an LLM and database.

### Safe Cypher generation

- [x] Added deterministic node `MERGE` statements.
- [x] Centralized node identity rules.
- [x] Added all four Release 1 relationship types.
- [x] Added relationship confidence, negation, and temporal metadata.
- [x] Added `dose`, `unit`, and `frequency` for `TAKES`.
- [x] Used parameters for every user- or LLM-derived value.
- [x] Restricted query syntax to fixed node, identity, and relationship
  allowlists.
- [x] Refused ontology-invalid GraphIR.

Node identity rules:

| Node | Deterministic identity |
| --- | --- |
| `Patient` | `patient_id` |
| `Disease` | `concept_id`, otherwise `canonical_name` |
| `Drug` | `concept_id`, otherwise `canonical_name` |
| `Symptom` | `concept_id`, otherwise `canonical_name` |

### Neo4j infrastructure and persistence

- [x] Exposed Browser on port 7474 and Bolt on port 7687 by default.
- [x] Stored Neo4j data in the named volume
  `medtext2kg_neo4j_data`.
- [x] Loaded credentials from environment configuration.
- [x] Added a reusable client using the official Neo4j driver.
- [x] Added connectivity, managed read, managed write, and idempotent close
  operations.
- [x] Reused one driver across calls and short-lived sessions per operation.
- [x] Added a repository that validates and generates every statement before
  the first write.
- [x] Returned structured persistence results.
- [x] Added a manual graph demo with dry-run output and optional persistence.
- [x] Added live-Neo4j integration tests with clean skip behavior.

### Teacher LLM

- [x] Added a provider-neutral `LLMProvider` interface and normalized request
  and response models.
- [x] Added an OpenAI-compatible Chat Completions provider using `httpx`.
- [x] Loaded provider URL, API key, model, and timeout from settings.
- [x] Kept API keys private and out of logs, metadata, and errors.
- [x] Added a versioned prompt generated from the typed ontology.
- [x] Required JSON-only GraphIR output and rejected Cypher-bearing output.
- [x] Required explicit facts only, with no invented entities, relationships,
  diagnoses, or concepts.
- [x] Preserved negation and explicit temporal context.
- [x] Kept family history separate from patient facts.
- [x] Documented and tested that metformin use does not imply Diabetes.
- [x] Mapped timeouts, connection failures, non-2xx responses, refusals,
  malformed provider payloads, and incomplete output to typed errors.

### Extraction and application services

- [x] Added the full extraction path: medical text -> Teacher -> JSON parse ->
  GraphIR -> ontology validation.
- [x] Returned GraphIR, validation, and operational Teacher metadata without
  chain-of-thought.
- [x] Returned structured failures for provider errors, timeouts, malformed
  JSON, invalid GraphIR, forbidden Cypher, and ontology violations.
- [x] Added the Release 1 `Text2KGService` orchestrator.
- [x] Reused the existing extraction service, validator, generator, and
  repository without duplicating rule logic.
- [x] Guaranteed `persist=false` does not construct a Neo4j client or write to
  the database.
- [x] Guaranteed `persist=true` reaches persistence only after successful
  extraction and validation.

### Release 1 API

- [x] Kept `GET /health` operational.
- [x] Added `POST /api/v1/extract` for extraction and validation.
- [x] Added `POST /api/v1/process` for extraction, validation, Cypher, and
  optional persistence.
- [x] Rejected blank text and unknown request fields.
- [x] Returned structured GraphIR, validation, Cypher, persistence, and Teacher
  metadata models.
- [x] Mapped Teacher and persistence failures to suitable HTTP status codes.
- [x] Added mocked-Teacher end-to-end coverage for hypertension, amlodipine,
  and negated chest pain.
- [x] Added an optional integration path that persists and reads graph data
  back when Neo4j is available.

## Final architecture and quality review

| Review area | Result | Evidence or final action |
| --- | --- | --- |
| Duplicate code | Pass | Moved the duplicated live-Neo4j fixture into `tests/integration/conftest.py`. Validation rules remain centralized in `OntologyValidator`; Cypher rules remain centralized in `CypherGenerator`. |
| Circular imports | Pass | Static import-graph inspection found zero package cycles. Dependencies flow from schemas/ontology toward validation, generation, persistence, services, then API. |
| Hardcoded credentials | Pass | Removed the Neo4j password fallback. Docker Compose now requires `NEO4J_PASSWORD`; application settings keep it optional until persistence is requested and wrap it in `SecretStr`. No OpenAI-shaped key was found in tracked files. |
| Global mutable state | Pass | Settings are frozen before being cached. Cypher identity strategies and validation type checkers use immutable mapping proxies. The module-level FastAPI app and settings cache are intentional lifecycle objects. |
| Unsafe Cypher | Pass | Values are always bound parameters. The only syntax interpolation is selected from immutable node-label, identity-field, and relationship allowlists after ontology validation. |
| Exception handling | Pass | Provider and parsing boundaries use typed, chained exceptions. API errors are sanitized. Integration setup now catches expected Neo4j, OS, and configuration failures instead of broad `Exception`. |
| Untyped public APIs | Pass | AST inspection of production modules found no public function or method with missing parameter or return annotations. |
| Raw Teacher output reaching the database | Pass | Teacher text is parsed into Pydantic `GraphIR`, rejected if it contains a Cypher key, validated, and passed to the deterministic generator before repository writes. |
| Unused dependencies | Pass | Removed unused `pytest-asyncio` and its obsolete Pytest setting. Runtime dependencies are used by package or documented runtime commands. |
| Dead code/configuration | Pass | Removed the unused YAML Teacher timeout setting; timeout now has one environment-backed source. No TODO/FIXME, empty implementation, dynamic execution, or unused production path was found in the final scan. |

The review also aligned project, application, ontology, and API release versions
at `1.0.0`, and added focused tests for secret handling, missing Neo4j
credentials, and the published API version.

## Security and data-flow invariants

- [x] The Teacher never receives a Neo4j client.
- [x] The repository accepts `GraphIR`, never raw Teacher text.
- [x] Invalid GraphIR causes zero Neo4j writes.
- [x] Cypher generation completes before the first repository write.
- [x] Arbitrary entity labels and relationship types cannot pass into Cypher.
- [x] User and model property values are never interpolated into query text.
- [x] API keys and database passwords are not committed or returned.
- [x] Teacher metadata contains provider, model, latency, prompt version, and
  finish reason only; it contains no chain-of-thought.

## Verification record

Final verification was run from the `chore/release1-finalization` branch:

```text
uv run ruff check .
All checks passed!

uv run ruff format --check .
42 files already formatted

uv run pytest
178 collected
176 passed, 2 skipped
```

The two skipped tests are marked `integration` and require a live Neo4j
instance. Their skip confirms the expected no-database behavior in the review
environment. Unit tests and mocked end-to-end tests require no paid or live LLM
API.

The final source reread covered all 54 files under `src`, `tests`, `scripts`,
and `configs`. Every Python file parsed successfully; no merge markers, NUL
bytes, missing final newlines, package import cycles, or untyped public APIs
were found. Docker Compose configuration and the 33-package `uv` lock also
validated successfully.

## Release checklist

- [x] README reflects the implementation and setup flow.
- [x] Release 1 architecture diagram is documented.
- [x] Environment variables and Teacher configuration are documented.
- [x] Neo4j and API startup commands are documented.
- [x] API request examples and sample GraphIR are documented.
- [x] Current ontology and node identity strategy are documented.
- [x] Known limitations are documented.
- [x] No direct Teacher -> Neo4j path exists.
- [x] No LLM-generated production Cypher exists.
- [x] No real credentials are tracked.
- [x] No property value is interpolated into Cypher.
- [x] Public production APIs have type hints.
- [x] No major circular import or duplicated validation logic remains.
- [x] Unit and mocked end-to-end tests pass.
- [x] Integration tests pass when Neo4j is available or skip cleanly otherwise.
- [x] `uv run ruff check .` passes.
- [x] `uv run pytest` passes.

## Known limitations

- Only `Patient`, `Disease`, `Drug`, and `Symptom` entity types are supported.
- There is no UMLS integration.
- There is no SNOMED CT integration.
- There is no ontology retrieval or FAISS retrieval.
- There is no Student model.
- There is no knowledge distillation.
- There is no frontend.
- Only one OpenAI-compatible Teacher provider is implemented.
- There is no automated repair loop for invalid Teacher output.
- Ontology cardinality constraints are not implemented.
- A graph persistence operation executes stable, managed statements but is not
  one graph-wide database transaction.
