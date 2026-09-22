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
