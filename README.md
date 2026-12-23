# MedText2KG

MedText2KG is a research prototype for turning clinical text into ontology-constrained medical knowledge graphs.

## Pipeline

`Clinical text → extraction model → GraphIR → ontology validation → parameterized Cypher → optional Neo4j`

The model returns structured graph data, not database commands. The application validates each graph before generating queries or persisting it.

## Features

- YAML ontology and typed GraphIR
- Teacher and Student extraction workflows with optional ontology retrieval
- FastAPI endpoints for extraction, processing, and batch workflows
- Optional Neo4j persistence and Redis-backed jobs
- Dataset, inference, and evaluation tools

## Quick start

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

For a local mock run, set `DEMO_MODE=true` in `.env`. For live Teacher extraction, configure `TEACHER_API_KEY`. Configure model and database settings as needed for your environment.

Start the API:

```bash
uv run uvicorn medtext2kg.api.main:app --reload
```

Open the API docs at <http://127.0.0.1:8000/docs>. The health endpoint is <http://127.0.0.1:8000/health>.

Neo4j and Redis are optional for development. To start them with Docker Compose, set `NEO4J_PASSWORD` in `.env`, then run:

```bash
docker compose up -d neo4j redis
```

## Development

```bash
uv run pytest -m "not integration and not sealed"
uv run ruff check .
uv run ruff format --check .
```

## Project layout

- `configs/` — ontology and application settings
- `src/medtext2kg/` — API, extraction, validation, retrieval, and graph services
- `scripts/` — dataset, model, and evaluation utilities
- `tests/` — unit, integration, and artifact-backed tests

Keep credentials in the ignored `.env` file. Do not commit clinical payloads, model weights, or generated research artifacts.
