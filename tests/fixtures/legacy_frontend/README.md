# MedText2KG Frontend Clinical Workstation

A standalone Single Page Application (SPA) serving as the Clinical Decision Support and Knowledge Graph Workstation for **MedText2KG**.

## 1. Directory Structure

```text
frontend/
├── index.html              # Main HTML entrypoint with 5 clinical tabs
├── css/
│   └── style.css           # Vanilla CSS design system (Dark Mode, responsive layouts)
├── js/
│   └── app.js              # Vanilla ES6 application logic connecting to FastAPI v4 REST API
├── vendor/
│   └── cytoscape.min.js    # Local Cytoscape.js for interactive KG topology rendering
└── README.md               # Frontend architecture and developer guidelines
```

## 2. Core Functional Tabs

1. **Tab 1: Clinical Narrative Workbench**
   - Free-text clinical note ingestion with HIPAA Safe Harbor de-identification preview.
   - Extracted standardized medical entities table.
   - Extracted semantic clinical relationships preview (`Source -> Type -> Target`, Confidence %, Provenance Span).
   - Real-time character counter with 10,000-character safety validation limit.
   - Quarantine safety isolation warning banner with quick navigation to Tab 2.
2. **Tab 2: Quarantine & Safety Review (HITL)**
   - Human-in-the-loop clinical adjudication queue for safety violations or low-confidence mentions.
   - Status filtering (`PENDING`, `APPROVED`, `REJECTED`, `ALL`).
   - Server-side pagination controls (Previous / Next, page index, total count).
   - Reviewer identity anti-spoofing (injected strictly from authenticated principal).
   - Role-based adjudication authorization (Physician Reviewer and System Admin).
3. **Tab 3: Batch & Task Queue Monitor**
   - Asynchronous batch ingestion with Redis task queue integration.
   - Session job tracking and real-time status polling.
4. **Tab 4: Knowledge Graph Explorer**
   - Subgraph topology inspection rendered via Cytoscape.js.
   - Document-level and concept-level neighborhood traversals.
5. **Tab 5: System Profiling & Benchmark**
   - Live Neo4j and Redis connectivity metrics.
   - Immutable clinical audit trail viewer with zero PHI leakage.
   - 2,000-cohort historical benchmark profiling statistics.

## 3. Serving Architecture

- **FastAPI Static Mounting:** The backend FastAPI application resolves `frontend/` dynamically and mounts it at `/` and `/static`.
- **Zero External CDNs:** All vendor libraries (Cytoscape.js) are hosted locally within `vendor/` to satisfy offline HIPAA compliance requirements.
- **Pure Web Standards:** Built using semantic HTML5, Vanilla CSS tokens, and ES6 JavaScript modules without heavy frontend build frameworks.
