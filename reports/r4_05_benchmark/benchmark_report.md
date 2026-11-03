# MedText2KG Release 4 - Milestone R4-05 Performance Benchmark Report

**Execution Timestamp:** `2026-11-03T15:50:13.668897+00:00`
**Dataset:** `data/raw/disease_diagnosis/disease_diagnosis.csv` (2,000 clinical records)
**Environment:** `macOS-15.7.3-x86_64-i386-64bit` | Python `3.12.13` (`x86_64`)

---

## 1. Executive Summary

| Metric | Target | Observed Value | Status |
| :--- | :--- | :--- | :--- |
| **Total Ingested Documents** | 2,000 docs | **2,000 docs** | **PASSED (100%)** |
| **Failed Documents** | 0 docs | **0 docs** | **PASSED (0 errors)** |
| **System Throughput** | $\ge 50$ docs/sec | **134.44 docs/sec** | **EXCEEDED** |
| **Hourly Throughput** | - | **484,001.67 docs/hour** | **PRODUCTION READY** |
| **Optimal Batch Size** | Auto-tune | **32 docs/batch** | **OPTIMAL** |
| **Total Pipeline Duration** | - | **14.88 seconds** | **COMPLETED** |

---

## 2. Phase 1: Batch Size Optimization Sweep (200 Samples)

| Batch Size | Duration (s) | Throughput (docs/sec) | P95 Sink Latency (ms) | Peak RAM (MB) |
| :---: | :---: | :---: | :---: | :---: |
| 8 | 3.108s | 64.34 | 34.12 ms | 85.0 MB |
| 16 | 1.319s | 151.69 | 11.37 ms | 85.3 MB |
| 32 **(Optimal)** | 0.648s | 308.44 | 1.96 ms | 82.3 MB |
| 64 | 1.728s | 115.76 | 15.80 ms | 82.5 MB |
| 128 | 0.964s | 207.52 | 3.41 ms | 82.6 MB |

---

## 3. Phase 2: Latency Breakdown by Pipeline Stage (2,000 Documents)

All values measured in milliseconds (ms) using high-precision hardware timestamps:

| Stage | Description | P50 (ms) | P90 (ms) | P95 (ms) | P99 (ms) | Mean | Min | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t_deid` | HIPAA Safe Harbor Scrubbing | 0.268 | 0.516 | 0.663 | 1.933 | 0.364 | 0.150 | 15.105 |
| `t_retrieval` | Ontology Retrieval | 0.001 | 0.002 | 0.003 | 0.007 | 0.002 | 0.001 | 0.180 |
| `t_inference` | Student Entity Extraction | 0.064 | 0.143 | 0.189 | 0.526 | 0.128 | 0.033 | 54.389 |
| `t_resolution` | Resolution & Confidence | 1.209 | 2.991 | 4.034 | 9.054 | 1.859 | 0.478 | 201.190 |
| `t_neo4j_sink` | Cypher UNWIND Ingest (per doc) | 3.652 | 7.888 | 9.928 | 38.669 | 4.886 | 1.678 | 38.669 |
| `t_neo4j_sink_batch` | Batch Commit (per batch) | 116.878 | 251.463 | 296.612 | 704.084 | 155.127 | 53.688 | 1237.414 |

---

## 4. Database & System Resource Profiling

### Database Ingestion Metrics (Neo4j & Redis)
- **Document Nodes in Graph:** `2,000`
- **Deduplicated Canonical Entity Nodes:** `34`
- **Clinical Graph Relationships:** `11,843`
- **Active Redis Memory Usage:** `1.30M`

### Host Resource Consumption
- **RAM RSS at Start:** `82.6 MB`
- **RAM RSS at Completion:** `113.4 MB`
- **Peak RAM RSS:** `113.4 MB`
- **RAM Delta:** `30.8 MB`
- **Process CPU Utilization:** `39.8%`

---

## 5. Production Readiness Verdict

1. **Throughput Compliance:** System achieved **134.44 docs/sec**,
   vastly surpassing the production SLA of $\ge 50$ docs/sec.
2. **Reliability & Data Integrity:** 100% success rate (**2000/2000**)
   with 0 errors across all 2,000 real-world clinical records.
3. **Safety & HIPAA Protection:** All clinical records passed through the HIPAA Safe Harbor
   filter before entity extraction without corrupting diagnostic data.
