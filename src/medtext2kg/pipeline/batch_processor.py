"""Batch Pipeline Processor for scalable document ingestion in Milestone R4-03.

Supports:
- High-throughput chunked processing of text lists and .jsonl files.
- Batch inference and GraphIR transformation.
- Bulk persistence to Neo4j via Cypher UNWIND transactions.
- Performance and throughput measurement.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field

from medtext2kg.benchmark.profiler import LatencyTracker
from medtext2kg.graphir.models import GraphIRDocument
from medtext2kg.pipeline.e2e import EndToEndPipeline
from medtext2kg.pipeline.incremental import (
    IncrementalTracker,
    compute_content_sha256,
)
from medtext2kg.queue.task_queue import PipelineTask, TaskQueue, TaskStatus
from medtext2kg.storage.neo4j_sink import Neo4jSink

logger = logging.getLogger(__name__)

T = TypeVar("T")


class BatchProcessingReport(BaseModel):
    """Execution metrics and summary for a batch pipeline processing run."""

    total_documents: int = 0
    successful_documents: int = 0
    skipped_documents: int = 0
    failed_documents: int = 0
    total_batches: int = 0
    batch_size: int = 32
    total_nodes_ingested: int = 0
    total_edges_ingested: int = 0
    duration_seconds: float = 0.0
    throughput_docs_per_sec: float = 0.0
    errors: list[dict[str, Any]] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


def chunk_sequence(items: list[T], chunk_size: int) -> Iterator[list[T]]:
    """Yield successive chunks of size chunk_size from items."""
    size = max(1, chunk_size)
    for i in range(0, len(items), size):
        yield items[i : i + size]


class BatchPipelineProcessor:
    """Orchestrates batch processing of clinical texts with bulk Neo4j ingestion."""

    def __init__(
        self,
        pipeline: EndToEndPipeline | None = None,
        neo4j_sink: Neo4jSink | None = None,
        task_queue: TaskQueue | None = None,
        incremental_tracker: IncrementalTracker | None = None,
        latency_tracker: LatencyTracker | None = None,
        *,
        default_batch_size: int = 32,
    ) -> None:
        self.pipeline = pipeline or EndToEndPipeline()
        self.neo4j_sink = neo4j_sink or self.pipeline.neo4j_sink
        self.task_queue = task_queue
        self.incremental_tracker = incremental_tracker
        self.default_batch_size = default_batch_size
        self.latency_tracker = latency_tracker or getattr(self.pipeline, "latency_tracker", None)
        if self.latency_tracker is not None and hasattr(self.pipeline, "latency_tracker"):
            self.pipeline.latency_tracker = self.latency_tracker

    def process_texts(
        self,
        texts: list[str],
        document_ids: list[str] | None = None,
        *,
        tenant_id: str | None = None,
        batch_size: int | None = None,
        ingest: bool = True,
        skip_unchanged: bool = True,
    ) -> tuple[list[GraphIRDocument], BatchProcessingReport]:
        """Process a list of clinical text strings in configurable batches."""
        target_batch_size = batch_size or self.default_batch_size
        doc_ids = document_ids or [f"doc-{uuid4().hex[:12]}" for _ in range(len(texts))]

        if len(texts) != len(doc_ids):
            raise ValueError(
                f"Mismatch: len(texts)={len(texts)} but len(document_ids)={len(doc_ids)}"
            )

        start_time = time.perf_counter()
        all_documents: list[GraphIRDocument] = []
        errors: list[dict[str, Any]] = []
        total_nodes = 0
        total_edges = 0
        batch_count = 0
        skipped_count = 0

        paired_inputs = list(zip(texts, doc_ids, strict=True))

        # Check incremental tracker if enabled
        if self.incremental_tracker is not None and skip_unchanged:
            raw_pairs = [(did, txt) for txt, did in paired_inputs]
            to_process_info, skipped_ids = self.incremental_tracker.filter_documents(raw_pairs)
            skipped_count = len(skipped_ids)
            if skipped_count > 0:
                logger.info("Incremental tracker skipped %d unchanged documents", skipped_count)
            # Reconstruct paired_inputs for only NEW or STALE documents
            paired_inputs = [(item[1], item[0]) for item in to_process_info]

        for batch in chunk_sequence(paired_inputs, target_batch_size):
            batch_count += 1
            batch_docs: list[GraphIRDocument] = []

            for text, doc_id in batch:
                try:
                    c_hash = compute_content_sha256(text)
                    doc = self.pipeline.process_text(
                        text,
                        document_id=doc_id,
                        tenant_id=tenant_id,
                        ingest=False,
                    )
                    doc.metadata["content_sha256"] = c_hash
                    doc.metadata["tenant_id"] = tenant_id or "default_tenant"
                    batch_docs.append(doc)
                    all_documents.append(doc)

                    # Update incremental tracker state
                    if self.incremental_tracker is not None:
                        self.incremental_tracker.record_document(doc_id, c_hash)
                except Exception as exc:
                    logger.error("Failed processing text for doc %s: %s", doc_id, exc)
                    errors.append({"document_id": doc_id, "error": str(exc)})

            # Bulk persist batch to Neo4j in a single UNWIND transaction
            if ingest and self.neo4j_sink is not None and batch_docs:
                try:
                    t0_sink = time.perf_counter_ns()
                    res = self.neo4j_sink.bulk_ingest_documents(batch_docs)
                    t_sink_batch_ns = time.perf_counter_ns() - t0_sink

                    if self.latency_tracker is not None:
                        self.latency_tracker.record_ns("t_neo4j_sink_batch", t_sink_batch_ns)
                        per_doc_ns = int(t_sink_batch_ns / len(batch_docs))
                        for _ in batch_docs:
                            self.latency_tracker.record_ns("t_neo4j_sink", per_doc_ns)

                    total_nodes += res.get("nodes_ingested", 0)
                    total_edges += res.get("edges_ingested", 0)
                    logger.debug(
                        "Batch %d: bulk ingested %d docs into Neo4j",
                        batch_count,
                        len(batch_docs),
                    )
                except Exception as exc:
                    logger.error("Bulk ingestion failed for batch %d: %s", batch_count, exc)
                    for d in batch_docs:
                        errors.append(
                            {"document_id": d.document_id, "error": f"Bulk ingest error: {exc}"}
                        )

        duration = time.perf_counter() - start_time
        success_count = len(all_documents)
        throughput = success_count / duration if duration > 0 else 0.0

        report = BatchProcessingReport(
            total_documents=len(texts),
            successful_documents=success_count,
            skipped_documents=skipped_count,
            failed_documents=len(errors),
            total_batches=batch_count,
            batch_size=target_batch_size,
            total_nodes_ingested=total_nodes,
            total_edges_ingested=total_edges,
            duration_seconds=duration,
            throughput_docs_per_sec=throughput,
            errors=errors,
        )
        return all_documents, report

    def process_jsonl(
        self,
        file_path: Path | str,
        *,
        text_field: str = "text",
        id_field: str = "id",
        batch_size: int | None = None,
        ingest: bool = True,
    ) -> tuple[list[GraphIRDocument], BatchProcessingReport]:
        """Read and process documents from a JSONL file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"JSONL file not found at {path}")

        texts: list[str] = []
        doc_ids: list[str] = []

        with open(path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f, 1):
                clean_line = line.strip()
                if not clean_line:
                    continue
                try:
                    record = json.loads(clean_line)
                    txt = record.get(text_field) or record.get("raw_text") or ""
                    did = (
                        record.get(id_field)
                        or record.get("document_id")
                        or f"doc-jsonl-{idx}-{uuid4().hex[:6]}"
                    )
                    if txt:
                        texts.append(txt)
                        doc_ids.append(did)
                except Exception as exc:
                    logger.warning("Skipping invalid JSON line %d: %s", idx, exc)

        return self.process_texts(
            texts,
            document_ids=doc_ids,
            batch_size=batch_size,
            ingest=ingest,
        )

    def process_queue_tasks(
        self,
        max_tasks: int = 100,
        *,
        batch_size: int | None = None,
        ingest: bool = True,
    ) -> BatchProcessingReport:
        """Process queued tasks from TaskQueue in batches."""
        if not self.task_queue:
            raise RuntimeError("TaskQueue is not configured on BatchPipelineProcessor")

        target_batch_size = batch_size or self.default_batch_size
        start_time = time.perf_counter()

        dequeued_tasks: list[PipelineTask] = []
        while len(dequeued_tasks) < max_tasks:
            t = self.task_queue.dequeue(timeout=0)
            if not t:
                break
            dequeued_tasks.append(t)

        if not dequeued_tasks:
            return BatchProcessingReport(duration_seconds=0.0)

        texts = [t.raw_text for t in dequeued_tasks]
        doc_ids = [t.document_id for t in dequeued_tasks]

        docs, report = self.process_texts(
            texts,
            document_ids=doc_ids,
            batch_size=target_batch_size,
            ingest=ingest,
        )

        # Update queue task statuses
        success_doc_ids = {d.document_id for d in docs}
        for task in dequeued_tasks:
            if task.document_id in success_doc_ids:
                self.task_queue.update_status(task.task_id, TaskStatus.SUCCESS)
            else:
                self.task_queue.handle_failure(
                    task,
                    error=f"Processing failed for document {task.document_id}",
                )

        report.duration_seconds = time.perf_counter() - start_time
        if report.duration_seconds > 0:
            report.throughput_docs_per_sec = (
                report.successful_documents / report.duration_seconds
            )
        return report
