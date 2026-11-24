"""Clinical batch ingestion processor with Redis-backed telemetry (R5-04).

Design rules enforced here:
* Canonical review statuses only (``PENDING_REVIEW``, never ``NEEDS_REVIEW``).
* Triage uses ``ConfidenceScorer.classify_tier`` so MEDIUM stays
  ``VERIFIED_WITH_WARNING`` and is committed, not quarantined.
* Telemetry logs never contain raw document identifiers or clinical text; only a
  stable content hash reference is exposed.
* Job state lives in Redis (24h TTL) so every worker sees the same telemetry.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from medtext2kg.batch.job_store import (
    BatchJobStore,
    BatchTelemetry,
    get_job_store,
    utc_now_iso,
)
from medtext2kg.common.status import (
    ConfidenceTier,
    ErrorCode,
    JobStatus,
    ReviewStatus,
    TelemetryLogLevel,
    normalize_review_status,
)
from medtext2kg.config import get_settings
from medtext2kg.pipeline.e2e import EndToEndPipeline
from medtext2kg.safety.confidence import ConfidenceScorer
from medtext2kg.storage.neo4j_sink import Neo4jSink

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".json", ".jsonl", ".csv")
_DOC_ID_KEYS = ("doc_id", "document_id", "id")
_TEXT_KEYS = ("text", "clinical_note", "note", "content", "raw_text")
_FILENAME_ALLOWED = re.compile(r"[^A-Za-z0-9._-]+")


class BatchInputError(ValueError):
    """Raised for rejected batch payloads; carries a stable error code."""

    def __init__(self, message: str, *, code: ErrorCode | str) -> None:
        super().__init__(message)
        self.code = str(code)


def sanitize_filename(filename: str | None) -> str:
    """Reduce an upload filename to a safe display token (no path traversal)."""
    if not filename:
        return "upload.bin"
    base = Path(filename.replace("\\", "/")).name
    cleaned = _FILENAME_ALLOWED.sub("_", base).strip("._")
    return (cleaned or "upload.bin")[:120]


def document_reference(doc_id: str) -> str:
    """Non-reversible reference used in telemetry logs (zero PHI / zero identifiers)."""
    digest = hashlib.sha256((doc_id or "").encode("utf-8")).hexdigest()[:10]
    return f"doc:{digest}"


def text_digest(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class BatchDocumentItem:
    index: int
    doc_id: str
    text: str


@dataclass
class DocumentOutcome:
    doc_id: str
    ok: bool = True
    committed_entities: int = 0
    quarantined_entities: int = 0
    committed_docs: int = 0
    quarantined_docs: int = 0
    error_code: str | None = None
    status_counts: dict[str, int] = field(default_factory=dict)


def build_items_from_texts(texts: list[str], *, prefix: str = "batch") -> list[BatchDocumentItem]:
    """Create content-addressed items from a raw narrative list."""
    items: list[BatchDocumentItem] = []
    seen: set[str] = set()
    for index, text in enumerate(texts):
        clean = (text or "").strip()
        if not clean:
            raise BatchInputError(
                f"Document at position {index} is empty.",
                code=ErrorCode.VALIDATION_FAILED,
            )
        doc_id = f"{prefix}-{text_digest(clean)}"
        if doc_id in seen:
            raise BatchInputError(
                f"Duplicate document content at position {index}.",
                code=ErrorCode.DUPLICATE_DOCUMENT_ID,
            )
        seen.add(doc_id)
        items.append(BatchDocumentItem(index=index, doc_id=doc_id, text=clean))
    return items


class ClinicalBatchProcessor:
    """Worker-pool batch processor writing ontology-constrained entities to Neo4j."""

    DEFAULT_CONCURRENCY = 5

    def __init__(
        self,
        pipeline: EndToEndPipeline | None = None,
        neo4j_sink: Neo4jSink | None = None,
        *,
        concurrency_limit: int | None = None,
        store: BatchJobStore | None = None,
        confidence_scorer: ConfidenceScorer | None = None,
    ) -> None:
        settings = get_settings()
        self.concurrency_limit = max(1, int(concurrency_limit or settings.batch_concurrency))
        self.max_upload_bytes = settings.batch_max_upload_bytes
        self.max_documents = settings.batch_max_documents
        self.pipeline = pipeline or EndToEndPipeline(neo4j_sink=neo4j_sink)
        self.neo4j_sink = neo4j_sink or getattr(self.pipeline, "neo4j_sink", None) or Neo4jSink()
        self.confidence_scorer = confidence_scorer or ConfidenceScorer()
        self.store = store or get_job_store()

    # ------------------------------------------------------------------ parsing

    def parse_input_file(
        self, file_content: bytes | str, filename: str | None = None
    ) -> list[BatchDocumentItem]:
        """Parse .json (array or object), .jsonl (multi-line) and .csv payloads."""
        if isinstance(file_content, (bytes, bytearray)):
            content_size = len(file_content)
        else:
            content_size = len(str(file_content).encode("utf-8"))
        if content_size > self.max_upload_bytes:
            raise BatchInputError(
                f"Upload exceeds the maximum size of {self.max_upload_bytes} bytes.",
                code=ErrorCode.PAYLOAD_TOO_LARGE,
            )

        safe_name = sanitize_filename(filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise BatchInputError(
                f"Unsupported file format '{suffix or 'unknown'}'. "
                f"Allowed: {', '.join(SUPPORTED_EXTENSIONS)}.",
                code=ErrorCode.UNSUPPORTED_FILE_FORMAT,
            )

        try:
            raw = (
                file_content.decode("utf-8")
                if isinstance(file_content, bytes | bytearray)
                else str(file_content)
            )
        except UnicodeDecodeError as exc:
            raise BatchInputError(
                "Batch files must use UTF-8 encoding.", code=ErrorCode.MALFORMED_PAYLOAD
            ) from exc
        raw = raw.lstrip("\ufeff").strip()
        if not raw:
            raise BatchInputError("Uploaded file is empty.", code=ErrorCode.EMPTY_BATCH)

        records: list[Any]
        if suffix == ".csv":
            records = self._parse_csv(raw)
        elif raw.startswith("["):
            records = self._parse_json_array(raw)
        elif raw.startswith("{"):
            records = self._parse_json_objects(raw)
        else:
            records = [line.strip() for line in raw.splitlines() if line.strip()]

        return self.build_items(records)

    @staticmethod
    def _parse_json_array(raw: str) -> list[Any]:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise BatchInputError(
                f"Malformed JSON array at line {exc.lineno} column {exc.colno}.",
                code=ErrorCode.MALFORMED_PAYLOAD,
            ) from exc
        if not isinstance(parsed, list):
            raise BatchInputError(
                "JSON payload must be an array of documents.",
                code=ErrorCode.MALFORMED_PAYLOAD,
            )
        return parsed

    @staticmethod
    def _parse_json_objects(raw: str) -> list[Any]:
        """Accept a single JSON object or newline-delimited JSON objects (.jsonl)."""
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return parsed

        records: list[Any] = []
        for line_number, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise BatchInputError(
                    f"Malformed JSONL record at line {line_number}.",
                    code=ErrorCode.MALFORMED_PAYLOAD,
                ) from exc
        if not records:
            raise BatchInputError(
                "No JSON records found in payload.", code=ErrorCode.MALFORMED_PAYLOAD
            )
        return records

    @staticmethod
    def _parse_csv(raw: str) -> list[dict[str, Any]]:
        try:
            reader = csv.DictReader(io.StringIO(raw), strict=True)
            headers = reader.fieldnames or []
            if (
                not headers
                or len(set(headers)) != len(headers)
                or not any(key in headers for key in _TEXT_KEYS)
            ):
                raise BatchInputError(
                    "CSV requires unique headers and a clinical text column.",
                    code=ErrorCode.MALFORMED_PAYLOAD,
                )
            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise BatchInputError(
                        "CSV row does not match its header columns.",
                        code=ErrorCode.MALFORMED_PAYLOAD,
                    )
                rows.append(dict(row))
        except csv.Error as exc:
            raise BatchInputError(
                f"Malformed CSV payload: {type(exc).__name__}.",
                code=ErrorCode.MALFORMED_PAYLOAD,
            ) from exc
        if not rows:
            raise BatchInputError("CSV payload contains no data rows.", code=ErrorCode.EMPTY_BATCH)
        return rows

    def build_items(self, records: list[Any]) -> list[BatchDocumentItem]:
        if len(records) > self.max_documents:
            raise BatchInputError(
                f"Batch contains {len(records)} documents; maximum allowed is "
                f"{self.max_documents}.",
                code=ErrorCode.BATCH_LIMIT_EXCEEDED,
            )

        items: list[BatchDocumentItem] = []
        seen_ids: set[str] = set()
        for index, record in enumerate(records):
            if isinstance(record, str):
                text = record.strip()
                explicit_id = None
            elif isinstance(record, dict):
                text = ""
                for key in _TEXT_KEYS:
                    value = record.get(key)
                    if isinstance(value, str) and value.strip():
                        text = value.strip()
                        break
                explicit_id = None
                for key in _DOC_ID_KEYS:
                    value = record.get(key)
                    if isinstance(value, str | int) and str(value).strip():
                        explicit_id = str(value).strip()
                        break
            else:
                raise BatchInputError(
                    f"Record at position {index} must be a string or object.",
                    code=ErrorCode.VALIDATION_FAILED,
                )

            if not text:
                raise BatchInputError(
                    f"Record at position {index} has no clinical text.",
                    code=ErrorCode.VALIDATION_FAILED,
                )

            doc_id = explicit_id or f"doc-{text_digest(text)}"
            if doc_id in seen_ids:
                raise BatchInputError(
                    f"Duplicate document_id '{document_reference(doc_id)}' at position {index}.",
                    code=ErrorCode.DUPLICATE_DOCUMENT_ID,
                )
            seen_ids.add(doc_id)
            items.append(BatchDocumentItem(index=index, doc_id=doc_id, text=text))

        if not items:
            raise BatchInputError(
                "Batch payload contains no documents.", code=ErrorCode.EMPTY_BATCH
            )
        return items

    # --------------------------------------------------------------- processing

    def _triage_node(self, node: Any) -> str:
        """Assign canonical review status/confidence tier to one extracted node."""
        label = str(getattr(node, "label", "") or getattr(node, "entity_type", "") or "").lower()
        if label == "patient":
            node.review_status = ReviewStatus.AUTO_APPROVED.value
            node.confidence_level = ConfidenceTier.HIGH.value
            return ReviewStatus.AUTO_APPROVED.value

        score = float(node.confidence_score)
        is_canonical = bool(node.canonical_id)

        tier, raw_status = self.confidence_scorer.classify_tier(score)
        status = normalize_review_status(raw_status)
        node.confidence_level = str(tier)
        node.review_status = status

        properties = getattr(node, "properties", None)
        if not isinstance(properties, dict):
            properties = {}
            try:
                node.properties = properties
            except Exception:  # pragma: no cover - frozen models
                properties = {}

        if status == ReviewStatus.PENDING_REVIEW.value:
            node.confidence_level = ConfidenceTier.LOW.value
            properties["quarantined"] = True
            properties["quarantine_reason"] = (
                "MISSING_ONTOLOGY_MAPPING" if not is_canonical else "LOW_EXTRACTION_CONFIDENCE"
            )
            properties["quarantine_confidence_score"] = round(score, 4)
        else:
            properties.pop("quarantined", None)
            properties.pop("quarantine_reason", None)
        return status

    def process_document_item(
        self, item: BatchDocumentItem, *, tenant_id: str | None = None
    ) -> DocumentOutcome:
        """Run the full pipeline for one document and ingest the validated graph."""
        outcome = DocumentOutcome(doc_id=item.doc_id)
        try:
            doc = self.pipeline.process_text(
                item.text,
                document_id=item.doc_id,
                tenant_id=tenant_id,
                ingest=False,
            )
        except ValueError as exc:
            outcome.ok = False
            outcome.error_code = ErrorCode.VALIDATION_FAILED.value
            logger.warning("Batch document rejected by pipeline validation: %s", type(exc).__name__)
            return outcome

        nodes = list(getattr(doc, "nodes", None) or [])
        quarantined_in_doc = 0
        for node in nodes:
            status = self._triage_node(node)
            outcome.status_counts[status] = outcome.status_counts.get(status, 0) + 1
            if status == ReviewStatus.PENDING_REVIEW.value:
                outcome.quarantined_entities += 1
                quarantined_in_doc += 1
            else:
                outcome.committed_entities += 1

        try:
            self.neo4j_sink.ingest_document(doc, tenant_id=tenant_id)
        except Exception as exc:
            outcome.ok = False
            outcome.error_code = ErrorCode.NEO4J_UNAVAILABLE.value
            logger.error(
                "Batch ingestion failed for %s: %s",
                document_reference(item.doc_id),
                type(exc).__name__,
            )
            return outcome

        if quarantined_in_doc:
            outcome.quarantined_docs = 1
        if outcome.committed_entities:
            outcome.committed_docs = 1
        return outcome

    # -------------------------------------------------------------- execution

    def execute_job(
        self,
        job_id: str,
        items: list[BatchDocumentItem],
        *,
        tenant_id: str | None = None,
        store: BatchJobStore | None = None,
    ) -> BatchTelemetry:
        """Process every item with a bounded worker pool, streaming telemetry."""
        store = store or self.store
        total = len(items)
        started = time.perf_counter()

        store.update(
            job_id,
            status=JobStatus.RUNNING,
            tenant_id=tenant_id or "default_tenant",
            total_docs=total,
            processed_docs=0,
            progress_percent=0.0,
            started_at=utc_now_iso(),
        )
        store.append_log(
            job_id,
            f"Worker pool started: {total} documents, concurrency={self.concurrency_limit}.",
        )

        processed = 0
        committed_docs = 0
        quarantined_docs = 0
        failed_docs = 0
        committed_entities = 0
        quarantined_entities = 0
        errors: list[dict[str, Any]] = []

        with ThreadPoolExecutor(
            max_workers=self.concurrency_limit, thread_name_prefix=f"batch-{job_id[:12]}"
        ) as pool:
            futures = {
                pool.submit(self.process_document_item, item, tenant_id=tenant_id): item
                for item in items
            }
            for future in as_completed(futures):
                item = futures[future]
                processed += 1
                ref = document_reference(item.doc_id)
                try:
                    outcome = future.result()
                except Exception as exc:
                    failed_docs += 1
                    code = ErrorCode.DOCUMENT_PROCESSING_FAILED.value
                    errors.append({"doc_ref": ref, "code": str(code)})
                    store.append_log(
                        job_id,
                        f"[{processed}/{total}] {ref} failed ({code}).",
                        TelemetryLogLevel.ERROR,
                    )
                    logger.warning("Batch document %s failed: %s", ref, type(exc).__name__)
                else:
                    if not outcome.ok:
                        failed_docs += 1
                        errors.append({"doc_ref": ref, "code": outcome.error_code or "FAILED"})
                        store.append_log(
                            job_id,
                            f"[{processed}/{total}] {ref} failed ({outcome.error_code}).",
                            TelemetryLogLevel.ERROR,
                        )
                    else:
                        committed_docs += outcome.committed_docs
                        quarantined_docs += outcome.quarantined_docs
                        committed_entities += outcome.committed_entities
                        quarantined_entities += outcome.quarantined_entities
                        store.append_log(
                            job_id,
                            f"[{processed}/{total}] {ref} committed "
                            f"{outcome.committed_entities} entities, "
                            f"{outcome.quarantined_entities} quarantined.",
                            (
                                TelemetryLogLevel.WARN
                                if outcome.quarantined_entities
                                else TelemetryLogLevel.INFO
                            ),
                        )

                elapsed = max(time.perf_counter() - started, 1e-6)
                store.update(
                    job_id,
                    processed_docs=processed,
                    committed_docs=committed_docs,
                    quarantined_docs=quarantined_docs,
                    failed_docs=failed_docs,
                    success_count=committed_docs,
                    error_count=failed_docs,
                    quarantine_count=quarantined_docs,
                    committed_entities=committed_entities,
                    quarantined_entities=quarantined_entities,
                    progress_percent=round(processed / total * 100, 2) if total else 100.0,
                    speed_docs_per_sec=round(processed / elapsed, 3),
                    duration_seconds=round(elapsed, 3),
                    errors=errors[-20:],
                )

        if failed_docs == 0:
            final_status = JobStatus.COMPLETED
        elif committed_docs or quarantined_docs:
            final_status = JobStatus.PARTIAL
        else:
            final_status = JobStatus.FAILED

        duration = round(time.perf_counter() - started, 3)
        telemetry = store.update(
            job_id,
            status=final_status,
            completed_at=utc_now_iso(),
            duration_seconds=duration,
            speed_docs_per_sec=round(processed / duration, 3) if duration else 0.0,
            progress_percent=100.0 if final_status is not JobStatus.FAILED else 0.0,
        )
        store.append_log(
            job_id,
            f"Job finished with status {final_status.value}: {committed_docs} committed docs, "
            f"{quarantined_docs} docs with quarantine, {failed_docs} failures.",
            (
                TelemetryLogLevel.INFO
                if final_status is JobStatus.COMPLETED
                else TelemetryLogLevel.WARN
            ),
        )
        if telemetry is None:
            raise RuntimeError("Batch telemetry expired during execution")
        return telemetry
