/**
 * Asynchronous Batch Ingestion & Telemetry Types (Milestone R5-04).
 */

export interface JobSubmitRequest {
  texts?: string[];
  items?: unknown[];
  priority?: 'normal';
  document_ids?: string[];
}

export interface JobSubmitResponse {
  job_id: string;
  tenant_id: string;
  status: BatchJobStatus;
  total_documents: number;
  total_items: number;
  submitted_at: string;
  estimated_duration_seconds: number;
}

export interface JobStatusResponse {
  job_id: string;
  tenant_id: string;
  status: BatchJobStatus;
  total_documents: number;
  processed_documents: number;
  failed_documents: number;
  progress_pct: number;
  duration_seconds: number;
  throughput_docs_per_sec: number;
  errors: Record<string, unknown>[];
  total_items?: number;
  processed_items?: number;
}

export type BatchJobStatus = 'PENDING' | 'RUNNING' | 'COMPLETED' | 'PARTIAL' | 'FAILED' | 'UNKNOWN';

export const TERMINAL_JOB_STATUSES: readonly BatchJobStatus[] = ['COMPLETED', 'PARTIAL', 'FAILED', 'UNKNOWN'];

export interface BatchUploadResponse {
  job_id: string;
  status: BatchJobStatus;
  total_docs: number;
  filename: string;
  message: string;
  tenant_id: string;
  demo_mode: boolean;
}

export interface BatchSampleResponse {
  filename: string;
  demo_mode: boolean;
  records: { doc_id: string; text: string }[];
}

export interface BatchTelemetryLog {
  timestamp: string;
  message: string;
  level: string;
}

export interface BatchTelemetryResponse {
  job_id: string;
  tenant_id: string;
  status: BatchJobStatus;
  failed_docs: number;
  committed_docs: number;
  quarantined_docs: number;
  committed_entities: number;
  quarantined_entities: number;
  errors: { doc_ref?: string; code: string }[];
  total_docs: number;
  processed_docs: number;
  success_count: number;
  quarantine_count: number;
  error_count: number;
  speed_docs_per_sec: number;
  progress_percent: number;
  duration_seconds: number;
  logs: BatchTelemetryLog[];
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  filename?: string | null;
}
