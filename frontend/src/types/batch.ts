/**
 * Asynchronous Batch Ingestion Types.
 */

export interface JobSubmitRequest {
  texts?: string[];
  items?: unknown[];
  priority?: 'low' | 'normal' | 'high';
  document_ids?: string[];
  batch_size?: number;
}

export interface JobSubmitResponse {
  job_id: string;
  status: string;
  total_documents: number;
  total_items: number;
  batch_size: number;
  submitted_at: string;
  estimated_duration_seconds: number;
}

export interface JobStatusResponse {
  job_id: string;
  status: 'PENDING' | 'RUNNING' | 'IN_PROGRESS' | 'COMPLETED' | 'FAILED' | string;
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

