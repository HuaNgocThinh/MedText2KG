/**
 * Quarantine & Physician HITL Review Types (Milestone R5-04).
 */

export interface QuarantineRecordSummary {
  record_id: string;
  document_id: string;
  created_at: string;
  status: 'PENDING' | 'APPROVED' | 'REJECTED' | string;
  confidence_score: number;
  entity_count: number;
  relationship_count: number;
  quarantine_reason: string;
  reason?: string;
}

export interface QuarantineListResponse {
  total_records: number;
  limit: number;
  offset: number;
  records: QuarantineRecordSummary[];
}

export interface QuarantineReviewRequest {
  action: 'APPROVE' | 'REJECT';
  review_notes?: string;
}

export interface QuarantineReviewResponse {
  record_id: string;
  action: string;
  status: string;
  reviewer_id: string;
  reviewed_at: string;
  promoted_nodes: number;
  promoted_edges: number;
  audit_event_id: string;
}

export type ReviewStatus = 'AUTO_APPROVED' | 'VERIFIED_WITH_WARNING' | 'PENDING_REVIEW' | 'MANUAL_APPROVED' | 'ADJUDICATED_REJECTED' | 'REMAPPED';

export interface QuarantineItem {
  item_id: string;
  document_ids: string[];
  entity_mention: string;
  suggested_label: string;
  suggested_code: string;
  confidence_score: number;
  context_span: string;
  quarantine_reason: string;
  status: ReviewStatus;
  created_at: string | null;
  tenant_id: string;
  reviewed_by: string | null;
  reviewed_at: string | null;
  remapped_from: string | null;
  merged_into: string | null;
  rejection_reason: string | null;
}

export interface QuarantineItemListResponse {
  total_count: number;
  items: QuarantineItem[];
  status_filter: ReviewStatus | 'ALL' | 'ADJUDICATED';
  limit: number;
  offset: number;
  demo_mode: boolean;
}

export interface AdjudicateRequest {
  item_id: string;
  action: 'APPROVE' | 'REJECT' | 'REMAP';
  new_concept_code?: string;
  rationale?: string;
  tenant_id?: string;
}

export interface AdjudicateResponse {
  success: boolean;
  item_id: string;
  action: AdjudicateRequest['action'];
  status: ReviewStatus;
  message: string;
  tenant_id: string;
  reviewed_by: string;
  reviewed_at: string | null;
  merged_into: string | null;
  remapped_from: string | null;
  promoted_edges: number;
  skipped_edges: { relation_type: string; reason: string }[];
}
