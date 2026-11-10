/**
 * Quarantine & Physician HITL Review Types.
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

