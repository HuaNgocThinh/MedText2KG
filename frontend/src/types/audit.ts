/**
 * Enterprise Audit Trail Explorer Types.
 */

export interface AuditLogItemResponse {
  event_id: string;
  timestamp: string;
  user_id: string;
  tenant_id: string;
  role: string;
  action: string;
  resource_id: string;
  status: string;
  details: Record<string, unknown>;
}

export interface AuditLogListResponse {
  total_logs: number;
  logs: AuditLogItemResponse[];
}

