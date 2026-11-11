/**
 * Enterprise API Client with Auth / Tenant Interceptors & Error Sanitization.
 */

import { useAuthStore } from '@/stores/auth-store';
import type {
  PipelineProcessRequest,
  PipelineProcessResponse,
} from '@/types/workbench';
import type {
  GraphStatsResponse,
  SubgraphEdge,
  SubgraphNode,
  SubgraphResponse,
} from '@/types/graph';
import type {
  QuarantineListResponse,
  QuarantineReviewRequest,
  QuarantineReviewResponse,
} from '@/types/quarantine';
import type {
  JobStatusResponse,
  JobSubmitRequest,
  JobSubmitResponse,
} from '@/types/batch';
import type {
  AuditLogListResponse,
} from '@/types/audit';
import type { UserRole } from '@/types/auth';

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, message: string, code = 'API_ERROR') {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

export class UnauthorizedError extends ApiError {
  constructor(message = 'Session expired or authentication required.') {
    super(401, message, 'UNAUTHORIZED');
    this.name = 'UnauthorizedError';
  }
}

export class ForbiddenError extends ApiError {
  constructor(message = 'Access denied: You lack required privileges for this clinical operation.') {
    super(403, message, 'FORBIDDEN');
    this.name = 'ForbiddenError';
  }
}

export class ServerError extends ApiError {
  constructor(status: number, message: string, code = 'SERVER_ERROR') {
    super(status, message, code);
    this.name = 'ServerError';
  }
}

interface RequestConfig extends RequestInit {
  params?: Record<string, string | number | boolean | undefined>;
}

export async function request<T>(endpoint: string, config: RequestConfig = {}): Promise<T> {
  const { params, headers: customHeaders, ...customConfig } = config;

  // Build query string if params are provided
  let url = endpoint;
  if (params) {
    const searchParams = new URLSearchParams();
    for (const [key, val] of Object.entries(params)) {
      if (val !== undefined && val !== null) {
        searchParams.append(key, String(val));
      }
    }
    const queryString = searchParams.toString();
    if (queryString) {
      url += (url.includes('?') ? '&' : '?') + queryString;
    }
  }

  // Get auth store state
  const { token, tenantId } = useAuthStore.getState();

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    Accept: 'application/json',
    ...(customHeaders as Record<string, string>),
  };

  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }

  // Ensure X-Tenant-ID header is explicitly sent from custom headers or active store state
  const effectiveTenant =
    (customHeaders as Record<string, string> | undefined)?.['X-Tenant-ID'] ||
    tenantId ||
    'tenant_hospital_a';

  if (effectiveTenant) {
    headers['X-Tenant-ID'] = effectiveTenant;
  }

  let response: Response;
  try {
    response = await fetch(url, {
      ...customConfig,
      headers,
    });
  } catch (networkErr: unknown) {
    const message = networkErr instanceof Error ? networkErr.message : 'Network connection failed';
    throw new ServerError(503, `Network error: ${message}`, 'NETWORK_ERROR');
  }

  if (!response.ok) {
    let errorDetail = '';
    let errorCode = 'ERROR';
    try {
      const errorJson = (await response.json()) as { detail?: string | { message?: string; code?: string }; code?: string };
      if (typeof errorJson.detail === 'string') {
        errorDetail = errorJson.detail;
      } else if (typeof errorJson.detail === 'object' && errorJson.detail !== null) {
        errorDetail = errorJson.detail.message || JSON.stringify(errorJson.detail);
        errorCode = errorJson.detail.code || errorCode;
      }
      if (errorJson.code) {
        errorCode = errorJson.code;
      }
    } catch {
      // Body is not JSON
    }

    if (response.status === 401) {
      const isExpiredOrUnauthorized =
        !errorDetail ||
        /expired|unauthorized|token|credential/i.test(errorDetail) ||
        /TOKEN_EXPIRED|UNAUTHORIZED/i.test(errorCode);

      if (isExpiredOrUnauthorized && typeof window !== 'undefined' && !window.location.pathname.startsWith('/login')) {
        setTimeout(() => {
          useAuthStore.getState().logout();
          window.location.href = '/login?session_expired=true';
        }, 2000);
      }

      throw new UnauthorizedError(errorDetail || 'Missing or expired authentication credentials');
    }

    if (response.status === 403) {
      throw new ForbiddenError(
        errorDetail || 'Access denied: You do not possess the required RBAC privileges for this clinical operation.'
      );
    }

    if (response.status === 504) {
      throw new ServerError(
        504,
        'The extraction pipeline timed out while processing clinical text. Consider chunking long narratives.',
        'GATEWAY_TIMEOUT'
      );
    }

    if (response.status >= 500) {
      const safeMessage =
        errorDetail ||
        'An internal server error occurred while executing the knowledge pipeline. Service logs have captured this incident.';
      throw new ServerError(response.status, safeMessage, errorCode || 'INTERNAL_ERROR');
    }

    throw new ApiError(response.status, errorDetail || `Request failed with status ${response.status}`, errorCode);
  }

  return (await response.json()) as T;
}

// -----------------------------------------------------------------------------
// Typed Domain API Services
// -----------------------------------------------------------------------------

export const pipelineApi = {
  process: (payload: PipelineProcessRequest): Promise<PipelineProcessResponse> =>
    request<PipelineProcessResponse>('/api/v1/pipeline/process', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};

export const graphApi = {
  getStats: (explicitTenantId?: string): Promise<GraphStatsResponse> => {
    const activeTenant = explicitTenantId || useAuthStore.getState().tenantId;
    return request<GraphStatsResponse>('/api/v1/graph/stats', {
      method: 'GET',
      headers: activeTenant ? { 'X-Tenant-ID': activeTenant } : {},
    });
  },

  getSubgraph: (
    documentId?: string,
    options?: { limit?: number; relationTypes?: string[]; tenantId?: string }
  ): Promise<SubgraphResponse> => {
    const activeTenant = options?.tenantId || useAuthStore.getState().tenantId;
    return request<SubgraphResponse>('/api/v1/graph/subgraph', {
      method: 'GET',
      headers: activeTenant ? { 'X-Tenant-ID': activeTenant } : {},
      params: {
        document_id: documentId,
        subgraph_limit: options?.limit ?? 50,
        relation_types: options?.relationTypes?.join(','),
      },
    });
  },

  searchGraph: (
    query: string,
    options?: { limit?: number; tenantId?: string }
  ): Promise<SubgraphResponse> => {
    const activeTenant = options?.tenantId || useAuthStore.getState().tenantId;
    return request<SubgraphResponse>('/api/v1/graph/subgraph', {
      method: 'GET',
      headers: activeTenant ? { 'X-Tenant-ID': activeTenant } : {},
      params: {
        document_id: query,
        subgraph_limit: options?.limit ?? 50,
      },
    });
  },
};

export const quarantineApi = {
  listRecords: (options?: {
    status?: string;
    limit?: number;
    offset?: number;
  }): Promise<QuarantineListResponse> =>
    request<QuarantineListResponse>('/api/v1/quarantine/records', {
      method: 'GET',
      params: {
        status: options?.status,
        limit: options?.limit ?? 20,
        offset: options?.offset ?? 0,
      },
    }),

  reviewRecord: (
    recordId: string,
    payload: QuarantineReviewRequest
  ): Promise<QuarantineReviewResponse> =>
    request<QuarantineReviewResponse>(`/api/v1/quarantine/${recordId}/review`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};

export const batchApi = {
  submit: (payload: JobSubmitRequest, explicitTenantId?: string): Promise<JobSubmitResponse> => {
    const activeTenant = explicitTenantId || useAuthStore.getState().tenantId;
    return request<JobSubmitResponse>('/api/v1/jobs/submit', {
      method: 'POST',
      headers: activeTenant ? { 'X-Tenant-ID': activeTenant } : {},
      body: JSON.stringify(payload),
    });
  },

  submitJob: (payload: JobSubmitRequest, explicitTenantId?: string): Promise<JobSubmitResponse> =>
    batchApi.submit(payload, explicitTenantId),

  getJobStatus: (jobId: string): Promise<JobStatusResponse> =>
    request<JobStatusResponse>(`/api/v1/jobs/${jobId}`, {
      method: 'GET',
    }),
};

export const auditApi = {
  getLogs: (options?: {
    userId?: string;
    action?: string;
    tenantId?: string;
    limit?: number;
    offset?: number;
  }): Promise<AuditLogListResponse> =>
    request<AuditLogListResponse>('/api/v1/audit/logs', {
      method: 'GET',
      params: {
        user_id: options?.userId,
        action: options?.action,
        tenant_id: options?.tenantId,
        limit: options?.limit ?? 50,
        offset: options?.offset ?? 0,
      },
    }),
};

export interface MockTokenResponse {
  access_token: string;
  token_type: string;
  tenant_id: string;
  user: {
    user_id: string;
    username: string;
    email: string;
    roles: UserRole[];
    role?: UserRole;
    tenant_id: string;
    is_active?: boolean;
  };
}

export const authApi = {
  getMockToken: (role: string, tenantId: string, username?: string): Promise<MockTokenResponse> =>
    request<MockTokenResponse>('/api/v1/auth/mock-token', {
      method: 'GET',
      params: {
        role,
        tenant_id: tenantId,
        username,
      },
    }),
};

export interface RAGQueryRequest {
  query: string;
  max_hops?: number;
  include_subgraph?: boolean;
}

export interface RAGQueryResponse {
  answer: string;
  cypher_query: string;
  citations: string[];
  evidence_graph: {
    nodes: SubgraphNode[];
    edges: SubgraphEdge[];
  };
  execution_time_ms: number;
}

export interface Text2CypherRequest {
  query: string;
}

export interface Text2CypherResponse {
  cypher_query: string;
  sanitized_query: string;
  parameters: Record<string, unknown>;
  execution_time_ms: number;
}

export const ragApi = {
  query: (payload: RAGQueryRequest, explicitTenantId?: string): Promise<RAGQueryResponse> => {
    const activeTenant = explicitTenantId || useAuthStore.getState().tenantId;
    return request<RAGQueryResponse>('/api/v1/rag/query', {
      method: 'POST',
      headers: activeTenant ? { 'X-Tenant-ID': activeTenant } : {},
      body: JSON.stringify(payload),
    });
  },

  text2cypher: (payload: Text2CypherRequest, explicitTenantId?: string): Promise<Text2CypherResponse> => {
    const activeTenant = explicitTenantId || useAuthStore.getState().tenantId;
    return request<Text2CypherResponse>('/api/v1/rag/text2cypher', {
      method: 'POST',
      headers: activeTenant ? { 'X-Tenant-ID': activeTenant } : {},
      body: JSON.stringify(payload),
    });
  },
};


