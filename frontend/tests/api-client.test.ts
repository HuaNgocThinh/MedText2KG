import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, batchApi, quarantineApi } from '@/services/api-client';
import { useAuthStore } from '@/stores/auth-store';
import type { BatchTelemetryResponse } from '@/types/batch';

const fetchMock = vi.fn();

beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock);
  fetchMock.mockReset();
  useAuthStore.setState({ token: 'signed-token', tenantId: 'isolated-tenant', isAuthenticated: true });
});

afterEach(() => vi.unstubAllGlobals());

describe('batch and quarantine HTTP contracts', () => {
  it('uploads FormData with auth and tenant but without a JSON content type', async () => {
    fetchMock.mockResolvedValue(new Response(JSON.stringify({ job_id: 'job-real' })));
    await batchApi.uploadFile(new File(['[]'], 'input.json'));
    const [url, config] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/v1/batch/upload');
    expect(config.body).toBeInstanceOf(FormData);
    expect(config.headers.get('Content-Type')).toBeNull();
    expect(config.headers.get('Authorization')).toBe('Bearer signed-token');
    expect(config.headers.get('X-Tenant-ID')).toBe('isolated-tenant');
  });

  it.each([404, 409, 413, 503])('preserves HTTP %s rather than synthesizing success', async (status) => {
    fetchMock.mockResolvedValue(new Response(JSON.stringify({ detail: { message: 'Rejected', code: 'REJECTED' } }), { status }));
    await expect(batchApi.getTelemetry('unknown')).rejects.toMatchObject({ status, message: 'Rejected' });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('preserves AbortError', async () => {
    const aborted = new DOMException('Cancelled', 'AbortError');
    fetchMock.mockRejectedValue(aborted);
    await expect(batchApi.getTelemetry('job', new AbortController().signal)).rejects.toBe(aborted);
  });

  it('uses the tenant header for quarantine and sends pagination', async () => {
    fetchMock.mockResolvedValue(new Response('{}'));
    await quarantineApi.listItems({ status: 'PENDING_REVIEW', tenant: 'other-tenant', offset: 50 });
    const [url, config] = fetchMock.mock.calls[0];
    expect(url).toContain('offset=50');
    expect(url).not.toContain('tenant=');
    expect(config.headers.get('X-Tenant-ID')).toBe('other-tenant');
  });

  it('binds adjudication to the selected record tenant and AbortSignal', async () => {
    useAuthStore.setState({ tenantId: 'ALL' });
    fetchMock.mockResolvedValue(new Response('{}'));
    const controller = new AbortController();
    await quarantineApi.adjudicate({ item_id: 'item', action: 'REMAP', tenant_id: 'record-tenant', new_concept_code: 'SNOMED:12345' }, controller.signal);
    const [, config] = fetchMock.mock.calls[0];
    expect(config.headers.get('X-Tenant-ID')).toBe('record-tenant');
    expect(JSON.parse(config.body).tenant_id).toBe('record-tenant');
    expect(config.signal).toBe(controller.signal);
  });

  it('does not log out a newer session after an older request returns 401', async () => {
    vi.useFakeTimers();
    try {
      fetchMock.mockResolvedValue(new Response(JSON.stringify({ detail: 'Token expired' }), { status: 401 }));
      await expect(batchApi.getTelemetry('job')).rejects.toMatchObject({ status: 401 });
      useAuthStore.setState({ token: 'new-signed-token', isAuthenticated: true });
      await vi.runAllTimersAsync();
      expect(useAuthStore.getState().token).toBe('new-signed-token');
      expect(useAuthStore.getState().isAuthenticated).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it('reads split UTF-8 and CRLF SSE frames with authenticated headers', async () => {
    const snapshot = { job_id: 'job', status: 'COMPLETED', logs: [{ message: 'đã xong' }] };
    const bytes = new TextEncoder().encode(`event: progress\r\ndata: ${JSON.stringify(snapshot)}\r\n\r\nevent: complete\r\ndata: ${JSON.stringify(snapshot)}\r\n\r\n`);
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (let i = 0; i < bytes.length; i += 3) controller.enqueue(bytes.slice(i, i + 3));
        controller.close();
      },
    });
    fetchMock.mockResolvedValue(new Response(stream));
    const progress = vi.fn<(value: BatchTelemetryResponse) => void>();
    await batchApi.streamTelemetry('job', progress, new AbortController().signal);
    expect(progress).toHaveBeenCalledTimes(2);
    expect(progress.mock.calls[1][0]).toEqual(snapshot);
    expect(fetchMock.mock.calls[0][1].headers.get('Authorization')).toBe('Bearer signed-token');
    expect(fetchMock.mock.calls[0][1].headers.get('Accept')).toBe('text/event-stream');
  });

  it('does not turn an SSE error into a telemetry snapshot', async () => {
    const bytes = new TextEncoder().encode('event: error\ndata: {"code":"JOB_NOT_FOUND","message":"Missing"}\n\n');
    fetchMock.mockResolvedValue(new Response(new ReadableStream({ start(controller) { controller.enqueue(bytes); controller.close(); } })));
    const progress = vi.fn();
    await expect(batchApi.streamTelemetry('job', progress, new AbortController().signal)).rejects.toBeInstanceOf(ApiError);
    expect(progress).not.toHaveBeenCalled();
  });
});

describe('explicit demo initialization', () => {
  beforeEach(() => {
    localStorage.clear();
    useAuthStore.setState({ token: null, user: null, tenantId: '', isAuthenticated: false, isLoading: true });
  });

  it.each([false, true])('only initializes a demo session when demo_mode is %s', async (demo_mode) => {
    fetchMock.mockResolvedValue(new Response(JSON.stringify({ demo_mode })));
    await useAuthStore.getState().initializeAuth();
    expect(useAuthStore.getState().isAuthenticated).toBe(demo_mode);
    expect(useAuthStore.getState().token).toBe(demo_mode ? 'test_token_physician' : null);
  });

  it('does not overwrite a login while the demo health request is pending', async () => {
    let resolveHealth!: (response: Response) => void;
    fetchMock.mockReturnValue(new Promise<Response>(resolve => { resolveHealth = resolve; }));
    const initialization = useAuthStore.getState().initializeAuth();
    useAuthStore.setState({ token: 'new-login-token', isAuthenticated: true });
    resolveHealth(new Response(JSON.stringify({ demo_mode: true })));
    await initialization;
    expect(useAuthStore.getState().token).toBe('new-login-token');
  });

  it('clears the active tenant when logging out', () => {
    useAuthStore.setState({ token: 'signed-token', tenantId: 'isolated-tenant', isAuthenticated: true });
    useAuthStore.getState().logout();
    expect(useAuthStore.getState().tenantId).toBe('');
    expect(useAuthStore.getState().isAuthenticated).toBe(false);
  });

  it('remains unauthenticated when runtime health is unavailable', async () => {
    fetchMock.mockRejectedValue(new Error('Offline'));
    await useAuthStore.getState().initializeAuth();
    expect(useAuthStore.getState().isAuthenticated).toBe(false);
  });

  it('does not invent a tenant when restoring or logging in', async () => {
    const user = { user_id: 'user', username: 'user', email: '', roles: ['CLINICIAN'] as const, tenant_id: '' };
    useAuthStore.getState().login('signed-token', { ...user, roles: [...user.roles] });
    expect(useAuthStore.getState().tenantId).toBe('');
    useAuthStore.setState({ token: null, tenantId: '', isAuthenticated: false });
    await useAuthStore.getState().initializeAuth();
    expect(useAuthStore.getState().tenantId).toBe('');
  });

  it.each([403, 503])('preserves the session when demo role minting fails with %s', async (status) => {
    useAuthStore.setState({ token: 'signed-token', tenantId: 'isolated-tenant', isAuthenticated: true });
    fetchMock.mockResolvedValue(new Response(JSON.stringify({ detail: { message: 'Demo token unavailable' } }), { status }));
    await expect(useAuthStore.getState().setRole('test_token_admin')).rejects.toMatchObject({ status });
    expect(useAuthStore.getState().token).toBe('signed-token');
    expect(useAuthStore.getState().tenantId).toBe('isolated-tenant');
  });

  it('uses the server-issued role identity rather than synthesizing a token', async () => {
    useAuthStore.setState({ token: 'signed-token', tenantId: 'isolated-tenant', isAuthenticated: true });
    const user = { user_id: 'server-user', username: 'server-reviewer', email: '', roles: ['REVIEWER'], tenant_id: 'isolated-tenant' };
    fetchMock.mockResolvedValue(new Response(JSON.stringify({ access_token: 'server-issued-jwt', user, tenant_id: 'isolated-tenant' })));
    await useAuthStore.getState().setRole('test_token_physician');
    expect(useAuthStore.getState().token).toBe('server-issued-jwt');
    expect(useAuthStore.getState().user).toEqual(user);
    expect(fetchMock.mock.calls[0][0]).toContain('role=PHYSICIAN_REVIEWER');
  });

  it('ignores a role response belonging to an older tenant or session', async () => {
    useAuthStore.setState({ token: 'signed-token', tenantId: 'isolated-tenant', isAuthenticated: true });
    let resolveToken!: (response: Response) => void;
    fetchMock.mockReturnValue(new Promise<Response>(resolve => { resolveToken = resolve; }));
    const switching = useAuthStore.getState().setRole('test_token_admin');
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    useAuthStore.setState({ token: 'new-session', tenantId: 'new-tenant' });
    resolveToken(new Response(JSON.stringify({ access_token: 'old-role-token', tenant_id: 'isolated-tenant', user: {} })));
    await switching;
    expect(useAuthStore.getState().token).toBe('new-session');
    expect(useAuthStore.getState().tenantId).toBe('new-tenant');
  });
});
