// @ts-check
const { test, expect } = require('@playwright/test');
const { randomUUID } = require('crypto');
const { execFileSync } = require('child_process');
const path = require('path');
const ROOT = path.resolve(__dirname, '../..');
const UPLOAD = path.join(ROOT, 'tests/fixtures/r5_batch_upload.jsonl');

function graphState(tenant, cleanup = false) {
  return JSON.parse(execFileSync('uv', ['run', 'python', '-c', `
import json, sys
from medtext2kg.storage.neo4j_sink import Neo4jSink
from medtext2kg.batch.job_store import BatchJobStore
tenant, cleanup = sys.argv[1], sys.argv[2] == 'true'
assert tenant.startswith('r5_e2e_')
with Neo4jSink() as sink:
    with sink.session() as session:
        if cleanup:
            session.run('MATCH (n {tenant_id: $tenant}) DETACH DELETE n', tenant=tenant).consume()
            store = BatchJobStore()
            try:
                for job_id in store.list_job_ids(tenant_id=tenant, limit=None):
                    store._client.delete(store._key(job_id))
            finally:
                store.close()
            print(json.dumps({'cleaned': True}))
        else:
            nodes = session.run('MATCH (n {tenant_id: $tenant}) RETURN n.id AS id, labels(n) AS labels, properties(n) AS props', tenant=tenant).data()
            edges = session.run('MATCH (s {tenant_id: $tenant})-[r]->(t {tenant_id: $tenant}) RETURN s.id AS source, t.id AS target, type(r) AS type', tenant=tenant).data()
            print(json.dumps({'nodes': nodes, 'edges': edges}, default=str))
`, tenant, String(cleanup)], {
    cwd: ROOT,
    env: { ...process.env, PYTHONPATH: path.join(ROOT, 'src'), DEMO_MODE: 'true' },
    encoding: 'utf8',
  }));
}

test.describe('11 - Real batch upload and quarantine lifecycle', () => {
  let tenant;
  let auth;
  let headers;

  test.beforeEach(async ({ page, request }) => {
    tenant = `r5_e2e_${randomUUID().replaceAll('-', '')}`;
    const response = await request.get(`/api/v1/auth/mock-token?role=REVIEWER&tenant_id=${tenant}`);
    expect(response.status()).toBe(200);
    auth = await response.json();
    headers = { Authorization: `Bearer ${auth.access_token}`, 'X-Tenant-ID': tenant };
    await page.addInitScript(({ auth, tenant }) => {
      if (localStorage.getItem('medtext2kg_auth_token')) return;
      localStorage.setItem('medtext2kg_auth_token', auth.access_token);
      localStorage.setItem('medtext2kg_auth_user', JSON.stringify(auth.user));
      localStorage.setItem('medtext2kg_auth_tenant', tenant);
      localStorage.removeItem('medtext2kg_logged_out');
    }, { auth, tenant });
  });

  test.afterEach(async ({ request }) => {
    if (!tenant || !headers) return;
    await expect.poll(async () => {
      const response = await request.get('/api/v1/batch/jobs', { headers });
      if (!response.ok()) return false;
      const body = await response.json();
      return body.items.every(job => !['PENDING', 'RUNNING'].includes(job.status));
    }, { timeout: 40000 }).toBe(true);
    expect(graphState(tenant, true).cleaned).toBe(true);
  });

  test('uploads JSONL, streams real telemetry, approves/remaps/rejects, verifies graph and RAG', async ({ page, request }) => {
    const pageErrors = [];
    page.on('pageerror', error => pageErrors.push(error.message));
    await page.goto('/batch');
    await expect(page.getByText(/DEMO MODE/)).toBeVisible();
    const uploadResponse = page.waitForResponse(response =>
      response.url().includes('/api/v1/batch/upload') && response.request().method() === 'POST');
    await page.locator('#batch-file-input').setInputFiles(UPLOAD);
    const accepted = await uploadResponse;
    expect(accepted.status()).toBe(202);
    const job = await accepted.json();
    expect(job.tenant_id).toBe(tenant);
    expect(job.total_docs).toBe(3);
    await expect.poll(async () => {
      const response = await request.get(`/api/v1/batch/status/${job.job_id}`, { headers });
      expect(response.status()).toBe(200);
      return (await response.json()).status;
    }, { timeout: 30000 }).toBe('COMPLETED');
    const telemetry = await (await request.get(`/api/v1/batch/status/${job.job_id}`, { headers })).json();
    expect(telemetry.processed_docs).toBe(3);
    expect(telemetry.quarantined_docs).toBe(3);
    expect(telemetry.quarantined_entities).toBe(3);
    await expect(page.locator('#badge-processed-docs')).toContainText('3 / 3');
    await expect(page.locator('#badge-quarantine-docs')).toContainText('3 entities');
    await expect(page.locator('#batch-terminal-log')).toContainText('Job finished with status COMPLETED');
    const stream = await request.get(`/api/v1/batch/stream/${job.job_id}`, { headers });
    expect(stream.status()).toBe(200);
    expect(await stream.text()).toContain('event: complete');
    const queue = await (await request.get('/api/v1/quarantine/items', { headers })).json();
    expect(queue.total_count).toBe(3);
    expect(new Set(queue.items.map(item => item.item_id)).size).toBe(3);
    expect(queue.items.every(item => item.status === 'PENDING_REVIEW')).toBe(true);
    const originalApprovedItem = queue.items.find(item => item.entity_mention === 'Metformin');
    expect(originalApprovedItem.confidence_score).toBeGreaterThan(0);
    expect(originalApprovedItem.confidence_score).toBeLessThan(0.65);

    await page.goto('/quarantine');
    for (const [mention, action, button] of [
      ['Metformin', 'APPROVE', '#btn-approve-quarantine'],
      ['Aspirin', 'REMAP', '#btn-modal-remap'],
      ['Insulin', 'REJECT', '#btn-reject-quarantine'],
    ]) {
      const item = queue.items.find(item => item.entity_mention === mention);
      expect(item).toBeTruthy();
      const row = page.locator('#quarantine-tbody tr').filter({ hasText: mention });
      await row.locator('button').click();
      await page.locator('#q-reject-reason').fill(`Synthetic reviewer rationale for ${action}`);
      if (action === 'REMAP') await page.locator('#q-remap-code-input').fill('SNOMED:387458008');
      const decisionResponse = page.waitForResponse(response =>
        response.url().includes('/api/v1/quarantine/adjudicate') && response.request().method() === 'POST');
      await page.locator(button).click();
      const decision = await decisionResponse;
      expect(decision.status()).toBe(200);
      const result = await decision.json();
      expect(result.item_id).toBe(item.item_id);
      expect(result.audit_event_id).toBeTruthy();
      expect(result.status).toBe({ APPROVE: 'MANUAL_APPROVED', REMAP: 'REMAPPED', REJECT: 'ADJUDICATED_REJECTED' }[action]);
      const repeat = await request.post('/api/v1/quarantine/adjudicate', {
        headers, data: { item_id: item.item_id, action, new_concept_code: 'SNOMED:387458008' },
      });
      expect(repeat.status()).toBe(409);
      await expect(row).toHaveCount(0);
    }
    const empty = await (await request.get('/api/v1/quarantine/items', { headers })).json();
    expect(empty.total_count).toBe(0);
    const history = await (await request.get('/api/v1/quarantine/history', { headers })).json();
    expect(history.total_count).toBe(3);
    await page.locator('#btn-quarantine-history').click();
    await expect(page.locator('#quarantine-tbody tr')).toHaveCount(3);
    const graph = graphState(tenant);
    const approved = graph.nodes.find(node => node.props.review_status === 'MANUAL_APPROVED');
    const rejected = graph.nodes.find(node => node.props.review_status === 'ADJUDICATED_REJECTED');
    const remapped = graph.nodes.find(node => node.props.canonical_id === 'SNOMED:387458008');
    expect(approved.labels).toContain('Entity');
    expect(approved.labels).not.toContain('QuarantineEntity');
    expect(approved.props.quarantined).toBeUndefined();
    expect(approved.id).toBe(originalApprovedItem.item_id);
    expect(approved.props.confidence_score).toBe(originalApprovedItem.confidence_score);
    expect(rejected.labels).toContain('QuarantineEntity');
    expect(remapped.labels).toContain('Entity');
    expect(graph.nodes.filter(node => node.props.canonical_id === 'SNOMED:387458008')).toHaveLength(1);
    expect(graph.edges.filter(edge => edge.type === 'MENTIONS' && [approved.id, remapped.id].includes(edge.target))).toHaveLength(2);
    expect(graph.edges.filter(edge => edge.type === 'TAKES' && [approved.id, remapped.id].includes(edge.target))).toHaveLength(2);
    await page.goto('/rag');
    await page.locator('#rag-query-input').fill('Tell me about Metformin');
    const ragResponse = page.waitForResponse(response =>
      response.url().includes('/api/v1/rag/query') && response.request().method() === 'POST');
    await page.locator('#btn-rag-submit').click();
    const rag = await ragResponse;
    expect(rag.status()).toBe(200);
    const evidence = (await rag.json()).evidence_graph;
    expect(evidence.nodes.some(node => node.id === approved.id)).toBe(true);
    expect(evidence.edges.some(edge => edge.target === approved.id && (edge.type || edge.relation_type) === 'TAKES')).toBe(true);
    await expect(page.locator('#rag-answer-panel')).toContainText('Metformin');
    expect(pageErrors).toEqual([]);
  });

  test('a stale review returns 409, removes the stale selection and reloads the real queue', async ({ page, request }) => {
    const submission = await request.post('/api/v1/batch/submit', { headers, data: { texts: ['Patient takes metformin.'] } });
    expect(submission.status()).toBe(202);
    const job = await submission.json();
    await expect.poll(async () => (await (await request.get(`/api/v1/batch/status/${job.job_id}`, { headers })).json()).status).toBe('COMPLETED');
    const queue = await (await request.get('/api/v1/quarantine/items', { headers })).json();
    expect(queue.total_count).toBe(1);
    const item = queue.items[0];
    await page.goto('/quarantine');
    const row = page.locator(`[data-item-id="${item.item_id}"]`);
    await row.locator('button').click();
    await page.locator('#q-reject-reason').fill('Synthetic stale review');
    const competing = await request.post('/api/v1/quarantine/adjudicate', { headers, data: { item_id: item.item_id, action: 'APPROVE' } });
    expect(competing.status()).toBe(200);
    const decision = page.waitForResponse(response => response.url().includes('/api/v1/quarantine/adjudicate') && response.request().method() === 'POST');
    await page.locator('#btn-approve-quarantine').click();
    expect((await decision).status()).toBe(409);
    await expect(page.locator('#quarantine-action-conflict')).toBeVisible();
    await expect(row).toHaveCount(0);
    await expect(page.locator('#q-detail-id')).toHaveText('-');
    await expect(page.getByText(/Action APPROVE completed/)).toHaveCount(0);
  });

  test('an administrator viewing ALL remaps only the selected concrete tenant', async ({ page, request }) => {
    const submission = await request.post('/api/v1/batch/submit', { headers, data: { texts: ['Patient takes metformin.'] } });
    expect(submission.status()).toBe(202);
    const job = await submission.json();
    await expect.poll(async () => (await (await request.get(`/api/v1/batch/status/${job.job_id}`, { headers })).json()).status).toBe('COMPLETED');
    const queue = await (await request.get('/api/v1/quarantine/items', { headers })).json();
    expect(queue.total_count).toBe(1);
    const item = queue.items[0];
    const adminResponse = await request.get(`/api/v1/auth/mock-token?role=SYSTEM_ADMIN&tenant_id=${tenant}`);
    expect(adminResponse.status()).toBe(200);
    const admin = await adminResponse.json();
    await page.goto('/quarantine');
    await page.evaluate(admin => {
      localStorage.setItem('medtext2kg_auth_token', admin.access_token);
      localStorage.setItem('medtext2kg_auth_user', JSON.stringify(admin.user));
      localStorage.setItem('medtext2kg_auth_tenant', 'ALL');
    }, admin);
    await page.reload();
    const row = page.locator(`[data-item-id="${item.item_id}"]`);
    await row.locator('button').click();
    await page.locator('#q-remap-code-input').fill('SNOMED:12345');
    await page.locator('#q-reject-reason').fill('Synthetic admin remap');
    const decision = page.waitForResponse(response => response.url().includes('/api/v1/quarantine/adjudicate') && response.request().method() === 'POST');
    await page.locator('#btn-modal-remap').click();
    const response = await decision;
    expect(response.status()).toBe(200);
    expect(response.request().headers()['x-tenant-id']).toBe(tenant);
    expect(response.request().postDataJSON().tenant_id).toBe(tenant);
    expect((await response.json()).status).toBe('REMAPPED');
    expect(graphState(tenant).nodes.filter(node => node.props.canonical_id === 'SNOMED:12345')).toHaveLength(1);
  });

  test('unknown IDs and cross-tenant status/SSE never produce synthetic success', async ({ page, request }) => {
    await page.goto('/batch');
    await page.locator('#inspect-job-id').fill('job-does-not-exist');
    await page.locator('#btn-inspect-job').click();
    await expect(page.getByText('Batch job not found.')).toBeVisible();
    await expect(page.locator('#job-inspect-result')).toHaveCount(0);
    const upload = await request.post('/api/v1/batch/submit', { headers, data: { texts: ['Patient has asthma.'] } });
    expect(upload.status()).toBe(202);
    const job = await upload.json();
    const otherResponse = await request.get(`/api/v1/auth/mock-token?role=REVIEWER&tenant_id=${tenant}_other`);
    const other = await otherResponse.json();
    const otherHeaders = { Authorization: `Bearer ${other.access_token}`, 'X-Tenant-ID': `${tenant}_other` };
    for (const route of ['status', 'stream']) {
      const response = await request.get(`/api/v1/batch/${route}/${job.job_id}`, { headers: otherHeaders });
      expect(response.status()).toBe(404);
    }
    for (const item_id of ['q-unknown', 'mock-unknown']) {
      const response = await request.post('/api/v1/quarantine/adjudicate', { headers, data: { item_id, action: 'APPROVE' } });
      expect(response.status()).toBe(404);
    }
  });
});
