// @ts-check
const { test: base, expect } = require('../../../frontend/node_modules/@playwright/test');
const { randomUUID } = require('crypto');
const { execFileSync } = require('child_process');
const path = require('path');
const ROOT = path.resolve(__dirname, '../../..');

async function tokenFor(request, tenant, role) {
  const response = await request.get(`/api/v1/auth/mock-token?role=${role}&tenant_id=${tenant}`);
  expect(response.status()).toBe(200);
  return response.json();
}

const test = base.extend({
  isolatedTenant: [async ({ page, request }, use, testInfo) => {
    const tenant = `r5_e2e_${randomUUID().replaceAll('-', '')}`;
    const auth = await tokenFor(request, tenant, 'PHYSICIAN_REVIEWER');
    const admin = await tokenFor(request, tenant, 'SYSTEM_ADMIN');
    const headers = { Authorization: `Bearer ${admin.access_token}`, 'X-Tenant-ID': tenant };
    await page.addInitScript(({ auth, tenant }) => {
      if (localStorage.getItem('medtext2kg_auth_token')) return;
      localStorage.setItem('medtext2kg_auth_token', auth.access_token);
      localStorage.setItem('medtext2kg_auth_user', JSON.stringify(auth.user));
      localStorage.setItem('medtext2kg_auth_tenant', tenant);
      localStorage.removeItem('medtext2kg_logged_out');
    }, { auth, tenant });
    try {
      if (/\/(03-quarantine|05-graph-explorer|09-error-recovery|10-rag-assistant)\.spec\.js$/.test(testInfo.file)) {
        const texts = /\/(05-graph-explorer|10-rag-assistant)\.spec\.js$/.test(testInfo.file)
          ? ['Patient has asthma and wheezing.', 'Patient has pneumonia and cough.']
          : ['Patient takes metformin.'];
        const submission = await request.post('/api/v1/batch/submit', { headers, data: { texts } });
        expect(submission.status()).toBe(202);
        const { job_id } = await submission.json();
        await expect.poll(async () => {
          const response = await request.get(`/api/v1/batch/status/${job_id}`, { headers });
          expect(response.status()).toBe(200);
          return (await response.json()).status;
        }, { timeout: 40000 }).toBe('COMPLETED');
      }
      await use(tenant);
    } finally {
      await expect.poll(async () => {
        const response = await request.get('/api/v1/batch/jobs', { headers });
        expect(response.status()).toBe(200);
        return (await response.json()).items.every(job => !['PENDING', 'RUNNING'].includes(job.status));
      }, { timeout: 40000 }).toBe(true);
      execFileSync('uv', ['run', 'python', '-c', `
import sys
from medtext2kg.storage.neo4j_sink import Neo4jSink
from medtext2kg.batch.job_store import BatchJobStore
tenant = sys.argv[1]
assert tenant.startswith('r5_e2e_')
with Neo4jSink() as sink:
    with sink.session() as session:
        session.run('MATCH (n {tenant_id: $tenant}) DETACH DELETE n', tenant=tenant).consume()
store = BatchJobStore()
try:
    for job_id in store.list_job_ids(tenant_id=tenant, limit=None):
        store._client.delete(store._key(job_id))
finally:
    store.close()
`, tenant], { cwd: ROOT, env: { ...process.env, PYTHONPATH: path.join(ROOT, 'src'), DEMO_MODE: 'true' } });
    }
  }, { auto: true }],
});

function isExpectedReadinessReloadAbort(request, errorText, reloadInProgress) {
  if (!reloadInProgress || request.method() !== 'GET' || errorText !== 'net::ERR_ABORTED') {
    return false;
  }
  return new URL(request.url()).pathname === '/health/ready';
}

async function switchRole(page, role, { onReloadStart, onReloadEnd } = {}) {
  const tenant = await page.evaluate(() => localStorage.getItem('medtext2kg_auth_tenant'));
  expect(tenant).toMatch(/^r5_e2e_/);
  const roles = {
    test_token_physician: 'PHYSICIAN_REVIEWER',
    test_token_researcher: 'CLINICAL_RESEARCHER',
    test_token_admin: 'SYSTEM_ADMIN',
  };
  const auth = await tokenFor(page.request, tenant, roles[role]);
  await page.evaluate(({ auth, tenant }) => {
    localStorage.setItem('medtext2kg_auth_token', auth.access_token);
    localStorage.setItem('medtext2kg_auth_user', JSON.stringify(auth.user));
    localStorage.setItem('medtext2kg_auth_tenant', tenant);
    localStorage.removeItem('medtext2kg_logged_out');
  }, { auth, tenant });
  onReloadStart?.();
  try {
    await page.reload();
  } finally {
    onReloadEnd?.();
  }
}

module.exports = { test, expect, switchRole, isExpectedReadinessReloadAbort };
