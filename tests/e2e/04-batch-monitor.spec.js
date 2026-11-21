// @ts-check
const { test, expect } = require('./helpers/auth');

test.describe('04 - Batch Pipeline & Queue Monitor Workflow', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/batch');
    await expect(page.locator('#batch-input')).toBeVisible();
  });

  test('should submit asynchronous batch job and display in session history', async ({ page }) => {
    const batchInput = page.locator('#batch-input');
    const btnSubmit = page.locator('#btn-submit-batch');
    const jobsTbody = page.locator('#batch-jobs-tbody');

    // Input two clinical notes in JSON array format
    const payload = JSON.stringify([
      'Patient reports chronic migraine with photophobia.',
      'Individual diagnosed with hypertension stage 2.'
    ]);
    await batchInput.fill(payload);

    await btnSubmit.click();

    // Verify success toast or session table row
    await expect(jobsTbody.locator('tr').first()).toBeVisible({ timeout: 10000 });
    const firstRow = jobsTbody.locator('tr').first();

    // Verify row has Job ID and status badge
    await expect(firstRow).not.toContainText(/no batch jobs in current session/i);
    const jobIdCell = firstRow.locator('td').first();
    await expect(jobIdCell).toContainText(/job-/i);

    // Wait for terminal status (SUCCESS or COMPLETED)
    await expect(firstRow).toContainText(/SUCCESS|COMPLETED/i, { timeout: 15000 });
  });

  test('should inspect batch job status by ID', async ({ page }) => {
    const batchInput = page.locator('#batch-input');
    const btnSubmit = page.locator('#btn-submit-batch');
    const inspectInput = page.locator('#inspect-job-id');
    const btnInspect = page.locator('#btn-inspect-job');
    const inspectResult = page.locator('#job-inspect-result');

    // Submit a job
    await batchInput.fill('["Patient has acute pharyngitis and mild fever."]');
    await btnSubmit.click();

    // Inspect input should automatically receive the new job ID
    await expect(inspectInput).not.toHaveValue('', { timeout: 10000 });
    const jobId = await inspectInput.inputValue();

    // Inspect manually
    await btnInspect.click();

    // Inspect result should display job details
    await expect(inspectResult).toBeVisible();
    await expect(inspectResult).toContainText(jobId);
    await expect(inspectResult).toContainText(/SUCCESS|PROCESSING|COMPLETED|PENDING|RUNNING/);
  });

  test('should pause and resume real batch polling on visibility change (G-UX-03)', async ({ page }) => {
    test.setTimeout(60000);
    let statusRequests = 0;
    let streamRequests = 0;
    page.on('request', (request) => {
      const pathname = new URL(request.url()).pathname;
      if (pathname.startsWith('/api/v1/batch/status/')) statusRequests += 1;
      if (pathname.startsWith('/api/v1/batch/stream/')) streamRequests += 1;
    });
    await page.locator('#batch-input').fill(JSON.stringify(Array.from({ length: 400 }, (_, i) =>
      `Patient has asthma and wheezing. Synthetic visit number ${i}.`
    )));
    await page.locator('#btn-submit-batch').click();
    await expect(page.locator('#inspect-job-id')).not.toHaveValue('');
    await expect.poll(() => statusRequests, { timeout: 15000 }).toBeGreaterThanOrEqual(2);
    await expect.poll(() => streamRequests).toBeGreaterThanOrEqual(1);
    await expect(page.locator('#batch-jobs-tbody tr').first()).toContainText(/PENDING|RUNNING/);

    await page.evaluate(() => {
      Object.defineProperty(document, 'hidden', { value: true, configurable: true });
      document.dispatchEvent(new Event('visibilitychange'));
    });
    await expect.poll(() => page.evaluate(() => document.hidden)).toBe(true);
    const pausedStatus = statusRequests;
    const pausedStreams = streamRequests;
    await page.waitForTimeout(3500);
    expect(statusRequests).toBe(pausedStatus);
    expect(streamRequests).toBe(pausedStreams);

    await page.evaluate(() => {
      Object.defineProperty(document, 'hidden', { value: false, configurable: true });
      document.dispatchEvent(new Event('visibilitychange'));
    });
    await expect.poll(() => statusRequests).toBeGreaterThan(pausedStatus);
    await expect(page.locator('#batch-jobs-tbody tr').first()).toContainText(/COMPLETED/, { timeout: 30000 });
  });
});
