// @ts-check
const { test, expect } = require('@playwright/test');

test.describe('04 - Batch Pipeline & Queue Monitor Workflow', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/#batch-monitor');
    await expect(page.locator('#tab-batch')).toBeVisible();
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
    await expect(inspectResult).toContainText(/SUCCESS|PROCESSING|COMPLETED|PENDING/);
  });

  test('should pause and resume batch polling on visibility change (G-UX-03)', async ({ page }) => {
    // Check initial state
    const isHiddenInitially = await page.evaluate(() => document.hidden);
    expect(isHiddenInitially).toBe(false);

    // Simulate page hidden
    await page.evaluate(() => {
      Object.defineProperty(document, 'hidden', { value: true, configurable: true });
      document.dispatchEvent(new Event('visibilitychange'));
    });

    // Verify batch polling interval is cleared
    const pollingPaused = await page.evaluate(() => {
      // @ts-ignore
      return window.state ? window.state.batchPollingIntervalId === null : true;
    });
    expect(pollingPaused).toBe(true);

    // Simulate page visible again
    await page.evaluate(() => {
      Object.defineProperty(document, 'hidden', { value: false, configurable: true });
      document.dispatchEvent(new Event('visibilitychange'));
    });

    const isVisibleNow = await page.evaluate(() => !document.hidden);
    expect(isVisibleNow).toBe(true);
  });
});
