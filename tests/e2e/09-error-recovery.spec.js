// @ts-check
const { test, expect } = require('@playwright/test');

test.describe('09 - API Failure & Error Recovery Workflows', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
    await expect(page.locator('#main-content')).toBeVisible();
  });

  test('should handle 401 Unauthorized gracefully without UI crash', async ({ page }) => {
    // Intercept pipeline execution with 401
    await page.route('**/api/v1/pipeline/process', async (route) => {
      await route.fulfill({
        status: 401,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'Missing or expired authentication credentials' }),
      });
    });

    const narrativeInput = page.locator('#narrative-input');
    const btnProcess = page.locator('#btn-process-narrative');
    const spinner = page.locator('#process-spinner');

    await narrativeInput.fill('Sample clinical note');
    await btnProcess.click();

    // Verify error toast or message appears
    const toast = page.locator('.toast.error');
    await expect(toast.first()).toBeVisible({ timeout: 5000 });
    await expect(toast.first()).toContainText(/failed|unauthorized|error/i);

    // Verify spinner is hidden and button re-enabled
    await expect(spinner).toBeHidden();
    await expect(btnProcess).toBeEnabled();

    // Verify zero stack traces in body
    const bodyText = await page.locator('body').innerText();
    expect(bodyText).not.toContain('Traceback (most recent call last)');
    expect(bodyText).not.toContain('File "/app/');
  });

  test('should handle 404 Not Found in Graph Explorer with retry option', async ({ page }) => {
    await page.goto('/#graph-explorer');
    await expect(page.locator('#tab-graph')).toBeVisible();

    await page.route(/\/api\/v1\/graph\/subgraph/, async (route) => {
      await route.fulfill({
        status: 404,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'Document DOC-NONEXISTENT not found in Knowledge Graph' }),
      });
    });

    const docInput = page.locator('#graph-doc-id');
    const btnFetch = page.locator('#btn-fetch-graph');

    await docInput.fill('DOC-NONEXISTENT');
    await btnFetch.click();

    // Graph status banner or error toast should show not found
    await expect(btnFetch).toBeEnabled({ timeout: 10000 });
    const banner = page.locator('#graph-status-banner');
    await expect(banner).toBeVisible();
    await expect(banner).toContainText(/not found|404/i);
  });

  test('should safely sanitize Graph Explorer error banner to prevent XSS execution', async ({ page }) => {
    await page.goto('/#graph-explorer');
    await expect(page.locator('#tab-graph')).toBeVisible();

    const xssPayload = '<img src="x" onerror="window.__xss_fired=true">';
    await page.route(/\/api\/v1\/graph\/subgraph/, async (route) => {
      await route.fulfill({
        status: 502,
        contentType: 'application/json',
        body: JSON.stringify({ detail: xssPayload }),
      });
    });

    const docInput = page.locator('#graph-doc-id');
    const btnFetch = page.locator('#btn-fetch-graph');

    await docInput.fill('DOC-XSS-TEST');
    await btnFetch.click();

    await expect(btnFetch).toBeEnabled({ timeout: 10000 });
    const banner = page.locator('#graph-status-banner');
    await expect(banner).toBeVisible();

    // Verify raw payload displays as plain text in the banner
    await expect(banner).toContainText('<img src="x" onerror="window.__xss_fired=true">');

    // Verify no actual <img> element was injected into the DOM
    const imgCount = await banner.locator('img').count();
    expect(imgCount).toBe(0);

    // Verify window.__xss_fired was never executed
    const xssFired = await page.evaluate(() => window.__xss_fired);
    expect(xssFired).toBeUndefined();
  });

  test('should handle 409 Conflict in Quarantine Review', async ({ page }) => {
    await page.goto('/#quarantine');
    await expect(page.locator('#tab-quarantine')).toBeVisible();

    // Intercept review endpoint with 409 Conflict
    await page.route('**/api/v1/quarantine/*/review', async (route) => {
      await route.fulfill({
        status: 409,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'Record has already been adjudicated by another reviewer' }),
      });
    });

    // Select row and attempt approve
    const queueTbody = page.locator('#quarantine-tbody');
    await page.locator('#quarantine-filter-status').selectOption('ALL');
    await expect(queueTbody.locator('tr').first()).toBeVisible({ timeout: 10000 });

    const reviewBtn = queueTbody.locator('tr').first().locator('button');
    await reviewBtn.click();

    const approveBtn = page.locator('#btn-approve-quarantine');
    await approveBtn.click();

    // Conflict banner or toast should alert user
    const conflictAlert = page.locator('#quarantine-action-conflict, .toast.error');
    await expect(conflictAlert.first()).toBeVisible({ timeout: 5000 });
    await expect(conflictAlert.first()).toContainText(/adjudicated|conflict|failed/i);
  });

  test('should handle 422 Validation Error gracefully', async ({ page }) => {
    await page.route('**/api/v1/pipeline/process', async (route) => {
      await route.fulfill({
        status: 422,
        contentType: 'application/json',
        body: JSON.stringify({ detail: [{ loc: ['body', 'text'], msg: 'Field required', type: 'value_error.missing' }] }),
      });
    });

    const btnProcess = page.locator('#btn-process-narrative');
    await page.locator('#narrative-input').fill('Test text');
    await btnProcess.click();

    // Toast indicates failure
    const toast = page.locator('.toast.error');
    await expect(toast.first()).toBeVisible({ timeout: 5000 });

    // Spinner hidden, button re-enabled
    await expect(page.locator('#process-spinner')).toBeHidden();
    await expect(btnProcess).toBeEnabled();
  });

  test('should handle 500 Internal Server Error without UI freeze', async ({ page }) => {
    await page.route('**/api/v1/pipeline/process', async (route) => {
      await route.fulfill({
        status: 500,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'Internal database ingestion timeout' }),
      });
    });

    const btnProcess = page.locator('#btn-process-narrative');
    await page.locator('#narrative-input').fill('Test text');
    await btnProcess.click();

    const toast = page.locator('.toast.error');
    await expect(toast.first()).toBeVisible({ timeout: 5000 });
    await expect(page.locator('#process-spinner')).toBeHidden();
    await expect(btnProcess).toBeEnabled();
  });

  test('should handle network timeout/abort and allow recovery on retry', async ({ page }) => {
    let shouldFail = true;

    await page.route('**/api/v1/pipeline/process', async (route) => {
      if (shouldFail) {
        await route.abort('failed');
      } else {
        await route.continue();
      }
    });

    const presetsSelect = page.locator('#narrative-presets');
    const btnProcess = page.locator('#btn-process-narrative');

    await presetsSelect.selectOption('bronchitis');

    // 1. First attempt fails due to network error
    await btnProcess.click();
    const toast = page.locator('.toast.error');
    await expect(toast.first()).toBeVisible({ timeout: 5000 });
    await expect(btnProcess).toBeEnabled();

    // 2. Network recovers
    shouldFail = false;

    // Uncheck persist for test safety
    const chkPersist = page.locator('#chk-persist');
    if (await chkPersist.isChecked()) {
      await chkPersist.uncheck();
    }

    // 3. Retry succeeds
    await btnProcess.click();
    await expect(page.locator('#pipeline-status-text')).toContainText(/completed|success/i, { timeout: 15000 });
  });
});
