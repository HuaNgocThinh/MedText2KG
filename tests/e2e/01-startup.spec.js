// @ts-check
const { test, expect } = require('@playwright/test');

test.describe('01 - Startup, Shell Navigation & Hash Routing', () => {
  test('should load application root without uncaught console errors', async ({ page }) => {
    const consoleErrors = [];
    page.on('console', (msg) => {
      // Ignore normal API polling logs or info
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });

    const pageErrors = [];
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });

    const failedRequests = [];
    page.on('requestfailed', (req) => {
      failedRequests.push(`${req.url()} (${req.failure()?.errorText})`);
    });

    const response = await page.goto('/');
    expect(response?.status()).toBe(200);

    // Title and shell elements
    await expect(page).toHaveTitle(/MedText2KG/i);
    await expect(page.locator('#health-bar')).toBeVisible();
    await expect(page.locator('#role-select')).toBeVisible();
    await expect(page.locator('#main-content')).toBeVisible();

    // Verify nav tab buttons
    const tabWorkbench = page.locator('#tab-btn-workbench');
    const tabQuarantine = page.locator('#tab-btn-quarantine');
    const tabBatch = page.locator('#tab-btn-batch');
    const tabGraph = page.locator('#tab-btn-graph');
    const tabProfiling = page.locator('#tab-btn-profiling');

    await expect(tabWorkbench).toBeVisible();
    await expect(tabQuarantine).toBeVisible();
    await expect(tabBatch).toBeVisible();
    await expect(tabGraph).toBeVisible();
    await expect(tabProfiling).toBeVisible();

    // Default active tab is workbench
    await expect(tabWorkbench).toHaveAttribute('aria-selected', 'true');
    await expect(page.locator('#tab-workbench')).toBeVisible();

    // Ensure no static asset failed
    expect(failedRequests).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test('should switch tabs and update URL hash correctly', async ({ page }) => {
    await page.goto('/');

    // Switch to Quarantine tab
    await page.click('#tab-btn-quarantine');
    await expect(page.locator('#tab-quarantine')).toBeVisible();
    await expect(page.locator('#tab-workbench')).not.toBeVisible();
    expect(page.url()).toContain('#quarantine');

    // Switch to Batch tab
    await page.click('#tab-btn-batch');
    await expect(page.locator('#tab-batch')).toBeVisible();
    expect(page.url()).toContain('#batch-monitor');

    // Switch to Graph tab
    await page.click('#tab-btn-graph');
    await expect(page.locator('#tab-graph')).toBeVisible();
    expect(page.url()).toContain('#graph-explorer');

    // Switch to Profiling tab
    await page.click('#tab-btn-profiling');
    await expect(page.locator('#tab-profiling')).toBeVisible();
    expect(page.url()).toContain('#system-dashboard');

    // Switch back to Workbench tab
    await page.click('#tab-btn-workbench');
    await expect(page.locator('#tab-workbench')).toBeVisible();
    expect(page.url()).toContain('#workbench');
  });

  test('should restore active tab from URL hash on direct load', async ({ page }) => {
    await page.goto('/#graph-explorer');
    await expect(page.locator('#tab-graph')).toBeVisible();
    await expect(page.locator('#tab-btn-graph')).toHaveAttribute('aria-selected', 'true');
    await expect(page.locator('#tab-workbench')).not.toBeVisible();
  });
});
