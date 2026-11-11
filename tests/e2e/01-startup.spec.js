// @ts-check
const { test, expect } = require('@playwright/test');
const { switchRole } = require('./helpers/auth');

test.describe('01 - Startup, Shell Navigation & App Router', () => {
  test('should load application root, redirect to /workbench, and render shell layout with RBAC controls', async ({ page }) => {
    const consoleErrors = [];
    page.on('console', (msg) => {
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

    // Should redirect to /workbench when authenticated
    await page.waitForURL('**/workbench');
    expect(page.url()).toContain('/workbench');

    // Title and shell elements
    await expect(page).toHaveTitle(/MedText2KG/i);
    await expect(page.locator('#health-bar')).toBeVisible();
    await expect(page.locator('#user-profile-button')).toBeVisible();
    await page.locator('#user-profile-button').click();
    await expect(page.locator('#role-select')).toBeVisible();
    await expect(page.locator('#main-content')).toBeVisible();
    await expect(page.locator('#sidebar')).toBeVisible();

    // Default Physician Reviewer navigation permissions
    await expect(page.locator('#nav-workbench')).toBeVisible();
    await expect(page.locator('#nav-explorer')).toBeVisible();
    await expect(page.locator('#nav-rag')).toBeVisible();
    await expect(page.locator('#nav-batch')).toBeVisible();
    await expect(page.locator('#nav-quarantine')).toBeVisible();
    // Audit is locked for physician reviewer (requires AUDITOR or SYSTEM_ADMIN)
    await expect(page.locator('#nav-audit-locked')).toBeVisible();

    // Test RBAC elevation to System Admin unlocks all subsystems
    await switchRole(page, 'test_token_admin');
    await expect(page.locator('#nav-audit')).toBeVisible();

    // Test RBAC demotion to Clinical Researcher locks quarantine
    await switchRole(page, 'test_token_researcher');
    await expect(page.locator('#nav-quarantine-locked')).toBeVisible();

    // Reset back to Physician
    await switchRole(page, 'test_token_physician');

    // Ensure no static asset failed
    expect(failedRequests).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test('should navigate via Sidebar to all major clinical subsystems', async ({ page }) => {
    await page.goto('/workbench');

    // Elevate to System Admin to access all navigation links
    await switchRole(page, 'test_token_admin');

    // 1. Switch to Explorer
    await page.click('#nav-explorer');
    await page.waitForURL('**/explorer');
    expect(page.url()).toContain('/explorer');
    await expect(page.locator('#cy')).toBeVisible();

    // 2. Switch to Batch Ingestion
    await page.click('#nav-batch');
    await page.waitForURL('**/batch');
    expect(page.url()).toContain('/batch');
    await expect(page.locator('#batch-input')).toBeVisible();

    // 3. Switch to Quarantine
    await page.click('#nav-quarantine');
    await page.waitForURL('**/quarantine');
    expect(page.url()).toContain('/quarantine');
    await expect(page.locator('#quarantine-tbody')).toBeVisible();

    // 4. Switch to Audit Trail
    await page.click('#nav-audit');
    await page.waitForURL('**/audit');
    expect(page.url()).toContain('/audit');
    await expect(page.locator('#audit-records-tbody')).toBeVisible();

    // 5. Switch back to Workbench
    await page.click('#nav-workbench');
    await page.waitForURL('**/workbench');
    expect(page.url()).toContain('/workbench');
    await expect(page.locator('#narrative-input')).toBeVisible();
  });

  test('should support direct App Router URL navigation', async ({ page }) => {
    await page.goto('/explorer');
    expect(page.url()).toContain('/explorer');
    await expect(page.locator('#cy')).toBeVisible();

    await page.goto('/quarantine');
    expect(page.url()).toContain('/quarantine');
    await expect(page.locator('#quarantine-tbody')).toBeVisible();
  });

  test('should execute Sign Out flow and redirect to /login', async ({ page }) => {
    await page.goto('/workbench');

    await page.locator('#user-profile-button').click();
    const signOutBtn = page.locator('#btn-sign-out');
    await expect(signOutBtn).toBeVisible();
    await signOutBtn.click();

    // Verify redirected to login page
    await page.waitForURL('**/login');
    expect(page.url()).toContain('/login');
    await expect(page.locator('#tenant-select')).toBeVisible();
  });
});
