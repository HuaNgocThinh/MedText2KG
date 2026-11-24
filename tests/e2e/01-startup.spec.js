// @ts-check
const { test, expect } = require('./helpers/auth');
const { isExpectedReadinessReloadAbort, switchRole } = require('./helpers/auth');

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
    let roleReloadInProgress = false;
    const switchRoleDuringNavigation = (role) => switchRole(page, role, {
      onReloadStart: () => { roleReloadInProgress = true; },
      onReloadEnd: () => { roleReloadInProgress = false; },
    });
    page.on('requestfailed', (req) => {
      const failure = req.failure()?.errorText;
      // React Query aborts in-flight fetches when the old document is
      // unmounted by the intentional role-switch reload. Treat only the
      // readiness request cancellation as expected; all other request
      // failures remain fatal.
      if (isExpectedReadinessReloadAbort(req, failure, roleReloadInProgress)) {
        return;
      }
      failedRequests.push(`${req.method()} ${req.url()} (${failure})`);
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
    await switchRoleDuringNavigation('test_token_admin');
    await expect(page.locator('#nav-audit')).toBeVisible();

    // Test RBAC demotion to Clinical Researcher locks quarantine
    await switchRoleDuringNavigation('test_token_researcher');
    await expect(page.locator('#nav-quarantine-locked')).toBeVisible();

    // Reset back to Physician
    await switchRoleDuringNavigation('test_token_physician');

    // Ensure no static asset failed
    expect(failedRequests).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test('only classifies readiness reload cancellation as expected', () => {
    const request = (url) => ({ method: () => 'GET', url: () => url });
    expect(isExpectedReadinessReloadAbort(
      request('http://127.0.0.1/health/ready'), 'net::ERR_ABORTED', true,
    )).toBe(true);
    expect(isExpectedReadinessReloadAbort(
      request('http://127.0.0.1/api/v1/graph/stats'), 'net::ERR_ABORTED', true,
    )).toBe(false);
    expect(isExpectedReadinessReloadAbort(
      request('http://127.0.0.1/health/ready'), 'net::ERR_ABORTED', false,
    )).toBe(false);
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

  test('demo role switch obtains a real signed token for the same owned tenant', async ({ page, isolatedTenant }) => {
    await page.goto('/workbench');
    await expect(page.locator('#health-bar')).toContainText('Neo4j / Redis connected');
    await expect(page.locator('#tenant-select')).toHaveValue(isolatedTenant);
    await expect(page.locator('#tenant-select option:checked')).toHaveText(isolatedTenant);
    await page.locator('#user-profile-button').click();
    await expect(page.locator('#user-profile-menu')).toContainText('Demo session');
    await expect(page.locator('#user-profile-menu')).not.toContainText('HIPAA Certified');
    const minted = page.waitForResponse(response => response.url().includes('/api/v1/auth/mock-token'));
    await page.locator('#role-select').selectOption('test_token_admin');
    const tokenResponse = await minted;
    expect(tokenResponse.status()).toBe(200);
    const auth = await tokenResponse.json();
    expect(auth.tenant_id).toBe(isolatedTenant);
    await expect(page.locator('#active-role-badge')).toContainText('SYSTEM_ADMIN');
    await expect(page.locator('#nav-audit')).toBeVisible();
    const storedToken = await page.evaluate(() => localStorage.getItem('medtext2kg_auth_token'));
    expect(storedToken).toBe(auth.access_token);
    expect(storedToken).not.toBe('test_token_admin');
    const verified = await page.request.get('/api/v1/batch/jobs', {
      headers: { Authorization: `Bearer ${storedToken}`, 'X-Tenant-ID': isolatedTenant },
    });
    expect(verified.status()).toBe(200);
  });

  test('does not claim operational readiness when the readiness probe fails', async ({ page }) => {
    await page.route('**/health/ready', route => route.fulfill({
      status: 503, contentType: 'application/json', body: JSON.stringify({ status: 'not_ready' }),
    }));
    await page.goto('/workbench');
    await expect(page.locator('#health-bar')).toContainText('Readiness unavailable');
    await expect(page.locator('#health-bar')).not.toContainText(/Operational|connected/);
    await page.locator('#user-profile-button').click();
    await expect(page.locator('#role-select')).toHaveCount(0);
    await expect(page.locator('#user-profile-menu')).not.toContainText('HIPAA Certified');
  });

  test('a failed readiness refresh hides cached demo role controls', async ({ page }) => {
    await page.clock.install();
    await page.goto('/workbench');
    await expect(page.locator('#health-bar')).toContainText('Neo4j / Redis connected');
    await page.locator('#user-profile-button').click();
    await expect(page.locator('#role-select')).toBeVisible();
    const before = await page.evaluate(() => localStorage.getItem('medtext2kg_auth_token'));
    await page.route('**/health/ready', route => route.fulfill({
      status: 503, contentType: 'application/json', body: JSON.stringify({ status: 'not_ready' }),
    }));
    await page.clock.fastForward(30001);
    await expect(page.locator('#health-bar')).toContainText('Readiness unavailable');
    await expect(page.locator('#health-bar')).not.toContainText('connected');
    await expect(page.locator('#role-select')).toHaveCount(0);
    expect(await page.evaluate(() => localStorage.getItem('medtext2kg_auth_token'))).toBe(before);
  });

  test('role mint failure keeps the previous real session and shows an error', async ({ page }) => {
    await page.goto('/workbench');
    const before = await page.evaluate(() => localStorage.getItem('medtext2kg_auth_token'));
    await page.locator('#user-profile-button').click();
    await expect(page.locator('#role-select')).toBeVisible();
    await page.route('**/api/v1/auth/mock-token?*', route => route.fulfill({
      status: 503, contentType: 'application/json',
      body: JSON.stringify({ detail: { code: 'ENGINE_NOT_CONFIGURED', message: 'Role mint unavailable' } }),
    }));
    await page.locator('#role-select').selectOption('test_token_admin');
    await expect(page.locator('#user-profile-menu [role="alert"]')).toContainText('Role mint unavailable');
    expect(await page.evaluate(() => localStorage.getItem('medtext2kg_auth_token'))).toBe(before);
    await expect(page.locator('#nav-audit-locked')).toBeVisible();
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
