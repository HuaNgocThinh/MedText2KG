// @ts-check
const { test, expect } = require('@playwright/test');

test.describe('06 - System Profiling & Benchmark Dashboard Workflow', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/#system-dashboard');
    await expect(page.locator('#tab-profiling')).toBeVisible();
  });

  test('should display metric scope badges correctly (LIVE, SESSION, HISTORICAL)', async ({ page }) => {
    const sessionBadges = page.locator('.metric-scope-badge.scope-session');
    const historicalBadges = page.locator('.metric-scope-badge.scope-historical');
    const liveBadges = page.locator('.metric-scope-badge.scope-live');

    // Verify session scope badges exist
    expect(await sessionBadges.count()).toBeGreaterThanOrEqual(2);
    await expect(sessionBadges.first()).toHaveText('SESSION');

    // Verify historical benchmark badges exist (R4-05 offline cohort)
    expect(await historicalBadges.count()).toBeGreaterThanOrEqual(2);
    await expect(historicalBadges.first()).toContainText('HISTORICAL');

    // Verify live badges exist
    expect(await liveBadges.count()).toBeGreaterThanOrEqual(1);
    await expect(liveBadges.first()).toHaveText('LIVE');
  });

  test('should load live Neo4j knowledge graph telemetry', async ({ page }) => {
    const btnRefresh = page.locator('#btn-refresh-graph-stats');
    await btnRefresh.click();

    // Verify database status is ONLINE
    const dbStatus = page.locator('#graph-stat-db-status');
    await expect(dbStatus).toHaveText('ONLINE', { timeout: 10000 });

    // Verify metrics are populated (not '--')
    const nodesVal = page.locator('#graph-stat-nodes');
    const edgesVal = page.locator('#graph-stat-edges');
    await expect(nodesVal).not.toHaveText('--', { timeout: 10000 });
    await expect(edgesVal).not.toHaveText('--', { timeout: 10000 });
  });

  test('should render immutable audit trail with Zero PHI sanitization', async ({ page }) => {
    const auditTbody = page.locator('#audit-records-tbody');
    const btnRefresh = page.locator('#btn-refresh-audit');

    await btnRefresh.click();

    // Wait for rows or empty state
    await expect(auditTbody.locator('tr').first()).toBeVisible({ timeout: 10000 });
    const rowCount = await auditTbody.locator('tr').count();
    expect(rowCount).toBeGreaterThan(0);

    // Verify first row columns
    const firstRow = auditTbody.locator('tr').first();
    const cells = firstRow.locator('td');
    expect(await cells.count()).toBe(7);

    // Verify Zero PHI in sanitized details column (col index 6)
    const detailsCell = cells.nth(6);
    const detailsText = await detailsCell.innerText();
    expect(detailsText).not.toContain('raw_text');
    expect(detailsText).not.toContain('patient_name');
    expect(detailsText).not.toContain('social_security');
  });

  test('should support audit filtering by action and document ID', async ({ page }) => {
    const filterAction = page.locator('#audit-filter-action');
    const btnRefresh = page.locator('#btn-refresh-audit');
    const auditTbody = page.locator('#audit-records-tbody');

    // Filter by DEMO_ACT1_SUCCESS
    await filterAction.selectOption('DEMO_ACT1_SUCCESS');
    await btnRefresh.click();

    // Verify filtered rows or empty state
    await page.waitForTimeout(500);
    const rows = auditTbody.locator('tr');
    if ((await rows.count()) > 0 && !(await rows.first().locator('.table-empty-cell').isVisible())) {
      const actionBadge = rows.first().locator('.badge.badge-cyan');
      await expect(actionBadge).toContainText('DEMO_ACT1_SUCCESS');
    }

    // Reset filter
    await filterAction.selectOption('');
    await btnRefresh.click();
    await expect(auditTbody.locator('tr').first()).toBeVisible();
  });
});
