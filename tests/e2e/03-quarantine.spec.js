// @ts-check
const { test, expect } = require('@playwright/test');
const { switchRole } = require('./helpers/auth');

test.describe('03 - Quarantine & Safety Review (HITL) Workflow', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/quarantine');
    await expect(page.locator('#quarantine-tbody')).toBeVisible();
  });

  test('should load quarantine queue and support status filtering', async ({ page }) => {
    const queueTbody = page.locator('#quarantine-tbody');
    const filterSelect = page.locator('#quarantine-filter-status');
    const refreshBtn = page.locator('#btn-refresh-quarantine');

    await refreshBtn.click();
    await filterSelect.selectOption('ALL');
    await expect(queueTbody.locator('tr').first()).toBeVisible({ timeout: 10000 });

    const rowCount = await queueTbody.locator('tr').count();
    expect(rowCount).toBeGreaterThan(0);

    const firstRow = queueTbody.locator('tr').first();
    const cells = firstRow.locator('td');
    await expect(cells.first()).not.toBeEmpty();
  });

  test('should display detail panel and enforce Zero PHI in draft payload (G-DATA-03)', async ({ page }) => {
    const filterSelect = page.locator('#quarantine-filter-status');
    await filterSelect.selectOption('ALL');

    const queueTbody = page.locator('#quarantine-tbody');
    const firstRow = queueTbody.locator('tr').first();
    await expect(firstRow).toBeVisible({ timeout: 10000 });

    // Click the review button
    const reviewBtn = firstRow.locator('button');
    await reviewBtn.click();

    // Detail panel should be visible
    const detailView = page.locator('#quarantine-detail-view');
    await expect(detailView).toBeVisible();

    const recordId = page.locator('#q-detail-id');
    await expect(recordId).not.toHaveText('-');

    // G-DATA-03: Verify draft payload preview contains only safe structured data, zero PHI
    const payloadPre = page.locator('#q-detail-payload');
    await expect(payloadPre).toBeVisible();
    const payloadText = await payloadPre.innerText();

    // Sensitive clinical narrative keys must not appear in payload
    expect(payloadText).not.toContain('raw_text');
    expect(payloadText).not.toContain('unredacted_narrative');
    expect(payloadText).not.toContain('patient_name');
    expect(payloadText).not.toContain('social_security');
  });

  test('should enforce role-based adjudication authorization (Physician vs Researcher)', async ({ page }) => {
    const filterSelect = page.locator('#quarantine-filter-status');
    await filterSelect.selectOption('ALL');

    const queueTbody = page.locator('#quarantine-tbody');
    const firstRow = queueTbody.locator('tr').first();
    await expect(firstRow).toBeVisible({ timeout: 10000 });

    const reviewBtn = firstRow.locator('button');
    await reviewBtn.click();

    const authNotice = page.locator('#quarantine-auth-notice');
    const approveBtn = page.locator('#btn-approve-quarantine');
    const rejectBtn = page.locator('#btn-reject-quarantine');

    // 1. As Physician (default): auth notice hidden, buttons enabled
    await expect(authNotice).toBeHidden();
    await expect(approveBtn).toBeEnabled();
    await expect(rejectBtn).toBeEnabled();

    // 2. Switch to Researcher role: auth notice visible, buttons disabled
    await switchRole(page, 'test_token_researcher');

    // Re-select row in queue to trigger updateQuarantineAuthorization
    await reviewBtn.click();
    await expect(authNotice).toBeVisible();
    await expect(approveBtn).toBeDisabled();
    await expect(rejectBtn).toBeDisabled();

    // 3. Switch back to Physician
    await switchRole(page, 'test_token_physician');
    await reviewBtn.click();
    await expect(authNotice).toBeHidden();
    await expect(approveBtn).toBeEnabled();
    await expect(rejectBtn).toBeEnabled();
  });

  test('should support rejection with adjudication notes', async ({ page }) => {
    const filterSelect = page.locator('#quarantine-filter-status');
    await filterSelect.selectOption('ALL');

    const queueTbody = page.locator('#quarantine-tbody');
    const firstRow = queueTbody.locator('tr').first();
    await expect(firstRow).toBeVisible({ timeout: 10000 });

    const reviewBtn = firstRow.locator('button');
    await reviewBtn.click();

    const rejectNotes = page.locator('#q-reject-reason');
    await rejectNotes.fill('Adjudicated: duplicate entity extraction test');

    const rejectBtn = page.locator('#btn-reject-quarantine');
    await expect(rejectBtn).toBeEnabled();
  });
});
