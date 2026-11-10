// @ts-check
const { test, expect } = require('@playwright/test');

test.describe('02 - Clinical Narrative Workbench Workflow', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/workbench');
    await expect(page.locator('#narrative-input')).toBeVisible();
  });

  test('should load preset case and update char counter', async ({ page }) => {
    const presetsSelect = page.locator('#narrative-presets');
    const narrativeInput = page.locator('#narrative-input');
    const docIdInput = page.locator('#doc-id-input');
    const charCounter = page.locator('#char-counter');

    await presetsSelect.selectOption('bronchitis');
    await expect(narrativeInput).not.toBeEmpty();
    await expect(docIdInput).toHaveValue('DOC-BRONCHITIS-001');

    const textLength = (await narrativeInput.inputValue()).length;
    await expect(charCounter).toHaveText(`${textLength.toLocaleString()} / 10,000`);
  });

  test('should execute clinical pipeline and populate extraction tables', async ({ page }) => {
    const presetsSelect = page.locator('#narrative-presets');
    const btnProcess = page.locator('#btn-process-narrative');
    const statusText = page.locator('#pipeline-status-text');
    const entitiesTbody = page.locator('#entities-tbody');
    const relationsTbody = page.locator('#relations-tbody');
    const btnViewInGraph = page.locator('#btn-view-in-graph');

    // Load bronchitis preset
    await presetsSelect.selectOption('bronchitis');

    // Uncheck persist to avoid polluting database during test runs
    const chkPersist = page.locator('#chk-persist');
    if (await chkPersist.isChecked()) {
      await chkPersist.uncheck();
    }

    // Process narrative
    await btnProcess.click();

    // Verify completion
    await expect(statusText).toContainText(/completed|success/i, { timeout: 15000 });

    // Entities table must have rows
    const entityRows = entitiesTbody.locator('tr');
    await expect(entityRows.first()).toBeVisible();
    const entityCount = await entityRows.count();
    expect(entityCount).toBeGreaterThan(0);

    // Confidence score formatting check (G-DATA-01) - Column index 3
    const firstScoreCell = entityRows.first().locator('td').nth(3);
    await expect(firstScoreCell).not.toBeEmpty();
    const scoreText = await firstScoreCell.innerText();
    expect(scoreText).toMatch(/(\d+(\.\d+)?%|0\.\d+|1\.0)/);

    // Relations table check
    const relationRows = relationsTbody.locator('tr');
    const relCount = await relationRows.count();
    expect(relCount).toBeGreaterThanOrEqual(1);

    // View in Graph button must be enabled
    await expect(btnViewInGraph).toBeEnabled();
  });

  test('should preserve canonical doc ID and synchronize with Graph Explorer (G-DATA-02)', async ({ page }) => {
    const presetsSelect = page.locator('#narrative-presets');
    const btnProcess = page.locator('#btn-process-narrative');
    const docIdInput = page.locator('#doc-id-input');
    const btnViewInGraph = page.locator('#btn-view-in-graph');

    await presetsSelect.selectOption('bronchitis');
    const canonicalDocId = await docIdInput.inputValue();

    // Process
    await btnProcess.click();
    await expect(page.locator('#pipeline-status-text')).toContainText(/completed|success/i, { timeout: 15000 });
    await expect(btnViewInGraph).toBeEnabled();

    // Intentionally mutate docIdInput to simulate user desync attempt
    await docIdInput.fill('DOC-MUTATED-UNPROCESSED-999');

    // Click View in Graph
    await btnViewInGraph.click();

    // Verify Graph Explorer is activated
    await page.waitForURL('**/explorer*');
    expect(page.url()).toContain('/explorer');
    await expect(page.locator('#cy')).toBeVisible();

    // Verify Graph input has the canonical processed doc ID, NOT the mutated one
    const graphDocInput = page.locator('#graph-doc-id');
    await expect(graphDocInput).toHaveValue(canonicalDocId);
  });

  test('should clear narrative input and reset results state', async ({ page }) => {
    const presetsSelect = page.locator('#narrative-presets');
    const narrativeInput = page.locator('#narrative-input');
    const btnClear = page.locator('#btn-clear-narrative');
    const entitiesTbody = page.locator('#entities-tbody');
    const btnViewInGraph = page.locator('#btn-view-in-graph');

    await presetsSelect.selectOption('bronchitis');
    await expect(narrativeInput).not.toBeEmpty();

    await btnClear.click();

    await expect(narrativeInput).toHaveValue('');
    await expect(btnViewInGraph).toBeDisabled();
    await expect(entitiesTbody).toContainText(/no entities extracted/i);
  });
});
