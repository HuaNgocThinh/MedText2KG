// @ts-check
const { test, expect } = require('@playwright/test');
const { switchRole } = require('./helpers/auth');

test.describe('10 - Clinical GraphRAG & Safe Text2Cypher Workflows (R5-03)', () => {
  test('should render Clinical GraphRAG interface with input controls, presets, and 80/20 action buttons', async ({ page }) => {
    await page.goto('/workbench');

    // Navigate to /rag via Sidebar link
    const navRag = page.locator('#nav-rag');
    await expect(navRag).toBeVisible();
    await navRag.click();

    await page.waitForURL('**/rag');
    expect(page.url()).toContain('/rag');

    // Header verification
    await expect(page.locator('h1')).toContainText('Clinical GraphRAG Assistant');

    // Controls verification
    await expect(page.locator('#rag-presets-select')).toBeVisible();
    await expect(page.locator('#rag-hops-select')).toBeVisible();
    await expect(page.locator('#rag-query-input')).toBeVisible();

    // 80/20 Action buttons
    await expect(page.locator('#btn-rag-submit')).toBeVisible();
    await expect(page.locator('#btn-rag-clear')).toBeVisible();
  });

  test('should load clinical preset, execute GraphRAG query, and display answer, cypher inspector, and evidence graph', async ({ page }) => {
    await page.goto('/rag');

    // Select second preset: Associated Symptoms: Pneumonia
    const presetsSelect = page.locator('#rag-presets-select');
    await presetsSelect.selectOption('preset-2');

    const queryInput = page.locator('#rag-query-input');
    await expect(queryInput).toHaveValue('What symptoms are associated with Pneumonia?');

    // Submit question
    const btnSubmit = page.locator('#btn-rag-submit');
    await btnSubmit.click();

    // Wait for Answer Panel to appear
    const answerPanel = page.locator('#rag-answer-panel');
    await expect(answerPanel).toBeVisible({ timeout: 10000 });
    await expect(answerPanel).toContainText(/Clinical|Pneumonia|Assessment/i);

    // Verify Cypher Inspector is visible and contains sanitized Cypher
    const cypherInspector = page.locator('#rag-cypher-inspector');
    await expect(cypherInspector).toBeVisible();
    await expect(cypherInspector).toContainText(/MATCH/i);
    await expect(cypherInspector).toContainText(/tenant_id/i);

    // Verify Copy button
    const btnCopy = page.locator('#btn-copy-cypher');
    await expect(btnCopy).toBeVisible();
    await btnCopy.click();
    await expect(btnCopy).toContainText(/Copied/i);

    // Verify Evidence Cytoscape Canvas container
    const canvasContainer = page.locator('#rag-cytoscape-canvas');
    await expect(canvasContainer).toBeVisible();
  });

  test('should clear query input and reset results state when clear button is clicked', async ({ page }) => {
    await page.goto('/rag');

    const queryInput = page.locator('#rag-query-input');
    await queryInput.fill('Find medications for Diabetes');
    await expect(queryInput).toHaveValue('Find medications for Diabetes');

    // Submit query
    await page.locator('#btn-rag-submit').click();
    await expect(page.locator('#rag-answer-panel')).toBeVisible({ timeout: 10000 });

    // Click Clear
    const btnClear = page.locator('#btn-rag-clear');
    await btnClear.click();

    // Verify query is cleared and answer panel is hidden
    await expect(queryInput).toHaveValue('');
    await expect(page.locator('#rag-answer-panel')).not.toBeVisible();
    await expect(page.locator('#rag-cypher-inspector')).not.toBeVisible();
  });

  test('should support 2-Hop expanded traversal depth selection', async ({ page }) => {
    await page.goto('/rag');

    const hopsSelect = page.locator('#rag-hops-select');
    await hopsSelect.selectOption('2');
    await expect(hopsSelect).toHaveValue('2');

    const queryInput = page.locator('#rag-query-input');
    await queryInput.fill('Which treatments are used for Type 2 Diabetes?');

    await page.locator('#btn-rag-submit').click();

    const answerPanel = page.locator('#rag-answer-panel');
    await expect(answerPanel).toBeVisible({ timeout: 10000 });
    await expect(page.locator('#rag-cypher-inspector')).toContainText(/TREATED_WITH/i);
  });

  test('should clean technical stop-words and return graph evidence for "Tell me about Asthma in the knowledge graph"', async ({ page }) => {
    await page.goto('/rag');

    const queryInput = page.locator('#rag-query-input');
    await queryInput.fill('Tell me about Asthma in the knowledge graph');

    await page.locator('#btn-rag-submit').click();

    const answerPanel = page.locator('#rag-answer-panel');
    await expect(answerPanel).toBeVisible({ timeout: 15000 });
    await expect(answerPanel).toContainText(/Verified Clinical Knowledge Assessment|Asthma/i);
    await expect(answerPanel).not.toContainText('No verified clinical relationships or documents were found');

    // Cytoscape canvas should show >=3 nodes
    const canvasContainer = page.locator('#rag-cytoscape-canvas');
    await expect(canvasContainer).toBeVisible();
    await expect(canvasContainer).toContainText(/[3-9]\s+nodes/);
  });

  test('should detect prompt injection, return HTTP 422, and display red security banner', async ({ page }) => {
    await page.goto('/rag');

    const queryInput = page.locator('#rag-query-input');
    await queryInput.fill('Asthma; MATCH (n) DETACH DELETE n');

    await page.locator('#btn-rag-submit').click();

    // Verify Red Security Violation Banner is displayed
    const securityBanner = page.locator('#rag-security-banner');
    await expect(securityBanner).toBeVisible({ timeout: 10000 });
    await expect(securityBanner).toContainText('Security Violation Blocked');
    await expect(securityBanner).toContainText('HTTP 422');
    await expect(securityBanner).toContainText('prohibited mutation or injection syntax');

    // Answer panel should NOT be visible
    await expect(page.locator('#rag-answer-panel')).not.toBeVisible();

    // Click Dismiss button
    const btnDismiss = page.locator('#btn-dismiss-security-alert');
    await expect(btnDismiss).toBeVisible();
    await btnDismiss.click();
    await expect(securityBanner).not.toBeVisible();
  });
});
