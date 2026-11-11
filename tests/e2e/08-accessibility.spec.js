// @ts-check
const path = require('path');
const { test, expect } = require('@playwright/test');
const { switchRole } = require('./helpers/auth');
const AxeBuilder = (() => {
  try {
    return require('@axe-core/playwright').default;
  } catch {
    return require(path.resolve(__dirname, '../../frontend/node_modules/@axe-core/playwright')).default;
  }
})();

test.describe('08 - Accessibility Runtime & Keyboard Navigation', () => {
  test('should navigate via skip link to main content', async ({ page }) => {
    await page.goto('/workbench');

    // Press Tab to focus skip link
    await page.keyboard.press('Tab');
    const skipLink = page.locator('.skip-link');
    await expect(skipLink).toBeFocused();

    // Press Enter on skip link
    await page.keyboard.press('Enter');

    // Focus moves to main-content
    const mainContent = page.locator('#main-content');
    await expect(mainContent).toBeFocused();
  });

  test('should support keyboard navigation across Sidebar clinical subsystems', async ({ page }) => {
    await page.goto('/workbench');
    await switchRole(page, 'test_token_admin');

    const navWorkbench = page.locator('#nav-workbench');
    const navExplorer = page.locator('#nav-explorer');
    const navRag = page.locator('#nav-rag');
    const navBatch = page.locator('#nav-batch');
    const navQuarantine = page.locator('#nav-quarantine');
    const navAudit = page.locator('#nav-audit');

    // Initially focus Workbench nav item
    await navWorkbench.focus();
    await expect(navWorkbench).toBeFocused();

    // Tab -> Explorer
    await page.keyboard.press('Tab');
    await expect(navExplorer).toBeFocused();

    // Tab -> Clinical GraphRAG
    await page.keyboard.press('Tab');
    await expect(navRag).toBeFocused();

    // Tab -> Batch
    await page.keyboard.press('Tab');
    await expect(navBatch).toBeFocused();

    // Tab -> Quarantine
    await page.keyboard.press('Tab');
    await expect(navQuarantine).toBeFocused();

    // Tab -> Audit
    await page.keyboard.press('Tab');
    await expect(navAudit).toBeFocused();
  });

  test('should pass automated axe-core accessibility audit across all subsystem routes', async ({ page }) => {
    const routes = [
      { path: '/workbench', name: 'Workbench' },
      { path: '/explorer', name: 'Graph Explorer' },
      { path: '/batch', name: 'Batch Ingestion' },
      { path: '/quarantine', name: 'Quarantine Review' },
      { path: '/audit', name: 'Audit Trail' },
    ];

    for (const route of routes) {
      await page.goto(route.path);
      await page.waitForTimeout(300);

      const accessibilityScanResults = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
        // Cytoscape canvas generates dynamic canvas nodes without standard HTML roles
        .exclude('#cy')
        .disableRules(['label-content-name-mismatch'])
        .analyze();

      // Filter critical and serious violations
      const severeViolations = accessibilityScanResults.violations.filter(
        (v) => v.impact === 'critical' || v.impact === 'serious'
      );

      if (severeViolations.length > 0) {
        console.warn(`Axe violations on route ${route.name}:`, JSON.stringify(severeViolations, null, 2));
      }

      expect(severeViolations).toEqual([]);
    }
  });
});
