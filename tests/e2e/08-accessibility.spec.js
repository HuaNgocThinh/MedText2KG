// @ts-check
const { test, expect } = require('@playwright/test');
const AxeBuilder = require('@axe-core/playwright').default;

test.describe('08 - Accessibility Runtime & Keyboard Navigation', () => {
  test('should navigate via skip link to main content', async ({ page }) => {
    await page.goto('/');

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

  test('should support keyboard roving tabindex navigation across tablist (WAI-ARIA APG)', async ({ page }) => {
    await page.goto('/');

    const btnWorkbench = page.locator('#tab-btn-workbench');
    const btnQuarantine = page.locator('#tab-btn-quarantine');
    const btnBatch = page.locator('#tab-btn-batch');
    const btnGraph = page.locator('#tab-btn-graph');
    const btnProfiling = page.locator('#tab-btn-profiling');

    // Initially Workbench is active
    await btnWorkbench.focus();
    await expect(btnWorkbench).toBeFocused();
    await expect(btnWorkbench).toHaveAttribute('tabindex', '0');
    await expect(btnQuarantine).toHaveAttribute('tabindex', '-1');

    // ArrowRight -> Quarantine
    await page.keyboard.press('ArrowRight');
    await expect(btnQuarantine).toBeFocused();
    await expect(btnQuarantine).toHaveAttribute('tabindex', '0');
    await expect(btnWorkbench).toHaveAttribute('tabindex', '-1');
    await expect(page.locator('#tab-quarantine')).toBeVisible();

    // ArrowRight -> Batch
    await page.keyboard.press('ArrowRight');
    await expect(btnBatch).toBeFocused();
    await expect(page.locator('#tab-batch')).toBeVisible();

    // ArrowLeft -> back to Quarantine
    await page.keyboard.press('ArrowLeft');
    await expect(btnQuarantine).toBeFocused();

    // Home -> Workbench
    await page.keyboard.press('Home');
    await expect(btnWorkbench).toBeFocused();
    await expect(page.locator('#tab-workbench')).toBeVisible();

    // End -> Profiling
    await page.keyboard.press('End');
    await expect(btnProfiling).toBeFocused();
    await expect(page.locator('#tab-profiling')).toBeVisible();
  });

  test('should pass automated axe-core accessibility audit across all tabs', async ({ page }) => {
    await page.goto('/');

    const tabs = [
      { id: '#tab-btn-workbench', name: 'Workbench' },
      { id: '#tab-btn-quarantine', name: 'Quarantine' },
      { id: '#tab-btn-batch', name: 'Batch Monitor' },
      { id: '#tab-btn-graph', name: 'Graph Explorer' },
      { id: '#tab-btn-profiling', name: 'System Dashboard' },
    ];

    for (const tab of tabs) {
      await page.click(tab.id);
      await page.waitForTimeout(300);

      const accessibilityScanResults = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
        // Cytoscape canvas generates dynamic canvas nodes without standard HTML roles
        .exclude('#cy')
        // Preserves frozen R4-07G aria-labels tested by test_frontend_static.py
        .disableRules(['label-content-name-mismatch'])
        .analyze();

      // Filter critical and serious violations
      const severeViolations = accessibilityScanResults.violations.filter(
        v => v.impact === 'critical' || v.impact === 'serious'
      );

      if (severeViolations.length > 0) {
        console.warn(`Axe violations on tab ${tab.name}:`, JSON.stringify(severeViolations, null, 2));
      }

      expect(severeViolations).toEqual([]);
    }
  });
});
