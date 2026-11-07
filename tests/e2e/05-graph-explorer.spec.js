// @ts-check
const { test, expect } = require('@playwright/test');

test.describe('05 - Knowledge Graph Explorer Workflow', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/#graph-explorer');
    await expect(page.locator('#tab-graph')).toBeVisible();
  });

  test('should initialize Cytoscape canvas and controls', async ({ page }) => {
    await expect(page.locator('#cy')).toBeVisible();
    await expect(page.locator('.graph-legend')).toBeVisible();
    await expect(page.locator('#graph-btn-zoom-in')).toBeVisible();
    await expect(page.locator('#graph-btn-zoom-out')).toBeVisible();
    await expect(page.locator('#graph-btn-fit')).toBeVisible();
    await expect(page.locator('#graph-btn-reset')).toBeVisible();
    await expect(page.locator('#graph-inspector-card')).toBeVisible();
  });

  test('should load knowledge subgraph and render graph elements', async ({ page }) => {
    const btnFetch = page.locator('#btn-fetch-graph');
    await btnFetch.click();

    // Poll until Cytoscape elements are populated
    await expect.poll(async () => {
      return page.evaluate(() => {
        // @ts-ignore
        return window.state && window.state.cy ? window.state.cy.elements().length : 0;
      });
    }, { timeout: 15000 }).toBeGreaterThan(0);
  });

  test('should inspect node properties on selection and reset with clear button', async ({ page }) => {
    const btnFetch = page.locator('#btn-fetch-graph');
    await btnFetch.click();

    await expect.poll(async () => {
      return page.evaluate(() => {
        // @ts-ignore
        return window.state && window.state.cy ? window.state.cy.elements().length : 0;
      });
    }, { timeout: 15000 }).toBeGreaterThan(0);

    // Select the first node via Cytoscape API to simulate user click
    await page.evaluate(() => {
      // @ts-ignore
      const cy = window.state.cy;
      if (cy && cy.nodes().length > 0) {
        cy.nodes().first().emit('tap');
      }
    });

    // Inspector should now display concept details
    const nodeDetail = page.locator('#graph-node-detail');
    await expect(nodeDetail).not.toContainText(/no concept selected/i);
    await expect(nodeDetail).toContainText(/concept|element|node/i);

    // Clear inspector
    const btnClear = page.locator('#btn-clear-inspector');
    await btnClear.click();

    // Inspector should reset back to empty state
    await expect(page.locator('#graph-inspector-empty')).toBeVisible();
  });

  test('should respond to zoom and pan controls', async ({ page }) => {
    const btnFetch = page.locator('#btn-fetch-graph');
    await btnFetch.click();

    await expect.poll(async () => {
      return page.evaluate(() => {
        // @ts-ignore
        return window.state && window.state.cy ? window.state.cy.elements().length : 0;
      });
    }, { timeout: 15000 }).toBeGreaterThan(0);

    const initialZoom = await page.evaluate(() => {
      // @ts-ignore
      return window.state.cy ? window.state.cy.zoom() : 1;
    });

    // Click Zoom In
    await page.click('#graph-btn-zoom-in');
    const zoomedIn = await page.evaluate(() => {
      // @ts-ignore
      return window.state.cy ? window.state.cy.zoom() : 1;
    });
    expect(zoomedIn).toBeGreaterThan(initialZoom);

    // Click Reset
    await page.click('#graph-btn-reset');
    const resetZoom = await page.evaluate(() => {
      // @ts-ignore
      return window.state.cy ? window.state.cy.zoom() : 1;
    });
    expect(resetZoom).toBeLessThan(zoomedIn);
  });
});
