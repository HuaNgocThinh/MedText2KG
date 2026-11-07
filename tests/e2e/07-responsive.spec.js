// @ts-check
const path = require('path');
const { test, expect } = require('@playwright/test');

const VIEWPORTS = [
  { name: '1440-desktop', width: 1440, height: 900, filename: 'responsive-1440-desktop.png' },
  { name: '1280-laptop', width: 1280, height: 800, filename: 'responsive-1280-laptop.png' },
  { name: '768-tablet', width: 768, height: 1024, filename: 'responsive-768-tablet.png' },
  { name: '390-mobile', width: 390, height: 844, filename: 'responsive-390-mobile.png' },
  { name: '360-small-mobile', width: 360, height: 800, filename: 'responsive-360-small-mobile.png' },
];

test.describe('07 - Responsive Viewport Matrix', () => {
  for (const vp of VIEWPORTS) {
    test(`should render cleanly at ${vp.name} (${vp.width}x${vp.height}) without horizontal overflow`, async ({ page }) => {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      await page.goto('/');

      // Verify page loaded
      await expect(page.locator('#main-content')).toBeVisible();

      // Check no horizontal overflow on body/document
      const overflow = await page.evaluate(() => {
        const docWidth = document.documentElement.scrollWidth;
        const bodyWidth = document.body.scrollWidth;
        const windowWidth = window.innerWidth;
        return {
          docWidth,
          bodyWidth,
          windowWidth,
          hasDocOverflow: docWidth > windowWidth,
          hasBodyOverflow: bodyWidth > windowWidth,
        };
      });

      expect(overflow.hasDocOverflow).toBe(false);
      expect(overflow.hasBodyOverflow).toBe(false);

      // Verify navigation is usable
      const tabWorkbench = page.locator('#tab-btn-workbench');
      await expect(tabWorkbench).toBeVisible();

      // Capture screenshot into artifacts/r4-07h/
      const screenshotPath = path.resolve(__dirname, '../../artifacts/r4-07h', vp.filename);
      await page.screenshot({ path: screenshotPath, fullPage: false });
    });
  }

  test('should adapt Cytoscape canvas and inspector layout on tablet/mobile', async ({ page }) => {
    // Test on tablet 768x1024
    await page.setViewportSize({ width: 768, height: 1024 });
    await page.goto('/#graph-explorer');

    await expect(page.locator('#tab-graph')).toBeVisible();
    await expect(page.locator('#cy')).toBeVisible();
    await expect(page.locator('#graph-inspector-card')).toBeVisible();

    // Check no horizontal overflow
    const hasOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(hasOverflow).toBe(false);
  });
});
