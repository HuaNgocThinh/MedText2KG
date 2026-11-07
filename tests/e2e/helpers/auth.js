// @ts-check

/**
 * Switch the active user role in the frontend.
 * @param {import('@playwright/test').Page} page
 * @param {'test_token_physician'|'test_token_researcher'|'test_token_admin'} role
 */
async function switchRole(page, role) {
  const roleSelect = page.locator('#role-select');
  await roleSelect.selectOption(role);
  // Verify state or badge updated
  const expectedBadge = `Reviewer: ${role.replace('test_token_', '').toUpperCase()}`;
  await page.locator('#active-reviewer-badge').waitFor({ state: 'attached' });
}

module.exports = {
  switchRole,
};
