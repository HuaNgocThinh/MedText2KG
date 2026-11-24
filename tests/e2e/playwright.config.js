// @ts-check
const path = require('path');
const { execFileSync } = require('child_process');
const ROOT_DIR = path.resolve(__dirname, '../..');
module.paths.push(path.join(ROOT_DIR, 'frontend/node_modules'));
const { defineConfig, devices } = require('@playwright/test');

const apiURL = process.env.PLAYWRIGHT_API_URL || 'http://127.0.0.1:8000';
const frontendURL = process.env.PLAYWRIGHT_BASE_URL || 'http://127.0.0.1:3000';
const reuseExistingServer = process.env.PLAYWRIGHT_REUSE_EXISTING_SERVER === 'true';
const managedServers = process.env.PLAYWRIGHT_MANAGED_SERVERS !== 'false';
let commitSHA = process.env.PLAYWRIGHT_COMMIT_SHA;
if (!commitSHA) {
  try {
    commitSHA = execFileSync('git', ['rev-parse', 'HEAD'], {
      cwd: ROOT_DIR,
      encoding: 'utf8',
    }).trim();
  } catch {
    commitSHA = 'unknown';
  }
}
const apiPort = new URL(apiURL).port || '8000';
const frontendPort = new URL(frontendURL).port || '3000';

module.exports = defineConfig({
  testDir: './',
  timeout: 60000,
  expect: {
    timeout: 10000,
  },
  fullyParallel: false,
  workers: 1,
  reporter: [
    ['list'],
    ['json', { outputFile: path.join(ROOT_DIR, `artifacts/r5-04-e2e/${commitSHA}/e2e-report.json`) }],
  ],
  use: {
    baseURL: frontendURL,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'off',
    viewport: { width: 1440, height: 900 },
  },
  projects: [
    {
      name: 'chromium-desktop',
      use: {
        ...devices['Desktop Chrome'],
        viewport: { width: 1440, height: 900 }
      },
    },
  ],
  webServer: managedServers ? [
    {
      command: `uv run python -m uvicorn medtext2kg.api.main:app --port ${apiPort}`,
      cwd: ROOT_DIR,
      env: {
        ...process.env,
        PYTHONPATH: path.join(ROOT_DIR, 'src'),
        DEMO_MODE: 'true',
      },
      url: `${apiURL}/health/ready`,
      reuseExistingServer,
      timeout: 30000,
    },
    {
      command: `npm run start -- --hostname 127.0.0.1 -p ${frontendPort}`,
      cwd: path.join(ROOT_DIR, 'frontend'),
      url: frontendURL,
      reuseExistingServer,
      timeout: 60000,
    },
  ] : undefined,
});
