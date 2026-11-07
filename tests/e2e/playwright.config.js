// @ts-check
const path = require('path');
const { defineConfig, devices } = require('@playwright/test');

const ROOT_DIR = path.resolve(__dirname, '../..');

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
    ['json', { outputFile: path.join(ROOT_DIR, 'artifacts/r4-07h/e2e-report.json') }]
  ],
  use: {
    baseURL: 'http://127.0.0.1:8000',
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
  webServer: {
    command: 'uv run python -m uvicorn medtext2kg.api.main:app --port 8000',
    cwd: ROOT_DIR,
    env: {
      ...process.env,
      PYTHONPATH: path.join(ROOT_DIR, 'src'),
      NEO4J_PASSWORD: 'MedText2KG@2026',
    },
    url: 'http://127.0.0.1:8000/health/live',
    reuseExistingServer: true,
    timeout: 30000,
  },
});
