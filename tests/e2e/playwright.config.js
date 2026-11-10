// @ts-check
const path = require('path');
const ROOT_DIR = path.resolve(__dirname, '../..');
module.paths.push(path.join(ROOT_DIR, 'frontend/node_modules'));
const { defineConfig, devices } = require('@playwright/test');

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
    baseURL: 'http://localhost:3000',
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
  webServer: [
    {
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
    {
      command: 'npm run start -- -p 3000',
      cwd: path.join(ROOT_DIR, 'frontend'),
      url: 'http://localhost:3000',
      reuseExistingServer: true,
      timeout: 60000,
    },
  ],
});
