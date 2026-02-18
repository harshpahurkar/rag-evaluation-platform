import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./tests",
  timeout: 600_000,
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "retain-on-failure"
  },
  webServer: [
    {
      command: "python -m rag_eval_platform",
      cwd: "..",
      port: 8001,
      reuseExistingServer: true,
      timeout: 120_000
    },
    {
      command: "npm.cmd run dev",
      port: 5173,
      reuseExistingServer: true,
      timeout: 120_000
    }
  ],
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } }
  ]
});
