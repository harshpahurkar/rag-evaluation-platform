import { expect, test } from "@playwright/test";

test("ContextCheck Lab runs the core RAG workflow", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "ContextCheck Lab" })).toBeVisible();

  await page.getByRole("button", { name: /ingest sample/i }).first().click();
  await expect(page.locator("strong", { hasText: /chunks indexed/i })).toBeVisible();

  await page.getByLabel("Question").fill("How does hybrid search help weak document queries?");
  await page.getByRole("button", { name: /ask rag/i }).click();
  await expect(page.getByTestId("sourced-answer")).toBeVisible({ timeout: 120_000 });
  await expect(page.locator(".citation-card").first()).toBeVisible();

  await page.locator(".answer-inspector").getByRole("button", { name: /trace/i }).click();
  await expect(page.getByTestId("trace-drawer")).toBeVisible();
  await expect(page.getByTestId("trace-grid")).toContainText("trace events");
  await expect(page.getByTestId("trace-drawer").getByText("retrieval.hybrid")).toBeVisible();
  await page.getByRole("button", { name: /close trace drawer/i }).click();
  await expect(page.getByTestId("trace-drawer")).toBeHidden();

  await page.getByRole("button", { name: /run qa eval/i }).click();
  await expect(page.getByText(/^Total cases:/)).toBeVisible({ timeout: 420_000 });
});
