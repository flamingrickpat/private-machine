// Run from the repository root against the literal4 Spamuel evidence mount.
// Set ASK_DEBUGGER=1 to send two questions to the configured model.
import { chromium } from "playwright";
import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";

const base = process.env.DEBUGGER_URL || "http://127.0.0.1:8894/";
const evidence = ".runtime/flow-debug";
await mkdir(evidence, { recursive: true });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const failures = [];
page.on("pageerror", (error) => failures.push(error.message));
page.on("response", (response) => {
  if (response.status() >= 400) failures.push([response.status(), response.url()]);
});
const active = page.locator(".gx-node.active");
const detail = page.locator(".gx-details");
const button = (label) => page.getByRole("button", { name: label, exact: true });
const link = (label) => page.getByRole("link", { name: label, exact: true });
const hash = () => new URLSearchParams(new URL(page.url()).hash.split("?")[1]);
const call = "call:4890be93a5ae438e9220d43e023acee3";
const shot = async (label) => {
  await page.mouse.move(1, 1);
  await page.waitForTimeout(360);
  await page.screenshot({ path: evidence + "/" + label + ".png" });
};
async function go(path) {
  await page.goto(base + "#/" + path);
  await page.locator("#ghost-name").filter({ hasText: "Spamuel" }).waitFor({ state: "attached" });
}
async function ask(question) {
  const turns = await page.locator(".ask-answer").count();
  await page.locator(".ask-panel textarea").fill(question);
  await button("Send").click();
  await page.locator(".ask-answer,.ask-error").nth(turns).waitFor({ timeout: 150000 });
  assert.equal(await page.locator(".ask-error").count(), 0);
  const turn = page.locator(".ask-answer").last();
  console.log("Model answer", (await turn.innerText()).slice(0, 160), page.url());
  return turn;
}
try {
  await go("flow");
  await active.waitFor();
  // Check rendering independently of how the configured model phrases a reply.
  await page.evaluate(async () => {
    const { renderAnswer } = await import("./assistant-markdown.js");
    const body = renderAnswer(
      [
        "**Upstream support in the same cycle:** `DECISION_VARIANTS`",
        "",
        "- *Action selection*",
        "- [x] Checked",
        "",
        "> Recorded prompt",
        "",
        "| Plans | Returned |",
        "| --- | --- |",
        "| 1 | 1 |",
        "",
        "```json",
        '{"plans":[]}',
        "```",
        "",
        '<img src="/missing" onerror="alert(1)">',
        "",
        "[wrong view](#/agents) ![image](/missing)",
      ].join("\n"),
    );
    for (const selector of ["strong", "p code", "li em", "blockquote", "table tbody td", "pre code"]) {
      if (!body.querySelector(selector)) throw new Error("Missing Markdown element " + selector);
    }
    if (!body.textContent.includes("☑") || !body.textContent.includes("<img src=")) {
      throw new Error("Lost a task state or quoted markup");
    }
    if (body.querySelector("script, input, img, a, [href], [src], [onerror]")) {
      throw new Error("Assistant text created an interactive element");
    }
  });
  console.log("Assistant formatting and inert quoted markup");
  assert.equal(await active.getAttribute("data-id"), call);
  await detail.getByText(/Captured instruction.*1 choices/).waitFor();
  await shot("cycle-flow");
  await active.hover();
  await page.getByRole("tooltip").waitFor();
  await active.locator(".gx-expand").click();
  await page.locator(".gx-node.reading").waitFor();
  await active.locator(".gx-expand").click();
  await link("Zoom in Profiler").click();
  await page.locator(".pr-evidence-body").getByText("Action selection", { exact: true }).first().waitFor();
  assert.equal(hash().get("span"), call);
  await page
    .locator('[data-span="' + call + '"]')
    .first()
    .click();
  await shot("operation");
  await link("Focus in cycle flow").click();
  await active.waitFor();
  assert.equal(await active.getAttribute("data-id"), call);
  console.log("Timing ↔ graph", call);
  await button("Triage").click();
  await detail.getByText(/Input #11402 → assessment #11404/).waitFor();
  await shot("triage-flow");
  await page.locator('.gx-node[data-id="k:11404"] .gx-name').click();
  await detail
    .getByText(/Significant:/)
    .first()
    .waitFor();
  await link("Open record").click();
  const frame = page.frameLocator(".knoxel-frame");
  await frame.getByRole("heading", { name: "record 11404", exact: true }).waitFor();
  await page.locator(".knoxel-dialog-views").getByText("Relations").click();
  await frame.locator(".gx-node.active").waitFor();
  await page.keyboard.press("Escape");
  await page.locator(".knoxel-dialog").waitFor({ state: "detached" });
  assert.match(await page.evaluate(() => document.activeElement.textContent), /Open record/);
  assert.equal(await active.getAttribute("data-id"), "k:11404");
  console.log("Triage → record → relations → return");
  await button("Show all nodes").click();
  await page.getByText(/518 of 518 nodes/).waitFor();
  await page.getByLabel(/Hide memory/).check();
  await page.getByText(/160 of 518 nodes/).waitFor();
  await button("Features only").click();
  await page.getByText("Feature & subtypes", { exact: false }).first().click();
  await page
    .getByRole("button", { name: /^Only Dialogue$/ })
    .first()
    .click();
  const shown = await page.locator(".gx-index button").allTextContents();
  assert.ok(shown.length && shown.every((s) => s.includes("Feature")));
  await button("Reset").click();
  await page.getByLabel("Include cycle 816", { exact: true }).check();
  await page.waitForFunction(() => location.hash.includes("816"));
  await page.getByLabel("Graph scope").selectOption("Intentions");
  for (const mode of ["By cycle", "By time", "Subsystem lanes", "Thread lanes", "Top down", "Dependencies"]) {
    await page.getByLabel("Layout", { exact: true }).selectOption(mode);
    await page.locator(".gx-node").first().waitFor();
    if (mode === "By cycle") await shot("two-cycles");
  }
  console.log("Multi-cycle, layout and subtype filters");
  await go("relations");
  await active.waitFor();
  await shot("relations");
  await page.getByLabel("Find a starting knoxel").fill("list-keeping");
  await button("Find").click();
  await page.locator(".gx-search .gx-hit").first().waitFor();
  await page.getByLabel("Find a starting knoxel").fill("11467");
  await button("Find").click();
  await page.locator('.gx-node.active[data-id="k:11467"]').waitFor();
  await link("Trace lineage").click();
  await page.locator(".gx-node").filter({ hasText: "Historical" }).waitFor();
  await shot("intentions");
  await active.getByText("Supersedes #11347").waitFor();
  assert.equal(await page.getByLabel("Layout", { exact: true }).inputValue(), "By cycle");
  const arrow = page.locator(".react-flow__edge-path");
  const direction = await arrow.evaluate(
    (path) => path.getPointAtLength(0).x - path.getPointAtLength(path.getTotalLength()).x,
  );
  assert.ok(direction > 0, "The newer intention must point back to its predecessor");
  // A horizontal SVG path has zero DOM height even with a wide, clickable stroke.
  const midpoint = await arrow.evaluate((path) => {
    const point = path.getPointAtLength(path.getTotalLength() / 2).matrixTransform(path.getScreenCTM());
    return { x: point.x, y: point.y };
  });
  await page.mouse.click(midpoint.x, midpoint.y);
  await detail.getByRole("heading", { name: /supersedes.*Recorded/ }).waitFor();
  const card = await active.boundingBox();
  await page.mouse.move(card.x + 46, card.y + 26);
  await page.mouse.down();
  await page.mouse.move(card.x + 46, card.y + 125, { steps: 10 });
  await page.mouse.up();
  assert.ok((await active.boundingBox()).y > card.y + 85);
  await button("Center").click();
  await button("Fit graph").click();
  await button("Map").click();
  await page.locator(".react-flow__minimap").waitFor();
  await button("Map").click();
  console.log("Predecessor direction, edge evidence, drag, center, fit and minimap");
  await page.locator('.gx-node[data-id="k:11347"] .gx-name').click();
  await link("Open record").click();
  await frame.getByText("historical revision").waitFor();
  await page.keyboard.press("Escape");
  console.log("Old intention record resolved");
  await go("relations?record=2");
  await page.getByText(/32 of .* references loaded/).waitFor();
  await button("Load more").first().click();
  await page.getByText(/64 of .* references loaded/).waitFor();
  await page.locator(".gx-index button").nth(2).click();
  await button("Expand references").click();
  await page.waitForFunction(() => location.hash.includes("expand="));
  console.log("High-degree neighborhood and branch expansion");
  await go("chat?record=11402");
  await page.locator('[data-chat-id="11402"][aria-pressed=true]').waitFor();
  await link("Trace in Cycle flow →").click();
  await active.waitFor();
  assert.equal(await active.getAttribute("data-id"), "k:11402");
  await page.setViewportSize({ width: 3440, height: 1280 });
  await go("flow?tick=819");
  await active.waitFor();
  await shot("ultrawide");
  if (process.env.ASK_DEBUGGER === "1") {
    await go("chat?record=11402");
    await page.locator('[data-chat-id="11402"][aria-pressed=true]').waitFor();
    await button("Ask debugger").click();
    const answer = await ask("Go to the Action selection model call in cycle 819 in the cycle flow view.");
    await answer.locator(".ask-markdown").waitFor();
    await page.waitForFunction(
      (id) =>
        location.hash.startsWith("#/flow?") && new URLSearchParams(location.hash.split("?")[1]).get("span") === id,
      call,
    );
    await active.waitFor();
    assert.equal(await active.getAttribute("data-id"), call);
    await shot("assistant-call");
    await ask("Now show me the parent and successor graph of all list-keeping intentions.");
    await page.locator(".gx-node").filter({ hasText: "Historical" }).waitFor();
    await page.locator('.gx-node[data-id="k:11407"]').getByText("No recorded family link").waitFor();
    await shot("assistant-lineage");
    await page.locator(".ask-head button").last().click();
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await go("flow");
  await active.waitFor();
  await shot("phone");
  await button("Filters").click();
  await page.getByLabel(/Hide memory/).waitFor();
  await button("Graph").click();
  await active.locator(".gx-name").click();
  await detail.waitFor();
  await shot("phone-detail");
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  assert.deepEqual(failures, []);
  console.log("Responsive navigation passed without browser or HTTP errors.");
} finally {
  await browser.close();
}
