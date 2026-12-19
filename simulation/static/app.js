"use strict";
const $ = id => document.getElementById(id);
let catalog = {homes: [], runs: []};
let selectedHome = null;
let selectedRun = null;
let selectedCapture = null;
let historyRows = [];
let shownHistory = 100;
let runState = null;
let packages = [];
let polling = false;
let reportKey = "";
let recordCheckpoint = "";
let recordFeedback = {};
let visibleRecordLimit = 40;
let actorSummary = null;
let profileHome = null;
let factsRenderKey = "";
const renderedConversations = new WeakMap();
const RUN_TABS = ["conversation", "facts", "evidence", "script", "analysis", "debugger"];
const modelActions = "#start-capture,#load-canon,#generate,#create-run,#fork,#save-review,#save-capture-review,#save-analysis-settings,#rerun-analysis,[data-write]";
let pendingActions = 0;

function busy(message) {
  const bar = $("operation");
  bar.hidden = !message;
  bar.querySelector("span").textContent = message || "";
}

function savedView() {
  try {
    return window.sessionStorage.getItem("pm-simulation-view");
  } catch (error) {
    if (error instanceof DOMException && error.name === "SecurityError") return null;
    throw error;
  }
}
function rememberView(route) {
  try {
    const storage = window.sessionStorage;
    if (route === null) storage.removeItem("pm-simulation-view");
    else storage.setItem("pm-simulation-view", route);
  } catch (error) {
    if (error instanceof DOMException && ["SecurityError", "QuotaExceededError"].includes(error.name)) return;
    throw error;
  }
}

function node(tag, text, className) {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = String(text);
  if (className) result.className = className;
  return result;
}
async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || response.statusText);
  return value;
}
function notice(error) {
  $("notice").hidden = !error;
  $("notice").textContent = error ? String(error.message || error) : "";
}
function action(id, callback) {
  $(id).addEventListener("click", async () => {
    const control = $(id);
    if (control.hasAttribute("aria-busy")) return;
    notice(null);
    control.setAttribute("aria-disabled", "true");
    control.setAttribute("aria-busy", "true");
    pendingActions++;
    busy(control.dataset.pending || control.textContent.trim() + "…");
    try { await callback(); } catch (error) { notice(error); }
    finally {
      pendingActions--;
      if (!pendingActions) busy("");
      control.removeAttribute("aria-busy");
      control.removeAttribute("aria-disabled");
    }
  });
}
function show(section, title, status = "Ready") {
  for (const id of ["setup", "history", "run", "capture"]) $(id).hidden = id !== section;
  $("title").textContent = title;
  $("status").textContent = status;
}
function message(row) {
  const article = node("article", undefined, "message");
  const companion = row.kind === "speech" || (row.kind !== "actor" && row.speaker !== "Jesse" && row.source !== "Jesse");
  article.classList.add(companion ? "companion-bubble" : "partner-bubble");
  const identity = row.source || row.speaker || "";
  const hue = Array.from(identity).reduce((hash, ch) => (31 * hash + ch.codePointAt(0)) >>> 0, 0) % 360;
  if (companion) article.style.setProperty("--bubble-color", `hsl(${hue} 50% 90%)`);
  const head = node("div", undefined, "message-head");
  const name = row.speaker && row.source ? `${row.source}: ${row.speaker}` : row.speaker || row.source || "Participant";
  let timestamp = row.timestamp || "";
  if (/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?$/.test(timestamp)) timestamp += "Z";
  head.append(node("span", name, "speaker"), node("time", `Story ${timestamp.replace("T", " ") || "unknown"} | Real ${row.wall_at || "unrecorded"}`));
  article.append(head, node("div", row.text ?? row.content ?? "", "message-body"));
  return article;
}
function filterConversation() {
  const query = $("chat-search").value.toLocaleLowerCase();
  for (const bubble of $("conversation").children) bubble.hidden = !bubble.textContent.toLocaleLowerCase().includes(query);
}
function renderChat(target, rows) {
  const signatures = rows.map(row => JSON.stringify(row));
  const previous = renderedConversations.get(target);
  let unchanged = 0;
  if (previous) {
    while (unchanged < previous.length && unchanged < signatures.length && previous[unchanged] === signatures[unchanged]) unchanged++;
    if (unchanged === previous.length && unchanged === signatures.length) return;
  }
  while (target.children.length > unchanged) target.lastElementChild.remove();
  for (let index = unchanged; index < rows.length; index++) {
    const article = message(rows[index]);
    if (target.id === "conversation") article.id = `delivery-${index}`;
    target.append(article);
  }
  if (!rows.length) target.append(node("div", "No messages yet.", "empty"));
  renderedConversations.set(target, signatures);
  if (target.id === "conversation" && $("chat-search")) filterConversation();
}
function runStatusLabel(status) {
  switch (status) {
    case "running": return "▶ Running";
    case "starting": return "◷ Starting";
    case "paused": return "Ⅱ Paused";
    case "stopped": return "■ Stopped";
    case "crashed": return "⚠ Crashed";
    case "failed": return "⚠ Failed";
    case "incomplete": return "Incomplete";
    case "completed": return "✓ Completed";
    default: return status;
  }
}

async function refreshCatalog() {
  catalog = await api("/api/catalog");
  $("model-banner").hidden = Boolean(catalog.config);
  for (const control of document.querySelectorAll(modelActions)) {
    if (!catalog.config) control.disabled = true;
  }
  $("captures").replaceChildren();
  $("capture-group").hidden = !catalog.captures?.length;
  for (const capture of catalog.captures || []) {
    const button = node("button", capture.title);
    button.disabled = !capture.available;
    button.addEventListener("click", () => openCapture(capture.id).catch(notice));
    $("captures").append(button);
  }
  $("homes").replaceChildren();
  for (const home of catalog.homes) {
    const button = node("button", home.folder);
    button.append(node("small", `${home.name} · ${home.user}`));
    button.addEventListener("click", () => openHome(home).catch(notice));
    $("homes").append(button);
  }
  renderRunLinks();
  for (const id of ["primary", "secondary"]) {
    const current = $(id).value;
    $(id).replaceChildren();
    if (id === "secondary") $(id).append(new Option("No connection", ""));
    for (const home of catalog.homes) $(id).append(new Option(`${home.folder} (${home.name})`, home.id));
    if ([...$(id).options].some(option => option.value === current)) $(id).value = current;
  }
}
function renderRunLinks() {
  const query = $("run-search").value.trim().toLowerCase();
  const sort = $("sort-runs").value;
  const runs = catalog.runs.filter(run => [run.title, run.brief, run.id, run.status].join(" ").toLowerCase().includes(query));
  runs.sort((a, b) => sort === "recent" ? b.created_at.localeCompare(a.created_at) : a[sort].localeCompare(b[sort]));
  $("runs").replaceChildren();
  if (!runs.length) $("runs").append(node("p", query ? "No runs match your search." : "Your first simulation will appear here.", "muted"));
  for (const run of runs) {
    const button = node("a", run.title, "run-link");
    button.dataset.runId = run.id;
    button.href = `#run/${encodeURIComponent(run.id)}/conversation`;
    if (run.brief) button.append(node("span",run.brief,"run-situation"));
    button.append(node("small", `${runStatusLabel(run.status)} · ${run.created_at.slice(0,16).replace("T"," ")} UTC`));
    if (run.id === selectedRun) button.setAttribute("aria-current", "page");
    $("runs").append(button);
  }
}
$("run-search").addEventListener("input", renderRunLinks);
$("sort-runs").addEventListener("change", renderRunLinks);
async function refreshActorProfile() {
  const home = $("primary").value;
  if (!home) return;
  const summary = await api(`/api/actor-profile?home=${encodeURIComponent(home)}`);
  if (home !== $("primary").value) return;
  actorSummary = summary;
  profileHome = home;
  $("plan-card").hidden = true;
  $("start-time").value = summary.suggested_start_time;
  $("actor-summary").textContent = `${summary.speaker_name}: ${summary.speaker_turns} historical messages with ${summary.companion_name}, their AI companion. History ends ${summary.continuity_at}.`;
  showTimeGap();
}
function showTimeGap() {
  if (!actorSummary) return;
  const hours = (Date.parse($("start-time").value) - Date.parse(actorSummary.continuity_at)) / 3600000;
  $("time-gap").textContent = hours > 24 ? `This starts ${Math.floor(hours / 24)} days after saved history. That absence becomes part of the scene.` : "Starts after the selected history, with no long absence added.";
}
$("primary").addEventListener("change", () => refreshActorProfile().catch(notice));
$("start-time").addEventListener("input", showTimeGap);

async function job(kind, body) {
  const started = await api(kind, body);
  for (;;) {
    const result = await api(`/api/jobs/${started.job_id}`);
    if (result.status === "failed") throw new Error(result.error);
    if (result.status === "completed") return result;
    $("job-status").textContent = result.progress ? `Planned ${result.progress.completed_days} / ${result.progress.total_days} days…` : "Working with the configured model…";
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}
function previewPlan() {
  const plan = JSON.parse($("plan-json").value);
  $("plan-preview").replaceChildren(node("h2", plan.title));
  const required = node("details");
  required.append(node("summary", `${plan.facts.length} required scenario facts`));
  for (const fact of plan.facts) required.append(node("p", `${fact.id} · ${fact.text}`, "muted"));
  $("plan-preview").append(required);
  renderSceneEditor(plan);
}
async function openHome(home) {
  selectedRun = null;
  selectedCapture = null;
  selectedHome = home;
  const route = `home/${encodeURIComponent(home.id)}`;
  if (location.hash !== `#${route}`) location.hash = route;
  rememberView(route);
  show("history", home.folder);
  const response = await api(`/api/history?home=${encodeURIComponent(home.id)}`);
  if (selectedHome !== home || selectedRun !== null) return;
  $("snapshot").replaceChildren(...response.snapshots.map(name => new Option(name, name)));
  $("snapshot").value = "ghost.db";
  historyRows = response.messages;
  shownHistory = 100;
  showHistory();
}
function showHistory() {
  renderChat($("history-chat"), historyRows.slice(-shownHistory));
  $("earlier").hidden = shownHistory >= historyRows.length;
}
async function openRun(id, tab = "conversation") {
  selectedRun = id;
  runState = null;
  $("ghost-actions").hidden = true;
  $("continuation").hidden = true;
  $("debugger-frame").removeAttribute("src");
  renderRunLinks();
  selectedHome = null;
  selectedCapture = null;
  reportKey = "";
  factsRenderKey = "";
  $("record-reader").hidden = true;
  show("run", "Loading run…");
  selectRunTab(tab);
  const feedback = await api(`/api/runs/${id}/feedback`);
  if (selectedRun !== id) return;
  recordFeedback = feedback.review?.records || {};
  $("review-notes").value = feedback.review?.notes || "";
  $("review-rating").value = feedback.review?.rating ?? "";
  await updateRun();
  await loadWorkspaceRun(id);
}
function showIncompleteScenes(panel, state, plan) {
  for (const scene of state.incomplete_scenes || []) {
    const details = node("details");
    const summary = `Scene ${scene.scene_id} incomplete after ${scene.turns} messages`;
    details.append(node("summary", summary));
    for (const id of scene.missing_fact_ids) {
      const fact = plan.facts.find(item => item.id === id);
      details.append(node("p", `Unconfirmed · ${fact?.text || id}`));
    }
    details.append(node("pre", scene.reason));
    panel.append(details);
  }
}

async function updateRun() {
  if (!selectedRun) return;
  const id = selectedRun;
  const value = await api(`/api/runs/${id}`);
  if (id !== selectedRun) return;
  runState = value.state;
  const statusLabel = runStatusLabel(runState.status);
  const sidebarStatus = document.querySelector(`[data-run-id="${CSS.escape(id)}"] small`);
  if (sidebarStatus) sidebarStatus.textContent = `${statusLabel} · attempt ${runState.attempt}`;
  const active = ["starting", "running"].includes(runState.status);
  const ended = ["completed", "incomplete"].includes(runState.status);
  const draining = active && runState.requested_status;
  for (const button of document.querySelectorAll("[data-command]")) {
    button.disabled = !catalog.config || button.hasAttribute("aria-busy") || Boolean(draining) || (button.dataset.command === "start" ? active || ended : !active || !runState.owns_attempt);
  }
  const labels = {title: runState.title,
    status: draining ? `${draining} requested · draining` : statusLabel,
    "run-progress": `${draining ? draining + " requested" : statusLabel} | Stage ${Math.min(runState.step_index + 1, value.plan.steps.length)} / ${value.plan.steps.length} · Story ${runState.clock} | Last saved ${runState.last_saved_at || "unknown"}`};
  if (runState.status === "incomplete") {
    labels["run-progress"] = "Schedule ended with unconfirmed scenes. Open Required facts for details.";
  }
  for (const [name, text] of Object.entries(labels)) if ($(name).textContent !== text) $(name).textContent = text;
  renderChat($("conversation"), runState.timeline);
  const bar = $("scene-progress");
  bar.hidden = true;
  if (value.plan.steps.every(step => step.completion_mode === "message_count")) {
    const total = value.plan.steps.reduce((sum, step) => sum + step.minimum_turns, 0);
    const delivered = runState.timeline.filter(row => row.kind === "actor").length;
    const phase = runState.status === "running" ? (runState.pending_input ? "Processing the delivery" : "Preparing the next message") : statusLabel;
    bar.hidden = false; bar.max = total; bar.value = delivered;
    $("run-progress").textContent = `${delivered} / ${total} Jesse messages delivered · ${phase} · Story ${runState.clock}`;
  }
  if (value.startup_progress?.length) {
    const prepared = value.startup_progress.map(row => `${row.participant}: ${row.ready.toLocaleString()} / ${row.total.toLocaleString()} stored vectors`);
    bar.hidden = false; bar.max = value.startup_progress.reduce((sum, row) => sum + row.total, 0);
    bar.value = value.startup_progress.reduce((sum, row) => sum + row.ready, 0);
    $("run-progress").textContent = "Starting character · " + prepared.join(" · ");
  }
  await updateGhostActions(id);
  await updateAnalysis(id);
  if (id !== selectedRun) return;
  const factsKey = JSON.stringify([id, value.plan.facts, runState.facts, runState.incomplete_scenes]);
  if (factsKey !== factsRenderKey) {
    factsRenderKey = factsKey;
    $("facts").replaceChildren(node("h2", "Required facts"));
    showIncompleteScenes($("facts"), runState, value.plan);
    if (!value.plan.facts.length) $("facts").append(node("p", "This conversation ends after its scheduled messages. There are no required story facts.", "muted"));
    for (const fact of value.plan.facts) {
      const line = node("div", undefined, "fact");
      line.append(node("span", runState.facts[fact.id] ? "✓" : "○", "check"), node("span", fact.text));
      if (runState.facts[fact.id]) line.append(node("p", runState.facts[fact.id].reason, "muted"));
      $("facts").append(line);
    }
  }
  const key = JSON.stringify([id, runState.status, runState.reports, runState.failures.length, runState.incomplete_scenes]);
  if (key !== reportKey) {
    reportKey = key;
    $("reports").replaceChildren(node("h2", "Captured attempts"));
    showIncompleteScenes($("reports"), runState, value.plan);
    for (const failure of runState.failures) $("reports").append(node("pre", JSON.stringify(failure, null, 2)));
    for (const path of runState.reports) {
      const button = node("button", path, "secondary");
      button.addEventListener("click", () => openReport(path).catch(notice));
      $("reports").append(button);
    }
    if (!runState.reports.length) $("reports").append(node("p", "Evidence appears after this attempt drains its running work.", "muted"));
  }
}
async function artifact(path) {
  const response = await fetch(`/api/runs/${selectedRun}/artifact?path=${encodeURIComponent(path)}`);
  if (!response.ok) throw new Error(await response.text());
  return path.endsWith(".json") ? response.json() : response.text();
}
async function openReport(path) {
  // Existing Windows captures contain filesystem separators in relative paths.
  path = path.replaceAll("\\", "/");
  const report = await artifact(path);
  const base = path.slice(0, path.lastIndexOf("/"));
  const panel = $("reports");
  panel.replaceChildren(node("h2", `Attempt ${report.run.attempt} · ${report.run.status}`), node("p", `Human review: ${report.human_review}. Fact checks are automated.`, "muted"));
  showIncompleteScenes(panel, report.run, report.plan);
  if (report.coordinated_checkpoint) {
    const restore = node("button", "Restore all participants to this checkpoint", "secondary");
    restore.disabled = !catalog.config || ["running", "starting"].includes(runState.status);
    restore.addEventListener("click", async () => {
      try { await api(`/api/runs/${selectedRun}/restore`, {attempt: report.run.attempt}); await updateRun(); }
      catch (error) { notice(error); }
    });
    panel.append(restore, node("p", "Restore archives the later branch and retains its reports.", "muted"));
  }
  for (const [id, participant] of Object.entries(report.participants)) {
    const prefix = base + "/evidence/" + id + "/";
    const section = node("section", undefined, "evidence-actor");
    section.append(node("h3", id), node("p", participant.cycles.length + " captured cycles and " + participant.prompt_files.length + " prompt files.", "muted"));
    const live = node("a", "Inspect this character home");
    live.href = "/ghosts/" + encodeURIComponent(selectedRun) + "/" + encodeURIComponent(id) + "/";
    live.target = "_blank"; live.rel = "noopener";
    section.append(live);
    const group = node("details");
    group.append(node("summary", "Browse this attempt's saved evidence"));
    const query = node("input"); query.type = "search"; query.ariaLabel = "Search saved evidence"; query.placeholder = "Find a cycle, package or prompt file";
    const order = node("select"); order.ariaLabel = "Evidence order";
    order.add(new Option("Capture order", "capture")); order.add(new Option("Name A-Z", "name"));
    const list = node("div", undefined, "report-links");
    const rows = [
      {label:"Public conversation", path:participant.chat},
      {label:"Private activity", path:participant.activity},
      {label:"Transactions", path:participant.transactions},
      ...participant.cycles.map(cycle => ({label:cycle.slot + " / Cycle " + cycle.tick_id, path:cycle.path})),
      ...participant.prompt_files.map(file => ({label:file, path:file}))
    ];
    let limit = 30;
    function draw() {
      const term = query.value.toLowerCase();
      const matches = rows.filter(row => (row.label + " " + row.path).toLowerCase().includes(term));
      if (order.value === "name") matches.sort((a,b) => a.label.localeCompare(b.label));
      list.replaceChildren();
      for (const row of matches.slice(0,limit)) {
        const button = node("button", row.label, "secondary");
        button.onclick = () => readPackage(prefix + row.path, id + " / " + row.label).catch(notice);
        list.append(button);
      }
      if (!matches.length) list.append(node("p","No captured files match your search.","muted"));
      if (matches.length > limit) {
        const more = node("button", "Show more (" + (matches.length-limit) + " remaining)", "secondary");
        more.onclick = () => { limit += 30; draw(); }; list.append(more);
      }
    }
    query.oninput = () => {limit=30; draw();}; order.onchange = draw;
    group.addEventListener("toggle", () => {if (group.open) draw();});
    group.append(query, order, list); section.append(group); panel.append(section);
  }
}
async function readPackage(path, title) {
  path = path.replaceAll("\\", "/");
  const value = await artifact(path);
  const checkpoint = path.match(/^(attempts\/\d+\/evidence\/[^/]+)\//);
  recordCheckpoint = checkpoint ? checkpoint[1] + "/ghost.db" : "";
  $("record-reader").hidden = false;
  $("reader-title").textContent = title;
  packages = typeof value === "string" ? [{content: value}] : value.records || value.transactions || [value];
  $("record-filter").value = "";
  $("record-order").value = "capture";
  visibleRecordLimit = 40;
  let display = null;
  if (value.schema_id === "pm.record-package.v1") {
    display = await api("/api/present", {package: value});
    for (const wrapped of packages) wrapped.links = display.cognition.records[String(wrapped.data.id)]?.links || [];
  }
  renderRecords();
  if (display) renderCycles(display, $("records"));
  $("record-reader").scrollIntoView({behavior: "smooth"});
}
function renderRecords() {
  const query = $("record-filter").value.toLocaleLowerCase();
  const exactId = query.match(/^#([0-9]+)$/);
  const records = exactId ? packages.filter(row => (row.data || row).id === Number(exactId[1]))
    : packages.filter(value => JSON.stringify(value).toLocaleLowerCase().includes(query));
  const order = $("record-order").value;
  if (order !== "capture") {
    const key = row => (row.data || row).id ?? Number.MAX_SAFE_INTEGER;
    records.sort((a,b) => order === "asc" ? key(a) - key(b) : key(b) - key(a));
  }
  $("records").replaceChildren();
  for (const wrapped of records.slice(0,visibleRecordLimit)) {
    const data = wrapped.data || wrapped;
    const card = node("details", undefined, "record");
    card.open = records.length < 8;
    card.append(node("summary", `${data.id ?? data.commit_id ?? ""} · ${wrapped.__type__ || "Record"} · ${(data.content || data.manifest?.kind || "").slice(0, 100)}`));
    if (data.content) card.append(node("div", data.content, "message-body"));
    card.append(node("div", `Tick ${data.tick_id ?? "—"} · ${data.timestamp_world_begin || ""}`, "record-meta"));
    const full = node("details");
    full.append(node("summary", "All captured fields"), node("pre", JSON.stringify(wrapped, null, 2)));
    card.append(full);
    card.title = JSON.stringify({tick: data.tick_id, source: data.provenance, created: data.timestamp_creation, metadata: data.metadata});
    if (data.id !== undefined && selectedRun && recordCheckpoint) {
      const feedbackKey = `${recordCheckpoint}:${data.id}`;
      const feedback = node("details");
      feedback.append(node("summary", "Owner notes and rating"));
      const notes = node("textarea"); notes.rows = 3;
      notes.value = recordFeedback[feedbackKey]?.notes || "";
      const rating = node("input"); rating.type = "number"; rating.min = "1"; rating.max = "5";
      rating.placeholder = "Unrated"; rating.value = recordFeedback[feedbackKey]?.rating ?? "";
      const save = node("button", "Save record feedback", "secondary");
      save.disabled = !catalog.config;
      save.addEventListener("click", async () => {
        try {
          const value = {notes: notes.value, rating: rating.value ? Number(rating.value) : null};
          await api(`/api/runs/${selectedRun}/feedback`, {records: {[feedbackKey]: value}});
          recordFeedback[feedbackKey] = value; save.textContent = "Saved separately";
        } catch (error) { notice(error); }
      });
      feedback.append(notes, rating, save); card.append(feedback);
    }
    if (data.id !== undefined) {
      card.id = `record-${data.id}`;
      {
        const links = wrapped.links || [];
        const strip = node("div", undefined, "report-links");
        for (const link of links) {
          const button = node("button", `${link.relation}: ${link.id}`, "quiet");
          button.addEventListener("click", () => followRecord(link.id).catch(notice));
          strip.append(button);
        }
        card.append(strip);
      }
    }
    $("records").append(card);
  }
  if (!records.length) $("records").append(node("p","No captured records match your search.","muted"));
  if (records.length > visibleRecordLimit) {
    const more = node("button", `Show more records (${records.length-visibleRecordLimit} remaining)`, "secondary");
    more.onclick = () => {visibleRecordLimit += 40; renderRecords();}; $("records").append(more);
  }
}
action("new", async () => { selectedRun = null; selectedHome = null; selectedCapture = null; rememberView(null); history.replaceState(null, "", location.pathname); show("setup", "New simulation"); if (profileHome !== $("primary").value) await refreshActorProfile(); });
action("reload", refreshCatalog);
action("load-canon", async () => { const name = prompt("New home folder name", "spamuel-new"); if (name) { await job("/api/homes/canon", {name}); await refreshCatalog(); } });
action("generate", async () => { const template = readTemplate(false); const result = await job("/api/template-plans", template); $("plan-json").value = JSON.stringify(result.plan, null, 2); $("plan-card").hidden = false; $("job-status").textContent = "Plan ready for review."; previewPlan(); });
action("preview", async () => previewPlan());
action("create-run", async () => {
  const primary = $("primary").value;
  if (!primary) throw new Error("Choose a primary character.");
  const participants = [{id: "primary", home: primary}];
  const edges = [];
  if ($("secondary").value) {
    participants.push({id: "other", home: $("secondary").value});
    edges.push({source: "primary", target: "other", name: "Other Spamuel"}, {source: "other", target: "primary", name: "Other Spamuel"});
  }
  const result = await api("/api/runs", {template: readTemplate(true)});
  await refreshCatalog(); await openRun(result.run_id);
});
action("fork", async () => { const name = prompt("New home folder name", selectedHome.folder + "-fork"); if (name) { await job("/api/homes/fork", {source: selectedHome.id, snapshot: $("snapshot").value, name}); await refreshCatalog(); } });
action("earlier", async () => { shownHistory += 100; showHistory(); });
$("snapshot").addEventListener("change", async () => { try { const result = await api(`/api/history?home=${encodeURIComponent(selectedHome.id)}&snapshot=${encodeURIComponent($("snapshot").value)}`); historyRows = result.messages; shownHistory = 100; showHistory(); } catch (error) { notice(error); } });
for (const button of document.querySelectorAll("[data-command]")) button.addEventListener("click", async () => {
  const run = selectedRun;
  button.disabled = true;
  button.setAttribute("aria-busy","true");
  busy(`Sending ${button.dataset.command} to the simulation…`);
  try { await api(`/api/runs/${run}/${button.dataset.command}`, {}); }
  catch (error) { notice(error); }
  finally {
    button.removeAttribute("aria-busy");
    busy("");
    if (run === selectedRun) updateRun().catch(notice);
  }
});
for (const button of document.querySelectorAll("[data-tab]")) button.addEventListener("click", () => selectRunTab(button.dataset.tab));
$("record-filter").addEventListener("input", () => {visibleRecordLimit=40;renderRecords();});
$("record-order").addEventListener("change", renderRecords);
action("save-review", async () => { const rating = $("review-rating").value; await api(`/api/runs/${selectedRun}/feedback`, {notes: $("review-notes").value, rating: rating ? Number(rating) : null}); $("review-saved").textContent = "Saved separately from captured evidence."; });
setInterval(async () => { if (!selectedRun || polling) return; polling = true; try { await updateRun(); } catch (error) { notice(error); } finally { polling = false; } }, 2000);
async function openRoute() {
  const run = location.hash.match(/^#run\/([A-Za-z0-9_-]+)(?:\/([a-z]+))?$/);
  if (run) {
    const tab = run[2] || "conversation";
    if (!RUN_TABS.includes(tab)) throw new Error(`Unknown run tab: ${tab}`);
    if (run[1] !== selectedRun) return openRun(run[1], tab);
    return selectRunTab(tab);
  }
  const capture = location.hash.match(/^#capture\/([A-Za-z0-9_-]+)$/);
  if (capture) {
    if (capture[1] !== selectedCapture) return openCapture(capture[1]);
    return;
  }
  const home = location.hash.match(/^#home\/(.+)$/);
  if (home) {
    const id = decodeURIComponent(home[1]);
    const selected = catalog.homes.find(item => item.id === id);
    if (!selected) throw new Error("This character home is not registered.");
    if (selectedHome?.id !== id) return openHome(selected);
    return;
  }
  if (location.hash) throw new Error("Unknown simulation view.");
  selectedRun = null; selectedHome = null; selectedCapture = null;
  rememberView(null);
  show("setup", "New simulation");
  if (profileHome !== $("primary").value) await refreshActorProfile();
}
refreshCatalog().then(() => {
  if (!location.hash) {
    const saved = savedView();
    if (saved) location.hash = saved;
  }
  return openRoute();
}).catch(notice);
window.addEventListener("hashchange", () => openRoute().catch(notice));

async function openCapture(id) {
  selectedRun = null;
  selectedHome = null;
  selectedCapture = id;
  const capture = await api(`/api/captures/${id}`);
  if (selectedCapture !== id) return;
  show("capture", capture.title || id, "Captured evidence");
  rememberView(`capture/${id}`);
  location.hash = `capture/${id}`;
  const panel = $("capture-items");
  panel.replaceChildren();
  for (const item of capture.items || []) {
    const section = node("section");
    section.append(node("h2", item.title || item.id));
    const seen = new Set();
    for (const pack of item.packages || []) {
      section.append(node("h3", pack.title));
      for (const wrapped of pack.records || []) {
        const data = wrapped.data || wrapped;
        if (seen.has(data.id)) continue;
        seen.add(data.id);
        const card = node("details", undefined, "record");
        card.append(node("summary", `${data.id}: ${wrapped.__type__ || "Record"}`));
        if (data.content) card.append(node("div", data.content, "message-body"));
        card.append(node("pre", JSON.stringify(wrapped, null, 2)));
        section.append(card);
      }
    }
    if (!(item.packages || []).length) {
      const details = node("details");
      details.append(node("summary", "All captured fields"), node("pre", JSON.stringify(item, null, 2)));
      section.append(details);
    }
    panel.append(section);
  }
  const feedback = await api(`/api/captures/${id}/feedback`);
  $("capture-notes").value = feedback.review?.notes || "";
}
action("save-capture-review", async () => {
  await api(`/api/captures/${selectedCapture}/feedback`, {notes: $("capture-notes").value});
});

async function followRecord(id) {
  let selected = document.getElementById(`record-${id}`);
  if (!selected && recordCheckpoint) {
    if (!packages.some(row => (row.data || row).id === id)) {
      const record = await api(`/api/runs/${selectedRun}/record?checkpoint=${encodeURIComponent(recordCheckpoint)}&id=${id}`);
      record.links = await api("/api/record-links", {record: record.data});
      packages.push(record);
    }
    $("record-filter").value = "#" + id;
    renderRecords();
    selected = document.getElementById(`record-${id}`);
  }
  if (!selected) throw new Error(`Record ${id} is outside this captured collection.`);
  selected.open = true;
  selected.scrollIntoView({behavior: "smooth", block: "center"});
}
function renderCycles(display, target) {
  for (const cycle of display.cycles || []) {
    const group = node("details");
    group.open = true;
    group.append(node("summary", cycle.title));
    for (const section of cycle.sections) {
      group.append(node("h3", section.title));
      if (section.note) group.append(node("p", section.note, "muted"));
      for (const row of section.rows || []) {
        const card = display.cognition.records[String(row.record_id ?? row.id)];
        const details = node("details", undefined, "record");
        details.append(node("summary", row.label || card?.role || (row.text || "Recorded state").slice(0,140)));
        details.append(node("div", card?.text || row.text || "", "message-body"));
        details.append(node("pre", JSON.stringify(card || row, null, 2)));
        group.append(details);
      }
    }
    target.prepend(group);
  }
}
