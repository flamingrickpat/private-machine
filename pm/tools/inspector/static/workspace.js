import { api, make, link, stamp, count, pretty } from "./investigation-ui.js";
import { renderInvestigation } from "./investigations.js";
import { installAssistant } from "./assistant.js";
import { renderChat } from "./chat.js";
import { renderSavedReviews } from "./reality-check.js";
import { installKnoxelInspector } from "./knoxel-inspector.js";
import { renderMemoryDetail } from "./memory-details.js";

const root = document.querySelector("#page");
installKnoxelInspector();
const loader = document.querySelector("#load-line");
if (new URLSearchParams(location.search).get("embedded") === "1") {
  document.querySelector(".workspace-header").hidden = true;
}
const get = (path, params, signal) => api("api/" + path, params, signal);
let navigation;

function box(cls, ...children) {
  const node = make("div", null, cls);
  node.append(...children);
  return node;
}

function metric(label, number, tab) {
  const node = link("", tab, {});
  node.className = "metric";
  node.append(make("b", count(number)), make("span", label));
  return node;
}

async function overview(signal) {
  const [summary, operation] = await Promise.all([
    get("overview", {}, signal),
    get("optimization/status", {}, signal),
  ]);
  const home = await get("home", {}, signal);
  document.querySelector("#ghost-name").textContent = summary.name;
  const name = box("overview-heading", make("h1", summary.name), make("span", home.home, "home-path"));
  const metrics = box(
    "metrics",
    metric("Stored records", summary.records, "records"),
    metric("Stored cycles", summary.cycles, "profiler"),
    metric("Compiled prompts", summary.builds, "agents"),
    metric("Optimization runs", summary.studies, "optimization"),
  );
  const action = box("sheet"),
    recent = box("sheet");
  const limits = make("details", null, "study-limits"),
    fields = box("study-fields");
  limits.append(make("summary", "Replay settings"), fields);
  function numberField(label, value, max, step) {
    const field = make("input");
    field.type = "number";
    field.required = true;
    field.min = String(step);
    field.max = String(max);
    field.step = String(step);
    field.value = String(value);
    const container = make("label", label);
    container.append(field);
    fields.append(container);
    return field;
  }
  const mode = make("select");
  for (const [key, title] of [["personal", "Personal - later decision windows"], ["research", "Research - complete scenes, export only"]]) {
    const option = make("option", title);
    option.value = key;
    mode.append(option);
  }
  const scope = make("label", "Optimization mode");
  scope.append(mode);
  fields.append(scope);
  const depth = make("select");
  for (const [key, title] of [["fast", "Fast – skip downstream checks"], ["balanced", "Balanced – check finalists"], ["deep", "Deep – check every candidate"]]) {
    const option = make("option", title);
    option.value = key;
    depth.append(option);
  }
  depth.value = "balanced";
  const level = make("label", "Evaluation depth");
  level.append(depth);
  fields.append(level);
  const cases = numberField("Sampled decisions", 24, 1000000, 1),
    rounds = numberField("Rounds", 1, 20, 1),
    minutes = numberField("Time limit (minutes)", 30, 1440, 0.1);
  depth.onchange = () => {
    cases.value = depth.value === "deep" ? "80" : "24";
    rounds.value = depth.value === "deep" ? "3" : "1";
  };
  limits.append(
    make(
      "p",
      "Personal tunes this companion. Research compares repository defaults and needs a simulation archive with scene boundaries for confirmation. Fast skips evidence investigation and order checks. Deep repeats comparisons and checks downstream results for every candidate, increasing time and cost.",
      "muted",
    ),
  );
  let poll;
  const draw = (state) => {
    clearTimeout(poll);
    action.replaceChildren(
      make("h2", "Input triage"),
      make(
        "p",
        state.captures === 1
          ? "1 committed assessment is available for replay."
          : count(state.captures) + " committed assessments are available for replay.",
      ),
    );
    const status = make("p", state.start_blocked_reason || state.message, "muted");
    const tools = box("toolbar");
    if (state.state === "running") {
      const progress = make("progress");
      progress.max = state.total || 1;
      progress.value = state.completed;
      action.append(progress, make("span", state.completed + " / " + state.total + " samples"));
    }
    const button = make(
      "button",
      state.state === "running" ? "Cancel optimization" : "Optimize input triage",
      "primary",
    );
    button.disabled =
      !state.configured ||
      !state.captures ||
      (state.state !== "running" && Boolean(state.start_blocked_reason));
    button.onclick = async () => {
      const cancel = state.state === "running";
      if (!cancel) {
        const invalid = [cases, rounds, minutes].find((field) => !field.validity.valid);
        if (invalid) {
          limits.open = true;
          invalid.reportValidity();
          return;
        }
      }
      button.disabled = true;
      clearTimeout(poll);
      button.textContent = cancel ? "Cancelling…" : "Starting optimization…";
      try {
        const result = await api(
          "api/optimization/" + (cancel ? "cancel" : "start"),
          {},
          signal,
          cancel
            ? { run_id: state.run_id }
            : {
                mode: mode.value,
                evaluation: depth.value,
                max_cases: cases.valueAsNumber,
                rounds: rounds.valueAsNumber,
                max_minutes: minutes.valueAsNumber,
              },
        );
        draw(result);
      } catch (error) {
        if (error.name !== "AbortError") {
          status.textContent = error.message;
          button.disabled = false;
          button.textContent = cancel ? "Cancel optimization" : "Optimize input triage";
        }
      }
    };
    tools.append(button);
    if (state.run_id)
      tools.append(link("Inspect run →", "optimization", { study: state.run_id, agent: "input_triage" }));
    action.append(tools, status);
    if (state.state !== "running" && state.configured && state.captures) action.append(limits);
    if (state.state === "running") {
      poll = setTimeout(async () => {
        try {
          draw(await get("optimization/status", {}, signal));
        } catch (error) {
          if (!signal.aborted) status.textContent = error.message;
        }
      }, 1800);
    }
  };
  signal.addEventListener("abort", () => clearTimeout(poll), { once: true });
  draw(operation);
  recent.append(make("h2", "Recent prompt activity"));
  if (!summary.recent.length)
    recent.append(
      make(
        "p",
        "A triage capture or optimization attempt will appear here after the ghost handles input.",
        "muted",
      ),
    );
  for (const event of summary.recent.slice(0, 5)) {
    const isStudy = event.category === "study";
    const a = link(
      "",
      isStudy ? "optimization" : "agents",
      isStudy ? { study: event.key } : { agent: event.agent, build: event.key },
    );
    a.className = "list-row";
    a.append(
      make("strong", isStudy ? "Optimization" : pretty(event.agent)),
      document.createTextNode(" · " + stamp(event.at)),
      make("small", event.description),
    );
    recent.append(a);
  }
  const more = box(
    "toolbar",
    link("Saved reviews", "reviews", {}),
    link("Cycle details", "cycles", {}),
    link("Prompt templates", "prompts", {}),
    link("Model request archive", "requests", {}),
    link("Inspector errors", "errors", {}),
  );
  root.replaceChildren(box("home-overview", name, metrics, box("overview-grid", action, recent), more));
}

async function listing(section, params, signal) {
  const clusters = section === "clusters";
  const columns = clusters
    ? [
        ["record_id", "Cluster"],
        ["cluster_type", "Type"],
        ["level", "Level"],
        ["events", "Events"],
        ["clusters", "Children"],
        ["preview", "Summary"],
      ]
    : [
        ["record_id", "Record"],
        ["kind", "Kind"],
        ["subtype", "Subtype"],
        ["tick_id", "Cycle"],
        ["timestamp", "Created"],
        ["preview", "Content"],
      ];
  const search = make("input");
  search.type = "search";
  search.placeholder = clusters ? "Find a cluster or summary" : "Find content, speaker or record ID";
  search.ariaLabel = search.placeholder;
  search.value = params.get("text") || "";
  const tools = box("toolbar", search),
    body = make("tbody"),
    head = make("tr"),
    table = make("table"),
    foot = box("toolbar");
  const counter = make("span", "", "muted"),
    tableArea = box("table-wrap", table);
  const title = clusters ? "Clusters" : "Records";
  root.replaceChildren(box("heading-row", make("h1", title), counter), tools, tableArea, foot);
  if (!clusters) {
    const tree = (await get("tree", {}, signal)).tree;
    const kind = make("select"),
      subtype = make("select");
    kind.ariaLabel = "Record kind";
    subtype.ariaLabel = "Record subtype";
    kind.add(new Option("All kinds", ""));
    tree.forEach((row) => kind.add(new Option(row.kind, row.kind)));
    kind.value = params.get("kind") || "";
    subtype.add(new Option("All subtypes", ""));
    [
      ...new Set(
        tree
          .filter((row) => !kind.value || row.kind === kind.value)
          .flatMap((row) => row.subtypes.map((s) => s.subtype)),
      ),
    ]
      .filter((s) => s !== "-")
      .sort()
      .forEach((s) => subtype.add(new Option(s, s)));
    subtype.value = params.get("subtype") || "";
    kind.onchange = () => go({ kind: kind.value, subtype: "", offset: 0 });
    subtype.onchange = () => go({ subtype: subtype.value, offset: 0 });
    tools.append(kind, subtype);
  }
  const offset = Number(params.get("offset") || 0),
    limit = 60;
  const sorted = params.get("sort") || (clusters ? "level" : "record_id"),
    dir = params.get("dir") || "desc";
  function go(changes) {
    const next = new URLSearchParams(params);
    for (const [k, v] of Object.entries(changes)) next.set(k, v);
    location.hash = "#/" + section + "?" + next;
  }
  const searchForm = make("form");
  tools.before(searchForm);
  searchForm.append(tools);
  const submit = make("button", "Search");
  tools.append(submit);
  searchForm.onsubmit = (event) => {
    event.preventDefault();
    go({ text: search.value.trim(), offset: 0 });
  };
  const data = await get(section, { ...Object.fromEntries(params), limit, offset }, signal);
  counter.textContent = count(data.total) + " matching";
  for (const [key, label] of columns) {
    const th = make("th"),
      button = make("button", label + (key === sorted ? (dir === "desc" ? " ↓" : " ↑") : ""));
    button.onclick = () =>
      go({ sort: key, dir: key === sorted && dir === "asc" ? "desc" : "asc", offset: 0 });
    if (sorted === key) th.setAttribute("aria-sort", dir === "asc" ? "ascending" : "descending");
    th.append(button);
    head.append(th);
  }
  const thead = make("thead");
  thead.append(head);
  table.append(thead, body);
  for (const item of data.items) {
    const tr = make("tr");
    for (const [key] of columns) {
      const value = item[key],
        td = make("td");
      if (key === "record_id") {
        td.append(link("#" + value, "record/" + value, {}));
        if (clusters) td.append(" · ", link("Members", "cluster/" + value, {}));
      }
      else if (key === "tick_id") td.append(link(String(value), "profiler", { tick: value }));
      else
        td.textContent = Array.isArray(value)
          ? count(value.length)
          : key === "timestamp"
            ? stamp(value)
            : value;
      tr.append(td);
    }
    body.append(tr);
  }
  if (!data.total) tableArea.append(make("p", "No matches. Change the search or filters.", "empty"));
  for (const [label, next] of [
    ["Previous", offset - limit],
    ["Next", offset + limit],
  ]) {
    const b = make("button", label);
    b.disabled = next < 0 || next >= data.total;
    b.onclick = () => go({ offset: next });
    foot.append(b);
  }
  foot.append(
    make(
      "span",
      data.total
        ? offset + 1 + "–" + Math.min(offset + limit, data.total) + " of " + count(data.total)
        : "0 results",
      "muted",
    ),
  );
}

function splitters(container) {
  for (const split of container.querySelectorAll(".split-view")) {
    if (split.dataset.resizeReady) continue;
    const panes = [...split.children].filter((x) => x.classList.contains("pane"));
    if (panes.length < 2) continue;
    split.dataset.resizeReady = "1";
    split.classList.add("work-split");
    const handles = [];
    function place() {
      handles.forEach((h, i) => (h.style.left = panes[i].offsetLeft + panes[i].offsetWidth + "px"));
    }
    for (let i = 0; i < panes.length - 1; i++) {
      const handle = make("div", null, "split-handle");
      handle.tabIndex = 0;
      handle.setAttribute("role", "separator");
      handle.setAttribute("aria-orientation", "vertical");
      handle.ariaLabel = "Resize adjacent panes";
      function move(delta) {
        const widths = panes.map((p) => p.offsetWidth),
          sum = widths[i] + widths[i + 1];
        widths[i] = Math.max(120, Math.min(sum - 160, widths[i] + delta));
        widths[i + 1] = sum - widths[i];
        split.style.gridTemplateColumns = widths.map((w) => "minmax(0," + w + "fr)").join(" ");
        place();
      }
      handle.onpointerdown = (e) => {
        e.preventDefault();
        handle.setPointerCapture(e.pointerId);
        let x = e.clientX;
        handle.onpointermove = (event) => {
          move(event.clientX - x);
          x = event.clientX;
        };
      };
      handle.onlostpointercapture = () => {
        handle.onpointermove = null;
      };
      handle.onkeydown = (e) => {
        if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
          e.preventDefault();
          move(e.key === "ArrowLeft" ? -18 : 18);
        }
      };
      split.append(handle);
      handles.push(handle);
    }
    const observer = new ResizeObserver(place);
    panes.forEach((p) => observer.observe(p));
    navigation.signal.addEventListener("abort", () => observer.disconnect(), { once: true });
    place();
  }
}

async function navigate() {
  navigation?.abort();
  navigation = new AbortController();
  const { signal } = navigation;
  const [path, qs] = location.hash.replace(/^#\/?/, "").split("?"),
    name = path.split("/")[0],
    params = new URLSearchParams(qs);
  const tab =
    {
      cycle: "profiler",
      cycles: "profiler",
      record: "records",
      types: "records",
      cluster: "clusters",
      requests: "agents",
      prompts: "agents",
      reviews: "",
    }[name] ?? name;
  document.querySelectorAll("#tabs a").forEach((a) => {
    if (a.hash === "#/" + tab) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  document.querySelector("#crumbs").replaceChildren();
  root.classList.toggle("full", ["agents", "optimization", "profiler", "relations", "flow", "chat"].includes(name));
  root.replaceChildren(make("p", "Loading " + (name || "ghost") + "…", "empty"));
  loader.hidden = false;
  try {
    if (!name) await overview(signal);
    else if (name === "reviews") await renderSavedReviews(root, params, signal);
    else if (name === "chat") await renderChat(root, params, signal);
    else if (name === "profiler") {
      const { renderProfiler } = await import("./profiler.js");
      await renderProfiler(root, params, signal);
    }
    else if (name === "relations" || name === "flow") {
      const { renderGraph } = await import("./graph.js");
      if (!signal.aborted) renderGraph(root, name, params, signal);
    } else if (name === "agents" || name === "optimization")
      await renderInvestigation(root, name, params, signal);
    else if (name === "clusters" || name === "records") await listing(name, params, signal);
    else renderMemoryDetail(signal);
    if (!signal.aborted) splitters(root);
  } catch (error) {
    if (!signal.aborted)
      root.replaceChildren(make("h1", "Could not open this view"), make("p", error.message, "empty"));
  } finally {
    if (!signal.aborted) loader.hidden = true;
  }
}
window.addEventListener("hashchange", navigate);
get("home", {}).then((home) => {
  installAssistant(home);
  document.querySelector("#readonly").hidden = home.configured;
  document.querySelector("#meta").textContent =
    "ghost.db · " + count(Math.round(home.database_bytes / 1048576)) + " MiB";
  document.querySelector("#ghost-name").textContent = home.companion_name;
});
navigate();
