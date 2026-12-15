import {
  api,
  make,
  link,
  route,
  pane,
  chooser,
  pretty,
  count,
  stamp,
  fold,
  textBlock,
  message,
} from "./investigation-ui.js";
import { promptReader } from "./prompt-reader.js";
import { renderStudy } from "./study-graph.js";
import { realityCheckButton } from "./reality-check.js";

const by = (a, b) => String(a ?? "").localeCompare(String(b ?? ""), undefined, { numeric: true });
const runName = (row) =>
  row.ghost_run
    ? "Triage optimization"
    : row.run_id.startsWith("playground-")
      ? "Playground experiments"
      : pretty(row.run_id);

export async function renderInvestigation(root, section, params, signal) {
  const split = make("div", null, "split-view inv-split");
  root.replaceChildren(split);
  if (section === "optimization") {
    const runsPane = pane(split, "Optimization runs"),
      agentPane = pane(split, "Agent"),
      view = pane(split, "Evolution");
    const runs = await api("api/studio", { op: "study_index" }, signal);
    if (signal.aborted) return;
    const wanted = params.get("agent");
    const selected = params.has("study")
      ? runs.find((r) => r.run_id === params.get("study"))
      : runs.find((r) => (!wanted || r.agents.includes(wanted)) && !r.run_id.startsWith("playground-")) ||
        runs.find((r) => !wanted || r.agents.includes(wanted));
    chooser(runsPane, runs, {
      signal,
      noun: "runs",
      empty: "No optimization runs have been recorded for this ghost.",
      sorts: [
        ["new", "Most recent"],
        ["old", "Oldest"],
        ["name", "Name"],
      ],
      title: runName,
      subtitle: (r) => stamp(r.updated) + " · " + count(r.events) + " events",
      active: (r) => r === selected,
      search: (r) => runName(r) + " " + r.run_id + " " + r.agents.join(" "),
      compare: (a, b, s) =>
        s === "name"
          ? by(a.run_id, b.run_id)
          : s === "old"
            ? by(a.updated, b.updated)
            : by(b.updated, a.updated),
      href: (r) =>
        route("optimization", { study: r.run_id, agent: r.agents.includes(wanted) ? wanted : r.agents[0] }),
    });
    if (!selected) {
      view.append(
        make(
          "p",
          params.has("study")
            ? "This run is absent from the open ghost."
            : "Start a triage optimization from Overview after this ghost captures model calls.",
          "inv-note",
        ),
        link("Open overview", "", {}),
      );
      return;
    }
    const agent = selected.agents.includes(wanted) ? wanted : selected.agents[0];
    chooser(agentPane, selected.agents, {
      signal,
      noun: "agents",
      empty: "No agent identity has been recorded yet.",
      sorts: [
        ["az", "Name A–Z"],
        ["za", "Name Z–A"],
      ],
      title: pretty,
      subtitle: () => "",
      active: (a) => a === agent,
      search: (a) => a,
      compare: (a, b, s) => (s === "za" ? by(b, a) : by(a, b)),
      href: (a) => route("optimization", { study: selected.run_id, agent: a }),
    });
    if (agent) {
      view.firstChild.remove();
      await renderStudy(view, selected, agent, params, signal);
    }
    return;
  }
  const agentsPane = pane(split, "Agents"),
    callsPane = pane(split, "Call instances"),
    view = pane(split, "Compiled prompt");
  const agents = await api("api/agents", {}, signal);
  if (signal.aborted) return;
  const active = params.get("agent") || agents.find((a) => a.optimizable)?.name || agents[0]?.name;
  if (!active) return;
  const [calls, failures] = await Promise.all([
    api("api/calls", { agent: active, focus: params.get("call") || "" }, signal),
    api("api/studio", { op: "agent_failures", key: active }, signal),
  ]);
  if (signal.aborted) return;
  const wanted = params.get("build"),
    call = params.get("call");
  const requested = calls.find((c) => (wanted && c.build === wanted) || (call && c.id === call));
  const optimizerAgent = (name) => name.startsWith("input_triage.optimizer.");
  const includeOptimization = params.get("optimization") === "1" || requested?.optimization || optimizerAgent(active);
  const scope = includeOptimization ? "1" : undefined;
  const checkbox = make("input");
  checkbox.type = "checkbox";
  checkbox.checked = Boolean(includeOptimization);
  const label = make("label", null, "inv-optimization-filter");
  label.append(checkbox, " Show optimization prompts");
  label.title = "Include isolated prompt comparisons, their repairs, and optimizer agents.";
  agentsPane.append(label);
  checkbox.onchange = () => {
    const next = new URLSearchParams(params);
    if (checkbox.checked) next.set("optimization", "1");
    else {
      next.delete("optimization");
      if (optimizerAgent(active) || requested?.optimization) {
        next.set("agent", optimizerAgent(active) ? "input_triage" : active);
        for (const key of ["call", "build", "against", "observation", "mark", "candidate", "failure"]) next.delete(key);
      }
    }
    location.hash = "#/agents?" + next;
  };
  const visibleAgents = agents.filter((a) => includeOptimization || !optimizerAgent(a.name));
  const visibleCalls = calls.filter((c) => includeOptimization || !c.optimization);
  const callCount = (a) => a.calls - (includeOptimization ? 0 : (a.optimization_calls ?? 0));
  chooser(agentsPane, visibleAgents, {
    signal,
    noun: "agents",
    empty: "This home has no registered agents or archived calls.",
    sorts: [
      ["name", "Name A–Z"],
      ["count", "Most calls"],
      ["desc", "Name Z–A"],
    ],
    group: (a) => a.group,
    title: (a) => pretty(a.name),
    subtitle: (a) => count(callCount(a)) + " calls" + (a.optimizable ? " · optimization available" : ""),
    active: (a) => a.name === active,
    search: (a) => a.name + " " + a.group,
    compare: (a, b, s) =>
      s === "count" ? callCount(b) - callCount(a) : s === "desc" ? by(b.name, a.name) : by(a.name, b.name),
    href: (a) => route("agents", { agent: a.name, optimization: scope }),
  });
  const selected = wanted
    ? calls.find((c) => c.build === wanted)
    : call
      ? calls.find((c) => c.id === call)
      : visibleCalls[0];
  chooser(callsPane, visibleCalls, {
    signal,
    noun: "calls",
    empty: "No call instances were captured for " + pretty(active) + ".",
    sorts: [
      ["new", "Newest first"],
      ["old", "Oldest first"],
      ["duration", "Longest first"],
      ["status", "Status"],
    ],
    title: (c) => c.preview || c.invocation || "Model call",
    subtitle: (c) =>
      [stamp(c.started_at), c.optimization ? "Optimization" : null, c.status, c.seconds == null ? null : Number(c.seconds).toFixed(1) + " s"]
        .filter(Boolean)
        .join(" · "),
    active: (c) => c === selected,
    search: (c) => [c.preview, c.invocation, c.model, c.status, c.id, c.build].join(" "),
    compare: (a, b, s) =>
      s === "old"
        ? by(a.started_at, b.started_at)
        : s === "duration"
          ? (b.seconds ?? -1) - (a.seconds ?? -1)
          : s === "status"
            ? by(a.status, b.status)
            : by(b.started_at, a.started_at),
    href: (c) => route("agents", { agent: active, call: c.id, build: c.build, optimization: scope }),
  });
  if (calls.some((c) => c.build))
    callsPane.firstChild.after(make("p", "Accepted means the response to that call passed validation.", "inv-note"));
  if (failures.length) {
    const menu = make("div");
    chooser(menu, failures, {
      signal,
      noun: "failures",
      empty: "No build failures.",
      sorts: [
        ["new", "Newest first"],
        ["old", "Oldest first"],
      ],
      title: (f) => f.diagnostic,
      subtitle: (f) => stamp(f.created_utc),
      active: (f) => f.id === params.get("failure"),
      search: (f) => f.diagnostic,
      compare: (a, b, s) =>
        s === "old" ? by(a.created_utc, b.created_utc) : by(b.created_utc, a.created_utc),
      href: (f) => route("agents", { agent: active, failure: f.id, optimization: scope }),
    });
    callsPane.append(fold("Build failures (" + failures.length + ")", menu, params.has("failure")));
  }
  if (params.has("failure")) {
    const data = await api("api/studio", { op: "failure", key: params.get("failure") }, signal);
    view.replaceChildren(
      make("h2", "Failed build", "panel-heading"),
      make("p", data.diagnostic, "inv-error"),
      make("p", stamp(data.created_utc), "inv-note"),
      fold("Compiler plan", textBlock(data.plan)),
      fold("Captured input", textBlock(data.snapshot)),
      fold("Prepared evidence", textBlock(data.prepared)),
    );
    return;
  }
  if (wanted || selected?.build) {
    await promptReader(view, wanted || selected.build, params, signal);
    return;
  }
  const receipt = call || selected?.id;
  if (!receipt) {
    message("Select a call with captured evidence to inspect its messages.", view);
    return;
  }
  // The profiler can address a transport receipt independently of the compiler's call list.
  const body = await api("api/call", { id: receipt }, signal);
  view.replaceChildren(make("h2", "Model call", "panel-heading"));
  view.append(realityCheckButton("call", receipt, pretty(active) + " · call " + receipt.slice(0, 12)));
  if (selected)
    view.append(
      make("p", [selected.model, stamp(selected.started_at)].filter(Boolean).join(" · "), "inv-note"),
    );
  let wire = body.request;
  if (typeof wire === "string") {
    try {
      wire = JSON.parse(wire);
    } catch {
      /* legacy request text */
    }
  }
  for (const [i, msg] of (wire?.messages || []).entries()) {
    const section = make("section", null, "inv-call-message");
    section.append(make("h3", i + 1 + " · " + msg.role), textBlock(msg.content));
    view.append(section);
  }
  view.append(
    fold("Request", textBlock(wire)),
    fold("Completion", textBlock(body.completion), true),
    fold("Call ID", textBlock(receipt)),
  );
}
