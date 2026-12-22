// Drill down from a timeline interval to its recorded evidence without moving the timeline.
import { api, count, fold, link, make, pretty } from "./investigation-ui.js";
import { duration } from "./cognition-timeline.js";

function properties(entries) {
  const dl = make("dl", null, "pr-properties");
  for (const [label, value] of entries) {
    if (value !== null && value !== undefined && value !== "")
      dl.append(make("dt", label), make("dd", String(value)));
  }
  return dl;
}

function recordLinks(label, ids, records, total) {
  const group = make("section", null, "pr-records");
  if (!ids?.length) return group;
  group.append(make("h3", label + " · " + count(total ?? ids.length)));
  const remaining = make("div");
  for (const id of ids) {
    const record = records.get(id);
    const type =
      record &&
      [record.kind, record.subtype !== "NoSubtype" && record.subtype, record.feature_subtype]
        .filter(Boolean)
        .map(pretty)
        .join(" · ");
    const text =
      "#" + id + (record ? " · " + type + (record.label !== record.kind ? " · " + record.label : "") : "");
    const anchor = link(text, "record/" + id, {});
    anchor.title = text;
    if (group.childElementCount < 3) group.append(anchor);
    else remaining.append(anchor);
  }
  if (remaining.childElementCount)
    group.append(fold("Show " + remaining.childElementCount + " more", remaining));
  return group;
}

function modelExcerpts(span) {
  const section = make("section", null, "pr-excerpts");
  if (span.kind !== "model") return section;
  if (span.constraint) {
    const limit = make("p", span.constraint, "pr-constraint");
    limit.prepend(make("strong", "Prompt rule  "));
    section.append(limit);
  }
  for (const [label, text, source] of [
    ["Input", span.input_preview, span.input_basis],
    [
      "Output",
      span.output_preview,
      span.operation_key === "action_selection" ? "Proposed actions" : "Model response",
    ],
  ]) {
    const item = make("div");
    const heading = make("h3", label);
    if (source) heading.append(make("small", source));
    const excerpt = make("p", text || "No text excerpt recorded.");
    item.append(heading, excerpt);
    section.append(item);
  }
  const toggle = make("button", "Expand excerpts");
  toggle.setAttribute("aria-expanded", "false");
  toggle.onclick = () => {
    const expanded = section.classList.toggle("expanded");
    toggle.textContent = expanded ? "Collapse excerpts" : "Expand excerpts";
    toggle.setAttribute("aria-expanded", String(expanded));
  };
  if (span.input_preview.length > 100 || span.output_preview.length > 100) section.append(toggle);
  return section;
}

export class SpanInspector {
  constructor(shell, signal) {
    this.shell = shell;
    this.signal = signal;
    this.detail = make("section", null, "pr-evidence-body");
    this.tree = make("section", null, "pr-tree");
    const head = make("div", null, "pr-tree-head");
    this.search = make("input");
    this.search.type = "search";
    this.search.placeholder = "Find a step or agent";
    this.search.ariaLabel = this.search.placeholder;
    this.search.oninput = () => this.drawTree();
    this.branches = make("div", null, "pr-branches");
    head.append(make("h2", "Execution tree"), this.search);
    this.tree.append(head, this.branches);
  }

  setSpans(spans) {
    this.spans = spans;
    this.byId = new Map(spans.map((s) => [s.id, s]));
    this.children = new Map();
    this.roots = [];
    for (const s of spans) {
      if (!this.byId.has(s.parent_id)) {
        this.roots.push(s);
        continue;
      }
      if (!this.children.has(s.parent_id)) this.children.set(s.parent_id, []);
      this.children.get(s.parent_id).push(s);
    }
    this.current = "";
    this.drawTree();
  }

  drawTree() {
    this.branches.replaceChildren();
    this.treeButtons = new Map();
    const normalize = (value) =>
      value
        .toLowerCase()
        .replace(/[_\s-]+/g, " ")
        .trim();
    const query = normalize(this.search.value);
    if (query) {
      const matches = this.spans.filter((s) =>
        normalize(
          [s.operation, s.label, s.operation_key, s.agent, s.kind, s.lane, s.tick, s.validation].join(" "),
        ).includes(query),
      );
      for (const span of matches) this.branches.append(this.treeButton(span));
      if (!matches.length) this.branches.append(make("p", "No steps match this search.", "pr-empty"));
    } else {
      for (const span of this.roots) this.branches.append(this.treeBranch(span));
      if (!this.spans.length) this.branches.append(make("p", "Recorded steps appear here.", "pr-empty"));
    }
    this.markTree();
  }

  treeBranch(span) {
    const children = this.children.get(span.id);
    if (!children?.length) return this.treeButton(span);
    const group = make("div", null, "pr-tree-group");
    const top = make("div", null, "pr-tree-line");
    const disclosure = make("button", null, "pr-expander");
    disclosure.ariaLabel = "Expand or collapse " + (span.label || pretty(span.operation));
    disclosure.setAttribute("aria-expanded", "false");
    const body = make("div", null, "pr-tree-children");
    body.hidden = true;
    disclosure.onclick = () => {
      body.hidden = !body.hidden;
      disclosure.setAttribute("aria-expanded", String(!body.hidden));
    };
    for (const child of children) body.append(this.treeBranch(child));
    top.append(disclosure, this.treeButton(span));
    group.append(top, body);
    return group;
  }

  treeButton(span) {
    const button = make("button", null, "pr-tree-button");
    button.append(make("span", span.label || pretty(span.operation)), make("small", duration(span.seconds)));
    button.title = (span.label || pretty(span.operation)) + " · " + pretty(span.kind);
    button.dataset.validation = span.validation;
    button.dataset.span = span.id;
    if (span.validation === "rejected") button.firstChild.prepend("Rejected · ");
    button.onclick = () => {
      this.shell.timeline.focusOn(span.id);
      this.showSpan(span, true);
    };
    this.treeButtons.set(span.id, button);
    return button;
  }

  markTree() {
    const button = this.treeButtons.get(this.current);
    if (!button) return;
    button.setAttribute("aria-current", "true");
    let node = button.closest(".pr-tree-children");
    while (node) {
      node.hidden = false;
      node.previousElementSibling.querySelector(".pr-expander").setAttribute("aria-expanded", "true");
      node = node.parentElement.closest(".pr-tree-children");
    }
    const children = button.closest(".pr-tree-line")?.nextElementSibling;
    if (children) {
      children.hidden = false;
      children.previousElementSibling.querySelector(".pr-expander").setAttribute("aria-expanded", "true");
    }
    button.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  select(id, reveal) {
    this.request?.abort();
    this.treeButtons.get(this.current)?.removeAttribute("aria-current");
    this.current = id;
    this.shell.selectSpan(id);
    this.shell.timeline.mark(id);
    if (reveal) this.shell.showPane("evidence");
    this.markTree();
    this.detail.scrollTop = 0;
  }

  showCycle(cycle, reveal) {
    this.select("", reveal);
    if (!cycle) {
      this.detail.replaceChildren(
        make("h2", "Span details"),
        make("p", "Select a bar or an execution step to inspect its evidence.", "pr-empty"),
      );
      return;
    }
    this.detail.replaceChildren(
      make("h2", "Cycle " + cycle.tick),
      link("View cycle flow", "flow", { tick: cycle.tick }),
      make("p", cycle.summary || "No summary was recorded for this cycle."),
      properties([
        ["Slot", pretty(cycle.slot)],
        ["Story time", cycle.at && new Date(cycle.at).toLocaleString()],
        ["Owned spans", cycle.span_count],
      ]),
    );
    if (cycle.slot !== "operation")
      this.detail.append(link("Open cycle evidence", "cycle/" + cycle.tick, {}));
    if (cycle.codelets.length) {
      const runs = make("div", null, "pr-records");
      for (const run of cycle.codelets)
        runs.append(make("p", run.codelet + " · wave " + run.wave + " · " + run.status));
      this.detail.append(fold("Codelet activations · " + cycle.codelets.length, runs));
    }
  }

  async showSpan(span, reveal) {
    this.select(span.id, reveal);
    this.request = new AbortController();
    const signal = AbortSignal.any([this.request.signal, this.signal]);
    const title = make("h2", span.label || pretty(span.operation));
    const owner = make(
      "p",
      [pretty(span.agent), pretty(span.kind), duration(span.seconds), span.validation || span.outcome]
        .filter(Boolean)
        .join(" · "),
      "pr-owner",
    );
    if (span.tick != null) owner.append(" · ", link("#" + span.tick, "cycle/" + span.tick, {}));
    if (span.validation === "rejected") owner.classList.add("pr-warning");
    const facts = properties([
      ["Duration", duration(span.seconds)],
      ["Status", span.outcome],
      ["Lane", span.lane],
      [
        "Start",
        new Date(span.started).toLocaleString(undefined, {
          hour12: false,
          fractionalSecondDigits: 3,
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        }),
      ],
    ]);
    const actions = make("div", null, "pr-detail-links");
    const flow = make("a", "Focus in cycle flow", "pr-flow-link");
    flow.href = this.shell.flowRoute(span);
    actions.append(flow);
    if (span.call)
      actions.append(link("Inspect model call", "agents", { agent: span.agent, call: span.call }));
    if (span.build)
      actions.append(link("Inspect compiled prompt", "agents", { agent: span.agent, build: span.build }));
    if (!span.call && !span.build && span.agent)
      actions.append(link("Inspect " + pretty(span.agent), "agents", { agent: span.agent }));
    if (span.agent === "input_triage")
      actions.append(link("Triage optimization", "optimization", { agent: "input_triage" }));
    const extra = make("div", "Loading recorded evidence…", "pr-detail-extra");
    this.detail.replaceChildren(title, owner, actions);
    if (span.operation_basis.startsWith("Inferred") || span.operation_basis.includes("inferred"))
      this.detail.append(make("small", span.operation_basis, "pr-inference"));
    this.detail.append(modelExcerpts(span), extra);
    try {
      const d = await api("api/profile/span", { id: span.id }, signal);
      if (signal.aborted) return;
      const records = new Map(d.records.map((r) => [r.id, r]));
      const topics = d.input_topics.length ? d.input_topics.join(", ") : "";
      const refs = make("div");
      refs.append(
        recordLinks("Outputs", d.output_ids, records, d.output_total),
        recordLinks(
          span.kind === "model" ? "Compiler inputs" : "Inputs",
          d.input_ids,
          records,
          d.input_total,
        ),
        recordLinks("Retrieved memory", d.retrieved_ids, records, d.retrieved_total),
      );
      extra.replaceChildren(
        properties([
          ["Input topics", topics],
          ["Model", d.model],
          [
            "Tokens",
            d.prompt_tokens != null && d.completion_tokens != null
              ? count(d.prompt_tokens) + " in · " + count(d.completion_tokens) + " out"
              : "",
          ],
          ["Prompt tokens", d.completion_tokens == null ? d.prompt_tokens : null],
          ["Output tokens", d.prompt_tokens == null ? d.completion_tokens : null],
          ["Diagnostic", d.diagnostic],
        ]),
        refs,
      );
      let offset = d.record_limit;
      const total = Math.max(d.input_total, d.output_total, d.retrieved_total);
      if (offset < total) {
        const more = make("button", "Load more record references");
        more.onclick = async () => {
          more.disabled = true;
          try {
            const page = await api("api/profile/span", { id: span.id, record_offset: offset }, signal);
            if (signal.aborted) return;
            const records = new Map(page.records.map((r) => [r.id, r]));
            refs.append(
              recordLinks("More inputs", page.input_ids, records),
              recordLinks("More outputs", page.output_ids, records),
              recordLinks("More retrieved memory", page.retrieved_ids, records),
            );
            offset += page.record_limit;
            if (offset >= total) more.remove();
          } catch (error) {
            if (!signal.aborted) more.textContent = "Retry loading references · " + error.message;
          } finally {
            more.disabled = false;
          }
        };
        extra.append(more);
      }
      const metadata = properties([
        ["Operation", span.operation_basis],
        ["Prompt ID", span.prompt_id],
        ["Validation", span.validation],
        ["Receipt", pretty(span.source)],
        ["Span", span.id],
        ["Invocation", span.invocation],
        ["Process", span.process_id],
        ["Thread", span.thread_id],
        ["Cycle link", pretty(span.tick_basis)],
        ["Parent link", pretty(span.parent_basis)],
        ["Parent", span.parent_id],
        ["Envelopes", d.envelopes.join(", ")],
        ["Correlations", d.correlations.join(", ")],
      ]);
      if (d.evidence) {
        for (const [name, value] of Object.entries(d.evidence)) {
          if (
            value == null ||
            value === "" ||
            Array.isArray(value) ||
            ["kind", "tick", "parent"].includes(name)
          )
            continue;
          metadata.append(make("dt", pretty(name)), make("dd", String(value)));
        }
      }
      const trace = make("div");
      trace.append(facts, metadata);
      extra.append(fold("Trace provenance", trace));
    } catch (error) {
      if (!signal.aborted) extra.textContent = "Could not read span evidence. " + error.message;
    }
  }
}
