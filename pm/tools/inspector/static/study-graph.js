import {
  api,
  make,
  link,
  fold,
  control,
  textBlock,
  pretty,
  count,
  stamp,
  message,
} from "./investigation-ui.js";
import { openReplayComparison } from "./replay-comparison.js";
import { realityCheckButton } from "./reality-check.js";
import { comparePublicScores, publicReplyProgress, publicReplyStudy } from "./experience-study.js";
import { showRecipeDiff } from "./recipe-diff.js";
import { renderedChanges, rendererChanges } from "./projection-comparison.js";
import { knoxelLink } from "./record-links.js";

const declarations = new Set([
  "agent recipe",
  "baseline",
  "context proposal",
  "layout proposal",
  "reflection",
  "instruction proposal",
  "request preview",
  "request sample",
  "preview",
]);
const outcomes = new Set([
  "agent replay",
  "sample",
  "accepted sample",
  "retained after rejection",
  "preview ready",
  "failed",
  "failed trial",
]);
const ns = "http://www.w3.org/2000/svg";
const pct = (n) =>
  Number.isFinite(n) ? (100 * n).toLocaleString(undefined, { maximumFractionDigits: 1 }) + "%" : "Unrated";
function replayScorecard(decision, nodes) {
  const panel = make("section", null, "inv-scorecard");
  const split = make("select");
  for (const [value, label] of [["all", "All inputs"], ["development", "Development inputs"], ["confirmation", "Held-out inputs"]])
    split.add(new Option(label, value));
  const filter = make("label", "Compare versions on ");
  filter.append(split);
  const clip = make("div", null, "inv-score-table");
  const table = make("table");
  table.setAttribute("aria-label", "Replay scores by version");
  const caption = make("caption");
  const header = make("tr");
  for (const [name, hint] of [
    ["Version", "Each version processes the same inputs."],
    ["Valid", "Final responses that passed validation."],
    ["First pass", "Valid responses on the first model call."],
    ["Retries", "Additional model calls across these replays."],
    ["Category", "Inputs with the same category as the blinded model reviewer."],
    ["Hold", "Agreement on whether to hold publication before replying."],
    ["Dispatch", "Agreement on the requested body operation or workflow."],
    ["Dropped claims", "Memory claims discarded after the model replied."],
    ["Chat tokens / replay", "Mean input and output tokens including retries."],
    ["Embedding tokens / replay", "Mean input tokens sent to the embedding model for retrieval."],
    ["Seconds / replay", "Mean elapsed time including preparation and repairs."]
  ]) {
    const cell = make("th", name);
    cell.scope = "col";
    cell.title = hint;
    header.append(cell);
  }
  const head = make("thead");
  head.append(header);
  const body = make("tbody");
  table.append(caption, head, body);
  clip.append(table);
  const note = make("p", null, "inv-note");
  function paint() {
    body.replaceChildren();
    let reference;
    for (const rating of decision.ranking) {
      const score = split.value === "all" ? rating : rating[split.value];
      if (!score) continue;
      reference = score;
      const version = nodes.find((node) => node.id === rating.candidate);
      const row = make("tr");
      const title = make("th", version ? "V" + version.number + " · " + version.title : "Recorded version");
      title.scope = "row";
      row.append(title);
      for (const value of [
        score.valid_samples + "/" + score.samples,
        score.first_pass_samples + "/" + score.samples,
        score.model_calls - score.samples,
        pct(score.review_category_agreement), pct(score.review_hold_agreement), pct(score.review_dispatch_agreement),
        score.omitted_claims, score.mean_total_tokens == null ? "Unknown" : count(Math.round(score.mean_total_tokens)),
        score.mean_embedding_input_tokens == null ? (score.embedding_calls ? "Unknown" : "—") : count(Math.round(score.mean_embedding_input_tokens)),
        score.mean_elapsed_seconds?.toFixed(1) ?? "Unknown"
      ]) row.append(make("td", String(value)));
      if (score.model_calls > score.samples) row.children[3].classList.add("inv-retries");
      body.append(row);
    }
    caption.textContent = reference ? reference.samples + " captured inputs per version" : "No held-out cases were available.";
    note.textContent = reference
      ? "The blinded model reviewer called for a hold on " + reference.review_positive_holds + " of " + reference.review_items +
        " inputs and a dispatch on " + reference.review_positive_dispatches + "."
      : "";
  }
  split.onchange = paint;
  paint();
  panel.append(filter, clip, note);
  const selected = decision.ranking.find((entry) => entry.candidate === decision.selected);
  const chosen = selected?.development;
  if (chosen && decision.selected === decision.development_winner) {
    const peers = decision.ranking.filter(({development: other}) => other &&
      other.review_category_agreement === chosen.review_category_agreement &&
      other.review_hold_agreement === chosen.review_hold_agreement &&
      other.review_dispatch_agreement === chosen.review_dispatch_agreement &&
      other.valid_samples === chosen.valid_samples && other.clean_samples < chosen.clean_samples &&
      other.model_calls < chosen.model_calls);
    const alternative = peers.sort((a, b) => a.development.model_calls - b.development.model_calls)[0];
    if (alternative) {
      const selectedNumber = nodes.find((n) => n.id === selected.candidate).number;
      const otherNumber = nodes.find((n) => n.id === alternative.candidate).number;
      panel.append(make("p", "V" + selectedNumber + " and V" + otherNumber + " tied on development validity and reviewer agreement. " +
        "V" + selectedNumber + " had " + chosen.clean_samples + "/" + chosen.samples + " valid replies with no discarded claims. " +
        "V" + otherNumber + " had " + alternative.development.clean_samples + "/" + chosen.samples + " and used " +
        alternative.development.model_calls + " calls against " + chosen.model_calls + ". The selection rule gives claim handling priority over call count."));
    }
  }
  if (decision.confirmation_result) {
    const held = selected?.confirmation;
    const matches = held ? " The selected version matched the reviewer's category on " +
      Math.round(held.review_items * held.review_category_agreement) + "/" + held.review_items + " held-out inputs." : "";
    panel.append(make("p", decision.confirmation_result + matches));
  }
  if (decision.reviewer_cost) {
    const cost = decision.reviewer_cost;
    const tokens = Number.isFinite(cost.total_tokens) ? " · " + count(cost.total_tokens) + " total tokens" : "";
    panel.append(make("p", "Separate cost of the blinded reference review · " + cost.calls + " model calls" + tokens, "inv-note"));
  }
  return fold("Replay performance by version", panel, true);
}

function usageColumns(usage) {
  return [usage?.seconds_per_usable?.toFixed(1) ?? "n/a", usage?.completion_tokens ?? "n/a",
    usage?.usd_per_usable?.toFixed(5) ?? "n/a"];
}

function rankingScorecard(report) {
  const panel = make("section", null, "inv-scorecard");
  panel.append(make("p", report.decision));
  const paired = report.ranking.some((entry) => entry.development.quality);
  if (paired) {
    const research = report.settings?.mode === "research";
    panel.append(make("p", research ? "Research - whole scenes, export only" : "Personal - later decision windows"));
    if (report.needs_review)
      panel.append(make("p", "Independent review requested. Share only the independent-review folder with your reviewer."));
    panel.append(
      make("p", "Margins compare each version with the baseline, from −1 to +1. Positive values favor the version. Each group has equal weight. Failed pairs and unknown votes reduce coverage.", "inv-note"),
      make("p", "Serving model " + report.model + " · Reviewer " + report.reviewer + " · Proposer " + report.proposer),
      make("p", report.controls + " verified controls across all checks"),
    );
  }
  for (const check of report.calibration || []) {
    if (check.aspect !== "all" || !["decision", "consequence"].includes(check.endpoint)) continue;
    if (!check.harmful && !check.equivalent && !check.skipped) continue;
    panel.append(make("p", pretty(check.endpoint) + " controls: " + check.caught + "/" + check.harmful +
      " defects detected, " + check.false_alarms + " false alarms, " + check.unresolved +
      " unresolved, " + check.skipped + " skipped", "inv-note"));
  }
  const clip = make("div", null, "inv-score-table");
  const table = make("table");
  const heading = table.createTHead().insertRow();
  const columns = paired ? ["Resolved groups", "Windows", "Scenes", "Margin", "Coverage", "Downstream", "Critical", "Retries", "Seconds / usable", "Completion tokens", "USD / usable"] : ["Mean points"];
  for (const label of ["Version", "Split", "Cases", ...columns, "Failures"]) heading.append(make("th", label));
  const body = table.createTBody();
  const margin = (metric) => metric?.coverage > 0 ? metric.margin.toFixed(3) : "—";
  for (const entry of report.ranking) {
    const title = entry.title + (entry.file === report.selected ? " (selected)" : entry.file === report.development_winner ? " (challenger)" : "");
    for (const split of ["development", "confirmation"]) {
      const score = entry[split];
      if (!score) continue;
      if (!paired) {
        const row = body.insertRow();
        for (const value of [title, pretty(split), score.cases, score.mean_points.toFixed(2), score.failures])
          row.insertCell().textContent = value;
        continue;
      }
      const quality = score.quality;
      const groups = quality.resolved_groups == null ? "n/a" : quality.resolved_groups + "/" + quality.groups;
      const counts = [pretty(split), score.cases, groups, score.windows ?? "n/a", score.scenes ?? "n/a"];
      // A confirmation stores both recipes on the challenger. Show its matched baseline, too.
      if (split === "confirmation" && score.baseline_use) {
        const baseline = body.insertRow();
        const values = ["Baseline", ...counts, "—", pct(quality.coverage), "—", "—",
          score.baseline_repairs, ...usageColumns(score.baseline_use), score.baseline_failures];
        for (const value of values) baseline.insertCell().textContent = value;
      }
      const row = body.insertRow();
      const values = [title, ...counts, margin(quality), pct(quality.coverage), margin(score.consequence),
        score.critical, score.repairs, ...usageColumns(score.candidate_use), score.failures];
      for (const value of values) row.insertCell().textContent = value;
    }
  }
  clip.append(table);
  panel.append(clip);
  return fold("Replay performance by version", panel, true);
}

function sampleResult(event) {
  if (event.source_valid === false)
    return event.replay_valid ? "Valid · unscored" : "Rejected · unscored";
  if (event.replay_valid === false) return "Rejected";
  if (event.kind === "agent replay" && event.replay_valid) return "Valid";
  return pct(event.quality);
}
function retryLabel(retries) {
  const count = make("span", retries == null ? "Retries unknown" : retries + (retries === 1 ? " retry" : " retries"),
    retries > 0 ? "inv-retries" : "");
  count.title = "Additional model calls after the first response in this replay.";
  return count;
}
function svg(tag, attrs, value) {
  const el = document.createElementNS(ns, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (value !== undefined) el.textContent = value;
  return el;
}

// Each recipe is drawn once. A repeated measured attempt belongs to its recipe.
// Only an explicit proposal/experiment can draw an ancestry edge. Selecting an
// existing candidate in a later round does not make it the child of a comparator.
export function versions(events) {
  const nodes = new Map();
  function get(id) {
    if (!nodes.has(id))
      nodes.set(id, {
        id,
        number: nodes.size + 1,
        title: "Recipe",
        parents: new Set(),
        events: [],
        samples: [],
      });
    return nodes.get(id);
  }
  for (const e of events) {
    if (!e.candidate) continue;
    const playgroundRequest = e.kind === "sample" && e.parent && e.quality === null && !e.source_build;
    const declaration = declarations.has(e.kind) || playgroundRequest;
    if (declaration && e.parent && e.parent !== e.candidate) get(e.parent);
    const node = get(e.candidate);
    node.events.push(e);
    if (declaration && e.parent && e.parent !== e.candidate) node.parents.add(e.parent);
    if (e.kind === "baseline") node.title = "Baseline";
    if (e.kind === "agent recipe" || e.kind === "agent replay") node.title = e.title;
    if (e.kind === "context proposal") {
      const cap = e.title.match(/up to (\d+) optional candidates/i);
      node.title = cap
        ? "Context cap " + cap[1]
        : e.title.startsWith("Trial ")
          ? "Context " + e.title.toLowerCase()
          : e.title;
    }
    if (e.kind === "layout proposal") node.title = e.title === "Attributed world history" ? "Attributed history" : "Chronological layout";
    if (e.kind === "instruction proposal") node.title = "Instruction edit";
    if (e.kind === "reflection") node.title = pretty(e.title);
    if (e.kind === "preview ready" && node.title === "Recipe") node.title = "Playground recipe";
    if (outcomes.has(e.kind) && !playgroundRequest) node.samples.push(e);
  }
  return [...nodes.values()];
}
function positions(nodes, expanded, scope, availableWidth, ranked) {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const depths = new Map();
  // An operator may revisit an old recipe. Such recorded revisits get a backward edge.
  function depth(n, visiting) {
    if (depths.has(n.id)) return depths.get(n.id);
    if (visiting.has(n.id)) return 0;
    visiting.add(n.id);
    let d = 0;
    for (const parent of n.parents)
      if (byId.has(parent)) d = Math.max(d, 1 + depth(byId.get(parent), visiting));
    visiting.delete(n.id);
    depths.set(n.id, d);
    return d;
  }
  const cells = new Map(),
    layers = [];
  function add(id, level, owner, event) {
    while (layers.length <= level) layers.push([]);
    const pos = { id, owner, event, level };
    layers[level].push(pos);
    cells.set(id, pos);
  }
  for (const n of nodes) {
    const level = depth(n, new Set()) * (expanded ? 2 : 1);
    add(n.id, level, n, null);
    if (expanded) for (const e of n.samples) if (fits(e, scope)) add("event-" + e.id, level + 1, n, e);
  }
  const rows = Math.max(1, ...layers.map((items) => items.length));
  const spacing = Math.max(206, Math.min(235, (availableWidth - 20) / layers.length));
  const rowHeight = ranked ? 64 : 45;
  for (const entries of layers)
    entries.forEach((p, i) => {
      p.x = 8 + p.level * spacing;
      p.y = 44 + (i + (rows - entries.length) / 2) * rowHeight;
    });
  return { cells, layers, width: (layers.length - 1) * spacing + 195, height: rows * rowHeight + 27 };
}
const fits = (e, scope) => scope === "all" || e.split === scope;
function rating(node, scope) {
  const seen = new Set(),
    scores = [];
  for (const e of node.samples) {
    if (!fits(e, scope) || !Number.isFinite(e.quality)) continue;
    if (e.attempt_id && seen.has(e.attempt_id)) continue;
    seen.add(e.attempt_id);
    scores.push(e.quality);
  }
  return {
    score: scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : null,
    n: scores.length,
  };
}
const ratingClass = (n) => (n === null ? "unrated" : n >= 0.9 ? "high" : n >= 0.5 ? "mid" : "low");
function drawGraph(box, nodes, current, base, expanded, scope, review, select, showEvent) {
  box.replaceChildren();
  const layout = positions(nodes, expanded, scope, box.clientWidth, Boolean(review));
  const eligible = review?.rankings.filter(row => row.development != null && !row.gate_failures.length) || [];
  const graph = svg("svg", {
    width: layout.width,
    height: layout.height,
    viewBox: "0 0 " + layout.width + " " + layout.height,
    role: "group",
    "aria-label": "Candidate lineage from left to right",
  });
  const paths = svg("g", { "aria-hidden": "true", class: "inv-edges" });
  graph.append(paths);
  for (const entries of layout.layers)
    if (entries.length) {
      const first = entries[0],
        label = first.event ? "Attempts" : "Generation " + (Math.floor(first.level / (expanded ? 2 : 1)) + 1);
      graph.append(svg("text", { x: first.x, y: 19, class: "inv-depth" }, label));
    }
  function edge(from, to, cls) {
    const left = from.x + 179,
      right = to.x,
      mid = (left + right) / 2;
    paths.append(
      svg("path", {
        d:
          "M " +
          left +
          " " +
          from.y +
          " C " +
          mid +
          " " +
          from.y +
          ", " +
          mid +
          " " +
          to.y +
          ", " +
          right +
          " " +
          to.y,
        class: cls,
      }),
    );
  }
  for (const cell of layout.cells.values()) {
    if (cell.event) edge(layout.cells.get(cell.owner.id), cell, "sample-edge");
    else
      for (const parent of cell.owner.parents)
        if (layout.cells.has(parent)) edge(layout.cells.get(parent), cell, "");
  }
  for (const cell of layout.cells.values()) {
    const n = cell.owner,
      e = cell.event,
      score = e ? e.quality : rating(n, scope).score;
    const selected = !e && n.id === current,
      baseline = !e && n.id === base;
    const label = e
      ? (e.kind === "sample" ? "Sample" : pretty(e.kind)) + " · " + e.id
      : "V" + n.number + "  " + n.title;
    const showRank = review && !e;
    const row = showRank && review.rankings.find(item => item.recipe === "V" + n.number);
    let rankLabel = row ? "Public reply · Ineligible" : "Public reply · Untested";
    if (eligible.includes(row)) {
      const place = 1 + eligible.filter(other => other.development > row.development).length;
      rankLabel = "Public reply #" + place + " · " + row.development.toFixed(1) + "/100";
    }
    const detail = showRank ? rankLabel + " · " + review.reviewer_model +
      " · Reserved score: " + (row?.confirmation == null ? "unscored" : row.confirmation.toFixed(1) + "/100") : "";
    const group = svg("g", {
      transform: "translate(" + cell.x + "," + cell.y + ")",
      tabindex: 0,
      role: "button",
      class:
        "inv-vertex " + ratingClass(score) + (selected ? " chosen" : "") + (baseline ? " compare-base" : ""),
      "aria-label": label + ", " + (e ? sampleResult(e) : pct(score)) + (detail ? ", " + detail : ""),
      "aria-pressed": String(selected),
    });
    group.append(
      svg("title", {}, label + " · " + (e ? sampleResult(e) + " · " + e.title : pct(score) + " · " + n.id) + (detail ? "\n" + detail : "")),
      svg("rect", { x: 0, y: -16, width: 180, height: showRank ? 54 : 36, rx: 4 }),
      svg("circle", { cx: 11, cy: 1, r: 4 }),
      svg("text", { x: 21, y: 0, class: "v-title" }, label.length > 26 ? label.slice(0, 25) + "…" : label),
      svg(
        "text",
        { x: 21, y: 15, class: "v-score" },
        (e?.source_valid === false ? "Validation only" : pct(score)) + (showRank ? " agreement" : "") +
          (selected && baseline ? " · before & after" : selected ? " · after" : baseline ? " · before" : ""),
      ),
    );
    if (showRank) group.append(svg("text", { x: 9, y: 31, class: "v-title" }, rankLabel));
    const choose = () => (e ? showEvent(e) : select(n.id));
    group.onclick = choose;
    group.onkeydown = (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        choose();
      }
    };
    graph.append(group);
  }
  box.append(graph);
}

const labels = {
  candidate_cap: "Maximum optional items",
  minimum_score: "Minimum admission score",
  salience_weight: "Salience weight",
  lexical_weight: "Lexical relevance weight",
  presentation: "Evidence format",
  projection: "Evidence projection",
  layout: "Message order",
  frames: "Message frames",
  instructions: "System instructions",
  sources: "Source policies",
  combine: "Ranking method",
  rank_constant: "Rank constant",
  input_cap: "Input token cap",
  output_cap: "Output token cap",
  oracles: "Scoring models",
  expansions: "Graph expansion",
  pools: "Retrieval pools",
  shared_prefix: "Shared prefix",
  tunables: "Optimizer controls",
  declarations: "Declared parameters",
  steps: "Compiler steps",
  retry: "Repair policy",
};
const hints = {
  candidate_cap: "Upper limit on optional context items.",
  minimum_score: "Candidates below this score are omitted.",
  lexical_weight: "How much matching the input wording contributes.",
  salience_weight: "How much stored salience contributes.",
  projection: "The renderer used to turn captured evidence into prompt text.",
  layout: "Section order as seen by the model.",
  instructions: "Instruction blocks included in the compiled prompt.",
  sources: "How evidence from each source is selected and packed.",
};
function display(v) {
  if (v === undefined) return "(absent)";
  if (typeof v === "number")
    return v.toLocaleString(undefined, { maximumSignificantDigits: 7, useGrouping: false });
  if (typeof v === "string") return v;
  if (Array.isArray(v) && v.every((item) => typeof item === "string")) return v.join("\n") || "(empty)";
  return JSON.stringify(v, null, 2);
}
function recipeFields(spec, peer, mode) {
  const fields = new Map();
  function field(key, title, value, hint) {
    fields.set(key, { title, value, hint, path: key });
  }
  function expand(key, value, path, title, depth = 0) {
    if (
      Array.isArray(value) &&
      value.length &&
      value.every((item) => item && typeof item === "object" && (item.source || item.name || item.model))
    ) {
      const keys = value.map((item) => item.source || item.name || item.model);
      if (new Set(keys).size === keys.length) {
        field(path + " (order)", title + " order", keys, hints[key]);
        value.forEach((item, i) =>
          expand(
            key,
            item,
            path + "[" + (item.source ? "source" : item.name ? "name" : "model") + "=" + keys[i] + "]",
            title + " / " + pretty(keys[i]),
            depth + 1,
          ),
        );
        return;
      }
    }
    if (value && typeof value === "object" && !Array.isArray(value)) {
      for (const [k, v] of Object.entries(value))
        expand(key, v, path + "." + k, title + " / " + pretty(k), depth + 1);
      return;
    }
    field(path, title, value, hints[key]);
  }
  const prompt = ["projection", "layout", "instructions", "frames", "shared_prefix"];
  for (const [key, value] of Object.entries(spec)) {
    if (["prompt_id", "spec_version", "contract_version", "source_layers", "authored_values"].includes(key))
      continue;
    if (key === "params") {
      for (const [k, v] of Object.entries(value))
        if ((mode === "prompt") === (k === "presentation"))
          field("params." + k, labels[k] || pretty(k), v, hints[k]);
    } else if (key === "sources" && mode === "context") {
      field(
        "sources (order)",
        "Source policies in this recipe",
        value.map((p) => p.source),
        "Sources with a recorded packing rule. The layout determines where each source is rendered.",
      );
      const peerSources = new Set(peer.sources.map((p) => p.source));
      for (const policy of value) {
        const title = pretty(policy.source);
        const path = "sources[source=" + policy.source + "]";
        if (peerSources.has(policy.source)) {
          expand(key, policy, path, title);
        } else {
          // Introducing a policy is one edit. Show its configured values together in the diff.
          const settings = Object.entries(policy)
            .filter(([name, v]) => name !== "source" && v != null && v !== "")
            .map(
              ([name, v]) =>
                pretty(name) +
                " = " +
                (Array.isArray(v) && v.every((x) => typeof x === "string") ? v.join(", ") : display(v)),
            )
            .join("\n");
          field(
            path,
            title + " / packing rule",
            settings,
            "This source has a rule in only one of the versions.",
          );
        }
      }
    } else if (key === "sources" && mode === "prompt") {
      for (const source of value) {
        const title = pretty(source.source);
        if (source.label)
          field(
            "sources[source=" + source.source + "].label",
            title + " / section heading",
            source.label,
            "Text shown before evidence from this source.",
          );
        if (source.field_layout)
          expand(
            "field_layout",
            source.field_layout,
            "sources[source=" + source.source + "].field_layout",
            title + " / displayed fields",
          );
      }
    } else if (prompt.includes(key) === (mode === "prompt"))
      expand(key, value, key, labels[key] || pretty(key));
  }
  return fields;
}
function diffView(box, left, right, mode) {
  if (!left || !right) {
    message(
      "The recipe was not retained for one of these versions. Its recorded attempts remain available below.",
      box,
    );
    return;
  }
  const a = recipeFields(left, right, mode),
    b = recipeFields(right, left, mode);
  const changes = [],
    same = [];
  for (const key of new Set([...a.keys(), ...b.keys()])) {
    const before = a.get(key),
      after = b.get(key);
    const item = {
      field: after || before,
      before: display(before?.value),
      after: display(after?.value),
      removed: before !== undefined,
      added: after !== undefined,
    };
    (JSON.stringify(before?.value) === JSON.stringify(after?.value) ? same : changes).push(item);
  }
  box.replaceChildren();
  if (!changes.length)
    box.append(
      make(
        "p",
        "No " + (mode === "prompt" ? "prompt" : "context rule") + " changes between these versions.",
        "inv-note",
      ),
    );
  for (const item of changes) {
    const row = make("section", null, "inv-change");
    const information = make("details", null, "inv-field-info");
    information.append(make("summary", item.field.title), make("code", item.field.path));
    if (item.field.hint) information.append(make("p", item.field.hint));
    row.append(information);
    const minus = make("div", null, "inv-minus"),
      plus = make("div", null, "inv-plus");
    const before = textBlock(item.before),
      after = textBlock(item.after);
    highlightEdit(before, after, item.before, item.after);
    minus.append(make("b", "−"), before);
    plus.append(make("b", "+"), after);
    if (item.removed) row.append(minus);
    if (item.added) row.append(plus);
    box.append(row);
  }
  const sameList = make("dl", null, "inv-facts");
  for (const item of same) sameList.append(make("dt", item.field.title), make("dd", item.after));
  if (same.length) box.append(fold("Unchanged fields (" + same.length + ")", sameList));
}
function highlightEdit(before, after, oldText, newText) {
  const a = oldText.split(/(\s+)/),
    b = newText.split(/(\s+)/);
  let head = 0,
    tail = 0;
  while (head < a.length && head < b.length && a[head] === b[head]) head++;
  while (
    head + tail < a.length &&
    head + tail < b.length &&
    a[a.length - tail - 1] === b[b.length - tail - 1]
  )
    tail++;
  if (!head && !tail) return;
  for (const [el, tokens] of [
    [before, a],
    [after, b],
  ]) {
    el.replaceChildren(
      tokens.slice(0, head).join(""),
      make("mark", tokens.slice(head, tokens.length - tail).join("")),
      tokens.slice(tokens.length - tail).join(""),
    );
  }
}

export async function renderStudy(root, run, agent, params, signal) {
  const pending = make("p", "Loading recorded versions and attempts…", "inv-note");
  pending.setAttribute("role", "status");
  root.append(pending);
  const read = (op, extra = {}) => api("api/studio", { op, study: run.run_id, ...extra }, signal);
  const [all, status] = await Promise.all([
    read("lineage"),
    api("api/optimization/status", run.ghost_run ? { run_id: run.run_id } : {}, signal),
  ]);
  const allowed = new Set(
    all
      .filter((e) => e.agent === agent)
      .flatMap((e) => [e.parent, e.candidate])
      .filter(Boolean),
  );
  const events = all.filter(
    (e) => e.agent === agent || (!e.agent && (!e.candidate || allowed.has(e.candidate))),
  );
  const nodes = versions(events),
    cache = new Map();
  const section = make("article", null, "inv-study"),
    header = make("div", null, "inv-section-head");
  pending.replaceWith(section);
  section.append(header);
  const workspace = run.run_id.startsWith("playground-");
  header.append(
    make("h2", workspace ? "Playground history" : run.ghost_run ? pretty(agent) + " optimization" : pretty(run.run_id)),
  );
  const when = stamp(run.updated);
  const sampleCount = nodes.reduce((n, node) => n + node.samples.length, 0);
  header.append(
    make("p", pretty(agent) + " · " + nodes.length + " versions · " + sampleCount + (run.ghost_run ? " case replays · " : " attempts · ") + when),
  );
  const statusBar = make("div", null, "inv-status");
  header.append(realityCheckButton("study", run.run_id, pretty(agent) + " · study " + run.run_id));
  statusBar.setAttribute("role", "status");
  section.append(statusBar);
  const evaluations = new Map();
  let lineageReview = null;
  let reviewRecord = "";
  let lineageReady = false;
  const rankLegend = make("p", null, "inv-note");
  for (const event of events)
    if (event.kind === "public reply evaluation") evaluations.set(event.title, event);
  const publicEvaluation = events.findLast(event => event.kind === "public reply evaluation");
  const publicProgress = events.findLast(event => event.kind === "public reply progress");
  const publicFailure = events.findLast(event => event.kind === "public reply failed");
  if (publicProgress && (!publicEvaluation || publicProgress.id > publicEvaluation.id)) {
    if (publicFailure && publicFailure.id > publicProgress.id)
      section.append(fold(publicFailure.title, textBlock(await read("event", { record: publicFailure.id }))));
    else section.append(publicReplyProgress(JSON.parse(await read("event", { record: publicProgress.id }))));
  }
  if (publicEvaluation) {
    const report = make("section");
    const results = [...evaluations.values()];
    const savedView = events.find(event => event.kind === "public reply evaluation" && String(event.id) === params.get("review"));
    const initialReport = savedView || publicEvaluation;
    if (savedView && !results.includes(savedView)) results.push(savedView);
    const scorecard = make("div");
    async function showEvaluation(record) {
      reviewRecord = record;
      scorecard.textContent = "Reading public replies…";
      try {
        const result = JSON.parse(await read("event", { record }));
        if (reviewRecord === record && !signal.aborted) {
          lineageReview = result;
          rankLegend.textContent = "Public reply rank uses " + result.reviewer_model +
            "’s development ratings, measured latency and token usage. Reserved inputs are scored separately.";
          scorecard.replaceChildren(publicReplyStudy(result));
        }
      } catch (failure) {
        if (reviewRecord === record && !signal.aborted) scorecard.textContent = failure.message;
      }
    }
    if (results.length > 1) {
      const chooser = make("select");
      for (const event of results) chooser.add(new Option(event.title, event.id));
      chooser.value = String(initialReport.id);
      chooser.onchange = async () => {
        lineageReview = null;
        rankLegend.textContent = "";
        if (lineageReady) renderLineage();
        await showEvaluation(chooser.value);
        if (lineageReady && !signal.aborted) draw().catch((e) => error(e.message));
      };
      const label = make("label", "Public reply results ");
      label.append(chooser);
      report.append(label);
    }
    report.append(scorecard);
    section.append(report);
    await showEvaluation(String(initialReport.id));
  }
  const ranking = events.findLast((e) => e.kind === "agent ranking");
  const agentStudy = ranking || events.some((e) => e.kind === "agent replay" || e.kind === "agent recipe");
  if (run.ghost_run && !agentStudy) {
    const guide = make("div");
    for (const [label, explanation] of [
      ["Case replay", "One recipe processes one saved input. Each retry adds another model call for that same input."],
      ["Valid", "The final answer passed the response checks. A replay can pass after several rejected answers."],
      ["Agreement", "The replay reproduced the recorded category and controls. The original model decision is the reference."],
      ["Unscored original", "The original run used a host fallback. This replay still counts toward validity and can have a separate reviewer decision."],
      ["Blinded review", "In studies with a reviewer, a separate model call judges the frozen evidence before seeing any replay. Its category, hold and dispatch decisions serve as a comparison."],
      ["Held-out inputs", "The optimizer picks a candidate using the development inputs. Held-out inputs check that choice."]
    ]) {
      const term = make("p");
      term.append(make("strong", label + ". "), explanation);
      guide.append(term);
    }
    section.append(fold("How to read replay results", guide));
  }
  const error = (msg) => {
    statusBar.textContent = msg;
    statusBar.classList.add("inv-error");
  };
  const selection = events.findLast((e) => e.kind === "selection");
  let winner;
  if (ranking) {
    const report = JSON.parse(await read("event", { record: ranking.id }));
    const chosen = report.ranking.find((entry) => entry.file === report.selected);
    if (chosen) {
      const matches = nodes.filter((n) => chosen.fingerprint ? n.id === chosen.fingerprint : n.title === chosen.title);
      if (matches.length === 1) winner = matches[0];
    }
    section.append(rankingScorecard(report));
  }
  if (status.run_id === run.run_id) {
    statusBar.textContent = (status.adopted ? "Active on this ghost · " : "") + status.message;
    if (selection) {
      const decision = JSON.parse(await read("event", { record: selection.id }));
      const chosen = nodes.find((n) => n.id === decision.selected);
      if (chosen) {
        winner = chosen;
        const score = decision.ranking.find((r) => r.candidate === chosen.id);
        statusBar.textContent =
          (publicEvaluation ? "Triage-only replay · " : "") +
          (status.adopted ? "Active on this ghost" : decision.candidate_bundle === decision.baseline_bundle ? "Active baseline retained" : "Saved for review") +
          " · V" +
          chosen.number +
          " " +
          chosen.title +
          " · " +
          score.valid_samples +
          "/" +
          score.samples +
          " valid" +
          (score.review_items > 0
            ? " · " + pct(score.review_category_agreement) + " category agreement with the blinded reviewer across " + score.review_items + " inputs" +
              " · " + score.first_pass_samples + "/" + score.samples + " valid on the first call"
            : Number.isFinite(score.agreement)
            ? " · " + pct(score.agreement) + " historical agreement across " + chosen.samples.filter((e) => Number.isFinite(e.quality)).length + " scored replays"
            : " · no rated references") +
          (score.mean_input_tokens == null
            ? ""
            : " · " + count(Math.round(score.mean_input_tokens)) + " mean input tokens");
        statusBar.append(make("small", decision.criterion));
        if (score.review_items > 0) section.append(replayScorecard(decision, nodes));
        if (decision.stopped_at_time_budget)
          statusBar.append(
            make(
              "small",
              "Time limit reached · " +
                count(status.completed) +
                " of " +
                count(status.total) +
                " replays completed. Selection uses fully evaluated versions.",
            ),
          );
      }
    }
    if (status.route_warning) {
      statusBar.append(make("small", status.route_warning));
      statusBar.classList.add("inv-error");
    }
    if (status.candidate_bundle || status.yaml_path || (ranking && status.state === "completed")) {
      const recipe = make("a", "Download selected YAML");
      const file = new URL("api/optimization/recipe", document.baseURI);
      file.search = new URLSearchParams(location.search);
      file.searchParams.set("run_id", run.run_id);
      recipe.href = file.href;
      recipe.download = agent + ".yaml";
      recipe.title = status.yaml_path || "Saved in ghost.db";
      header.append(recipe);
    }
    if (status.can_rollback)
      header.append(
        control(
          "Restore previous recipe",
          async () => {
            await api("api/optimization/rollback", {}, signal, { run_id: run.run_id });
            location.reload();
          },
          error,
        ),
      );
    if (status.can_adopt)
      header.append(
        control(
          "Use on this ghost",
          async () => {
            const result = await api("api/optimization/adopt", {}, signal, { run_id: run.run_id });
            statusBar.textContent = result.message || "Adopted by this ghost.";
            location.reload();
          },
          error,
        ),
      );
  }
  // Keep the selected comparison while the worker adds rounds to this very run.
  let liveTimer;
  if (status.run_id === run.run_id && status.state === "running") {
    const progress = make("progress");
    progress.value = status.completed;
    progress.max = status.total || 1;
    progress.setAttribute("aria-label", "Completed optimization samples");
    header.append(progress);
    async function poll() {
      try {
        const next = await api("api/optimization/status", { run_id: run.run_id }, signal);
        const fresh = await read("lineage");
        if (signal.aborted || !section.isConnected) return;
        if (fresh.length !== all.length || next.state !== status.state) {
          const preserve = new URLSearchParams(params);
          for (const [name, value] of Object.entries(section.compareSelection || {}))
            preserve.set(name, value);
          const anchor = root.scrollTop;
          section.remove();
          await renderStudy(root, run, agent, preserve, signal);
          root.scrollTop = anchor;
          return;
        }
        progress.value = next.completed;
        progress.max = next.total || 1;
        statusBar.textContent = next.message;
        liveTimer = setTimeout(poll, 2600);
      } catch (err) {
        if (err.name !== "AbortError") error(err.message);
      }
    }
    liveTimer = setTimeout(poll, 2600);
    signal.addEventListener("abort", () => clearTimeout(liveTimer), { once: true });
  }
  if (!nodes.length) section.append(make("p", "No recipe has been recorded for this agent yet.", "inv-note"));
  const graph = make("div", null, "inv-graph"),
    selectors = make("div", null, "inv-compare");
  const diff = make("div", null, "inv-recipe-diff"),
    evidence = make("div"),
    attempts = make("div"),
    log = make("div");
  const dialog = make("dialog", null, "inv-drawer"),
    close = make("button", "Close receipt"),
    detail = make("div");
  close.onclick = () => dialog.close();
  dialog.append(close, detail);
  section.append(dialog);
  let detailEpoch = 0;
  async function showEvent(e) {
    const epoch = ++detailEpoch;
    detail.replaceChildren(make("h3", pretty(e.kind)), make("p", "Loading receipt…"));
    if (!dialog.open) dialog.showModal();
    try {
      const data = await read("event", { record: e.id });
      if (epoch !== detailEpoch) return;
      let payload = data;
      try {
        payload = JSON.parse(data);
      } catch {
        /* optimizer log messages are text */
      }
      detail.replaceChildren(make("h3", e.source_build ? e.title + " · replay result" : pretty(e.kind)),
        make("p", e.source_build ? stamp(e.utc) : e.title + " · " + stamp(e.utc)));
      if (e.retry_count != null) detail.append(retryLabel(e.retry_count));
      const facts = make("dl", null, "inv-facts");
      if (Number.isSafeInteger(payload.source_record) && payload.source_record > 0) {
        const source = make("dd");
        source.append(knoxelLink(payload.source_record));
        facts.append(make("dt", "Captured classification"), source);
      }
      if (payload.source_valid === false) {
        facts.append(
          make("dt", "Evaluation"),
          make("dd", sampleResult(e)),
          make("dt", "Original run"),
          make("dd", "The model exhausted its classification budget. The host supplied the category, so this capture has no accepted decision to score against."),
        );
      }

      for (const [k, v] of [
        ["Agreement with captured decision", Number.isFinite(e.quality) ? pct(e.quality) : null],
        ["Split", e.split],
        ["Input tokens", e.input_tokens],
        ["Elapsed seconds", e.seconds?.toFixed(2)],
      ])
        if (v != null) facts.append(make("dt", k), make("dd", String(v)));
      detail.append(facts);
      if (payload.source_diagnostic)
        detail.append(fold("Original run · validation errors", textBlock(payload.source_diagnostic)));
      if (payload.omitted_claims?.length)
        detail.append(fold("Dropped memory claims (" + payload.omitted_claims.length + ")", textBlock(payload.omitted_claims)));
      if (payload.rejection)
        detail.append(fold("Replay · validation errors", textBlock(payload.rejection)));
      if (payload.source_text) detail.append(textBlock(payload.source_text));
      if (e.kind === "layout source") {
        facts.append(
          make("dt", "Recipe file"),
          make("dd", payload.source_file),
          make("dt", "File digest"),
          make("dd", payload.source_sha256),
          make("dt", "Projection"),
          make("dd", payload.projection),
        );
      }
      if (e.kind === "teacher answer" && payload.system && payload.user) {
        detail.append(
          fold("Instruction given to the optimizer", textBlock(payload.system), true),
          fold("Replay evidence shown to the optimizer", textBlock(payload.user)),
          fold("Proposed instruction", textBlock(payload.response?.instruction || payload.response), true),
        );
      }
      let original = e.source_build;
      if (!original && payload.case_id) original = await read("case_build", { key: payload.case_id });
      if (epoch !== detailEpoch) return;
      if (e.build_id) detail.append(link("Open compiled prompt", "agents", { agent, build: e.build_id }));
      if (original && e.build_id)
        detail.append(
          link("Compare replay with captured input", "agents", {
            agent,
            build: e.build_id,
            against: original,
          }),
        );
      if (Array.isArray(payload.items))
        for (const item of payload.items) {
          const row = make("section", null, "inv-item");
          const record = item.source_id ?? item.observed?.knoxel_id ?? item.knoxel_id;
          const heading = make("h4");
          if (Number.isSafeInteger(record) && record > 0)
            heading.append(knoxelLink(record, "Knoxel " + record));
          else heading.textContent = "Input" + (record == null ? "" : " " + record);
          row.append(heading);
          if (item.observed && item.replay) {
            const facts = make("dl", null, "inv-facts");
            facts.append(
              make("dt", payload.source_valid === false ? "Host fallback category" : "Captured category"),
              make("dd", item.observed.category),
              make("dt", "Replay category"),
              make("dd", item.replay.category),
            );
            if (item.review) {
              facts.append(make("dt", "Reviewer category"), make("dd", item.review.category));
              facts.append(make("dt", "Reviewer reason"), make("dd", item.review.reason));
            }
            if (item.matches != null)
              facts.append(
                make("dt", "Category and controls"),
                make("dd", item.matches ? "Match" : "Differ"),
              );
            row.append(facts);
            if (item.replay.reasoning) row.append(make("h5", "Replay reasoning"), make("p", item.replay.reasoning));
            row.append(fold("Decision evidence", textBlock(item)));
          }
          if (item.expected?.allowed_categories)
            row.append(
              make(
                "p",
                "Expected " + item.expected.allowed_categories.join(" or ") + " · returned " + item.category,
              ),
            );
          if (item.reasoning) row.append(make("p", item.reasoning));
          else if (!item.observed) row.append(textBlock(item));
          detail.append(row);
        }
      if (typeof payload === "string") detail.append(textBlock(payload));
      else detail.append(fold("Full event receipt", textBlock(payload)));
    } catch (err) {
      if (err.name !== "AbortError") message(err.message, detail);
    }
  }
  const logs = () => {
    const search = make("input");
    search.type = "search";
    search.placeholder = "Search events";
    search.setAttribute("aria-label", search.placeholder);
    const sort = make("select");
    sort.setAttribute("aria-label", "Sort events");
    for (const name of ["Oldest first", "Newest first", "Event type"]) sort.append(make("option", name));
    const rows = make("div", null, "inv-event-list");
    function fill() {
      const matches = events.filter((e) =>
        (e.kind + " " + e.title).toLowerCase().includes(search.value.toLowerCase()),
      );
      if (sort.value === "Newest first") matches.reverse();
      if (sort.value === "Event type") matches.sort((a, b) => a.kind.localeCompare(b.kind));
      rows.replaceChildren();
      for (const e of matches)
        rows.append(control(pretty(e.kind) + " · " + e.title, () => showEvent(e), error, "inv-log-row"));
    }
    search.oninput = fill;
    sort.onchange = fill;
    log.append(search, sort, rows);
    fill();
  };
  const logFold = fold("Event journal (" + events.length + ")", log);
  logFold.ontoggle = () => {
    if (logFold.open && !log.childElementCount) logs();
  };
  if (!nodes.length) {
    section.append(logFold);
    return;
  }
  const numeric = events.filter((e) => e.kind === "sample" && Number.isFinite(e.quality));
  const filterable = agentStudy ? events.filter((e) => e.kind === "agent replay") : numeric;
  let scope = params.get("split") || "all",
    expanded = params.get("attempts") === "1";
  const first =
    nodes.find((n) => n.id === (params.get("after") || params.get("to"))) ||
    winner ||
    nodes.findLast((n) => n.parents.size) ||
    nodes[0];
  let mode =
    params.get("mode") ||
    (first.events.some((e) => ["layout proposal", "instruction proposal", "reflection"].includes(e.kind))
      ? "prompt"
      : "context");
  let sharedCapture = params.get("capture") || "";
  let selected = first.id,
    base =
      nodes.find((n) => n.id === (params.get("before") || params.get("from")))?.id ||
      [...first.parents][0] ||
      nodes[0].id;
  const openCalls = make("button", "Compare replay calls");
  openCalls.title = "Compare full requests, model outputs and repairs for the same captured input.";
  openCalls.onclick = () => openReplayComparison(section, nodes, {
    study: run.run_id, agent, before: base, after: selected, capture: sharedCapture, review: reviewRecord,
    leftCall: params.get("leftCall"), rightCall: params.get("rightCall"), view: params.get("view")
  }, signal);
  const hasReplays = nodes.some((v) => v.samples.some((e) => e.source_build && e.attempt_id));
  if (hasReplays) header.append(openCalls);
  let diffStyle = ["unified", "split"].includes(params.get("diff")) ? params.get("diff") : "fields";
  const modeBar = make("div", null, "inv-tabs");
  const graphHeader = make("div", null, "inv-graph-header");
  graphHeader.append(make("h3", "Recipe lineage"));
  const expandLabel = make("label"),
    expand = make("input");
  expand.type = "checkbox";
  expand.checked = expanded;
  expandLabel.append(expand, run.ghost_run ? " Show case replays" : " Show attempts");
  const filter = make("select");
  filter.setAttribute("aria-label", "Rating sample split");
  filter.append(new Option(agentStudy ? "All replays" : "All scored samples", "all"));
  for (const key of new Set(filterable.map((e) => e.split).filter(Boolean)))
    filter.append(new Option(pretty(key) + " samples", key));
  filter.value = scope;
  graphHeader.append(expandLabel);
  if (filter.options.length > 1) graphHeader.append(filter);
  const legend = make("p", null, "inv-legend");
  if (run.ghost_run && !agentStudy) legend.append(make("strong", "Agreement on validated source decisions"));
  if (agentStudy) legend.hidden = true;
  for (const [cls, text] of [
    ["high", "90–100%"],
    ["mid", "50–89%"],
    ["low", "Below 50%"],
    ["unrated", "Unrated"],
  ])
    legend.append(make("span", text, cls));
  const investigation = make("div", null, "inv-study-workspace");
  const lineage = make("div", null, "inv-study-lineage"),
    comparison = make("div", null, "inv-study-comparison");
  lineage.append(graphHeader, graph, legend);
  if (publicEvaluation) lineage.append(rankLegend);
  const publicComparison = make("div");
  comparison.append(modeBar, selectors, publicComparison, diff);
  const receipts = make("div", null, "inv-study-receipts");
  receipts.append(evidence, attempts, logFold);
  investigation.append(lineage, comparison, receipts);
  section.append(investigation);
  const unlinked = events.filter(
    (e) => !e.candidate && ["rejected proposal", "failed trial", "failed"].includes(e.kind),
  );
  if (unlinked.length) {
    const records = make("div");
    records.append(make("p", "These attempts have no recorded candidate identity."));
    unlinked.forEach((e) =>
      records.append(control(pretty(e.kind) + " · " + e.title, () => showEvent(e), error)),
    );
    legend.after(fold("Unlinked attempts (" + unlinked.length + ")", records));
  }
  function versionSelect(title, chosen, update) {
    const label = make("label", title),
      select = make("select");
    select.setAttribute("aria-label", title);
    for (const n of nodes) select.append(new Option("V" + n.number + " · " + n.title, n.id));
    select.value = chosen;
    select.onchange = () => update(select.value);
    label.append(select);
    return label;
  }
  const spec = (id) => {
    if (!cache.has(id)) cache.set(id, read("candidate_recipe", { key: id }));
    return cache.get(id);
  };
  let revision = 0;
  function renderLineage() {
    publicComparison.replaceChildren();
    if (lineageReview) {
      const before = "V" + nodes.find(node => node.id === base).number;
      const after = "V" + nodes.find(node => node.id === selected).number;
      const comparison = comparePublicScores(lineageReview, before, after);
      if (comparison) publicComparison.append(comparison);
    }
    drawGraph(graph, nodes, selected, base, expanded, scope, lineageReview, (id) => {
      selected = id;
      draw().catch((e) => error(e.message));
    }, showEvent);
  }
  async function draw() {
    const epoch = ++revision,
      n = nodes.find((x) => x.id === selected);
    section.compareSelection = {
      before: base,
      after: selected,
      diff: diffStyle,
      mode,
      split: scope,
      attempts: expanded ? "1" : "0",
      review: reviewRecord,
    };
    const query = new URLSearchParams({
      agent,
      study: run.run_id,
      before: base,
      after: selected,
      mode,
      diff: diffStyle,
    });
    if (sharedCapture) query.set("capture", sharedCapture);
    if (reviewRecord) query.set("review", reviewRecord);
    if (scope !== "all") query.set("split", scope);
    if (expanded) query.set("attempts", "1");
    if (!signal.aborted) history.replaceState(null, "", "#/optimization?" + query);
    modeBar.replaceChildren(
      ...[
        ["compiled", "Compare full prompts"],
        ["context", "Context rules"],
        ["prompt", "Prompt evolution"],
        ["yaml", "Full recipe YAML"],
      ].map(([value, label]) => {
        const btn = control(
          label,
          () => {
            mode = value;
            if (value === "yaml" && diffStyle === "fields") diffStyle = "unified";
            return draw();
          },
          error,
        );
        if (value === "compiled") btn.title = "View the messages sent on the first call for two versions of the same captured input.";
        if (value === "prompt") btn.title = "Read the changes to the instructions in the saved recipes.";
        btn.setAttribute("aria-pressed", String(mode === value));
        return btn;
      }),
    );
    renderLineage();
    selectors.replaceChildren(
      versionSelect("Before", base, (id) => {
        base = id;
        draw().catch((e) => error(e.message));
      }),
      versionSelect("After", selected, (id) => {
        selected = id;
        draw().catch((e) => error(e.message));
      }),
    );
    if (mode === "yaml") {
      const label = make("label", "Layout"),
        style = make("select");
      style.ariaLabel = "YAML diff layout";
      style.add(new Option("Unified", "unified"));
      style.add(new Option("Side by side", "split"));
      style.value = diffStyle === "split" ? "split" : "unified";
      style.onchange = () => {
        diffStyle = style.value;
        draw().catch((err) => error(err.message));
      };
      label.append(style);
      selectors.append(label);
    }
    if (n.parents.size)
      selectors.append(
        control(
          "Use parent",
          () => {
            base = [...n.parents][0];
            return draw();
          },
          error,
        ),
      );
    const open = make("a", "Link to comparison");
    open.href = "#/optimization?" + query;
    selectors.append(open);
    const summary = rating(n, scope),
      subset = n.samples.filter((e) => fits(e, scope));
    evidence.replaceChildren();
    attempts.replaceChildren(make("h3", (run.ghost_run ? "Case replays for V" : "Attempts for V") + n.number));
    const measured = subset.filter((e) => typeof e.replay_valid === "boolean");
    if (measured.length) {
      const firstPass = measured.filter((e) => e.replay_valid && e.retry_count === 0).length;
      if (measured.every((e) => e.retry_count != null))
        attempts.append(make("p", firstPass + " of " + measured.length + " passed on the first call."));
      const valid = measured.filter((e) => e.replay_valid).length;
      const fallbacks = measured.filter((e) => e.source_valid === false).length;
      attempts.append(
        make(
          "p",
          valid +
            " of " +
            measured.length +
            " replays passed validation." +
            (agentStudy ? "" : " " + fallbacks +
            (fallbacks === 1 ? " original run used" : " original runs used") +
            " the host fallback. Agreement uses only scored cases."),
        ),
      );
    }
    if (summary.n) {
      const metric = numeric.some((e) => e.source_build)
        ? "Agreement with captured decisions"
        : "Label agreement";
      attempts.append(
        make(
          "p",
          metric +
            " · " +
            pct(summary.score) +
            " mean across " +
            summary.n +
            " measured " +
            (summary.n === 1 ? "attempt" : "attempts") +
            ".",
        ),
      );
    }
    if (!subset.length) attempts.append(make("p", "No recorded attempts for this selection.", "inv-note"));
    else {
      const search = make("input");
      search.type = "search";
      search.placeholder = run.ghost_run ? "Find a capture" : "Find an attempt";
      search.setAttribute("aria-label", search.placeholder);
      const order = make("select");
      order.setAttribute("aria-label", "Sort attempts");
      const orders = ["Recorded order", "Lowest score", "Most tokens"];
      if (subset.some((e) => e.retry_count != null)) orders.push("Most retries");
      for (const label of orders)
        order.append(make("option", label));
      const rows = make("div", null, "inv-samples");
      function fill() {
        const matches = subset.filter((e) =>
          (e.kind + " " + e.title + " " + (e.split || "") + " " + (e.source_build || "")).toLowerCase().includes(search.value.toLowerCase()),
        );
        if (order.value === "Lowest score")
          matches.sort((a, b) => (a.quality ?? Infinity) - (b.quality ?? Infinity));
        if (order.value === "Most retries")
          matches.sort((a, b) => (b.retry_count ?? -1) - (a.retry_count ?? -1));
        if (order.value === "Most tokens")
          matches.sort((a, b) => (b.input_tokens ?? -1) - (a.input_tokens ?? -1));
        rows.replaceChildren();
        for (const e of matches) {
          const button = control("", () => showEvent(e), error, "inv-sample");
          const title = workspace ? pretty(e.kind) : e.kind === "agent replay" ? pretty(e.split) + " · " + e.source_build : e.title;
          button.append(
            make("strong", title),
            e.source_build ? retryLabel(e.retry_count) : make("span", e.split || pretty(e.kind)),
            make("span", e.input_tokens == null ? "—" : count(e.input_tokens) + " tok"),
            make("b", sampleResult(e), "score " + ratingClass(e.quality)),
          );
          if (e.source_build && !agentStudy) button.lastChild.title = e.source_valid === false
            ? "The original run used a fallback, so agreement cannot be scored."
            : "Agreement with the recorded category and controls.";
          rows.append(button);
        }
        if (!matches.length) rows.append(make("p", "No replays match this search."));
      }
      search.oninput = fill;
      order.onchange = fill;
      attempts.append(search, order, rows);
      fill();
    }
    message("Reading the two saved recipes…", diff);
    const prev = nodes.find((x) => x.id === base);
    const [left, right] = await Promise.all([spec(base), spec(selected)]);
    if (epoch !== revision || signal.aborted) return;
    const projectionChanged = left && right && left.projection !== right.projection;
    if (mode === "yaml" && left && right) {
      const key = base + ":" + selected;
      if (!cache.has(key)) cache.set(key, read("recipe_comparison", { before: base, after: selected }));
      const saved = await cache.get(key);
      if (epoch !== revision || signal.aborted) return;
      showRecipeDiff(diff, saved, diffStyle === "split", "V" + prev.number, "V" + n.number);
    } else if (mode !== "compiled") {
      diffView(diff, left, right, mode);
    }
    const pairs = [];
    for (const e of n.samples) {
      if (!e.build_id) continue;
      const match = prev.samples.find(
        (old) =>
          old.build_id &&
          (e.source_build
            ? e.source_build === old.source_build
            : e.kind === "sample" && e.title === old.title && e.split === old.split),
      );
      if (match && prev.id !== n.id)
        pairs.push({ from: match.build_id, to: e.build_id, label: e.title, capture: e.source_build || e.title,
          before: match.initial_build, after: e.initial_build });
    }
    if (mode === "compiled" || projectionChanged) {
      const changes = make("section", null, "projection-comparison");
      if (mode === "compiled") diff.replaceChildren(changes);
      else diff.prepend(changes);
      if (projectionChanged) changes.append(make("h4", "Evidence renderer changed"),
        make("p", (left.projection || "Default projection") + " → " + (right.projection || "Default projection") +
          ". The projection selects the code that turns evidence into model messages."));
      const available = pairs.filter((pair) => pair.before && pair.after);
      if (!available.length) {
        changes.append(make("p", base === selected ? "Choose two different versions to compare." :
          "These versions have no shared capture with both initial model calls recorded."));
      } else {
        const pair = available.find((p) => p.capture === sharedCapture) || available[0];
        sharedCapture = pair.capture;
        query.set("capture", sharedCapture);
        history.replaceState(null, "", "#/optimization?" + query);
        open.href = "#/optimization?" + query;
        const picker = make("label", "Captured input "), select = make("select");
        for (const p of available) select.add(new Option(p.label, p.capture));
        select.value = sharedCapture;
        select.onchange = () => {
          sharedCapture = select.value;
          draw().catch((e) => error(e.message));
        };
        picker.append(select);
        const body = make("div", null, "inv-prompt-columns");
        changes.append(picker);
        const promptKey = "rendered:" + pair.before + ":" + pair.after;
        if (!cache.has(promptKey)) cache.set(promptKey, read("compare", { build: pair.after, key: pair.before }));
        const promptDelta = await cache.get(promptKey);
        if (epoch !== revision || signal.aborted) return;
        changes.append(renderedChanges(promptDelta, "V" + prev.number, "V" + n.number));
        if (projectionChanged) {
          const rendererKey = "renderer:" + pair.before + ":" + pair.after;
          if (!cache.has(rendererKey)) cache.set(rendererKey, read("projection_compare", { build: pair.after, key: pair.before }));
          try {
            const renderer = await cache.get(rendererKey);
            if (epoch !== revision || signal.aborted) return;
            changes.append(rendererChanges(renderer));
          } catch (failure) {
            if (epoch !== revision || signal.aborted) return;
            cache.delete(rendererKey);
            changes.append(make("p", "Renderer source comparison unavailable. " + failure.message, "inv-note"));
          }
        }
        if (mode === "compiled") {
          changes.append(make("p", "First model call for each recipe, in message order."), body);
          message("Loading both compiled prompts…", body);
          const builds = await Promise.all([read("build", { build: pair.before }), read("build", { build: pair.after })]);
          if (epoch !== revision || signal.aborted) return;
          body.replaceChildren();
          for (const [index, build] of builds.entries()) {
            const pane = make("section");
            pane.append(make("h4", index === 0 ? "Before · V" + prev.number + " " + prev.title : "After · V" + n.number + " " + n.title));
            const messages = make("div", null, "inv-prompt-messages");
            messages.tabIndex = 0;
            for (const [order, msg] of build.messages.entries())
              messages.append(make("h5", (order + 1) + " · " + msg.role), make("pre", msg.text));
            pane.append(messages);
            body.append(pane);
          }
        }
      }
    }
    if (pairs.length) {
      const panel = make("div"),
        select = make("select"),
        seen = new Set(),
        distinct = [];
      select.setAttribute("aria-label", "Shared capture");
      for (const p of pairs)
        if (!seen.has(p.from + p.to)) {
          seen.add(p.from + p.to);
          distinct.push(p);
          select.append(new Option(p.label, String(distinct.length - 1)));
        }
      const result = make("div");
      const label = make("label", "Shared capture ");
      label.append(select);
      panel.append(label, result);
      let pairRevision = 0;
      async function showPair() {
        const request = ++pairRevision,
          p = distinct[Number(select.value)];
        message("Comparing the selected evidence…", result);
        const [before, after] = await Promise.all([
          read("shown_evidence", { build: p.from }),
          read("shown_evidence", { build: p.to }),
        ]);
        if (signal.aborted || epoch !== revision || request !== pairRevision) return;
        const a = new Map(before.map((x) => [x.key, x])),
          b = new Map(after.map((x) => [x.key, x]));
        const removed = before.filter((item) => !b.has(item.key)),
          added = after.filter((item) => !a.has(item.key));
        const revised = after.filter(
          (item) =>
            a.has(item.key) &&
            (item.detail !== a.get(item.key).detail ||
              item.rendered_digest !== a.get(item.key).rendered_digest),
        );
        result.replaceChildren(
          make(
            "p",
            added.length +
              " added · " +
              removed.length +
              " removed · " +
              revised.length +
              " changed text or detail",
          ),
        );
        for (const [items, build, cls, title] of [
          [removed, p.from, "inv-minus", "Removed"],
          [added, p.to, "inv-plus", "Added"],
          [revised, p.to, "inv-plus", "Changed"],
        ]) {
          for (const item of items) {
            const row = make("div", null, cls + " inv-evidence-row");
            const references = make("div", null, "knoxel-candidate-links");
            if (item.record_id != null)
              references.append(knoxelLink(item.record_id, "Knoxel " + item.record_id));
            references.append(
              link(item.record_id == null ? pretty(item.source) : "Captured candidate", "agents", {
                agent,
                build,
                candidate: item.key,
              }),
            );
            row.append(make("b", title), references, make("span", item.excerpt));
            result.append(row);
          }
        }
        result.append(
          link("Open the two compiled prompts", "agents", { agent, build: p.to, against: p.from }),
        );
      }
      const box = fold("Selected knoxels for shared inputs", panel);
      box.ontoggle = () => {
        if (box.open && !result.childElementCount) showPair().catch((e) => error(e.message));
      };
      select.onchange = () => showPair().catch((e) => error(e.message));
      evidence.append(box);
    }
  }
  expand.onchange = () => {
    expanded = expand.checked;
    draw().catch((e) => error(e.message));
  };
  filter.onchange = () => {
    scope = filter.value;
    draw().catch((e) => error(e.message));
  };
  lineageReady = true;
  await draw();
  if (hasReplays && params.get("replay") === "1" && !signal.aborted) {
    openCalls.focus();
    openCalls.click();
  }
}
