// All selected work uses one wall clock. Lane height and type stay in CSS pixels at every zoom.
import { make, pretty } from "./investigation-ui.js";

const kindColors = {
  workflow: "#376c98",
  phase: "#22796f",
  codelet: "#955615",
  model: "#6d55a0",
  minecraft: "#925646",
  commit: "#596b39",
  triage: "#61557d",
};
const agentColors = [
  "#376b91",
  "#367469",
  "#82549a",
  "#946026",
  "#4c609a",
  "#865562",
  "#42717b",
  "#616d37",
  "#94513a",
];
const workflowOrder = ["main_cog", "inner_thought", "input_triage", "interaction", "dialogue", "tool_call"];

export function duration(seconds) {
  if (seconds == null) return "End unrecorded";
  if (seconds < 1) return Math.round(seconds * 1000) + " ms";
  if (seconds < 60) return Number(seconds.toFixed(2)) + " s";
  return Math.floor(seconds / 60) + "m " + Math.floor(seconds % 60) + "s";
}

function agentColor(agent) {
  const known = workflowOrder.indexOf(agent);
  if (known >= 0) return agentColors[known];
  let hash = 0;
  for (const char of agent) hash = (hash * 31 + char.charCodeAt(0)) >>> 0;
  return agentColors[hash % agentColors.length];
}

function interval(span) {
  const start = Date.parse(span.started);
  const end = span.ended ? Date.parse(span.ended) : start + (span.seconds || 0) * 1000;
  return { start, end: Math.max(start, end) };
}

function niceStep(rough) {
  const base = 10 ** Math.floor(Math.log10(rough));
  return ([1, 2, 5, 10].find((n) => n * base >= rough) || 10) * base;
}

function tickLabel(milliseconds, step) {
  if (milliseconds < 60000) return "+" + duration(milliseconds / 1000);
  const minutes = Math.floor(milliseconds / 60000);
  const seconds = (milliseconds % 60000) / 1000;
  const digits = step >= 1000 ? 0 : step >= 100 ? 1 : step >= 10 ? 2 : 3;
  return "+" + minutes + ":" + seconds.toFixed(digits).padStart(digits ? 3 + digits : 2, "0");
}

function selectControl(label, items) {
  const select = make("select");
  select.ariaLabel = label;
  for (const [value, name] of items) select.add(new Option(name, value));
  return select;
}

export class CognitionTimeline {
  constructor(inspector, signal) {
    this.inspector = inspector;
    this.spans = [];
    this.cycles = [];
    this.zoom = 1;
    this.active = "";
    this.lastWidth = 0;
    this.element = make("section", null, "pr-timeline");
    const header = make("div", null, "pr-timeline-head");
    const heading = make("div", null, "pr-heading");
    this.stats = make("small");
    heading.append(make("h2", "Cognition timeline"), this.stats);
    this.group = selectControl("Group timeline lanes", [
      ["workflow", "Workflow lanes"],
      ["thread", "Native threads"],
    ]);
    this.colors = selectControl("Color timeline bars", [
      ["operation", "Subsystem colors"],
      ["agent", "Agent colors"],
      ["kind", "Operation colors"],
    ]);
    this.group.onchange = this.colors.onchange = () => this.draw();
    header.append(heading, this.group, this.colors);
    this.viewport = make("div", null, "pr-viewport");
    this.viewport.tabIndex = 0;
    this.viewport.ariaLabel = "Cognition timeline. Drag to pan, or use Control and the mouse wheel to zoom.";
    this.surface = make("div", null, "pr-surface");
    this.viewport.append(this.surface);
    this.navig = make("div", null, "pr-navigation");
    const zoomLabel = make("label", "Zoom");
    this.zoomInput = make("input");
    this.zoomInput.type = "range";
    this.zoomInput.min = "0";
    this.zoomInput.max = "8";
    this.zoomInput.step = "0.05";
    this.zoomInput.value = "0";
    this.zoomInput.oninput = () => this.setZoom(2 ** Number(this.zoomInput.value));
    zoomLabel.append(this.zoomInput);
    this.zoomLevel = make("output", "1×");
    const fit = make("button", "Fit");
    fit.title = "Fit the entire selection";
    fit.onclick = () => this.setZoom(1);
    const panLabel = make("label", "Pan", "pr-pan");
    this.panInput = make("input");
    this.panInput.type = "range";
    this.panInput.min = "0";
    this.panInput.max = "1000";
    this.panInput.value = "0";
    this.panInput.oninput = () => {
      this.viewport.scrollLeft =
        (Number(this.panInput.value) / 1000) * (this.viewport.scrollWidth - this.viewport.clientWidth);
    };
    panLabel.append(this.panInput);
    this.navig.append(zoomLabel, this.zoomLevel, fit, panLabel);
    this.preview = make("aside", null, "pr-preview");
    this.preview.hidden = true;
    this.preview.setAttribute("role", "tooltip");
    this.element.append(header, this.viewport, this.navig, this.preview);
    this.viewport.onscroll = () => {
      this.preview.hidden = true;
      this.syncPan();
      this.paintRuler();
    };
    this.viewport.addEventListener(
      "wheel",
      (event) => {
        if (!event.ctrlKey && !event.metaKey) return;
        event.preventDefault();
        this.setZoom(
          this.zoom * Math.exp(-event.deltaY * 0.006),
          event.clientX - this.viewport.getBoundingClientRect().left,
        );
      },
      { passive: false },
    );
    this.viewport.onpointerdown = (event) => this.startPan(event);
    this.viewport.addEventListener(
      "click",
      (event) => {
        if (this.dragged) {
          event.stopImmediatePropagation();
          event.preventDefault();
          this.dragged = false;
        }
      },
      true,
    );
    const observer = new ResizeObserver(() => {
      const width = this.viewport.clientWidth;
      if (width > 0 && width !== this.lastWidth) {
        this.lastWidth = width;
        this.layoutScale();
        if (this.pendingFocus) this.focusOn(this.pendingFocus);
      }
    });
    observer.observe(this.viewport);
    signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  }

  startPan(event) {
    if (event.button !== 0 || event.pointerType === "touch") return;
    this.dragged = false;
    const x = event.clientX,
      y = event.clientY;
    const left = this.viewport.scrollLeft,
      top = this.viewport.scrollTop;
    const mouse = new AbortController();
    const clear = () => {
      this.viewport.classList.remove("panning");
      mouse.abort();
    };
    window.addEventListener(
      "pointermove",
      (e) => {
        if (e.pointerId !== event.pointerId) return;
        if (Math.abs(e.clientX - x) + Math.abs(e.clientY - y) < 5 && !this.dragged) return;
        this.dragged = true;
        this.viewport.classList.add("panning");
        this.viewport.scrollTo(left + x - e.clientX, top + y - e.clientY);
      },
      { signal: mouse.signal },
    );
    window.addEventListener("pointerup", clear, { once: true, signal: mouse.signal });
    window.addEventListener("pointercancel", clear, { once: true, signal: mouse.signal });
    window.addEventListener("blur", clear, { once: true, signal: mouse.signal });
  }

  setZoom(factor, anchor) {
    const old = this.zoom;
    this.zoom = Math.max(1, Math.min(256, factor));
    const x = Math.max(0, (anchor ?? (this.viewport.clientWidth + this.labelWidth) / 2) - this.labelWidth);
    const nextScroll = ((this.viewport.scrollLeft + x) * this.zoom) / old - x;
    this.layoutScale();
    this.viewport.scrollLeft = nextScroll;
    this.zoomInput.value = String(Math.log2(this.zoom));
    this.zoomLevel.textContent = Number(this.zoom.toFixed(1)) + "×";
    this.syncPan();
  }

  syncPan() {
    const extent = this.viewport.scrollWidth - this.viewport.clientWidth;
    this.panInput.disabled = extent <= 1;
    this.panInput.value = extent > 0 ? String((1000 * this.viewport.scrollLeft) / extent) : "0";
  }

  setSelection(cycles, spans, showUnassigned) {
    this.cycles = cycles;
    this.spans = spans;
    const windows = cycles
      .filter((c) => c.started)
      .map((c) => ({
        start: Date.parse(c.started),
        end: Date.parse(c.ended || c.observed_until || c.started),
      }));
    // Work owned by a selected tick can finish outside its cognition workflow.
    // Extend the ruler for that work, and clip unrelated overlapping threads at its edges.
    const ticks = new Set(cycles.map((c) => c.tick));
    const owned = spans.filter((s) => ticks.has(s.tick)).map(interval);
    const bounds = windows.length && !showUnassigned ? windows.concat(owned) : spans.map(interval);
    this.first = Infinity;
    this.last = -Infinity;
    for (const b of bounds) {
      this.first = Math.min(this.first, b.start);
      this.last = Math.max(this.last, b.end);
    }
    this.range = Math.max(1, this.last - this.first);
    this.draw();
    this.setZoom(1);
    this.viewport.scrollTop = 0;
  }

  laneFor(span) {
    if (this.group.value === "thread") return span.lane;
    const owner = this.invocationOwners.get(span.invocation);
    return owner || span.agent || span.lane;
  }

  draw() {
    this.preview.hidden = true;
    this.surface.replaceChildren();
    this.ruler = null;
    this.stats.textContent = "";
    this.buttons = new Map();
    if (!this.spans.length) {
      const message = this.cycles.length
        ? "These cycles have no recorded execution timings."
        : "Select a cycle to inspect its execution.";
      this.surface.append(make("p", message, "pr-empty"));
      this.layoutScale();
      return;
    }
    this.invocationOwners = new Map();
    for (const s of this.spans)
      if (s.kind === "workflow" && s.invocation) this.invocationOwners.set(s.invocation, s.operation);
    const groups = new Map();
    for (const span of this.spans) {
      const lane = this.laneFor(span);
      if (!groups.has(lane)) groups.set(lane, []);
      const { start, end } = interval(span);
      groups.get(lane).push({ span, start, end });
    }
    const date = new Date(this.first);
    this.stats.textContent = this.spans.length + " spans · " + duration(this.range / 1000);
    this.stats.title = date.toLocaleString() + " — " + new Date(this.last).toLocaleString();
    const rulerRow = make("div", null, "pr-track pr-ruler");
    this.ruler = make("div", null, "pr-rail");
    const clock = make("span", date.toLocaleTimeString([], { hour12: false }), "pr-stub");
    clock.title = "Wall clock at the left edge · " + date.toLocaleString();
    rulerRow.append(clock, this.ruler);
    this.surface.append(rulerRow);
    this.drawCycles();
    const names = [...groups.keys()].sort((a, b) => {
      const rankA = workflowOrder.indexOf(a),
        rankB = workflowOrder.indexOf(b);
      return (
        (rankA < 0 ? 99 : rankA) - (rankB < 0 ? 99 : rankB) ||
        a.localeCompare(b, undefined, { numeric: true })
      );
    });
    for (const name of names) this.drawLane(name, groups.get(name));
    this.layoutScale();
  }

  drawCycles() {
    // Main and inner cycles can overlap. They retain separate bands above the same wall clock.
    const groups = new Map();
    for (const cycle of this.cycles) {
      if (!cycle.started) continue;
      const name = cycle.slot || "cycle";
      if (!groups.has(name)) groups.set(name, []);
      groups.get(name).push(cycle);
    }
    for (const [name, cycles] of groups) {
      const row = make("div", null, "pr-track pr-cycle-band"),
        rail = make("div", null, "pr-rail");
      const ends = [];
      for (const cycle of [...cycles].sort((a, b) => Date.parse(a.started) - Date.parse(b.started))) {
        const tick = make("button", "#" + cycle.tick, "pr-band");
        const start = Date.parse(cycle.started),
          end = Date.parse(cycle.ended || cycle.observed_until || cycle.started);
        const line = this.stack(ends, start, end);
        tick.title = "Inspect cycle " + cycle.tick + (cycle.summary ? " · " + cycle.summary : "");
        this.position(tick, start, end, line);
        tick.onclick = () => this.inspector.showCycle(cycle, true);
        rail.append(tick);
      }
      rail.style.height = 4 + ends.length * 20 + "px";
      row.append(make("span", pretty(name) + " cycles", "pr-stub"), rail);
      this.surface.append(row);
    }
  }

  stack(ends, start, end) {
    let line = ends.findIndex((previous) => previous <= start);
    if (line < 0) line = ends.length;
    ends[line] = end;
    return line;
  }

  position(el, start, end, line) {
    const left = Math.max(0, Math.min(100, (100 * (start - this.first)) / this.range));
    const right = Math.max(left, Math.min(100, (100 * (end - this.first)) / this.range));
    el.style.left = "min(calc(100% - 3px), " + left + "%)";
    el.style.width = "max(3px, " + (right - left) + "%)";
    el.style.top = 2 + line * 20 + "px";
  }

  drawLane(name, items) {
    const row = make("div", null, "pr-track pr-lane"),
      rail = make("div", null, "pr-rail");
    const stub = make("div", null, "pr-stub"),
      nameLabel = make("strong", pretty(name));
    nameLabel.title = name;
    stub.append(nameLabel, make("small", items.length + (items.length === 1 ? " span" : " spans")));
    const ends = [];
    items.sort((a, b) => a.start - b.start || b.end - a.end);
    for (const { span, start, end } of items) {
      const label = span.label || pretty(span.operation);
      const kind = pretty(span.kind);
      const button = make("button", label, "pr-bar");
      const agent = span.kind === "codelet" ? span.operation : span.agent || name;
      const colorKey = this.colors.value === "operation" && span.operation_key ? span.operation_key : agent;
      button.style.setProperty(
        "--bar",
        this.colors.value === "kind" ? kindColors[span.kind] || "#546b83" : agentColor(colorKey),
      );
      button.ariaLabel = label + " · " + kind + " · " + duration(span.seconds);
      button.dataset.span = span.id;
      button.dataset.kind = span.kind;
      button.dataset.validation = span.validation;
      button.setAttribute("aria-pressed", String(this.active === span.id));
      this.position(button, start, end, this.stack(ends, start, end));
      button.onpointerenter = (event) => {
        if (!event.buttons && event.pointerType !== "touch") this.peek(button, span, event.clientX);
      };
      button.onfocus = () => {
        if (button.matches(":focus-visible")) this.peek(button, span);
      };
      button.onpointerleave = button.onblur = () => {
        this.preview.hidden = true;
      };
      button.onkeydown = (event) => {
        if (event.key === "Escape") this.preview.hidden = true;
      };
      button.onclick = () => {
        this.preview.hidden = true;
        this.inspector.showSpan(span, true);
      };
      this.buttons.set(span.id, button);
      rail.append(button);
    }
    rail.style.height = Math.max(38, 4 + ends.length * 20) + "px";
    row.append(stub, rail);
    this.surface.append(row);
  }

  peek(button, span, x) {
    const meta = [
      pretty(span.agent),
      span.tick != null ? "#" + span.tick : "",
      duration(span.seconds),
      span.validation || span.outcome,
    ];
    this.preview.replaceChildren(make("strong", span.label), make("small", meta.filter(Boolean).join(" · ")));
    for (const [label, text] of [
      ["Prompt rule", span.constraint],
      ["Input", span.input_preview],
      ["Output", span.output_preview],
    ]) {
      if (!text) continue;
      const snippet = make("p", text);
      snippet.prepend(make("b", label + "  "));
      this.preview.append(snippet);
    }
    this.preview.hidden = false;
    const bounds = button.getBoundingClientRect();
    const left = Math.min(innerWidth - this.preview.offsetWidth - 8, x ?? bounds.left);
    const top =
      bounds.bottom + 10 + this.preview.offsetHeight < innerHeight
        ? bounds.bottom + 10
        : bounds.top - this.preview.offsetHeight - 10;
    this.preview.style.left = Math.max(8, left) + "px";
    this.preview.style.top = Math.max(8, top) + "px";
  }

  focusOn(id) {
    const button = this.buttons.get(id);
    if (!button) return;
    if (!this.viewport.clientWidth) {
      this.pendingFocus = id;
      return;
    }
    this.pendingFocus = "";
    const span = this.inspector.byId.get(id);
    const available = this.viewport.clientWidth - this.labelWidth;
    const readableWidth = Math.min(160, available / 3);
    const fraction = Math.max(1, (span.seconds || 0) * 1000) / this.range;
    this.setZoom(readableWidth / available / fraction);
    const center = Date.parse(span.started) + (span.seconds || 0) * 500;
    this.viewport.scrollLeft = (((center - this.first) / this.range) * this.zoom - 0.5) * available;
    const box = button.getBoundingClientRect();
    this.viewport.scrollTop +=
      box.top - this.viewport.getBoundingClientRect().top - this.viewport.clientHeight / 2;
  }

  mark(id) {
    this.buttons?.get(this.active)?.setAttribute("aria-pressed", "false");
    this.active = id;
    this.buttons?.get(id)?.setAttribute("aria-pressed", "true");
  }

  layoutScale() {
    this.labelWidth = parseFloat(getComputedStyle(this.element).getPropertyValue("--stub")) || 118;
    const width = Math.max(1, this.viewport.clientWidth - this.labelWidth);
    const plotted = Math.max(1, Math.floor(width * this.zoom));
    this.surface.style.width = this.spans.length ? this.labelWidth + plotted + "px" : "100%";
    if (this.ruler && this.range > 0) {
      this.tickStep = niceStep((this.range * 96) / plotted);
      this.tickWidth = (plotted * this.tickStep) / this.range;
      this.surface.style.setProperty("--tick-step", this.tickWidth + "px");
      this.rulerStart = -1;
      this.paintRuler();
    }
    this.syncPan();
  }

  paintRuler() {
    if (!this.ruler || !this.tickWidth) return;
    const first = Math.max(0, Math.floor(this.viewport.scrollLeft / this.tickWidth) - 1);
    if (first === this.rulerStart) return;
    this.rulerStart = first;
    const end = first + Math.ceil(this.viewport.clientWidth / this.tickWidth) + 3;
    const labels = document.createDocumentFragment();
    for (let i = first; i < end && i * this.tickStep < this.range; i++) {
      const offset = i * this.tickStep;
      const label = make("span", tickLabel(offset, this.tickStep), "pr-tick");
      label.style.left = (offset / this.range) * 100 + "%";
      labels.append(label);
    }
    this.ruler.replaceChildren(labels);
  }
}
