// The cycle picker, shared timeline, and evidence pane all inspect the same selection.
import { api, count, make, pretty, route } from "./investigation-ui.js";
import { MentalStateChart } from "./mental-chart.js";
import { CognitionTimeline } from "./cognition-timeline.js";
import { SpanInspector } from "./span-inspector.js";

function resizeHandle(container, panel, property, orientation, direction, min, maximum, label) {
  const handle = make("div", null, "pr-resize");
  handle.tabIndex = 0;
  handle.setAttribute("role", "separator");
  handle.setAttribute("aria-orientation", orientation);
  handle.ariaLabel = label;
  const vertical = orientation === "vertical";
  const size = () => (vertical ? panel.offsetWidth : panel.offsetHeight);
  const apply = (pixels) => {
    const total = vertical ? panel.parentElement.clientWidth : panel.parentElement.clientHeight;
    const value = Math.max(min, Math.min(total * maximum, pixels));
    container.style.setProperty(property, value + "px");
    handle.setAttribute("aria-valuenow", String(Math.round(value)));
  };
  handle.onpointerdown = (event) => {
    event.preventDefault();
    handle.setPointerCapture(event.pointerId);
    const start = vertical ? event.clientX : event.clientY,
      initial = size();
    handle.onpointermove = (move) =>
      apply(initial + direction * ((vertical ? move.clientX : move.clientY) - start));
  };
  handle.onlostpointercapture = () => {
    handle.onpointermove = null;
    localStorage.setItem("pm:profiler:" + property, String(size()));
  };
  handle.onkeydown = (event) => {
    const keys = vertical ? ["ArrowLeft", "ArrowRight"] : ["ArrowUp", "ArrowDown"];
    if (!keys.includes(event.key)) return;
    event.preventDefault();
    apply(size() + (keys.indexOf(event.key) ? 16 : -16) * direction);
    localStorage.setItem("pm:profiler:" + property, String(size()));
  };
  const saved = Number(localStorage.getItem("pm:profiler:" + property));
  if (saved > 0) container.style.setProperty(property, saved + "px");
  return handle;
}

class CycleProfiler {
  constructor(root, data, params, signal) {
    this.signal = signal;
    this.cycles = [...data.cycles].sort((a, b) => b.tick - a.tick);
    this.chosen = new Set();
    const valid = new Set(this.cycles.map((c) => c.tick));
    for (const id of (params.get("tick") || "").split(",").filter(Boolean).map(Number))
      if (valid.has(id)) this.chosen.add(id);
    this.unassigned = params.has("unassigned");
    const first =
      this.cycles.find((c) => c.span_count && c.slot === "main") ||
      this.cycles.find((c) => c.span_count) ||
      this.cycles[0];
    if (!params.has("tick") && !this.unassigned && first) this.chosen.add(first.tick);
    this.unassignedCount = data.unassigned_count;
    this.untimedReceipts = data.untimed_receipts;
    this.limit = 100;
    this.shell = make("div", null, "pr-shell");
    this.mobileNav = make("div", null, "pr-mobile-nav");
    for (const [id, label] of [
      ["cycles", "Cycles"],
      ["timeline", "Timeline"],
      ["evidence", "Evidence"],
    ]) {
      const button = make("button", label);
      button.dataset.pane = id;
      button.onclick = () => this.showPane(id);
      this.mobileNav.append(button);
    }
    this.layout = make("div", null, "pr-layout");
    this.picker = make("aside", null, "pr-picker");
    this.center = make("div", null, "pr-center");
    this.evidence = make("aside", null, "pr-evidence");
    this.inspector = new SpanInspector(this, signal);
    this.timeline = new CognitionTimeline(this.inspector, signal);
    this.mental = new MentalStateChart(data.mental_channels, signal);
    this.banner = make("div", null, "pr-tools");
    this.flow = make("a", "View cycle flow", "pr-flow-link");
    const title = make("div", null, "pr-heading");
    this.selectedCount = make("small");
    title.append(make("h1", "Cycle profiler"), this.selectedCount);
    this.stateToggle = make("button");
    this.stateToggle.onclick = () => this.setChart(!this.chartVisible);
    this.banner.append(title, this.flow, this.stateToggle);
    this.chartGroup = make("section", null, "pr-chart-group");
    this.chartGroup.append(this.mental.element);
    this.chartHandle = resizeHandle(
      this.layout,
      this.chartGroup,
      "--state-height",
      "horizontal",
      1,
      120,
      0.62,
      "Resize mental state chart",
    );
    this.center.append(this.banner, this.chartGroup, this.chartHandle, this.timeline.element);
    this.detailHandle = resizeHandle(
      this.layout,
      this.inspector.detail,
      "--details-height",
      "horizontal",
      1,
      125,
      0.78,
      "Resize span details and execution tree",
    );
    this.evidence.append(this.inspector.detail, this.detailHandle, this.inspector.tree);
    this.layout.append(
      this.picker,
      resizeHandle(this.layout, this.picker, "--picker", "vertical", 1, 166, 0.35, "Resize cycle list"),
      this.center,
      resizeHandle(
        this.layout,
        this.evidence,
        "--evidence",
        "vertical",
        -1,
        215,
        0.44,
        "Resize evidence pane",
      ),
      this.evidence,
    );
    this.shell.append(this.mobileNav, this.layout);
    root.replaceChildren(this.shell);
    this.setupPicker();
    this.shell.addEventListener(
      "click",
      (event) => {
        if (event.target.closest("a")) this.savePosition();
      },
      { capture: true },
    );
    this.setChart(localStorage.getItem("pm:profiler:mental") !== "hidden");
    this.showPane("timeline");
  }

  flowRoute(span) {
    const ticks = new Set(this.chosen);
    if (span?.tick != null) ticks.add(span.tick);
    return route("flow", {
      tick: Array.from(ticks)
        .sort((a, b) => a - b)
        .join(","),
      span: span?.id,
    });
  }

  savePosition() {
    const state = {
      zoom: this.timeline.zoom,
      x: this.timeline.viewport.scrollLeft,
      y: this.timeline.viewport.scrollTop,
      group: this.timeline.group.value,
      colors: this.timeline.colors.value,
      filter: this.search.value,
      timed: this.timed.checked,
      limit: this.limit,
      list: this.list.scrollTop,
      tree: this.inspector.search.value,
      pane: this.shell.dataset.pane,
    };
    history.replaceState({ profiler: state }, "");
  }

  selectSpan(id) {
    const params = new URLSearchParams({ tick: [...this.chosen].sort((a, b) => a - b).join(",") });
    if (this.unassigned) params.set("unassigned", "1");
    if (id) params.set("span", id);
    history.replaceState(null, "", "#/profiler?" + params);
  }

  showPane(pane) {
    this.shell.dataset.pane = pane;
    for (const b of this.mobileNav.children) b.setAttribute("aria-pressed", String(b.dataset.pane === pane));
  }

  setChart(visible) {
    this.chartVisible = visible;
    this.center.classList.toggle("pr-no-chart", !visible);
    this.chartGroup.hidden = this.chartHandle.hidden = !visible;
    this.stateToggle.textContent = visible ? "Hide mental state" : "Show mental state";
    this.stateToggle.setAttribute("aria-pressed", String(visible));
    localStorage.setItem("pm:profiler:mental", visible ? "visible" : "hidden");
  }

  setupPicker() {
    const header = make("div", null, "pr-picker-head"),
      heading = make("div", null, "pr-heading");
    heading.append(make("h2", "Cycles"), make("small", count(this.cycles.length)));
    this.search = make("input");
    this.search.type = "search";
    this.search.placeholder = "Find a cycle or summary";
    this.search.ariaLabel = this.search.placeholder;
    const options = make("div", null, "pr-picker-options");
    const label = make("label", "Timed only");
    this.timed = make("input");
    this.timed.type = "checkbox";
    label.prepend(this.timed);
    this.clear = make("button", "Clear");
    this.clear.ariaLabel = "Clear selection";
    this.clear.onclick = () => {
      this.chosen.clear();
      this.unassigned = false;
      this.updateSelection();
    };
    options.append(label, this.clear);
    this.list = make("div", null, "pr-cycle-list");
    this.search.oninput = this.timed.onchange = () => {
      this.limit = 100;
      this.paintList();
    };
    header.append(heading, this.search, options);
    if (this.untimedReceipts) {
      header.append(make("small", count(this.untimedReceipts) + " receipts have no recorded start time."));
    }
    this.picker.append(header, this.list);
    if (this.unassignedCount) {
      this.unassignedButton = make(
        "button",
        "Unassigned activity · " + count(this.unassignedCount),
        "pr-unassigned",
      );
      this.unassignedButton.title = "Include work without a recorded cycle link";
      this.unassignedButton.onclick = () => {
        this.unassigned = !this.unassigned;
        this.updateSelection();
      };
      this.picker.append(this.unassignedButton);
    }
  }

  paintList() {
    const focused = document.activeElement?.dataset.focus;
    this.list.replaceChildren();
    this.unassignedButton?.setAttribute("aria-pressed", String(this.unassigned));
    this.clear.disabled = !this.chosen.size && !this.unassigned;
    const q = this.search.value.trim().toLowerCase();
    const visible = this.cycles.filter(
      (c) =>
        (!this.timed.checked || c.span_count) &&
        [c.tick, c.slot, c.summary].join(" ").toLowerCase().includes(q),
    );
    for (const cycle of visible.slice(0, this.limit)) {
      const row = make("div", null, "pr-cycle-row");
      row.classList.toggle("chosen", this.chosen.has(cycle.tick));
      const check = make("input");
      check.type = "checkbox";
      check.checked = this.chosen.has(cycle.tick);
      check.ariaLabel = "Include cycle " + cycle.tick;
      check.dataset.focus = "check-" + cycle.tick;
      check.onchange = () => {
        if (check.checked) this.chosen.add(cycle.tick);
        else this.chosen.delete(cycle.tick);
        this.updateSelection();
      };
      const choose = make("button", null, "pr-choose");
      choose.dataset.focus = "cycle-" + cycle.tick;
      choose.title = cycle.summary || "Inspect cycle " + cycle.tick;
      const line = make("span", null, "pr-cycle-label");
      line.append(make("strong", "Cycle " + cycle.tick), make("small", pretty(cycle.slot) || "state"));
      choose.append(
        line,
        make(
          "span",
          cycle.summary ||
            (cycle.span_count ? count(cycle.span_count) + " captured spans" : "No recorded timing"),
          "pr-summary",
        ),
      );
      choose.onclick = () => {
        this.chosen = new Set([cycle.tick]);
        this.unassigned = false;
        this.showPane("timeline");
        this.updateSelection();
      };
      row.append(check, choose);
      this.list.append(row);
    }
    if (focused)
      this.list.querySelector('[data-focus="' + CSS.escape(focused) + '"]')?.focus({ preventScroll: true });
    if (!visible.length) this.list.append(make("p", "No cycles match this filter.", "pr-empty"));
    if (this.limit < visible.length) {
      const more = make("button", "Show more cycles", "pr-more");
      more.onclick = () => {
        this.limit += 100;
        this.paintList();
      };
      this.list.append(more);
    }
  }

  async updateSelection(spanId = "", saved = null) {
    this.request?.abort();
    this.request = new AbortController();
    const signal = AbortSignal.any([this.signal, this.request.signal]);
    const ticks = [...this.chosen].sort((a, b) => a - b);
    const selected = this.cycles.filter((c) => this.chosen.has(c.tick)).reverse();
    if (saved) {
      this.search.value = saved.filter;
      this.timed.checked = saved.timed;
      this.limit = saved.limit;
      this.timeline.group.value = saved.group;
      this.timeline.colors.value = saved.colors;
      this.inspector.search.value = saved.tree;
      this.showPane(saved.pane);
    } else if (spanId) {
      const position = this.cycles.findIndex((cycle) => this.chosen.has(cycle.tick));
      this.limit = Math.max(this.limit, position + 1);
    }
    this.flow.href = this.flowRoute();
    this.flow.hidden = !ticks.length;
    this.paintList();
    if (saved) this.list.scrollTop = saved.list;
    else if (spanId) this.list.querySelector(".chosen")?.scrollIntoView({ block: "nearest" });
    this.mental.setCycles(selected);
    this.selectedCount.textContent =
      ticks.length + (ticks.length === 1 ? " cycle selected" : " cycles selected");
    this.timeline.element.setAttribute("aria-busy", "true");
    this.timeline.stats.textContent = "Reading timings…";
    this.inspector.setSpans([]);
    this.inspector.showCycle(selected.at(-1), false);
    this.selectSpan(spanId);
    try {
      const spans = new Map();
      for (let first = 0; first < Math.max(ticks.length, this.unassigned ? 1 : 0); first += 32) {
        let offset = 0;
        do {
          const args = { cycles: ticks.slice(first, first + 32).join(","), offset, limit: 500 };
          if (this.unassigned && first === 0) args.unassigned = 1;
          const data = await api("api/profile", args, signal);
          for (const span of data.spans) spans.set(span.id, span);
          offset = data.next_offset;
        } while (offset != null);
      }
      if (signal.aborted) return;
      if (spanId && !spans.has(spanId)) {
        // A triage call linked from Cycle flow can belong to an earlier tick.
        // Bring in its own clock window instead of attributing it to the current cycle.
        const owner = await api("api/profile/span", { id: spanId }, signal);
        if (signal.aborted) return;
        const tick = owner.span.tick;
        if (tick != null && !this.chosen.has(tick)) {
          this.chosen.add(tick);
          return this.updateSelection(spanId);
        }
        if (tick == null && !this.unassigned) {
          this.unassigned = true;
          return this.updateSelection(spanId);
        }
      }
      const ordered = [...spans.values()].sort((a, b) => Date.parse(a.started) - Date.parse(b.started));
      this.inspector.setSpans(ordered);
      this.timeline.setSelection(selected, ordered, this.unassigned);
      if (saved) {
        this.timeline.setZoom(saved.zoom);
        this.timeline.viewport.scrollTo(saved.x, saved.y);
      }
      if (spanId) {
        const exact = spans.get(spanId);
        if (!exact) {
          this.inspector.detail.prepend(
            make("p", "This span is unavailable in the selected cycles.", "pr-warning"),
          );
          this.showPane("evidence");
          return;
        }
        if (!saved) this.timeline.focusOn(spanId);
        await this.inspector.showSpan(exact, !saved && matchMedia("(max-width: 980px)").matches);
      } else {
        const focus =
          ordered.find((s) => s.kind === "workflow" && s.tick === selected[0]?.tick) || ordered[0];
        if (focus) await this.inspector.showSpan(focus, false);
      }
    } catch (error) {
      if (!signal.aborted) {
        this.timeline.setSelection([], [], false);
        this.timeline.surface.replaceChildren(
          make("p", "Could not read the selected timing receipts. " + error.message, "pr-empty"),
        );
      }
    } finally {
      if (!signal.aborted) this.timeline.element.removeAttribute("aria-busy");
    }
  }
}

export async function renderProfiler(root, params, signal) {
  const catalog = await api("api/profile", {}, signal);
  if (!Array.isArray(catalog.mental_channels) || catalog.total_cycles == null) {
    throw new Error(
      "Restart the running start_memory_debugger.py or start_simulator.py server to load the updated profiler API.",
    );
  }
  let offset = catalog.next_cycle_offset;
  while (offset != null) {
    const page = await api("api/profile", { cycle_offset: offset }, signal);
    catalog.cycles.push(...page.cycles);
    offset = page.next_cycle_offset;
  }
  const profiler = new CycleProfiler(root, catalog, params, signal);
  await profiler.updateSelection(params.get("span") || "", history.state?.profiler);
}
