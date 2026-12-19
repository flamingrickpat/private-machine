// uPlot 1.6.32 is shipped locally with its MIT license. No remote browser assets.
import uPlot from "./uPlot-1.6.32.js";
import { make } from "./investigation-ui.js";

const groups = {
  state_core: "Core affect", state_cognition: "Cognition", state_needs: "Needs",
  state_emotions: "Emotions", appraisal_general: "General appraisal", appraisal_social: "Social appraisal",
  state_neurochemical: "Neurochemistry", state_relationship: "Relationship", state_expression: "Expression",
  state_expression_ext: "Extended expression", state_personality: "Personality",
};
const defaults = ["state_core.valence", "state_core.arousal"];
const colors = ["#146c9e", "#a55612", "#277b54", "#824ca5", "#ac3e69", "#367b86", "#8a670b", "#5867aa"];
const savedChannels = "pm:profiler:mental:channels";
const savedScale = "pm:profiler:mental:scale";
const number = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 5 });
const axisKey = (channel) => channel.group + "." + channel.axis;
const groupLabel = (group) => groups[group] ?? group.replaceAll("_", " ");
const boundsLabel = (channel) => number.format(channel.minimum) + " to " + number.format(channel.maximum);
const neutral = { stroke: "#dce5ec", width: 1 };
const axisStyle = { font: "11px system-ui", stroke: "#4b5c6e", ticks: { show: false }, grid: neutral };

function button(text, label) {
  const control = make("button", text);
  control.type = "button";
  if (label) control.setAttribute("aria-label", label);
  return control;
}

/** Reuse the instance while cycle selection changes. The route signal releases the canvas and observer. */
export class MentalStateChart {
  constructor(channels, signal) {
    this.channels = channels.map((channel, index) => ({ ...channel, index, key: axisKey(channel) }));
    const saved = localStorage.getItem(savedChannels);
    const available = new Set(this.channels.map((channel) => channel.key));
    this.selected = new Set((saved === null ? defaults : saved.split(",")).filter((key) => available.has(key)));
    this.colors = new Map(defaults.map((key, index) => [key, colors[index]]));
    this.cycles = [];
    this.plot = null;
    this.element = make("section", null, "mental-chart");
    this.element.setAttribute("aria-label", "Mental state");
    this.channelButton = button("Choose channels");
    this.channelButton.setAttribute("aria-expanded", "false");
    this.channelButton.setAttribute("aria-controls", "mental-chooser");
    this.channelButton.setAttribute("aria-haspopup", "dialog");
    this.scale = make("select");
    this.scale.setAttribute("aria-label", "Mental state value scale");
    this.scale.add(new Option("Fit plotted values", "fit"));
    this.scale.add(new Option("Full channel bounds", "bounds"));
    this.scale.value = localStorage.getItem(savedScale) === "bounds" ? "bounds" : "fit";
    const header = make("div", null, "mental-heading");
    this.coverage = make("small");
    header.append(make("h3", "Mental state"), this.coverage, this.channelButton, this.scale);
    this.chooser = make("dialog", null, "mental-chooser");
    this.chooser.id = "mental-chooser";
    this.chooser.setAttribute("aria-labelledby","mental-dialog-title");
    const dialogHeader = make("div", null, "mental-dialog-head");
    const title = make("h2", "Mental state channels");
    title.id = "mental-dialog-title";
    const done = button("Done");
    done.className = "mental-done";
    done.onclick = () => this.chooser.close();
    this.dialogCount = make("p", null, "mental-dialog-count");
    dialogHeader.append(title, this.dialogCount, done);
    this.search = make("input");
    this.search.type = "search";
    this.search.placeholder = "Find a channel, group or vector index";
    this.search.setAttribute("aria-label", "Search mental state channels");
    const chooserTools = make("div", null, "mental-tools");
    const reset = button("Defaults", "Restore valence and arousal");
    const clear = button("Clear", "Clear selected channels");
    chooserTools.append(this.search, reset, clear);
    this.channelList = make("div", null, "mental-groups");
    const scroll = make("div", null, "mental-chooser-scroll");
    scroll.append(this.channelList);
    this.chooser.append(dialogHeader, chooserTools, scroll);
    this.legend = make("div", null, "mental-legend");
    this.legend.setAttribute("aria-label", "Plotted channels");
    this.plotArea = make("div", null, "mental-plot");
    this.plotArea.tabIndex = 0;
    this.plotArea.setAttribute("role", "group");
    this.plotArea.setAttribute("aria-label", "Mental state plot. Use left and right arrows to inspect cycles. Enter pins the values. Escape releases them.");
    this.host = make("div", null, "mental-canvas");
    this.tooltip = make("div", null, "mental-tooltip");
    this.tooltip.setAttribute("role", "status");
    this.tooltip.hidden = true;
    this.plotArea.append(this.host, this.tooltip);
    this.empty = make("p", null, "mental-empty");
    this.element.append(header, this.chooser, this.legend, this.empty, this.plotArea);
    this.channelButton.onclick = () => this.openChooser();
    this.search.oninput = () => this.renderChooser();
    this.chooser.onclose = () => {
      this.channelButton.setAttribute("aria-expanded", "false");
      this.channelButton.focus();
    };
    reset.onclick = () => { this.selected = new Set(defaults); this.saveChannels(); this.renderChooser(); };
    clear.onclick = () => { this.selected.clear(); this.saveChannels(); this.renderChooser(); };
    this.scale.onchange = () => { localStorage.setItem(savedScale, this.scale.value); this.refresh(); };
    this.plotArea.onkeydown = (event) => this.inspectByKeyboard(event);
    this.plotArea.onblur = () => { if (!this.pinned) this.tooltip.hidden = true; };
    this.plotArea.onpointerleave = () => { if (!this.pinned) this.tooltip.hidden = true; };
    this.plotArea.onpointerdown = (event) => {
      this.press = { x: event.clientX, y: event.clientY };
    };
    this.plotArea.onpointerup = (event) => {
      if (!this.press || this.tooltip.contains(event.target) || this.tooltip.hidden) return;
      if (Math.hypot(event.clientX - this.press.x, event.clientY - this.press.y) < 4) this.togglePin();
      this.press = null;
    };
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.host);
    signal.addEventListener("abort", () => {
      this.observer.disconnect();
      this.plot?.destroy();
      this.plot = null;
      if (this.chooser.open) this.chooser.close();
    }, { once: true });
  }

  resize() {
    const width = this.host.clientWidth, height = this.host.clientHeight;
    if (this.plotArea.hidden || !this.cycles.length || width <= 30 || height <= 25) return;
    if (!this.plot) this.createPlot(width, height);
    else if (width !== this.plot.width || height !== this.plot.height) this.plot.setSize({ width, height });
  }

  setCycles(cycles) {
    this.cycles = [...cycles].sort((a, b) => a.tick - b.tick);
    this.refresh();
    if (this.chooser.open) this.renderChooser();
  }

  openChooser() {
    this.renderChooser();
    this.channelButton.setAttribute("aria-expanded", "true");
    this.chooser.showModal();
    this.search.focus();
  }

  saveChannels() {
    localStorage.setItem(savedChannels, [...this.selected].join(","));
    this.refresh();
  }

  renderChooser() {
    const query = this.search.value.trim().toLowerCase();
    const matches = this.channels.filter((c) =>
      (c.label + " " + c.key + " " + c.description + " " + groupLabel(c.group) + " #" + c.position)
        .toLowerCase().includes(query));
    const tree = document.createDocumentFragment();
    for (const group of new Set([...Object.keys(groups), ...matches.map((c) => c.group)])) {
      const entries = matches.filter((c) => c.group === group);
      if (!entries.length) continue;
      const section = make("fieldset");
      section.append(make("legend", groupLabel(group)));
      for (const channel of entries) {
        const label = make("label");
        const check = make("input");
        check.type = "checkbox"; check.checked = this.selected.has(channel.key);
        check.value = channel.key;
        const help = [channel.description, "Bounds " + boundsLabel(channel), "Vector index " + channel.position].filter(Boolean).join(" · ");
        check.setAttribute("aria-description", help);
        label.title = help;
        check.onchange = () => {
          if (check.checked) this.selected.add(channel.key);
          else this.selected.delete(channel.key);
          this.saveChannels();
        };
        label.append(check, make("span", channel.label), make("small", "#" + channel.position));
        section.append(label);
      }
      tree.append(section);
    }
    if (!matches.length) tree.append(make("p", "No channels match this search.", "mental-empty"));
    this.channelList.replaceChildren(tree);
  }

  color(key) {
    if (!this.colors.has(key)) this.colors.set(key, colors[this.colors.size % colors.length]);
    return this.colors.get(key);
  }

  refresh() {
    this.plot?.destroy();
    this.plot = null;
    this.pinned = false;
    this.tooltip.classList.remove("pinned");
    this.tooltip.hidden = true;
    this.active = this.channels.filter((c) => this.selected.has(c.key));
    this.channelButton.textContent = "Choose channels (" + this.active.length + ")";
    this.dialogCount.textContent = this.active.length + " selected · " + this.channels.length + " channels";
    this.legend.replaceChildren();
    const swatches = this.active.slice(0, 6);
    for (const c of swatches) {
      const chip = button(c.label, "Remove " + c.label);
      chip.style.setProperty("--series", this.color(c.key));
      chip.title = groupLabel(c.group) + " · " + boundsLabel(c) + (c.description ? " · " + c.description : "");
      chip.onclick = () => { this.selected.delete(c.key); this.saveChannels(); };
      this.legend.append(chip);
    }
    if (this.active.length > swatches.length) {
      const more = button("+" + (this.active.length - swatches.length), "Inspect all selected channels");
      more.onclick = () => this.openChooser();
      this.legend.append(more);
    }
    const recorded = this.cycles.filter((c) => c.mental != null).length;
    this.coverage.textContent = recorded + " / " + this.cycles.length + " cycles recorded";
    let message = "";
    if (!this.cycles.length) message = "Select cycles to inspect their mental state.";
    else if (!recorded) message = "The selected cycles have no recorded mental state.";
    else if (!this.active.length) message = "Choose at least one channel to plot.";
    else if (!this.active.some((c) => this.cycles.some((r) => r.mental?.[c.index] != null))) {
      message = "The selected channels have no recorded values in these cycles.";
    }
    this.empty.textContent = message;
    this.empty.hidden = !message;
    this.plotArea.hidden = Boolean(message);
    if (!message) this.resize();
  }

  createPlot(width, height) {
    const series = [{}];
    const columns = [this.cycles.map((row, i) => i)];
    for (const c of this.active) {
      // Separate relationship lines by referent so two people never share one trend.
      const relationship = c.group === "state_relationship";
      const targets = relationship ? new Set(this.cycles.filter((r) => r.mental?.[c.index] != null).map((r) => r.relationship_entity_id)) : [null];
      let n = 0;
      for (const entity of targets) {
        columns.push(this.cycles.map((r) => relationship && r.relationship_entity_id !== entity ? null : (r.mental?.[c.index] ?? null)));
        series.push({ label: c.label, stroke: this.color(c.key), width: 1.8, spanGaps: false,
          dash: n++ % 2 ? [4, 3] : [], points: { show: this.cycles.length <= 60, size: 5 } });
      }
    }
    const domainMin = Math.min(...this.active.map((c) => c.minimum));
    const domainMax = Math.max(...this.active.map((c) => c.maximum));
    const yRange = (_plot, min, max) => {
      if (this.scale.value === "bounds") return [domainMin, domainMax];
      const pad = min === max ? Math.max((domainMax - domainMin) * .02, .0001) : (max - min) * .1;
      return [min - pad, max + pad];
    };
    const opts = {
      width, height,
      padding: [12, 14, 0, 0], series, legend: { show: false },
      scales: { x: { time: false, range: (_u, lo, hi) => lo === hi ? [lo - .5, hi + .5] : [lo, hi] }, y: { range: yRange } },
      axes: [
        { ...axisStyle, size: 23, grid: { show: false },
          splits: (u, _idx, lo, hi) => {
            const first = Math.max(0, Math.ceil(lo)), last = Math.min(this.cycles.length - 1, Math.floor(hi));
            const stride = Math.max(1, Math.ceil((last - first + 1) / Math.max(1, Math.floor((u.width - 65) / 75))));
            const ticks = [];
            for (let i = first; i <= last; i += stride) ticks.push(i);
            return ticks;
          },
          values: (_u, ticks) => ticks.map((index) => "#" + this.cycles[index].tick) },
        { ...axisStyle, size: 62, space: 37, values: (_u, ticks) => ticks.map((v) => number.format(v)) },
      ],
      cursor: { drag: { x: true, y: false }, y: false, points: { size: 7 }, focus: { prox: -1 } },
      hooks: { setCursor: [(u) => this.inspectCursor(u)] },
    };
    this.plot = new uPlot(opts, columns, this.host);
  }

  inspectByKeyboard(event) {
    if (!this.plot || !["ArrowLeft", "ArrowRight", "Home", "End", "Escape","Enter"].includes(event.key)) return;
    event.preventDefault();
    if (event.key === "Enter" && !this.tooltip.hidden) { this.togglePin(); return; }
    this.pinned = false;
    this.tooltip.classList.remove("pinned");
    if (event.key === "Escape") { this.tooltip.hidden = true; return; }
    const { min, max } = this.plot.scales.x;
    const first = Math.max(0, Math.ceil(min)), last = Math.min(this.cycles.length - 1, Math.floor(max));
    let index = this.plot.cursor.idx ?? first;
    if (event.key === "Home") index = first;
    else if (event.key === "End") index = last;
    else if (event.key !== "Enter") index += event.key === "ArrowRight" ? 1 : -1;
    index = Math.max(first, Math.min(last, index));
    this.plot.setCursor({ left: this.plot.valToPos(index, "x"), top: 20 });
    if (event.key === "Enter") this.togglePin();
  }

  togglePin() {
    this.pinned = !this.pinned;
    this.tooltip.classList.toggle("pinned", this.pinned);
    this.pinHint.textContent = this.pinned ? "Pinned · click plot to release" : "Click plot to pin";
    if (this.pinned) this.tooltip.scrollTop = 0;
  }

  inspectCursor(plot) {
    if (this.pinned) return;
    if (plot.cursor.left < 0 || plot.cursor.idx == null) { this.tooltip.hidden = true; return; }
    const cycle = this.cycles[plot.cursor.idx];
    const head = make("strong", "Cycle #" + cycle.tick);
    const at = make("small", cycle.at ? cycle.at.replace("T", " ") : "World time unavailable");
    const table = make("dl");
    for (const c of this.active) {
      const name = make("dt", c.label);
      name.style.setProperty("--series", this.color(c.key));
      const value = cycle.mental?.[c.index];
      const result = make("dd", value == null ? "Not recorded" : number.format(value));
      if (value != null) result.title = String(value);
      table.append(name, result);
    }
    this.tooltip.replaceChildren(head, at, table);
    if (this.active.some((c) => c.group === "state_relationship")) {
      this.tooltip.append(make("small", cycle.relationship_entity_id == null ? "No recorded relationship entity" : "Relationship entity #" + cycle.relationship_entity_id));
    }
    this.pinHint = make("small", "Click plot to pin", "mental-pin-hint");
    this.tooltip.append(this.pinHint);
    this.tooltip.classList.toggle("on-left", plot.cursor.left > plot.bbox.width / uPlot.pxRatio / 2);
    this.tooltip.hidden = false;
  }
}
