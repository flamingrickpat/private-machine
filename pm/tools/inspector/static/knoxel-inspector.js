// A dialog owns its own navigation and embeds the full record and relation views from this ghost.
// The outer workspace keeps its live DOM, selected spans, scroll anchors and filters.
import { api, make } from "./investigation-ui.js";
import { typeColor } from "./record-links.js";

const markerSelector = 'a[href^="#/record/"], [data-knoxel-marker]';
const recordHash = /^#\/record\/(\d+)$/;

function frameSelection(hash) {
  const record = recordHash.exec(hash);
  if (record) return { id: Number(record[1]), mode: "record" };
  if (hash.startsWith("#/relations?")) {
    const id = Number(new URLSearchParams(hash.split("?")[1]).get("record"));
    if (Number.isSafeInteger(id) && id > 0) return { id, mode: "relations" };
  }
  return null;
}

function labelFor(type) {
  return [type.kind, type.subtype === "NoSubtype" ? "" : type.subtype, type.feature_subtype].filter(Boolean).join(" · ");
}

class KnoxelMarkers {
  constructor() {
    this.types = new Map();
    this.pending = new Map();
    this.loading = false;
    this.scheduled = false;
  }

  watch() {
    this.collect(document.body);
    this.observer = new MutationObserver((changes) => {
      for (const change of changes) for (const node of change.addedNodes) this.collect(node);
    });
    this.observer.observe(document.body, { childList: true, subtree: true });
  }

  collect(root) {
    if (!(root instanceof Element)) return;
    if (root.matches(markerSelector)) this.mark(root);
    for (const node of root.querySelectorAll(markerSelector)) this.mark(node);
  }

  mark(node) {
    const id = Number(node.dataset.knoxelMarker || recordHash.exec(node.hash || "")?.[1]);
    if (!Number.isSafeInteger(id) || id < 1) return;
    if (node instanceof HTMLAnchorElement) {
      node.classList.add("knoxel-ref");
      if (!document.documentElement.classList.contains("knoxel-panel")) node.setAttribute("aria-haspopup", "dialog");
    }
    if (this.types.has(id)) { this.paint(node, this.types.get(id)); return; }
    if (!this.pending.has(id)) this.pending.set(id, new Set());
    this.pending.get(id).add(node);
    if (this.loading || this.scheduled) return;
    this.scheduled = true;
    queueMicrotask(() => this.resolve());
  }

  paint(node, type) {
    const color = type ? typeColor(type) : "#75828e";
    if (node instanceof SVGElement) { node.setAttribute("fill", color); return; }
    node.style.setProperty("--knoxel-color", color);
    if (node instanceof HTMLAnchorElement) {
      const description = type ? labelFor(type) : "Reference absent from this ghost";
      node.title = description + " · open knoxel inspector";
    } else {
      node.textContent = type ? labelFor(type) : "Absent from this ghost";
    }
  }

  async resolve() {
    this.scheduled = false;
    this.loading = true;
    try {
      while (this.pending.size) {
        const ids = [...this.pending.keys()].slice(0, 128);
        const answer = await api("api/knoxel-types", { ids: ids.join(",") });
        const records = new Map(answer.items.map((item) => [item.record_id, item]));
        for (const id of ids) {
          const type = records.get(id) || null;
          this.types.set(id, type);
          for (const node of this.pending.get(id)) if (node.isConnected) this.paint(node, type);
          this.pending.delete(id);
        }
      }
    } catch (error) {
      for (const nodes of this.pending.values()) for (const node of nodes) {
        if (node.isConnected) node.setAttribute("title", "Record type unavailable · " + error.message);
      }
      this.pending.clear();
    } finally { this.loading = false; }
  }
}

class KnoxelDialog {
  constructor() {
    this.box = make("dialog", null, "knoxel-dialog");
    this.box.setAttribute("aria-labelledby", "knoxel-dialog-title");
    const top = make("div", null, "knoxel-dialog-bar");
    this.heading = make("h2");
    this.heading.id = "knoxel-dialog-title";
    this.type = make("span", "", "knoxel-type");
    const navigation = make("div", null, "knoxel-dialog-views");
    navigation.setAttribute("role", "group");
    navigation.setAttribute("aria-label", "Knoxel view");
    this.record = make("button", "Record");
    this.graph = make("button", "Relations");
    this.record.onclick = () => this.go(this.id, "record");
    this.graph.onclick = () => this.go(this.id, "relations");
    navigation.append(this.record, this.graph);
    this.separate = make("a", "Open separately ↗");
    this.separate.target = "_blank";
    this.separate.rel = "noopener";
    const close = make("button", "Close", "knoxel-close");
    close.onclick = () => this.box.close();
    top.append(this.heading, this.type, navigation, this.separate, close);
    this.frame = make("iframe", null, "knoxel-frame");
    this.box.append(top, this.frame);
    this.frame.onload = () => {
      const child = this.frame.contentWindow;
      if (!child || !this.box.open) return;
      child.addEventListener("hashchange", () => this.sync(child.location.hash));
      child.document.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && !event.defaultPrevented) {
          event.preventDefault();
          this.box.close();
        }
      });
      this.sync(child.location.hash);
    };
    this.box.addEventListener("close", () => {
      this.box.remove();
      if (this.opener?.isConnected) this.opener.focus({ preventScroll: true });
    });
    this.box.addEventListener("click", (event) => {
      if (event.target !== this.box) return;
      const bounds = this.box.getBoundingClientRect();
      if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) this.box.close();
    });
  }

  open(id, opener) {
    this.opener = opener;
    document.body.append(this.box);
    this.box.showModal();
    this.go(id, "record");
  }

  go(id, mode) {
    const url = new URL(location.href);
    url.searchParams.set("embedded", "1");
    url.searchParams.set("knoxel_panel", "1");
    url.hash = mode === "relations" ? "/relations?record=" + id : "/record/" + id;
    this.sync(url.hash);
    this.frame.contentWindow.location.replace(url.href);
  }

  sync(hash) {
    const selection = frameSelection(hash);
    if (!selection) return;
    this.id = selection.id;
    this.heading.textContent = "Knoxel #" + this.id;
    const type = make("span", "Reading type…", "knoxel-type");
    type.dataset.knoxelMarker = this.id;
    this.type.replaceWith(type);
    this.type = type;
    this.frame.title = (selection.mode === "record" ? "Record" : "Relations") + " for knoxel " + this.id;
    this.graph.setAttribute("aria-pressed", String(selection.mode === "relations"));
    this.record.setAttribute("aria-pressed", String(selection.mode === "record"));
    const url = new URL(location.href);
    url.searchParams.delete("embedded");
    url.searchParams.delete("knoxel_panel");
    url.hash = hash;
    this.separate.href = url.href;
  }
}

export function installKnoxelInspector() {
  const inDialog = new URLSearchParams(location.search).get("knoxel_panel") === "1";
  if (inDialog) document.documentElement.classList.add("knoxel-panel");
  new KnoxelMarkers().watch();
  document.addEventListener("click", (event) => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || !(event.target instanceof Element)) return;
    const anchor = event.target.closest("a[href]");
    if (anchor?.target === "_blank") return;
    if (inDialog) {
      // Other destinations keep their full workspace chrome and open beside the investigation.
      if (anchor && anchor.hash.startsWith("#/") && !frameSelection(anchor.hash)) {
        const url = new URL(anchor.href);
        url.searchParams.delete("embedded");
        url.searchParams.delete("knoxel_panel");
        anchor.href = url.href;
        anchor.target = "_blank";
        anchor.rel = "noopener";
      }
      return;
    }
    const row = anchor ? null : event.target.closest("tr[data-knoxel-row]");
    const record = anchor && recordHash.exec(anchor.getAttribute("href"));
    const id = Number(record?.[1] || row?.dataset.knoxelRow);
    if (!Number.isSafeInteger(id) || id < 1) return;
    event.preventDefault();
    event.stopPropagation();
    new KnoxelDialog().open(id, anchor || row.querySelector("a"));
  }, true);
}
