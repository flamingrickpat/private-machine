import { api } from "./investigation-ui.js";
import { typeColor } from "./record-links.js";

export type Item = {
  id: string;
  role: "record" | "operation" | "workspace";
  tick: number;
  kind: string;
  subtype: string;
  feature_subtype: string;
  label: string;
  content: string;
  group: string;
  timestamp: string | null;
  record_id: number | null;
  span_id: string;
  call: string;
  agent: string;
  build: string;
  memory: boolean;
  featured: boolean;
  thread: string;
  status: string;
  lineage?: string;
  details: string[];
};
export type Link = {
  source: string;
  target: string;
  label: string;
  basis: string;
  inferred: boolean;
  relation: string;
};
export type Evidence = { nodes: Item[]; edges: Link[]; cycles: number[]; notes: string[] };
export type Cycle = { tick: number; summary: string; slot: string; at: string; started: string | null };
type Profile = { cycles: Cycle[]; next_cycle_offset: number | null };
export type Label = {
  record_id: number;
  kind: string;
  subtype: string;
  tick_id: number;
  preview: string;
  timestamp: string | null;
  historical: boolean;
  in_checkpoint: boolean;
};
export type Count = { name: string; count: number };
export type Neighborhood = {
  focus: Label | null;
  nodes: Label[];
  contents: Record<number, { text: string; feature_subtype: string; status: string }>;
  edges: { source_id: number; target_id: number; field: string }[];
  fields: Count[];
  kinds: Count[];
  incoming: number;
  outgoing: number;
};
export const title = (s: string) => s.replaceAll("_", " ").replace(/([a-z])([A-Z])/g, "$1 $2");
export const subtype = (n: Item) =>
  [n.subtype, n.feature_subtype]
    .filter((s) => s && s !== "NoSubtype" && s !== n.kind)
    .map(title)
    .join(" · ");
export const name = (n: Item) => (n.role === "record" ? title(n.kind) + " #" + n.record_id : n.label);
export function stamp(n: Item) {
  if (!n.timestamp) return "";
  if (!/(Z|[+-]\d\d:\d\d)$/.test(n.timestamp)) return n.timestamp.replace("T", " ").slice(0, 19) + " · world";
  return new Date(n.timestamp).toLocaleString(undefined, { hour12: false }) + " · local";
}
export const color = (n: Item) =>
  n.role === "workspace" ? "#14685e" : n.role === "operation" ? "#204783" : typeColor(n);
export const matches = (n: Item, q: string) =>
  [n.id, n.kind, n.label, n.group, subtype(n), n.status, n.content, ...n.details]
    .join(" ")
    .toLowerCase()
    .includes(q.toLowerCase());
export async function catalog(signal: AbortSignal) {
  let offset: number | null = 0;
  const cycles: Cycle[] = [];
  do {
    const page: Profile = await api("api/profile", { cycle_offset: offset }, signal);
    cycles.push(...page.cycles);
    offset = page.next_cycle_offset;
  } while (offset !== null);
  return cycles.sort((a, b) => b.tick - a.tick);
}

export function combine(pages: Neighborhood[], lineage: boolean): Evidence {
  const nodes = new Map<string, Item>(),
    edges = new Map<string, Link>();
  for (const page of pages) {
    for (const row of page.nodes) {
      const id = "k:" + row.record_id,
        full = page.contents[row.record_id];
      nodes.set(id, {
        id,
        record_id: row.record_id,
        role: "record",
        kind: row.kind,
        group: row.kind,
        subtype: row.subtype,
        feature_subtype: full?.feature_subtype || "",
        tick: row.tick_id,
        timestamp: row.timestamp,
        content: full?.text || row.preview,
        label: row.kind,
        span_id: "",
        agent: "",
        call: "",
        build: "",
        memory: false,
        featured: true,
        thread: "",
        status: row.historical ? "Historical" : row.in_checkpoint ? full?.status || "" : "Missing",
        details: [],
      });
    }
    for (const e of page.edges) {
      const source = "k:" + e.source_id,
        target = "k:" + e.target_id;
      edges.set([source, target, e.field].join("|"), {
        source,
        target,
        label: title(e.field),
        basis: e.field,
        inferred: false,
        relation: "reference",
      });
    }
  }
  if (lineage) {
    // Similar wording alone does not connect revisions. State both ends on the cards.
    for (const link of edges.values()) {
      const from = nodes.get(link.source)!,
        to = nodes.get(link.target)!;
      if (link.basis === "supersedes_id") {
        from.details.push("Supersedes #" + to.record_id);
        to.details.push("Replaced by #" + from.record_id);
      } else if (link.basis === "owner_ids") {
        from.details.push("Owner #" + to.record_id);
        to.details.push("Owns #" + from.record_id);
      } else if (link.basis === "precursor_ids") {
        from.details.push("Precursor #" + to.record_id);
        to.details.push("Precursor of #" + from.record_id);
      }
    }
    for (const row of pages[0].nodes) {
      const item = nodes.get("k:" + row.record_id)!;
      item.lineage = item.details.join(" · ") || "No recorded family link";
    }
  }
  return { nodes: [...nodes.values()], edges: [...edges.values()], cycles: [], notes: [] };
}
export const isOmission = (e: Link) => e.label === "omitted";
export const edgeKind = (e: Link) => (isOmission(e) ? "omitted" : e.relation);
export const layouts = [
  "Dependencies",
  "By cycle",
  "By time",
  "Subsystem lanes",
  "Thread lanes",
  "Top down",
] as const;
export type Layout = (typeof layouts)[number];
export const groups = [
  "Intake",
  "Triage",
  "Memory",
  "Appraisal",
  "Intentions",
  "Expectations",
  "Codelets",
  "Structures",
  "Attention",
  "Workspace",
  "Experience",
  "Action selection",
  "Routing",
  "Dialogue",
  "Thought",
  "Execution",
];
export function counts(names: string[]): Count[] {
  const map = new Map<string, number>();
  for (const name of names) if (name) map.set(name, (map.get(name) || 0) + 1);
  return [...map].map(([name, count]) => ({ name, count })).sort((a, b) => a.name.localeCompare(b.name));
}
export function localGraph(data: Evidence, selected: string, mode: string) {
  const ids = new Set([selected]);
  for (let depth = 0; depth < data.nodes.length; depth++) {
    const size = ids.size,
      next = new Set<string>();
    for (const e of data.edges) {
      if (mode !== "Downstream" && ids.has(e.target)) next.add(e.source);
      if (mode !== "Upstream" && ids.has(e.source)) next.add(e.target);
    }
    for (const key of next) ids.add(key);
    if (ids.size === size || mode === "Neighbors") break;
  }
  return ids;
}
