import dagre from "@dagrejs/dagre";
import { type Node, type XYPosition, Position } from "@xyflow/react";
import { name, groups, type Item, type Link, type Layout } from "./data";
export const width = 284;
export type Tile = Node<{ item: Item; vertical: boolean; lines: number; active: boolean }, "tile">;
export type MapLayout = {
  nodes: Tile[];
  routes: Map<string, XYPosition[]>;
  columns: { at: number; label: string }[];
  rows: { at: number; label: string }[];
  height: number;
  dense: boolean;
};
export function geometry(items: Item[], links: Link[], mode: Layout, lines: number, selected: string): MapLayout {
  const height = 91 + lines * 19,
    routes = new Map<string, XYPosition[]>(),
    vertical = mode === "Top down";
  const nodes: Tile[] = items.map((item) => ({
    id: item.id,
    type: "tile",
    position: { x: 0, y: 0 },
    zIndex: 2,
    width,
    height,
    data: { item, vertical, lines, active: false },
    ariaLabel: name(item),
    sourcePosition: vertical ? Position.Bottom : Position.Right,
    targetPosition: vertical ? Position.Top : Position.Left,
  }));
  const dense = (mode === "Top down" || mode === "Dependencies") && (nodes.length > 450 || links.length > 900);
  const result: MapLayout = { nodes, routes, columns: [], rows: [], height, dense };
  if (!nodes.length) return result;
  if (!dense && (vertical || mode === "Dependencies")) {
    const graph = new dagre.graphlib.Graph();
    graph.setGraph({
      rankdir: vertical ? "TB" : "LR",
      ranksep: vertical ? 88 : 135,
      nodesep: 26,
      edgesep: 18,
      ranker: "longest-path",
    });
    for (const node of nodes) graph.setNode(node.id, { width, height });
    for (const e of links) graph.setEdge(e.source, e.target, {});
    dagre.layout(graph);
    for (const node of nodes) {
      const p = graph.node(node.id);
      node.position = { x: p.x - width / 2, y: p.y - height / 2 };
    }
    for (const e of links) routes.set(e.source + "|" + e.target, graph.edge(e.source, e.target).points);
    return result;
  }
  if (dense) {
    // Dagre's crossing minimization stalls on thousands of overlapping prompt references.
    // Layer by shortest undirected distance from the entry node, retaining edge direction.
    const neighbors = new Map(nodes.map((n) => [n.id, [] as { id: string; step: number }[]]));
    for (const link of links) {
      neighbors.get(link.source)!.push({ id: link.target, step: 1 });
      neighbors.get(link.target)!.push({ id: link.source, step: -1 });
    }
    const origin = nodes.find((n) => n.id === selected) || nodes.find((n) => n.data.item.featured) || nodes[0];
    const ranks = new Map([[origin.id, 0]]);
    const queue = [origin.id];
    for (const id of queue) {
      const rank = ranks.get(id)!;
      for (const other of neighbors.get(id)!) {
        if (ranks.has(other.id)) continue;
        ranks.set(other.id, rank + (Math.sign(rank) || other.step));
        queue.push(other.id);
      }
    }
    const layers = new Map<number, Tile[]>();
    const outside = Math.max(...ranks.values()) + 1;
    for (const n of nodes) {
      const rank = ranks.get(n.id) ?? outside;
      if (!layers.has(rank)) layers.set(rank, []);
      layers.get(rank)!.push(n);
    }
    for (const [rank, layer] of layers) {
      layer.sort(
        (a, b) => a.data.item.tick - b.data.item.tick || a.data.item.group.localeCompare(b.data.item.group),
      );
      layer.forEach((n, i) => {
        const row = i - (layer.length - 1) / 2;
        n.position = { x: (vertical ? row : rank) * (width + 110), y: (vertical ? rank : row) * (height + 42) };
      });
    }
    return result;
  }
  const lane = (item: Item) =>
    mode === "Thread lanes" ? item.thread || "No thread" : mode === "Subsystem lanes" ? item.group : "";
  const timed = mode === "By time";
  const buckets = new Map<string, Map<string, Tile[]>>();
  const heights = new Map<string, number>();
  const ordered = [...nodes].sort((a, b) => {
    const x = a.data.item,
      y = b.data.item;
    return (
      (timed ? String(x.timestamp || "").localeCompare(String(y.timestamp || "")) : x.tick - y.tick) ||
      groups.indexOf(x.group) - groups.indexOf(y.group) ||
      x.id.localeCompare(y.id, undefined, { numeric: true })
    );
  });
  for (const node of ordered) {
    const n = node.data.item,
      row = lane(n);
    const key = timed
      ? n.timestamp
        ? n.timestamp.slice(0, 19).replace("T", " ") + (n.timestamp.endsWith("Z") ? " UTC" : " world")
        : "No time"
      : n.tick > 0
        ? "Cycle " + n.tick
        : "Outside cycles";
    if (!buckets.has(key)) buckets.set(key, new Map());
    const cells = buckets.get(key)!;
    if (!cells.has(row)) cells.set(row, []);
    const list = cells.get(row)!;
    list.push(node);
    heights.set(row, Math.max(heights.get(row) || 0, list.length));
  }
  const offsets = new Map<string, number>();
  let y = 0,
    x = 0;
  for (const [row, size] of [...heights].sort(
    ([a], [b]) => groups.indexOf(a) - groups.indexOf(b) || a.localeCompare(b),
  )) {
    offsets.set(row, y);
    if (row) result.rows.push({ at: y, label: row });
    y += size * (height + 32) + 70;
  }
  for (const [column, cells] of buckets) {
    result.columns.push({ at: x, label: column });
    for (const [row, list] of cells)
      list.forEach((node, i) => {
        node.position = { x, y: offsets.get(row)! + i * (height + 32) };
      });
    x += width + 170;
  }
  return result;
}
