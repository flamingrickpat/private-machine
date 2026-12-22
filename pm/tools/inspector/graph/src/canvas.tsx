import { memo, useEffect, useMemo, useState, type CSSProperties, type ReactNode } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  Handle,
  Position,
  MarkerType,
  BaseEdge,
  getBezierPath,
  useViewport,
  useNodesState,
  type NodeProps,
  type Edge,
  type EdgeProps,
  type ReactFlowInstance,
  type XYPosition,
} from "@xyflow/react";
import { curveBasis, line } from "d3-shape";
import * as T from "@radix-ui/react-tooltip";
import { Layers, Database, Zap, LocateFixed, Maximize2 } from "lucide-react";
import { name, subtype, color, title, type Evidence, type Layout, type Link } from "./data";
import { geometry, width, type Tile, type MapLayout } from "./layout";

export function Tip({ text, children }: { text: string; children: ReactNode }) {
  return (
    <T.Root open={text ? undefined : false}>
      <T.Trigger asChild>{children}</T.Trigger>
      <T.Portal>
        <T.Content className="gx-tip" sideOffset={8} collisionPadding={14}>
          {text}
          <T.Arrow />
        </T.Content>
      </T.Portal>
    </T.Root>
  );
}
const Card = memo(function Card({ data }: NodeProps<Tile>) {
  const n = data.item;
  const [open, expand] = useState(false);
  const Icon = n.role === "record" ? Database : n.role === "operation" ? Zap : Layers;
  const meta =
    n.role === "record"
      ? [n.lineage, subtype(n)].filter(Boolean).join(" · ")
      : n.label.toLowerCase() === n.group.toLowerCase()
        ? title(n.kind)
        : n.group;
  const text = n.content || n.details[0] || n.label;
  return (
    <>
      <Handle type="target" id="in" position={data.vertical ? Position.Top : Position.Left} />
      <Handle type="target" id="reverse-in" position={data.vertical ? Position.Bottom : Position.Right} />
      <Tip
        text={
          open
            ? ""
            : [name(n), meta, n.status, text.slice(0, 900) + (text.length > 900 ? "…" : "")]
                .filter(Boolean)
                .join("\n")
        }
      >
        <div
          className={"gx-node " + n.role + (data.active ? " active" : "") + (open ? " reading" : "")}
          style={{ "--tint": color(n), "--lines": data.lines } as CSSProperties}
          data-id={n.id}
        >
          <div className="gx-name">
            <Icon size={16} />
            <strong>{n.role === "record" ? title(n.kind) : name(n)}</strong>
            {n.role === "record" && <b className="gx-id">#{n.record_id}</b>}
            <button
              className="gx-expand nodrag nopan"
              aria-expanded={open}
              aria-label={(open ? "Collapse " : "Read full text of ") + name(n)}
              onClick={(e) => {
                e.stopPropagation();
                expand(!open);
              }}
            >
              {open ? "−" : "+"}
            </button>
          </div>
          {meta && <div className="gx-meta">{meta}</div>}
          <div
            className={"gx-copy" + (open ? " nowheel nodrag nopan" : "")}
            style={{ WebkitLineClamp: data.lines + (meta ? 0 : 1) }}
          >
            {text}
          </div>
          <div className="gx-foot">
            <span>{n.tick > 0 ? "Cycle " + n.tick : "Outside cycles"}</span>
            <b>{title(n.status)}</b>
          </div>
        </div>
      </Tip>
      <Handle type="source" id="out" position={data.vertical ? Position.Bottom : Position.Right} />
      <Handle type="source" id="reverse-out" position={data.vertical ? Position.Top : Position.Left} />
    </>
  );
});
type Wire = Edge<{ points?: XYPosition[]; links: Link[]; highlight: boolean; height: number }, "wire">;
function Curve(props: EdgeProps<Wire>) {
  const { id, markerEnd, data, style, sourceX, sourceY, targetX, targetY } = props;
  const points = data?.points;
  let [path, x, y] = getBezierPath(props);
  if (
    points &&
    points.length >= 3 &&
    Math.abs(points[0].x - sourceX) < 10 &&
    Math.abs(points[0].y - sourceY) < 10 &&
    Math.abs(points.at(-1)!.x - targetX) < 10 &&
    Math.abs(points.at(-1)!.y - targetY) < 10
  ) {
    path = line<XYPosition>()
      .x((p) => p.x)
      .y((p) => p.y)
      .curve(curveBasis)(points)!;
    const mid = points[Math.floor(points.length / 2)];
    x = mid.x;
    y = mid.y;
  } else if (props.sourcePosition === props.targetPosition) {
    // Two cards in one cycle share a column. Route outside the row of cards.
    if (props.sourcePosition === Position.Right) {
      const bend = 88 + Math.min(100, Math.abs(sourceY - targetY) * 0.08);
      path = `M${sourceX} ${sourceY} C${sourceX + bend} ${sourceY} ${targetX + bend} ${targetY} ${targetX} ${targetY}`;
      x = (sourceX + targetX) / 2 + bend * 0.75;
      y = (sourceY + targetY) / 2;
    } else {
      path = `M${sourceX} ${sourceY} C${sourceX} ${sourceY + 88} ${targetX} ${targetY + 88} ${targetX} ${targetY}`;
      x = (sourceX + targetX) / 2;
      y = (sourceY + targetY) / 2 + 66;
    }
  } else if (data && Math.abs(sourceX - targetX) > width && Math.abs(sourceY - targetY) < 4) {
    // A reference can skip a cycle. Keep the arrow and its label clear of intermediate cards.
    const dx = Math.sign(targetX - sourceX) * 48;
    y = sourceY - data.height / 2 - 13;
    x = (sourceX + targetX) / 2;
    path = `M${sourceX} ${sourceY} C${sourceX + dx} ${sourceY} ${sourceX + dx} ${y} ${sourceX + 2 * dx} ${y}
      H${targetX - 2 * dx} C${targetX - dx} ${y} ${targetX - dx} ${targetY} ${targetX} ${targetY}`;
  }
  let label =
    data?.links
      .map((e) =>
        e.label
          .replace("metadata.", "")
          .replace("lineage.", "")
          .replace(/ ids?$/, ""),
      )
      .join(" · ") || "";
  if (data?.links.length === 1 && data.links[0].basis === "supersedes_id" && Math.abs(sourceX - targetX) > width) {
    label = "#" + props.source.slice(2) + " supersedes #" + props.target.slice(2);
  }
  return (
    <>
      <title>{data?.links.map((e) => e.label + " · " + e.basis).join("\n")}</title>
      <BaseEdge id={id} path={path} markerEnd={markerEnd} style={style} interactionWidth={14} />
      {data?.highlight && label && (
        <text className="gx-edge-label" x={x} y={y - 5} textAnchor="middle">
          {label.length > 19 && Math.abs(sourceX - targetX) < width ? label.slice(0, 18) + "…" : label}
        </text>
      )}
    </>
  );
}
const nodeTypes = { tile: Card },
  edgeTypes = { wire: Curve };
function Axes({ layout }: { layout: MapLayout }) {
  const { x, y, zoom } = useViewport();
  if (zoom < 0.26) return null;
  return (
    <div className="gx-axes">
      {layout.columns.map((c) => (
        <span key={c.label} style={{ left: x + (c.at + width / 2) * zoom, maxWidth: 440 * zoom }}>
          {c.label}
        </span>
      ))}
      {layout.rows.map((r) => (
        <b key={r.label} style={{ top: y + (r.at - 18) * zoom }}>
          {r.label}
        </b>
      ))}
    </div>
  );
}
type Props = {
  data: Evidence;
  mode: Layout;
  lines: number;
  selected: string;
  focus: number;
  choose: (id: string) => void;
  inspect: (links: Link[]) => void;
};
export function Canvas({ data, mode, lines, selected, focus, choose, inspect }: Props) {
  const layout = useMemo(() => geometry(data.nodes, data.edges, mode, lines, selected), [data, mode, lines]);
  const [api, setApi] = useState<ReactFlowInstance<Tile, Wire>>();
  const [tiles, setTiles, onNodesChange] = useNodesState<Tile>(layout.nodes);
  const [hover, setHover] = useState("");
  const [edgeHover, highlightEdge] = useState("");
  const [labels, setLabels] = useState(false);
  const [mini, setMini] = useState(false);
  useEffect(() => {
    setTiles(layout.nodes);
    setHover("");
    highlightEdge("");
  }, [layout]);
  function center() {
    const target = tiles.find((n) => n.id === selected) || tiles[0];
    if (target && api)
      void api.setCenter(target.position.x + width / 2, target.position.y + layout.height / 2, {
        zoom: Math.min(1.05, Math.max(0.66, (document.querySelector(".gx-map")?.clientWidth || 980) / 1080)),
        duration: 180,
      });
  }
  useEffect(() => {
    if (!api) return;
    const frame = requestAnimationFrame(() => {
      const target = layout.nodes.find((n) => n.id === selected) || layout.nodes[0];
      if (!target) return;
      if (layout.nodes.length <= 6 && (!focus || window.innerWidth > 900))
        void api.fitView({ padding: 36, maxZoom: 1.04, minZoom: 0.62 });
      else
        void api.setCenter(target.position.x + width / 2, target.position.y + layout.height / 2, {
          zoom: Math.min(
            1,
            Math.max(
              window.innerWidth <= 900 ? 0.95 : 0.76,
              (document.querySelector(".gx-map")?.clientWidth || 980) / 1170,
            ),
          ),
          duration: 100,
        });
    });
    return () => cancelAnimationFrame(frame);
  }, [layout, api, focus]);
  const nodes = useMemo(() => {
    const emphasis = new Set<string>();
    if (hover || edgeHover) {
      for (const edge of data.edges) {
        if (
          edgeHover
            ? edge.source + "|" + edge.target === edgeHover
            : edge.source === hover || edge.target === hover
        ) {
          emphasis.add(edge.source);
          emphasis.add(edge.target);
        }
      }
    }
    return tiles.map((n) => {
      const active = n.id === selected;
      const dim = emphasis.size > 0 && !emphasis.has(n.id);
      if (!dim && !active) return n;
      return { ...n, data: { ...n.data, active }, style: { opacity: dim ? 0.36 : 1 }, zIndex: active ? 3 : 2 };
    });
  }, [tiles, selected, hover, edgeHover, data]);
  const wires = useMemo(() => {
    const positions = new Map(tiles.map((n) => [n.id, n.position]));
    const axis = mode === "Top down" ? "y" : "x";
    const map = new Map<string, Link[]>();
    for (const e of data.edges) {
      const key = e.source + "|" + e.target;
      if (!map.has(key)) map.set(key, []);
      map.get(key)!.push(e);
    }
    const active = hover || selected;
    const degree = data.edges.filter((e) => e.source === active || e.target === active).length;
    const edges: Wire[] = [];
    for (const [key, links] of map) {
      const { source, target } = links[0],
        hot = edgeHover ? key === edgeHover : source === active || target === active;
      const stroke = hot ? (source === active ? "#0c846d" : "#2266cc") : "#9daec0";
      const start = positions.get(source),
        end = positions.get(target);
      if (!start || !end) continue;
      const distance = end[axis] - start[axis];
      edges.push({
        id: key,
        type: "wire",
        source,
        target,
        sourceHandle: distance < -1 ? "reverse-out" : "out",
        targetHandle: distance <= 1 ? "reverse-in" : "in",
        markerEnd: { type: MarkerType.ArrowClosed, color: stroke, width: 16, height: 16 },
        zIndex: hot ? 1 : 0,
        style: {
          stroke,
          strokeWidth: hot ? 1.9 : 1.3,
          opacity: hot ? (degree > 12 && !edgeHover ? 0.66 : 1) : edgeHover || hover ? 0.09 : 0.44,
          strokeDasharray: links.every((e) => e.inferred) ? "6 5" : undefined,
        },
        data: {
          links,
          height: layout.height,
          points: layout.routes.get(key),
          highlight: labels || (hot && map.size < 16) || (!!hover && hot) || edgeHover === key,
        },
      });
    }
    return edges;
  }, [layout, data, tiles, mode, selected, hover, labels, edgeHover]);
  const hovered = wires.find((e) => e.id === edgeHover);
  return (
    <div
      className="gx-map"
      onKeyDown={(e) => {
        if (e.key !== "Enter" || !(e.target instanceof HTMLElement) || !e.target.matches(".react-flow__node"))
          return;
        const key = e.target.querySelector<HTMLElement>(".gx-node")?.dataset.id;
        if (key) choose(key);
      }}
    >
      <ReactFlow<Tile, Wire>
        nodes={nodes}
        edges={wires}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onInit={setApi}
        onNodesChange={onNodesChange}
        onNodeClick={(_, n) => choose(n.id)}
        onNodeDoubleClick={(_, n) => {
          choose(n.id);
          void api?.setCenter(n.position.x + width / 2, n.position.y + layout.height / 2, {
            zoom: 1.12,
            duration: 150,
          });
        }}
        onEdgeClick={(_, e) => inspect(e.data!.links)}
        onEdgeMouseEnter={(_, e) => highlightEdge(e.id)}
        onEdgeMouseLeave={() => highlightEdge("")}
        onNodeMouseEnter={(_, n) => setHover(n.id)}
        onNodeMouseLeave={() => setHover("")}
        onNodeDragStart={() => setHover("")}
        onNodeDragStop={() => setHover("")}
        nodesConnectable={false}
        elementsSelectable={false}
        deleteKeyCode={null}
        minZoom={0.001}
        maxZoom={2.2}
        onlyRenderVisibleElements={nodes.length > 100}
      >
        <Background gap={17} size={1.1} color="#c6d6e8" />
        <Controls showInteractive={false} fitViewOptions={{ padding: 32, maxZoom: 1.1 }} />
        {mini && (
          <MiniMap
            pannable
            zoomable
            nodeColor={(n) => color((n as Tile).data.item)}
            maskColor="#e0eaf595"
            maskStrokeColor="#2972c3"
            maskStrokeWidth={2}
          />
        )}
        <Axes layout={layout} />
      </ReactFlow>
      <div className="gx-map-tools">
        <button onClick={center} title="Center selected node">
          <LocateFixed size={16} />
          Center
        </button>
        <button onClick={() => api?.fitView({ padding: 32, maxZoom: 1.1 })}>
          <Maximize2 size={15} />
          Fit graph
        </button>
        <button aria-pressed={mini} onClick={() => setMini(!mini)}>
          Map
        </button>
        <button aria-pressed={labels} onClick={() => setLabels(!labels)}>
          Labels
        </button>
      </div>
      {hovered && (
        <div className="gx-link-tip">
          {hovered.data?.links.map((e) => (
            <div key={e.label}>
              <b>
                {e.inferred ? "Inferred · " : ""}
                {e.label}
              </b>{" "}
              {e.basis}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
