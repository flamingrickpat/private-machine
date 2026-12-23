import { useEffect, useMemo, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import {
  ReactFlow,
  Background,
  Controls,
  Handle,
  Position,
  BaseEdge,
  EdgeText,
  type EdgeProps,
  type NodeProps,
} from "@xyflow/react";
import { line, curveBasis } from "d3-shape";
import * as T from "@radix-ui/react-tooltip";
import {
  Network,
  ChevronRight,
  RotateCcw,
  Target,
  Database,
  Zap,
  Layers,
  Boxes,
  MessageSquare,
  ArrowRight,
  SlidersHorizontal,
  X,
  FlaskConical,
  Check,
  Route as RouteIcon,
  Info,
  GitFork,
  PanelLeft,
  TriangleAlert,
} from "lucide-react";
import {
  buildGraph,
  label,
  title,
  describe,
  type Config,
  type Route,
  type Choices,
  type Report,
  type PlanNode,
  type Link,
  type Card,
} from "./graph";
import "@xyflow/react/dist/style.css";
import "@fontsource-variable/inter/index.css";
import "./style.css";

const social = location.pathname === "/door/";
function Hint({ text, children }: { text: string; children: ReactNode }) {
  return (
    <T.Root>
      <T.Trigger asChild>{children}</T.Trigger>
      <T.Portal>
        <T.Content className="tip" sideOffset={7}>
          {text}
          <T.Arrow />
        </T.Content>
      </T.Portal>
    </T.Root>
  );
}
function Tile({ data }: NodeProps<PlanNode>) {
  const Icon = {
    Evidence: Database,
    Action: Zap,
    Goal: Target,
    Assumption: FlaskConical,
    State: Layers,
    Missing: TriangleAlert,
    Blocked: TriangleAlert,
  }[data.kind];
  return (
    <Hint text={data.info}>
      <div className={"tile " + data.kind + (data.active ? " active" : "")}>
        <Handle position={data.vertical ? Position.Top : Position.Left} type="target" />
        <i>
          <Icon size={20} />
        </i>
        <div>
          <small>
            {data.kind}
            {data.action ? " · " + data.action.cost + " effort" : ""}
            {data.kind === "State" ? " · " + data.facts.length + " facts" : ""}
          </small>
          <strong>{data.title}</strong>
        </div>
        <Handle position={data.vertical ? Position.Bottom : Position.Right} type="source" />
      </div>
    </Hint>
  );
}
function Wire(p: EdgeProps<Link>) {
  const { points, text } = p.data!;
  const mid = points[Math.floor(points.length / 2)];
  const path = line<{ x: number; y: number }>()
    .x((d) => d.x)
    .y((d) => d.y)
    .curve(curveBasis)([
    { x: p.sourceX, y: p.sourceY },
    ...points.slice(1, -1),
    { x: p.targetX, y: p.targetY },
  ])!;
  return (
    <>
      <BaseEdge path={path} style={p.style} markerEnd={p.markerEnd} />
      {text && (
        <EdgeText
          x={mid.x}
          y={mid.y}
          label={text}
          labelStyle={{ fontSize: 12, fill: "#243e5e" }}
          labelBgStyle={{ fill: "#fff" }}
        />
      )}
    </>
  );
}
const types = { card: Tile },
  edgeTypes = { line: Wire };
function Detail({ data, c, close }: { data: Card; c: Config; close: () => void }) {
  const a = data.action;
  return (
    <section className="detail">
      <button className="icon" aria-label="Close details" onClick={close}>
        <X />
      </button>
      <small>{data.kind}</small>
      <h2>{data.title}</h2>
      <p>{data.info}</p>
      {a && (
        <>
          {a.intent && data.info !== a.intent && <p>{a.intent}</p>}
          {(["requires", "unless", "add", "remove"] as const).map(
            (field) =>
              a[field].length > 0 && (
                <div key={field}>
                  <small>
                    {{ requires: "Requires", unless: "Blocked by", add: "Adds", remove: "Removes" }[field]}
                  </small>
                  {a[field].map((f) => (
                    <p key={f}>{describe(c, f)}</p>
                  ))}
                </div>
              ),
          )}
        </>
      )}
      {data.kind === "Evidence" &&
        data.facts.flatMap((f) =>
          c.observed[f].map((e) => (
            <div key={e.edge_id}>
              <small>{label(f)}</small>
              <p>
                Graph edge <a href={"#/record/" + e.edge_id}>#{e.edge_id}</a> · revision {e.revision}
              </p>
              <p>
                Source memory <a href={"#/record/" + e.memory_id}>#{e.memory_id}</a>
              </p>
            </div>
          )),
        )}
    </section>
  );
}
function RecordView({ c }: { c: Config }) {
  const [hash, set] = useState(location.hash);
  useEffect(() => {
    const update = () => set(location.hash);
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  const record = c.items.find((i) => i.record_id === Number(hash.match(/\d+$/)?.[0]));
  if (!record) return <p>Record unavailable</p>;
  return (
    <article>
      <small>Synthetic Spamuel · {record.kind}</small>
      <h2>
        #{record.record_id} {record.content}
      </h2>
      <h3>{hash.startsWith("#/relations") ? "All directed relations" : "Related records"}</h3>
      {c.items
        .filter((i) => i.links.includes(record.record_id) || record.links.includes(i.record_id))
        .map((i) => (
          <p key={i.record_id}>
            {i.links.includes(record.record_id) ? "Incoming from" : "Outgoing to"}{" "}
            <a href={"#/record/" + i.record_id}>#{i.record_id}</a> · {i.kind} · {i.content}
          </p>
        ))}
    </article>
  );
}
function defaults(c: Config): Choices {
  return { goal: c.scenario.goals, omit: [], assume: [], disable: [] };
}
function query(q: Choices) {
  const params = new URLSearchParams();
  for (const key of ["goal", "omit", "assume", "disable"] as const)
    for (const id of q[key]) params.append(key, id);
  return params.toString();
}
function start(c: Config): Choices {
  const params = new URLSearchParams(location.search);
  if (!params.has("goal")) return defaults(c);
  return {
    goal: params.getAll("goal"),
    omit: params.getAll("omit"),
    assume: params.getAll("assume"),
    disable: params.getAll("disable"),
  };
}
async function read<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(path, { signal });
  if (!res.ok)
    throw Error(
      res.status === 400
        ? await res.text()
        : "Search failed (" + res.status + "). Check the server terminal.",
    );
  return res.json();
}
function Explorer({ c }: { c: Config }) {
  const [q, set] = useState(() => start(c)),
    [states, view] = useState(false),
    [side, toggle] = useState(innerWidth > 760);
  const [result, show] = useState<{ url: string; report: Report }>(),
    [index, choose] = useState(0),
    [detail, inspect] = useState<Card>();
  const [error, fail] = useState(""),
    [revision, retry] = useState(0);
  const [narrow, resize] = useState(innerWidth <= 760),
    [focus, isolate] = useState(innerWidth <= 760);
  useEffect(() => {
    const media = matchMedia("(max-width:760px)");
    const update = () => {
      resize(media.matches);
      isolate(media.matches);
      toggle(!media.matches);
    };
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  const url = query(q);
  const report = result?.url === url ? result.report : undefined;
  useEffect(() => {
    const controller = new AbortController();
    history.replaceState(null, "", "?" + url);
    show(undefined);
    fail("");
    choose(0);
    inspect(undefined);
    const timer = setTimeout(
      () =>
        read<Report>("api/plan?" + url, controller.signal)
          .then((report) => show({ url, report }))
          .catch((e) => {
            if (!controller.signal.aborted) fail(e.message);
          }),
      120,
    );
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [url, revision]);
  const routes = useMemo(
    () => report?.openings.slice().sort((a, b) => (a.cost ?? Infinity) - (b.cost ?? Infinity)) ?? [],
    [report],
  );
  const route = routes[index] ?? report?.best;
  const graph = useMemo(
    () => (report && route ? buildGraph(c, q, report, route, states, focus, narrow && !states) : null),
    [q, report, route, states, focus, narrow],
  );
  function change(key: keyof Choices, id: string) {
    const values = q[key].includes(id) ? q[key].filter((k) => k !== id) : [...q[key], id];
    const next = { ...q, [key]: values };
    const activating = key === "omit" ? !values.includes(id) : values.includes(id);
    if (key !== "disable" && activating) {
      for (const group of c.scenario.exclusive.filter((g) => g.includes(id))) {
        const other = group.filter((k) => k !== id);
        if (key === "goal") next.goal = values.filter((k) => !other.includes(k));
        else {
          next.assume = next.assume.filter((k) => !other.includes(k));
          next.omit = Array.from(new Set([...next.omit, ...other.filter((k) => c.observed[k])]));
        }
      }
    }
    set(next);
  }
  function checks(key: keyof Choices, ids: string[]) {
    return ids.map((id) => {
      const checked = key === "goal" || key === "assume" ? q[key].includes(id) : !q[key].includes(id);
      const text = key === "disable" ? title(id) : label(id);
      return (
        <Hint
          key={id}
          text={
            key === "disable"
              ? c.scenario.actions.find((a) => a.name === id)?.intent || text
              : describe(c, id)
          }
        >
          <label>
            <input
              type="checkbox"
              checked={checked}
              disabled={key === "goal" && checked && q.goal.length === 1}
              onChange={() => change(key, id)}
            />
            {text}
          </label>
        </Hint>
      );
    });
  }
  const facts = Object.keys(c.scenario.facts);
  const goals = facts.filter((f) => c.scenario.actions.some((a) => a.add.includes(f)));
  const found = report && report.best.cost !== null;
  return (
    <div
      className="shell"
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          inspect(undefined);
          if (innerWidth <= 760) toggle(false);
        }
      }}
    >
      <header>
        <span className="logo">
          <Network size={21} />
        </span>
        <b>Private Machine</b>
        <ChevronRight size={16} />
        <strong>Plan explorer</strong>
        <span className="identity">
          <span />
          Spamuel <em>Synthetic</em>
        </span>
        <div className="scenario">
          {social ? <MessageSquare /> : <Boxes />}
          <select
            aria-label="Scenario"
            value={location.pathname}
            onChange={(e) => location.assign(e.target.value)}
          >
            <option value="/door/">Door invitation</option>
            <option value="/cottage/">Cottage build</option>
          </select>
        </div>
      </header>
      <main>
        {side && (
          <aside>
            <div className="row">
              <SlidersHorizontal />
              <h2>Search setup</h2>
              <button className="reset" onClick={() => set(defaults(c))}>
                <RotateCcw /> Reset
              </button>
              <button className="mobile icon" aria-label="Close setup" onClick={() => toggle(false)}>
                <X />
              </button>
            </div>
            <section>
              <h3>
                <Target /> Goals
              </h3>
              <details className="goals">
                <summary>{q.goal.map(label).join(" + ")}</summary>
                {checks("goal", goals)}
              </details>
              <p>All selected goals must hold together.</p>
            </section>
            <section>
              <h3>
                <Database /> Evidence{" "}
                <em>
                  {Object.keys(c.observed).length - q.omit.length}/{Object.keys(c.observed).length}
                </em>
              </h3>
              {checks("omit", Object.keys(c.observed))}
            </section>
            <section>
              <h3>
                <FlaskConical /> Assumptions
              </h3>
              {checks(
                "assume",
                facts.filter((f) => !c.observed[f] && !goals.includes(f)),
              )}
              <details>
                <summary>More assumptions</summary>
                {checks(
                  "assume",
                  goals.filter((f) => !c.observed[f]),
                )}
              </details>
            </section>
            <section>
              <details>
                <summary>Available actions · {c.scenario.actions.length - q.disable.length}</summary>
                {checks(
                  "disable",
                  c.scenario.actions.map((a) => a.name),
                )}
              </details>
            </section>
            <footer>PolyCog · Uniform-cost search</footer>
          </aside>
        )}
        <div className="workspace">
          <div className="toolbar">
            <button className="icon" aria-label="Toggle setup" onClick={() => toggle(!side)}>
              <PanelLeft />
            </button>
            <nav>
              {["Plan graph", "Search states"].map((name, i) => (
                <button
                  key={name}
                  aria-pressed={states === !!i}
                  onClick={() => {
                    view(!!i);
                    inspect(undefined);
                  }}
                >
                  {i ? <GitFork /> : <Network />}
                  {name}
                </button>
              ))}
            </nav>
            {!states && (
              <label className="focus">
                <input
                  type="checkbox"
                  checked={focus}
                  onChange={() => {
                    isolate(!focus);
                    inspect(undefined);
                  }}
                />
                Solo
              </label>
            )}
            <span className="stats" role="status">
              {report ? report.explored + " states explored" : error ? "Search paused" : "Searching…"}
            </span>
          </div>
          <div className="canvas">
            {graph && report ? (
              <ReactFlow<PlanNode, Link>
                key={url + states + focus + narrow + (focus ? index : 0)}
                nodes={graph.nodes}
                edges={graph.edges}
                nodeTypes={types}
                edgeTypes={edgeTypes}
                fitView
                fitViewOptions={{
                  padding: { x: narrow ? 16 : 36, top: 34, bottom: narrow ? 55 : 82 },
                  maxZoom: 1.16,
                }}
                minZoom={0.05}
                nodesDraggable={false}
                nodesConnectable={false}
                onNodeClick={(_, n) => inspect(n.data)}
                onSelectionChange={({ nodes }) => {
                  if (nodes.length) inspect(nodes[0].data);
                }}
                onPaneClick={() => inspect(undefined)}
              >
                <Background gap={19} color="#c0cede" size={1.1} />
                <Controls showInteractive={false} />
              </ReactFlow>
            ) : (
              <div className="loading">
                {error ? (
                  <>
                    {error}
                    <button onClick={() => retry(revision + 1)}>Retry</button>
                  </>
                ) : (
                  <>
                    <Network />
                    Searching with PolyCog…
                  </>
                )}
              </div>
            )}
            {detail && <Detail data={detail} c={c} close={() => inspect(undefined)} />}
            {found && (
              <div className="legend">
                <span />
                {states ? "Best plan" : "Selected plan"}
                {(!focus || states) && (
                  <>
                    <span />
                    {states ? "Other transitions" : "Other dependencies"}
                  </>
                )}
              </div>
            )}
          </div>
          <div className="dock">
            <div className="row">
              <RouteIcon />
              <h2>{states ? "Primary search" : "Action plans"}</h2>
              {!states && report && <em>{routes.filter((v) => v.cost !== null).length}</em>}
              <Hint text="Effort is the sum of scenario action costs. Each opening shows its cheapest continuation.">
                <button className="icon" aria-label="About costs">
                  <Info />
                </button>
              </Hint>
            </div>
            {report && !found && (
              <p className="warning">
                {report.best.undecided
                  ? "Search limit reached."
                  : "No route. Inspect the final actions and their requirements, or change the inputs."}
              </p>
            )}
            {report?.best.cost === 0 && <p>All goals already hold. No action needed.</p>}
            {report &&
              report.best.cost !== 0 &&
              (states ? (found ? [report.best] : []) : routes).map((v, i) => (
                <button
                  key={i}
                  className="plan"
                  disabled={states || v.cost === null}
                  aria-pressed={v.cost !== null && (states || i === index)}
                  onClick={() => {
                    choose(i);
                    inspect(undefined);
                  }}
                >
                  <span className="number">{String(i + 1).padStart(2, "0")}</span>
                  <span className="steps">
                    {v.steps.map((s, j) => (
                      <span key={j}>
                        {j > 0 && <ArrowRight />}
                        {title(s)}
                      </span>
                    ))}
                  </span>
                  {found && i === 0 && (
                    <span className="best">
                      <Check />
                      Lowest effort
                    </span>
                  )}
                  <strong>
                    {v.cost === null ? (v.undecided ? "Undecided" : "No route") : v.cost + " effort"}
                  </strong>
                </button>
              ))}
          </div>
        </div>
      </main>
    </div>
  );
}
const root = createRoot(document.getElementById("root")!);
read<Config>("api/config")
  .then((c) =>
    root.render(
      <T.Provider delayDuration={230}>
        {location.hash.startsWith("#/") ? <RecordView c={c} /> : <Explorer c={c} />}
      </T.Provider>,
    ),
  )
  .catch((e) => root.render(<p>{e.message}</p>));
