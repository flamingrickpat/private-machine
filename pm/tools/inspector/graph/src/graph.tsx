import { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import * as T from "@radix-ui/react-tooltip";
import { PanelLeft, PanelRight, RotateCcw, RefreshCw, ChevronRight, Network } from "lucide-react";
import { api, route } from "./investigation-ui.js";
import {
  type Link,
  type Evidence,
  type Layout,
  type Cycle,
  type Neighborhood,
  combine,
  catalog,
  matches,
  counts,
  layouts,
  name,
  subtype,
  localGraph,
  edgeKind,
  isOmission,
} from "./data";
import { Resize, Choice, Details, Picker, SearchRecords } from "./panes";
import { Canvas } from "./canvas";
import "@xyflow/react/dist/style.css";
import "./style.css";

const empty: Evidence = { nodes: [], edges: [], cycles: [], notes: [] };
type Page = "flow" | "relations";
type Props = { page: Page; params: URLSearchParams };
function Explorer({ page, params }: Props) {
  const flow = page === "flow";
  const param = (name: string) => params.get(name) || "";
  const list = (name: string) => param(name).split(",").filter(Boolean);
  const initial = param("span") || param("node") || (param("record") ? "k:" + param("record") : "");
  const [ticks, setTicks] = useState(list("tick").map(Number)),
    [cycles, setCycles] = useState<Cycle[]>([]);
  const [pages, setPages] = useState<Neighborhood[]>([]),
    [expanded, setExpanded] = useState(list("expand").map(Number)),
    [limit, setLimit] = useState(Number(param("limit")) || 32);
  const [data, setData] = useState(empty),
    [selected, setSelected] = useState(initial),
    [focus, setFocus] = useState(0),
    [links, setLinks] = useState<Link[]>([]);
  const [section, setSection] = useState(param("scope") || (flow && !initial ? "Highlights" : "All"));
  const [lens, setLens] = useState(param("trace") || (flow && initial ? "Neighbors" : "Whole graph")),
    [mode, setMode] = useState<Layout>(
      layouts.find((l) => l === param("layout")) || (params.has("lineage") ? "By cycle" : "Dependencies"),
    );
  const [lines, setLines] = useState(Number(param("lines")) || 4),
    [search, setSearch] = useState(param("q")),
    [near, setNear] = useState(param("near"));
  const [kinds, setKinds] = useState(list("hide")),
    [features, setFeatures] = useState(list("sub")),
    [groups, setGroups] = useState(list("groups")),
    [fields, setFields] = useState(
      flow && !params.has("fields") && !params.has("scope") ? ["omitted"] : list("fields"),
    );
  const [memory, setMemory] = useState(params.has("hideMemory")),
    [inferred, setInferred] = useState(params.has("exact")),
    [hidden, setHidden] = useState(list("hidden"));
  const [left, setLeft] = useState(true),
    [right, setRight] = useState(true),
    [mobile, setMobile] = useState("graph");
  const [busy, setBusy] = useState(true),
    [error, setError] = useState(""),
    [revision, refresh] = useState(0);
  const details = useRef<HTMLElement>(null),
    requested = useRef(initial);
  const restricted = !!param("records") || params.has("lineage");
  const root = pages[0]?.focus?.record_id || Number(param("record"));
  const index = useMemo(() => new Map(data.nodes.map((n) => [n.id, n])), [data]);
  const item = index.get(selected);
  const prior = useRef("");
  const selection = ticks.join(",");
  const filterRequest = flow || restricted ? "" : kinds.join(",") + "|" + fields.join(",") + "|" + near;
  useEffect(() => {
    if (!flow) return;
    const c = new AbortController();
    catalog(c.signal)
      .then(setCycles)
      .catch((err) => {
        if (!c.signal.aborted) setError(String(err));
      });
    return () => c.abort();
  }, [revision]);
  useEffect(() => {
    const controller = new AbortController(),
      signal = controller.signal;
    setBusy(true);
    setError("");
    setLinks([]);
    async function load() {
      let next: Evidence,
        origin = "";
      if (flow) {
        next = await api<Evidence>(
          "api/flow",
          { cycles: selection, span: requested.current === param("span") ? requested.current : "" },
          signal,
        );
        origin =
          next.nodes.find((n) => n.group === "Action selection" && n.role === "operation" && n.featured)?.id ||
          next.nodes.find((n) => n.group === "Action selection" && n.featured)?.id ||
          next.nodes.find((n) => n.featured)?.id ||
          next.nodes[0]?.id ||
          "";
      } else {
        const options = { limit, exclude_kinds: kinds.join(","), exclude_fields: fields.join(","), text: near };
        const first = await api<Neighborhood>(
          "api/relations/graph",
          { ...options, record: root, records: param("records"), lineage: param("lineage") },
          signal,
        );
        const loaded = [first];
        for (const id of expanded)
          loaded.push(await api<Neighborhood>("api/relations/graph", { ...options, record: id }, signal));
        next = combine(loaded, params.has("lineage"));
        origin = first.focus ? "k:" + first.focus.record_id : "";
        setPages(loaded);
      }
      if (signal.aborted) return;
      const target = requested.current || prior.current;
      const match = next.nodes.find((n) => n.id === target || (target && n.span_id === target));
      if (requested.current && !match)
        setError("This selection has no recorded node in the chosen cycles. Showing available evidence.");
      setSelected(match?.id || origin);
      if (
        !param("trace") &&
        flow &&
        !initial &&
        !selection &&
        !revision &&
        next.nodes.some((n) => n.id === origin && n.role === "operation")
      ) {
        setSection("All");
        setLens("Neighbors");
      }
      setData(next);
      setBusy(false);
    }
    load().catch((err) => {
      if (!signal.aborted) {
        setBusy(false);
        setError(String(err));
        setData(empty);
      }
    });
    return () => controller.abort();
  }, [selection, expanded, filterRequest, limit, revision]);
  const activeTicks = busy ? ticks : data.cycles;
  function choose(id: string, center = true) {
    prior.current = id;
    requested.current = "";
    setSelected(id);
    setLinks([]);
    setRight(true);
    if (center) setFocus((i) => i + 1);
    if (window.innerWidth <= 900) setMobile("detail");
    details.current?.scrollTo(0, 0);
  }
  function changeCycles(values: number[]) {
    requested.current = "";
    prior.current = "";
    if (lens !== "Whole graph") setSection("Highlights");
    setTicks(values);
    setSelected("");
    setMobile("graph");
    setHidden([]);
    setLens("Whole graph");
  }
  function reset() {
    setKinds([]);
    setFields(flow ? ["omitted"] : []);
    setGroups([]);
    setFeatures([]);
    setHidden([]);
    setMemory(false);
    setInferred(false);
    setSection("All");
    setLens("Whole graph");
    setSearch("");
    setNear("");
  }
  const filtered = useMemo(() => {
    const allowed = data.edges.filter(
      (e) => !(inferred && e.inferred) && !fields.includes(flow ? edgeKind(e) : e.basis),
    );
    const local =
      lens !== "Whole graph"
        ? localGraph(
            { ...data, edges: lens === "Neighbors" ? allowed : allowed.filter((e) => !isOmission(e)) },
            selected,
            lens,
          )
        : null;
    const nodes = data.nodes.filter((n) => {
      if (hidden.includes(n.id)) return false;
      if (local && !local.has(n.id)) return false;
      if (
        (memory && n.memory) ||
        kinds.includes(n.kind) ||
        groups.includes(n.group) ||
        features.includes(subtype(n))
      )
        return false;
      if (search && !matches(n, search)) return false;
      if (local) return true;
      if (section === "Highlights" && n.id === selected) return true;
      if (section === "Highlights") return n.featured;
      if (section === "Operations") return n.role === "operation";
      if (section === "Intentions") return ["Intentions", "Expectations"].includes(n.group);
      if (section === "Workspace")
        return n.role === "workspace" || ["Structures", "Attention", "Codelets"].includes(n.group);
      return true;
    });
    const ids = new Set(nodes.map((n) => n.id));
    const edges = allowed.filter((e) => {
      if (!ids.has(e.source) || !ids.has(e.target)) return false;
      if (lens === "Neighbors") return e.source === selected || e.target === selected;
      if (
        section === "Highlights" &&
        !local &&
        ["parent", "source event", "prompt match", "compiled"].includes(e.label)
      )
        return e.source === selected || e.target === selected;
      return true;
    });
    return { nodes, edges, notes: data.notes, cycles: data.cycles };
  }, [
    data,
    section,
    lens,
    lens === "Whole graph" && section === "All" ? "" : selected,
    hidden,
    memory,
    kinds,
    groups,
    features,
    search,
    fields,
    inferred,
  ]);
  const allKinds = useMemo(() => counts(data.nodes.map((n) => n.kind)), [data]);
  const allGroups = useMemo(() => counts(data.nodes.map((n) => n.group)), [data]);
  const allFeatures = useMemo(() => counts(data.nodes.map(subtype)), [data]);
  const allEdges = useMemo(() => counts(data.edges.map((e) => (flow ? edgeKind(e) : e.basis))), [data]);
  const options = pages[0];
  const loaded = pages.find((p) => p.focus?.record_id === item?.record_id);
  const total = pages.reduce((sum, p) => sum + p.incoming + p.outgoing, 0);
  const visible = filtered.nodes.some((n) => n.id === selected);
  useEffect(() => {
    if (busy || !data.nodes.length) return;
    const query = new URLSearchParams();
    function set(key: string, value: string | number | boolean | undefined) {
      if (value) query.set(key, String(value));
    }
    if (flow) set("tick", activeTicks.join(","));
    else {
      set("record", root);
      set("records", param("records"));
      set("lineage", param("lineage"));
      set("expand", expanded.join(","));
      set("limit", limit !== 32 ? limit : 0);
    }
    if (item?.span_id) set("span", item.span_id);
    else if (item) set("node", item.id);
    set("layout", mode);
    set("trace", lens);
    set("scope", section);
    set("q", search);
    set("near", near);
    set("lines", lines);
    set("hide", kinds.join(","));
    set("groups", groups.join(","));
    set("sub", features.join(","));
    set("fields", fields.join(","));
    set("hideMemory", memory);
    set("exact", inferred);
    set("hidden", hidden.join(","));
    history.replaceState(null, "", "#/" + page + "?" + query);
  }, [busy, filtered, item, mode, lines]);
  const stages = [
    ["Triage", data.nodes.find((n) => n.group === "Triage" && n.role === "operation" && n.featured)],
    ["CSM", data.nodes.find((n) => n.id.endsWith(":csm"))],
    ["Memory", data.nodes.find((n) => n.id.endsWith(":retrieval"))],
    ["Codelets", data.nodes.find((n) => n.id.endsWith(":codelets"))],
    ["Attention", data.nodes.find((n) => n.group === "Attention" && n.role === "workspace")],
    ["GWT", data.nodes.find((n) => n.id.includes(":gwt:"))],
    ["Intentions", data.nodes.find((n) => n.id.endsWith(":Intentions"))],
    ["Decision", data.nodes.find((n) => n.group === "Action selection" && n.role === "operation" && n.featured)],
    ["Routing", data.nodes.find((n) => n.id.endsWith(":decide"))],
    ["Dialogue", data.nodes.find((n) => n.group === "Dialogue" && n.role === "operation")],
  ] as const;
  const trace = (
    <select aria-label="Trace direction" value={lens} onChange={(e) => setLens(e.target.value)}>
      {["Whole graph", "Neighbors", "Upstream", "Downstream"].map((t) => (
        <option key={t}>{t}</option>
      ))}
    </select>
  );
  return (
    <T.Provider delayDuration={420}>
      <div className="gx" data-mobile={mobile} data-left={left} data-right={right}>
        <div className="gx-toolbar">
          <button className="gx-desktop" title="Toggle filters" aria-pressed={left} onClick={() => setLeft(!left)}>
            <PanelLeft size={17} />
          </button>
          <div className="gx-title">
            {flow ? "Cycle flow" : "Relations"}{" "}
            <small>{flow ? "#" + activeTicks.join(", #") : root ? "#" + root : ""}</small>
          </div>
          <div className="gx-mobile">
            {["filters", "graph", "detail"].map((k) => (
              <button key={k} aria-pressed={mobile === k} onClick={() => setMobile(k)}>
                {k.charAt(0).toUpperCase() + k.slice(1)}
              </button>
            ))}
          </div>
          <div className="gx-display">
            {flow && (
              <select
                title="Graph scope · choosing one exits a local trace"
                value={lens === "Whole graph" ? section : "Focus"}
                aria-label="Graph scope"
                onChange={(e) => {
                  setSection(e.target.value);
                  setLens("Whole graph");
                }}
              >
                {lens !== "Whole graph" && <option disabled>Focus</option>}
                {["Highlights", "All", "Operations", "Intentions", "Workspace"].map((t) => (
                  <option key={t}>{t}</option>
                ))}
              </select>
            )}
            {trace}
            <select aria-label="Layout" value={mode} onChange={(e) => setMode(e.target.value as Layout)}>
              {layouts
                .filter((t) => flow || t !== "Thread lanes")
                .map((l) => (
                  <option key={l} value={l}>
                    {!flow && l === "Subsystem lanes" ? "Type lanes" : l}
                  </option>
                ))}
            </select>
            <select aria-label="Content density" value={lines} onChange={(e) => setLines(Number(e.target.value))}>
              <option value={2}>Compact</option>
              <option value={4}>Standard</option>
              <option value={9}>Expanded</option>
            </select>
          </div>
          <div className="gx-line gx-end">
            {flow && (
              <a
                href={route("profiler", {
                  tick: activeTicks.join(","),
                  span: item?.span_id || "",
                  unassigned: item?.span_id && !item.tick ? 1 : null,
                })}
              >
                Profiler <ChevronRight size={14} />
              </a>
            )}
            <button title="Refresh evidence" onClick={() => refresh((i) => i + 1)}>
              <RefreshCw size={15} />
            </button>
            <button
              className="gx-desktop"
              title="Toggle evidence"
              aria-pressed={right}
              onClick={() => setRight(!right)}
            >
              <PanelRight size={17} />
            </button>
          </div>
        </div>
        <div className="gx-body">
          <aside className="gx-left">
            {flow ? <Picker cycles={cycles} ticks={activeTicks} change={changeCycles} /> : <SearchRecords />}
            <div className="gx-line gx-heading">
              <h2>Filters</h2>
              <button onClick={reset}>
                <RotateCcw size={14} />
                Reset
              </button>
            </div>
            {!flow && !restricted && (
              <form
                className="gx-line"
                key={near}
                onSubmit={(e) => {
                  e.preventDefault();
                  setNear(String(new FormData(e.currentTarget).get("text") || ""));
                }}
              >
                <input type="search" defaultValue={near} name="text" placeholder="All neighbors" />
                <button>Apply</button>
              </form>
            )}
            <input
              type="search"
              placeholder="Filter loaded nodes"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                if (e.target.value) {
                  setSection("All");
                  setLens("Whole graph");
                }
              }}
            />
            {flow && (
              <>
                <label>
                  <input type="checkbox" checked={memory} onChange={() => setMemory(!memory)} />
                  Hide memory ({data.nodes.filter((n) => n.memory).length})
                </label>
                <label>
                  <input type="checkbox" checked={inferred} onChange={() => setInferred(!inferred)} />
                  Recorded links only
                </label>
                <Choice
                  label="Subsystems"
                  rows={allGroups}
                  hidden={groups}
                  update={(h) => {
                    setSection("All");
                    setLens("Whole graph");
                    setGroups(h);
                  }}
                />
              </>
            )}
            <Choice
              label="Knoxel & node types"
              rows={!flow && !restricted && options ? options.kinds : allKinds}
              hidden={kinds}
              update={(h) => {
                setSection("All");
                setLens("Whole graph");
                setKinds(h);
              }}
            />
            {flow && data.nodes.some((n) => n.kind === "Feature") && (
              <button
                className="gx-only"
                onClick={() => {
                  setLens("Whole graph");
                  setSection("All");
                  setKinds(allKinds.map((r) => r.name).filter((k) => k !== "Feature"));
                  setFeatures([]);
                }}
              >
                Features only
              </button>
            )}
            <Choice
              label="Feature & subtypes"
              rows={allFeatures}
              hidden={features}
              update={(h) => {
                setSection("All");
                setLens("Whole graph");
                setFeatures(h);
              }}
            />
            <Choice
              label={flow ? "Link types" : "Reference fields"}
              rows={!flow && !restricted && options ? options.fields : allEdges}
              hidden={fields}
              update={setFields}
            />
            {hidden.length > 0 && <button onClick={() => setHidden([])}>Restore {hidden.length} hidden</button>}
            <details className="gx-index" open>
              <summary>
                Visible nodes <small>{filtered.nodes.length}</small>
              </summary>
              {filtered.nodes.map((n) => (
                <button key={n.id} data-picked={selected === n.id} className="gx-hit" onClick={() => choose(n.id)}>
                  {name(n)}
                  <small>{n.content}</small>
                </button>
              ))}
            </details>
          </aside>
          <Resize side="left" />
          <div className="gx-center">
            {flow && !busy && stages.some(([, n]) => n) && (
              <div className="gx-stages" aria-label="Jump to evidence">
                {stages.map(
                  ([label, n]) =>
                    n && (
                      <button
                        key={label}
                        aria-pressed={selected === n.id}
                        title={name(n) + " · cycle " + n.tick}
                        onClick={() => {
                          reset();
                          setFields(["omitted"]);
                          setLens("Neighbors");
                          choose(n.id);
                          setMobile("graph");
                        }}
                      >
                        {label}
                      </button>
                    ),
                )}
              </div>
            )}
            {error && (
              <div className="gx-error" role="alert">
                {error}
              </div>
            )}
            {busy ? (
              <div className="gx-loading">
                <progress />
                {flow ? "Tracing cycle evidence…" : "Reading knoxel references…"}
              </div>
            ) : filtered.nodes.length ? (
              <Canvas
                data={filtered}
                mode={mode}
                lines={lines}
                selected={selected}
                focus={focus}
                choose={(id) => choose(id, false)}
                inspect={(refs) => {
                  setLinks(refs);
                  setRight(true);
                  setMobile("detail");
                  details.current?.scrollTo(0, 0);
                }}
              />
            ) : (
              <div className="gx-loading">
                {data.nodes.length || near || kinds.length
                  ? "No nodes match these filters."
                  : "No evidence for this selection."}
                <button onClick={reset}>Clear filters</button>
              </div>
            )}
            <div className="gx-status">
              <span>
                {filtered.nodes.length} of {data.nodes.length} nodes · {filtered.edges.length} links
              </span>
              {flow && filtered.nodes.length < data.nodes.length && (
                <button
                  onClick={() => {
                    reset();
                    setFields(["omitted"]);
                  }}
                >
                  Show all nodes
                </button>
              )}
              {!flow && <span>Source → referenced ID</span>}
              {!flow && !restricted && (
                <>
                  <span>
                    {pages.reduce((sum, p) => sum + p.edges.length, 0)} of {total} references loaded
                  </span>
                  {pages.some((p) => p.edges.length < p.incoming + p.outgoing) && (
                    <button onClick={() => setLimit(Math.min(limit * 2, 10000))} disabled={limit >= 10000}>
                      Load more
                    </button>
                  )}
                </>
              )}
              <span className="gx-legend">
                <i />
                Incoming <i />
                Outgoing {flow && " · Dashed = inferred"}
              </span>
            </div>
          </div>
          <Resize side="right" />
          <aside ref={details} className="gx-right">
            {item && (
              <>
                <div className="gx-line gx-heading">
                  <h2>
                    {item.role === "record" ? "Knoxel" : item.role === "operation" ? "Operation" : "Workspace"}
                  </h2>
                  <button disabled={!visible} onClick={() => setHidden([...hidden, selected])}>
                    Hide node
                  </button>
                </div>
                {!visible && <button onClick={reset}>Selection hidden · Show all</button>}
                {params.has("lineage") && <p className="gx-fact">{item.lineage}</p>}
                {!flow && (
                  <div className="gx-note">
                    Arrows follow stored fields from a knoxel to the IDs it names. Use Cycle flow for execution
                    order.
                  </div>
                )}
                {flow &&
                  item.role === "operation" &&
                  data.edges.some((e) => e.inferred && e.target === selected && e.label === "prompt match") && (
                    <div className="gx-note">
                      Dashed inputs include text matches. A shared passage can match several revisions.
                    </div>
                  )}
                <Details
                  key={item.id}
                  item={item}
                  items={index}
                  edges={data.edges}
                  selectedLinks={links}
                  ticks={activeTicks}
                  choose={choose}
                >
                  <div className="gx-actions">
                    {flow && (
                      <button
                        onClick={() => {
                          setLens(lens === "Upstream" ? "Neighbors" : "Upstream");
                          setMobile("graph");
                        }}
                      >
                        {lens === "Upstream" ? "Direct links" : "Trace sources"}
                      </button>
                    )}
                    <button
                      onClick={() => {
                        setLens(lens === "Neighbors" ? "Whole graph" : "Neighbors");
                        setMobile("graph");
                      }}
                    >
                      <Network size={15} />
                      {lens === "Neighbors" ? "Whole graph" : "Isolate neighbors"}
                    </button>
                    {!flow && item.record_id && (
                      <>
                        {(!loaded || (restricted && !expanded.includes(item.record_id))) && (
                          <button
                            onClick={() => {
                              prior.current = item.id;
                              requested.current = "";
                              setExpanded([...expanded, item.record_id!]);
                              setMobile("graph");
                            }}
                          >
                            Expand references
                          </button>
                        )}
                        {loaded && loaded.edges.length < loaded.incoming + loaded.outgoing && !restricted && (
                          <button onClick={() => setLimit(Math.min(limit * 2, 10000))}>Load more</button>
                        )}
                        <a href={route("relations", { record: item.record_id })}>Focus here</a>
                        <a href={route("relations", { record: item.record_id, lineage: 1 })}>Trace lineage</a>
                      </>
                    )}
                  </div>
                </Details>
              </>
            )}
            {!item && !busy && <p>Select a node for evidence.</p>}
            {data.notes.length > 0 && (
              <details className="gx-notes">
                <summary>Evidence notes · {data.notes.length}</summary>
                {data.notes.map((note, i) => (
                  <p key={i}>{note}</p>
                ))}
              </details>
            )}
          </aside>
        </div>
      </div>
    </T.Provider>
  );
}
export function renderGraph(root: HTMLElement, page: Page, params: URLSearchParams, signal: AbortSignal) {
  root.replaceChildren();
  const app = createRoot(root);
  signal.addEventListener("abort", () => app.unmount(), { once: true });
  app.render(<Explorer page={page} params={params} />);
}
