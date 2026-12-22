import { useEffect, useRef, useState, type ReactNode } from "react";
import { ChevronRight, ChevronLeft, ArrowUpRight, ScanSearch, ArrowRight, ArrowLeft, Search } from "lucide-react";
import { api, route } from "./investigation-ui.js";
import {
  stamp,
  name,
  title,
  color,
  subtype,
  type Item,
  type Link,
  type Count,
  type Cycle,
  type Label,
} from "./data";

export function Resize({ side }: { side: "left" | "right" }) {
  const element = useRef<HTMLDivElement>(null);
  const key = "--gx-" + side,
    direction = side === "left" ? 1 : -1;
  function size() {
    return (side === "left" ? element.current!.previousElementSibling : element.current!.nextElementSibling)!
      .clientWidth;
  }
  function change(value: number) {
    const px = Math.min(690, Math.max(207, value)) + "px";
    element.current!.parentElement!.style.setProperty(key, px);
    localStorage.setItem(key, px);
  }
  useEffect(() => {
    const px = localStorage.getItem(key);
    if (px) element.current!.parentElement!.style.setProperty(key, px);
  }, []);
  return (
    <div
      ref={element}
      role="separator"
      aria-label={"Resize " + side + " pane"}
      aria-orientation="vertical"
      tabIndex={0}
      className="gx-resize"
      onKeyDown={(e) => {
        if (["ArrowLeft", "ArrowRight"].includes(e.key))
          change(size() + direction * (e.key === "ArrowLeft" ? -20 : 20));
      }}
      onPointerDown={(e) => {
        const x = e.clientX,
          start = size();
        e.currentTarget.setPointerCapture(e.pointerId);
        e.currentTarget.onpointermove = (move) => change(start + direction * (move.clientX - x));
        e.currentTarget.onlostpointercapture = () => {
          element.current!.onpointermove = null;
        };
      }}
    />
  );
}

export function Choice({
  label,
  rows,
  hidden,
  update,
}: {
  label: string;
  rows: Count[];
  hidden: string[];
  update: (hidden: string[]) => void;
}) {
  const [find, setFind] = useState("");
  if (!rows.length) return null;
  return (
    <details className="gx-choice">
      <summary>
        {label}
        <small>
          {rows.filter((r) => !hidden.includes(r.name)).length} / {rows.length}
        </small>
      </summary>
      <div className="gx-line">
        <button onClick={() => update([])}>All</button>
        <button onClick={() => update(rows.map((r) => r.name))}>None</button>
        {rows.length > 7 && (
          <input type="search" value={find} onChange={(e) => setFind(e.target.value)} placeholder="Filter list" />
        )}
      </div>
      {rows
        .filter((r) => r.name.toLowerCase().includes(find.toLowerCase()))
        .map((r) => (
          <div key={r.name} className="gx-option">
            <label>
              <input
                type="checkbox"
                checked={!hidden.includes(r.name)}
                onChange={(e) =>
                  update(e.target.checked ? hidden.filter((x) => x !== r.name) : [...hidden, r.name])
                }
              />
              {title(r.name)} <small>{r.count}</small>
            </label>
            <button
              aria-label={"Only " + title(r.name)}
              onClick={() => update(rows.map((x) => x.name).filter((s) => s !== r.name))}
            >
              Only
            </button>
          </div>
        ))}
    </details>
  );
}

export function Picker({
  cycles,
  ticks,
  change,
}: {
  cycles: Cycle[];
  ticks: number[];
  change: (ticks: number[]) => void;
}) {
  const [search, setSearch] = useState(""),
    [main, setMain] = useState(false),
    [limit, setLimit] = useState(60);
  const filtered = cycles.filter(
    (c) =>
      (!main || c.slot === "main") &&
      [c.tick, c.slot, c.summary].join(" ").toLowerCase().includes(search.toLowerCase()),
  );
  return (
    <details open className="gx-pick">
      <summary>
        Cycles <small>{ticks.length} selected</small>
      </summary>
      <input
        value={search}
        type="search"
        placeholder="Cycle number or summary"
        onChange={(e) => setSearch(e.target.value)}
      />
      <label>
        <input type="checkbox" checked={main} onChange={() => setMain(!main)} />
        Main only <small>{filtered.length} cycles</small>
      </label>
      <div className="gx-scroll">
        {filtered.slice(0, limit).map((c) => (
          <div className="gx-cycle" key={c.tick} data-picked={ticks.includes(c.tick)}>
            <input
              type="checkbox"
              aria-label={"Include cycle " + c.tick}
              checked={ticks.includes(c.tick)}
              disabled={ticks.includes(c.tick) ? ticks.length === 1 : ticks.length >= 32}
              onChange={(e) => change(e.target.checked ? [...ticks, c.tick] : ticks.filter((n) => n !== c.tick))}
            />
            <button title={c.summary} onClick={() => change([c.tick])}>
              <strong>Cycle {c.tick}</strong> · {c.slot || "state"}
              <small>{c.summary || "No summary"}</small>
            </button>
          </div>
        ))}
        {filtered.length > limit && <button onClick={() => setLimit(limit + 80)}>More cycles</button>}
        {!filtered.length && <p>No matching cycle</p>}
      </div>
    </details>
  );
}
type Results = { total: number; items: Label[]; offset: number };
export function SearchRecords() {
  const [query, setQuery] = useState(""),
    [results, setResults] = useState<Results>(),
    [state, setState] = useState(""),
    [dir, setDir] = useState("desc");
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), []);
  async function find(offset = 0, sort = dir) {
    request.current?.abort();
    const controller = (request.current = new AbortController());
    if (/^#?[1-9]\d*$/.test(query.trim())) {
      location.hash = route("relations", { record: query.trim().replace("#", "") });
      return;
    }
    setState("Searching all revisions…");
    try {
      const data = await api<Results>(
        "api/relations/search",
        { text: query, limit: 12, offset, dir: sort },
        controller.signal,
      );
      setResults(data);
      setState(data.total ? data.total + " matches · includes history" : "No matching records");
    } catch (error) {
      if (!controller.signal.aborted) setState(String(error));
    }
  }
  return (
    <div className="gx-search">
      <form
        className="gx-line"
        onSubmit={(e) => {
          e.preventDefault();
          void find();
        }}
      >
        <input
          required
          type="search"
          placeholder="Text or knoxel ID"
          aria-label="Find a starting knoxel"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <button>
          <Search size={15} />
          Find
        </button>
      </form>
      {state && <small>{state}</small>}
      {results && results.items.length > 0 && (
        <>
          <div className="gx-line">
            <button
              onClick={() => {
                const s = dir === "desc" ? "asc" : "desc";
                setDir(s);
                void find(0, s);
              }}
            >
              {dir === "desc" ? "Newest" : "Oldest"}
            </button>
            <button
              aria-label="Previous results"
              disabled={!results.offset}
              onClick={() => find(results.offset - 12)}
            >
              <ChevronLeft size={16} />
            </button>
            <button
              aria-label="Next results"
              disabled={results.offset + 12 >= results.total}
              onClick={() => find(results.offset + 12)}
            >
              <ChevronRight size={16} />
            </button>
          </div>
          <div className="gx-scroll">
            {results.items.map((n) => (
              <a key={n.record_id} className="gx-hit" href={route("relations", { record: n.record_id })}>
                {title(n.kind)} #{n.record_id}
                {n.historical ? " · history" : ""}
                <small>{n.preview}</small>
              </a>
            ))}
          </div>
          <a href={route("relations", { records: results.items.map((n) => n.record_id).join(",") })}>
            Graph these {results.items.length} hits
          </a>
        </>
      )}
    </div>
  );
}
type DetailProps = {
  item: Item;
  items: Map<string, Item>;
  edges: Link[];
  selectedLinks: Link[];
  ticks: number[];
  choose: (id: string) => void;
  children: ReactNode;
};
export function Details({ item: n, items, edges, selectedLinks, ticks, choose, children }: DetailProps) {
  const constraints = n.details.filter(
    (d) => d.startsWith("Captured instruction") || d.startsWith("Current ") || d.includes("superseded by"),
  );
  const notes = n.details.filter((d) => !constraints.includes(d));
  const refs = edges.filter((e) => e.source === n.id || e.target === n.id);
  const [limit, setLimit] = useState(24);
  const tick =
    n.span_id && n.tick > 0 && !ticks.includes(n.tick) ? String(n.tick) : ticks.join(",") || String(n.tick);
  const [to, from] = [refs.filter((e) => e.target === n.id), refs.filter((e) => e.source === n.id)];
  const [query, filterLinks] = useState("");
  const [showNotes, toggleNotes] = useState(false);
  function connections(links: Link[], incoming: boolean) {
    if (!links.length) return null;
    if (query)
      links = links.filter((e) =>
        [
          e.label,
          e.basis,
          name(items.get(incoming ? e.source : e.target)!),
          items.get(incoming ? e.source : e.target)!.content,
        ]
          .join(" ")
          .toLowerCase()
          .includes(query.toLowerCase()),
      );
    return (
      <section>
        <h3>
          {incoming ? <ArrowLeft size={16} /> : <ArrowRight size={16} />}
          {ticks.length ? (incoming ? "Incoming" : "Outgoing") : incoming ? "Referenced by" : "References"} ·{" "}
          {links.length}
        </h3>
        {links.slice(0, limit).map((e, i) => {
          const other = items.get(incoming ? e.source : e.target)!;
          return (
            <button
              className="gx-hit"
              key={i}
              style={{ borderLeftColor: color(other) }}
              onClick={() => choose(other.id)}
              title={e.basis}
            >
              <small>
                {e.inferred ? "Inferred · " : ""}
                {e.label}
              </small>
              <strong>{name(other)}</strong>
              <small>{other.content}</small>
            </button>
          );
        })}
        {links.length > limit && <button onClick={() => setLimit(limit + 40)}>Show more links</button>}
      </section>
    );
  }
  return (
    <div className="gx-details">
      {selectedLinks.map((e, i) => (
        <section key={i}>
          <h3>
            {e.label} · {e.inferred ? "Inferred" : "Recorded"}
          </h3>
          <button onClick={() => choose(e.source)}>{name(items.get(e.source)!)}</button> →{" "}
          <button onClick={() => choose(e.target)}>{name(items.get(e.target)!)}</button>
          <p>{e.basis}</p>
        </section>
      ))}
      <section>
        <h2 style={{ color: color(n) }}>{name(n)}</h2>
        <div className="gx-sub">
          {[subtype(n), n.status, n.tick > 0 ? "Cycle " + n.tick : "", stamp(n)].filter(Boolean).join(" · ")}
        </div>
        <div className="gx-actions">
          {n.record_id && (
            <a href={"#/record/" + n.record_id}>
              Open record <ArrowUpRight size={14} />
            </a>
          )}
          {n.span_id && (
            <a href={route("profiler", { tick, span: n.span_id, unassigned: n.tick ? null : 1 })}>
              Zoom in Profiler
            </a>
          )}
          {n.record_id && ticks.length > 0 && <a href={route("relations", { record: n.record_id })}>Relations</a>}
          {n.record_id && n.tick > 0 && !ticks.includes(n.tick) && (
            <a href={route("flow", { tick: n.tick, record: n.record_id })}>Cycle flow #{n.tick}</a>
          )}
          {(n.call || n.build) && (
            <a href={route("agents", { agent: n.agent, call: n.call, build: n.build })}>
              <ScanSearch size={15} />
              Inspect {n.build ? "compiled prompt" : "model call"}
            </a>
          )}
        </div>
        {children}
        <div className="gx-text" dir="auto">
          {n.content}
        </div>
        {constraints.map((d, i) => (
          <p key={i} className="gx-constraint">
            {d}
          </p>
        ))}
        {notes.length > 0 && (
          <details className="gx-basis" open={showNotes} onToggle={(e) => toggleNotes(e.currentTarget.open)}>
            <summary>Evidence & provenance · {notes.length}</summary>
            {notes.map((d, i) => (
              <p key={i} className="gx-fact">
                {d}
              </p>
            ))}
          </details>
        )}
        {n.thread && <small>{n.thread}</small>}
      </section>
      {refs.length > 7 && (
        <input
          type="search"
          placeholder="Find a connection"
          value={query}
          onChange={(e) => filterLinks(e.target.value)}
        />
      )}
      {connections(from, false)}
      {connections(to, true)}
    </div>
  );
}
