import dagre from "@dagrejs/dagre";
import { MarkerType, type Node, type Edge, type XYPosition } from "@xyflow/react";

export type Fact = { source: string; relation: string; target: string };
export type Action = {
  name: string;
  intent: string | null;
  cost: number;
  requires: string[];
  unless: string[];
  add: string[];
  remove: string[];
};
export type Config = {
  scenario: { facts: Record<string, Fact>; goals: string[]; actions: Action[]; exclusive: string[][] };
  observed: Record<string, { edge_id: number; memory_id: number; revision: number }[]>;
  items: { record_id: number; kind: string; content: string; links: number[] }[];
};
export type Route = { steps: string[]; cost: number | null; undecided: boolean };
export type Report = {
  best: Route;
  openings: Route[];
  explored: number;
  transitions: { before: string[]; after: string[]; action: string }[];
};
export type Choices = { goal: string[]; omit: string[]; assume: string[]; disable: string[] };
export type Card = {
  kind: "Evidence" | "Assumption" | "Action" | "Goal" | "State" | "Missing" | "Blocked";
  title: string;
  info: string;
  facts: string[];
  action?: Action;
  active?: boolean;
  vertical?: boolean;
};
export type PlanNode = Node<Card, "card">;
export type Link = Edge<{ points: XYPosition[]; text: string }, "line">;
export function describe(c: Config, id: string) {
  const fact = c.scenario.facts[id];
  return [fact.source, fact.relation, fact.target].join(" ");
}
export function title(text: string) {
  return text[0].toUpperCase() + text.slice(1);
}

const labels: Record<string, string> = {
  chat: "Can text Jesse",
  question: "Jesse asked for news",
  doorway: "Doorway finished",
  choices: "Oak or birch available",
  camera: "Can share screenshots",
  busy: "Jesse wants quiet",
  picture: "Screenshot ready",
  updated: "Progress shared",
  invited: "Door choice offered",
  deferred: "Question saved",
  handled: "Invitation handled",
  picked_birch: "Jesse picked birch",
  acknowledged: "Choice acknowledged",
  at_meadow: "At the meadow",
  at_site: "At the build site",
  birch: "Birch in meadow",
  cache: "Planks at site",
  logs: "Logs in inventory",
  planks: "Planks in inventory",
  wall: "Wall built",
  roof: "Roof built",
};
export function label(id: string) {
  return labels[id] ?? title(id.replaceAll("_", " "));
}

export function buildGraph(
  c: Config,
  q: Choices,
  r: Report,
  selected: Route,
  states: boolean,
  focus: boolean,
  vertical: boolean,
) {
  const graph = new dagre.graphlib.Graph({ multigraph: true });
  graph.setGraph({ rankdir: vertical ? "TB" : "LR", ranksep: states ? 155 : 94, nodesep: 32, edgesep: 24 });
  const cards = new Map<string, Card>();
  const lines = new Map<string, { source: string; target: string; text: string; active: boolean }>();
  function card(id: string, data: Card, active: boolean) {
    graph.setNode(id, { width: 214, height: 76 });
    cards.set(id, { ...data, vertical, active: active || cards.get(id)?.active });
  }
  function link(source: string, target: string, text: string, active: boolean) {
    const id = JSON.stringify([source, target, text]);
    lines.set(id, { source, target, text, active: active || !!lines.get(id)?.active });
    graph.setEdge(source, target, { weight: 1 }, id);
  }
  const initial = [...Object.keys(c.observed).filter((f) => !q.omit.includes(f)), ...q.assume].sort();
  const actions = new Map(c.scenario.actions.map((a) => [a.name, a]));
  if (states) {
    const winning = new Set<string>();
    let cursor = initial;
    for (const step of r.best.steps) {
      winning.add(JSON.stringify([cursor, step]));
      const action = actions.get(step)!;
      cursor = Array.from(
        new Set([...cursor.filter((f) => !action.remove.includes(f)), ...action.add]),
      ).sort();
    }
    function state(facts: string[], active: boolean) {
      const id = JSON.stringify(facts);
      if (!cards.has(id)) {
        const goal = q.goal.every((f) => facts.includes(f));
        const name = cards.size === 0 ? "Initial state" : (goal ? "Goal state " : "State ") + cards.size;
        card(
          id,
          {
            kind: goal ? "Goal" : "State",
            title: name,
            info: facts.map(label).join(" · ") || "No active facts",
            facts,
          },
          active,
        );
      } else if (active) cards.get(id)!.active = true;
      return id;
    }
    state(initial, true);
    for (const t of r.transitions) {
      const active = winning.has(JSON.stringify([t.before, t.action]));
      link(state(t.before, active), state(t.after, active), t.action, active);
    }
  } else {
    const goals = q.goal.map(label).join(" + ");
    card(
      "goal",
      { kind: "Goal", title: goals, info: q.goal.map((f) => describe(c, f)).join(" · "), facts: q.goal },
      true,
    );
    function evidence(f: string, active: boolean) {
      const kind = !initial.includes(f) ? "Missing" : q.assume.includes(f) ? "Assumption" : "Evidence";
      card(f, { kind, title: label(f), info: describe(c, f), facts: [f] }, active);
    }
    const routes = r.openings.filter((route) => route.cost !== null);
    if (r.best.cost === 0) routes.push(r.best);
    if (focus && selected.cost !== null) routes.splice(0, routes.length, selected);
    for (const route of routes) {
      const active = route.steps.join("|") === selected.steps.join("|");
      const origin = new Map(initial.map((f) => [f, f]));
      const prefix: string[] = [];
      function connect(f: string, target: string) {
        const source = origin.get(f)!;
        if (vertical && source === f && c.observed[f]) {
          const id = "sources:" + target;
          const facts = [...(cards.get(id)?.facts ?? []), f];
          card(
            id,
            {
              kind: "Evidence",
              title: facts.length === 1 ? label(f) : facts.length + " source facts",
              info: facts.map((k) => describe(c, k)).join(" · "),
              facts,
            },
            active,
          );
          link(id, target, "sources", active);
          return;
        }
        if (source === f) evidence(f, active);
        link(source, target, f, active);
      }
      let last = "";
      for (const name of route.steps) {
        prefix.push(name);
        const id = JSON.stringify(prefix);
        const a = actions.get(name)!;
        card(
          id,
          {
            kind: "Action",
            title: title(name),
            info: a.intent || "Produces " + a.add.map(label).join(", "),
            facts: a.add,
            action: a,
          },
          active,
        );
        for (const f of a.requires) connect(f, id);
        if (last && ![...a.requires].some((f) => origin.get(f) === last)) link(last, id, "sequence", active);
        last = id;
        for (const f of a.remove) origin.delete(f);
        for (const f of a.add) if (!origin.has(f)) origin.set(f, id);
      }
      for (const f of q.goal) connect(f, "goal");
    }
    if (!routes.length) {
      for (const f of q.goal) {
        if (initial.includes(f)) {
          evidence(f, true);
          link(f, "goal", f, true);
          continue;
        }
        const producers = c.scenario.actions.filter((a) => a.add.includes(f));
        if (!producers.length) {
          evidence(f, false);
          link(f, "goal", f, false);
        }
        for (const a of producers) {
          const id = "blocked:" + a.name;
          const blocked = a.unless.filter((k) => initial.includes(k));
          const info = q.disable.includes(a.name)
            ? "Disabled"
            : blocked.length
              ? "Blocked by " + blocked.map(label).join(", ")
              : "Requirements at the initial state";
          card(id, { kind: "Blocked", title: title(a.name), info, facts: a.add, action: a }, false);
          for (const k of [...a.requires, ...blocked]) {
            evidence(k, false);
            link(k, id, k, false);
          }
          link(id, "goal", f, false);
        }
      }
    }
  }
  dagre.layout(graph);
  const nodes: PlanNode[] = [],
    edges: Link[] = [];
  for (const [id, data] of cards) {
    const p = graph.node(id);
    nodes.push({ id, type: "card", data, position: { x: p.x - 107, y: p.y - 38 }, ariaLabel: data.title });
  }
  for (const [id, l] of lines) {
    const points = graph.edge(l.source, l.target, id).points;
    const color = l.active ? "#2773e7" : "#9baec5";
    edges.push({
      id,
      source: l.source,
      target: l.target,
      type: "line",
      data: { points, text: states ? l.text : l.text === "sequence" ? "then" : "" },
      style: { stroke: color, strokeWidth: l.active ? 2.7 : 1.55 },
      zIndex: l.active ? 1 : 0,
      markerEnd: { type: MarkerType.ArrowClosed, color, width: 6, height: 6 },
      animated: l.active,
      ariaLabel: states || !c.scenario.facts[l.text] ? l.text : describe(c, l.text),
    });
  }
  return { nodes, edges };
}
