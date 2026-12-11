// Shared controls for the call and optimizer investigations. All evidence is inserted as text.
export function make(tag, label, cls) {
  const el = document.createElement(tag);
  if (label != null) el.textContent = label;
  if (cls) el.className = cls;
  return el;
}

export function link(text, section, params) {
  const a = make("a", text);
  a.href = route(section, params);
  return a;
}

export function route(section, params) {
  const query = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== "") query.set(k, v);
  return "#/" + section + (query.size ? "?" + query : "");
}

export function fold(title, body, open = false) {
  const section = make("details", null, "inv-fold");
  section.append(make("summary", title), body);
  section.open = open;
  return section;
}

export function textBlock(value) {
  const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  return make("pre", text, "inv-text");
}

export function message(text, target) {
  target.replaceChildren(make("p", text, "inv-note"));
}

export function control(text, work, errors, cls = "") {
  const button = make("button", text, cls);
  button.type = "button";
  button.onclick = async () => {
    if (button.disabled) return;
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    try {
      await work();
    } catch (error) {
      if (error.name !== "AbortError") errors(error.message);
    } finally {
      button.removeAttribute("aria-busy");
      button.disabled = false;
    }
  };
  return button;
}

export async function api(path, args, signal, body) {
  const url = new URL(path, document.baseURI);
  const current = new URLSearchParams(location.search);
  for (const key of ["run", "participant", "home"])
    if (current.has(key)) url.searchParams.set(key, current.get(key));
  for (const [key, value] of Object.entries(args)) if (value !== undefined) url.searchParams.set(key, value);
  const options = { signal };
  if (body !== undefined)
    Object.assign(options, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw Error(data.error || data.detail || response.statusText);
  return data;
}

export const pretty = (name) =>
  String(name || "")
    .replaceAll("_", " ")
    .replaceAll("-", " ");
export const count = (n) => Number(n).toLocaleString();
export function stamp(value) {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.valueOf())
    ? value
    : date.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function pane(root, title) {
  const p = make("section", null, "pane inv-pane");
  const heading = make("h2", title, "panel-heading");
  p.append(heading);
  root.append(p);
  return p;
}

// The filter searches all materialized rows, including collapsed groups. The group label stays navigable.
export function chooser(container, items, options) {
  const [view, query] = location.hash.split("?");
  const params = new URLSearchParams(query);
  const subject =
    options.noun === "calls" || options.noun === "failures" ? params.get("agent") || "input_triage" : "";
  const storage =
    "pm-selector:" + location.pathname + location.search + view + ":" + options.noun + ":" + subject;
  const search = make("input");
  search.type = "search";
  search.placeholder = "Find " + options.noun;
  search.setAttribute("aria-label", search.placeholder);
  const sort = make("select");
  sort.setAttribute("aria-label", "Sort " + options.noun);
  for (const [id, label] of options.sorts) {
    const option = make("option", label);
    option.value = id;
    sort.append(option);
  }
  search.value = sessionStorage.getItem(storage + ":search") || "";
  const previousSort = sessionStorage.getItem(storage + ":sort");
  if (options.sorts.some(([id]) => id === previousSort)) sort.value = previousSort;
  const bar = make("div", null, "inv-filter");
  bar.append(search, sort);
  const list = make("div", null, "inv-list");
  function draw() {
    sessionStorage.setItem(storage + ":search", search.value);
    sessionStorage.setItem(storage + ":sort", sort.value);
    list.replaceChildren();
    const term = search.value.toLocaleLowerCase();
    const filtered = items.filter((item) => options.search(item).toLocaleLowerCase().includes(term));
    filtered.sort((a, b) => options.compare(a, b, sort.value));
    if (!filtered.length) {
      message(items.length ? "No matching " + options.noun + "." : options.empty, list);
      return;
    }
    const groups = new Map();
    for (const item of filtered) {
      const group = options.group?.(item);
      if (group && !groups.has(group)) {
        const content = make("div");
        groups.set(group, content);
        list.append(fold(group, content, true));
      }
      const parent = group ? groups.get(group) : list;
      const entry = make("a", null, "inv-row");
      entry.href = options.href(item);
      if (options.active(item)) entry.setAttribute("aria-current", "true");
      entry.append(make("strong", options.title(item)));
      const secondary = options.subtitle(item);
      if (secondary) entry.append(make("small", secondary));
      parent.append(entry);
    }
  }
  search.oninput = draw;
  sort.onchange = draw;
  const compact = make("details", null, "inv-compact-list");
  const active = items.find(options.active);
  const summary = make("summary", active ? options.title(active) : "Choose from " + options.noun);
  compact.append(summary, bar, list);
  const narrow = matchMedia("(max-width:850px)");
  compact.open = !narrow.matches;
  narrow.addEventListener(
    "change",
    () => {
      compact.open = !narrow.matches;
    },
    { signal: options.signal },
  );
  container.append(compact);
  draw();
}
