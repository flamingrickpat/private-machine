import { api, make, link, route, fold, control, textBlock, count as nf, stamp } from "./investigation-ui.js";
import { recipeEditor } from "./recipe-editor.js";
import { realityCheckButton } from "./reality-check.js";
import { knoxelLink } from "./record-links.js";

// Mount an isolated reader per selection. Pending responses keep references to that
// reader, so an earlier large build cannot paint over the newly selected call.
export async function promptReader(root, id, params, signal) {
  const state = { build: null, compare: null, tab: "Prompt", status: null };
  const compact = (value) => String(value || "").slice(0, 10);
  const format = (value) => (typeof value === "string" ? value : JSON.stringify(value, null, 2));
  const raw = textBlock;
  root.classList.add("inv-reader");
  const parts = new Map();
  const part = (name, tag, cls) => {
    const node = make(tag, null, cls);
    parts.set(name, node);
    return node;
  };
  const $ = (name) => parts.get(name);
  const title = part("title", "div", "inv-title"),
    tabs = part("tabs", "nav", "inv-tabs");
  tabs.setAttribute("aria-label", "Prompt details");
  const status = part("status", "div", "inv-status");
  status.setAttribute("role", "status");
  const paper = part("paper", "article", "inv-paper"),
    detailDialog = make("dialog", null, "inv-drawer");
  const details = part("details", "div", "inv-details");
  const detailClose = make("button", "Close details");
  detailClose.onclick = () => detailDialog.close();
  detailDialog.append(detailClose, details);
  const sourceDialog = part("source", "dialog", "inv-source");
  const sourceClose = make("button", "Close source");
  sourceClose.onclick = () => sourceDialog.close();
  sourceDialog.append(
    sourceClose,
    part("sourceTitle", "h2"),
    part("sourceMeta", "div"),
    part("sourceControls", "div", "toolbar"),
    part("sourceCode", "pre", "inv-code"),
  );
  root.replaceChildren(title, tabs, status, paper, detailDialog, sourceDialog);
  function report(message, error = false) {
    status.textContent = message;
    status.classList.toggle("inv-error", error);
  }
  function inspect(...nodes) {
    details.replaceChildren(...nodes);
    if (!detailDialog.open) detailDialog.showModal();
    details.scrollTop = 0;
  }
  const action = (label, work, cls) => control(label, work, (err) => report(err, true), cls);
  const row = (heading, sub, work) => {
    const button = action("", work, "inv-row");
    button.append(make("strong", heading), make("small", sub));
    return button;
  };
  function setTitle(label, titleText, subtitle) {
    title.replaceChildren(make("h2", label), make("small", titleText + " · " + subtitle));
  }
  function setTabs(names, choose, selected) {
    tabs.replaceChildren(
      ...names.map((name) => {
        const button = action(name, () => choose(name));
        if (name === selected) button.setAttribute("aria-current", "page");
        return button;
      }),
    );
  }
  const request = (suffix, parameters, body) => api("api/studio" + suffix, parameters, signal, body);
  const read = (op, parameters = {}) => request("", { op, ...parameters });
  const readBuild = (op, parameters = {}) =>
    read(op, { build: state.build.id, observation: state.build.observation, ...parameters });
  const pinKey = "pm-pinned-build:" + location.pathname + location.search;
  function pinBuild(build) {
    state.compare = build;
    sessionStorage.setItem(pinKey, build.id);
  }
  function openBuild(build, observation, extra = {}) {
    location.hash = route("agents", { agent: state.build.prompt, build, observation, ...extra });
  }
  function download(name, text) {
    const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
    const a = make("a");
    a.href = url;
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }
  async function editor(container) {
    await recipeEditor(container, state.build, state.status.live, readBuild, request, report, (result) => {
      pinBuild(state.build);
      openBuild(result, undefined, { against: state.build.id });
    });
  }
  function tree(value) {
    if (value === null || typeof value !== "object") return raw(value);
    const block = make("div");
    for (const [key, v] of Object.entries(value)) {
      if (v !== null && typeof v === "object") {
        const part = make("details");
        part.append(make("summary", key + " · " + Object.keys(v).length));
        part.ontoggle = () => {
          if (part.open && part.children.length === 1) part.append(tree(v));
        };
        block.append(part);
      } else block.append(make("strong", key), raw(v));
    }
    return block;
  }
  async function openRecord(id) {
    const data = await read("record", { record: id });
    inspect(
      make("h2", "Knoxel " + id),
      knoxelLink(id, "Inspect current record"),
      make("p", data.record.data?.content || "", "prose"),
      ...data.uses.map((use) =>
        row(compact(use.build_id), use.included ? "Shown in prompt" : "Omitted from prompt", () =>
          openBuild(use.build_id),
        ),
      ),
      fold("Record fields", tree(data.record)),
    );
  }
  async function renderBuild() {
    const b = state.build,
      previous = $("paper"),
      paper = make("article", null, "inv-paper");
    previous.replaceWith(paper);
    parts.set("paper", paper);
    setTitle(
      "Compiled prompt",
      b.prompt.replaceAll("_", " "),
      b.model + " · " + b.version + " · " + compact(b.id),
    );
    const bar = make("div", undefined, "metrics");
    bar.append(
      make("b", nf(b.budget.estimated_tokens) + " estimated tokens"),
      make("span", nf(b.budget.input_ceiling) + " input ceiling"),
      make("span", b.decisions.filter((d) => d.included).length + " / " + b.decisions.length + " selected"),
    );
    $("title").append(bar);
    bar.append(realityCheckButton("build", b.id, b.prompt.replaceAll("_", " ") + " · build " + compact(b.id)));
    const tabs = ["Prompt", "Selection", "Attempts", "Compare", "Sources", "Wire"];
    if (state.status.playground && ["input_triage", "needs_appraisal"].includes(b.prompt)) tabs.push("Playground");
    setTabs(
      tabs,
      async (name) => {
        state.tab = name;
        await renderBuild();
      },
      state.tab,
    );
    if (b.studies.length) {
      const related = make("div", undefined, "related-runs");
      related.append(make("span", "Optimization history"));
      for (const study of b.studies) {
        const label = study.startsWith("playground-")
          ? "Playground run"
          : study.startsWith("triage-")
            ? "Triage optimization"
            : study;
        const target = link(label, "optimization", { agent: b.prompt, study });
        target.title = study;
        related.append(target);
      }
      $("title").append(related);
    }
    if (state.tab === "Prompt") {
      if (b.parent) paper.append(action("Open parent build", () => openBuild(b.parent)));
      const controls = make("div", undefined, "bar");
      const issues = [],
        outline = [],
        duplicateLines = new Map();
      b.messages.forEach((m, index) => {
        const card = make("section", undefined, "message " + m.role);
        const spans = b.spans.filter((s) => s.message === index);
        const label = [...new Set(spans.map((s) => s.source))].join(" · ");
        outline.push({
          label: label || "Message",
          role: m.role,
          characters: Array.from(m.text).length,
          card,
        });
        for (const line of m.text.split("\n")) {
          const key = line.trim();
          if (key.length < 50) continue;
          if (!duplicateLines.has(key)) duplicateLines.set(key, []);
          duplicateLines.get(key).push(index);
        }
        card.append(
          make("div", String(index + 1).padStart(2, "0") + " / " + m.role.toUpperCase() + "   " + label),
        );
        if (m.role === "user" && m.text.includes("<validation_diagnostic>"))
          card.append(make("p", "Repair request. These errors came from earlier responses. Open Attempts to inspect the response to this request."));
        const pre = make("pre"),
          chars = Array.from(m.text);
        pre.onclick = (event) => {
          const selection = window.getSelection();
          if (!selection.rangeCount || selection.isCollapsed) return;
          const range = selection.getRangeAt(0);
          if (!pre.contains(range.startContainer) || !pre.contains(range.endContainer)) return;
          const prefix = document.createRange();
          prefix.selectNodeContents(pre);
          prefix.setEnd(range.startContainer, range.startOffset);
          const literal = Array.from(range.toString()).slice(0, 200).join("");
          if (literal.trim()) {
            event.stopImmediatePropagation();
            origin(index, Array.from(prefix.toString()).length, literal).catch((e) =>
              report(e.message, true),
            );
          }
        };
        let offset = 0;
        const addText = (start, end, span) => {
          if (end <= start) return;
          const text = chars.slice(start, end).join(""),
            chunk = make("span", undefined, "chunk");
          let at = 0;
          for (const hit of text.matchAll(
            /\b(?:[a-f0-9]{64}|[a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})\b/gi,
          )) {
            chunk.append(document.createTextNode(text.slice(at, hit.index)));
            const pos = start + Array.from(text.slice(0, hit.index)).length;
            const link = action(hit[0], () => origin(index, pos, hit[0]), "identifier");
            link.title = "Trace this identifier to its renderer";
            link.onclick = (ev) => {
              ev.stopPropagation();
              origin(index, pos, hit[0]).catch((e) => report(e.message, true));
            };
            link.id = "m" + index + "-" + pos;
            issues.push(link);
            chunk.append(link);
            at = hit.index + hit[0].length;
          }
          chunk.append(document.createTextNode(text.slice(at)));
          if (span) {
            chunk.onclick = () => {
              if (window.getSelection().isCollapsed) spanDetails(span).catch((e) => report(e.message, true));
            };
            chunk.title = span.rule;
          }
          pre.append(chunk);
        };
        for (const span of spans) {
          addText(offset, span.start, null);
          addText(span.start, span.end, span);
          offset = span.end;
        }
        addText(offset, chars.length, null);
        card.append(pre);
        if (m.notes.length) card.append(fold("Media notes", raw(m.notes)));
        paper.append(card);
      });
      let issueIndex = 0;
      const outlineButton = action("Message outline", () =>
        inspect(
          make("h2", "Message outline"),
          ...outline.map((entry, i) =>
            row(i + 1 + " · " + entry.label, entry.role + " · " + nf(entry.characters) + " characters", () =>
              entry.card.scrollIntoView({ block: "start" }),
            ),
          ),
        ),
      );
      controls.append(outlineButton);
      const repeated = [...duplicateLines].filter(([, locations]) => locations.length > 1);
      if (repeated.length)
        controls.append(
          action(repeated.length + " repeated lines", () =>
            inspect(
              make("h2", "Repeated lines"),
              ...repeated.map(([line, places]) =>
                fold(places.length + "× " + line.slice(0, 95), makePlaces(line, places, outline)),
              ),
            ),
          ),
        );
      if (issues.length)
        controls.append(
          action(issues.length + " long identifiers · inspect next", () => {
            const issue = issues[issueIndex++ % issues.length];
            issue.scrollIntoView({ block: "center" });
            issue.focus();
            issue.click();
          }),
        );
      controls.append(
        action("Pin for comparison", () => {
          pinBuild(b);
          report("Pinned " + compact(b.id) + " for comparison.");
        }),
      );
      paper.prepend(controls);
    } else if (state.tab === "Selection") {
      const search = make("input");
      search.type = "search";
      search.placeholder = "Filter by source, reason or knoxel";
      search.setAttribute("aria-label", search.placeholder);
      const order = make("select");
      order.setAttribute("aria-label", "Sort evidence");
      for (const label of ["Recorded order", "Highest score", "Source name"])
        order.append(make("option", label));
      const list = make("div");
      const aliases = new Map(b.aliases.entries.map((entry) => [entry.key, entry]));
      const redraw = () => {
        list.replaceChildren();
        const values = [...b.decisions];
        if (order.value === "Highest score") values.sort((a, b) => b.score - a.score);
        if (order.value === "Source name") values.sort((a, b) => a.source.localeCompare(b.source));
        for (const d of values) {
          if (!(d.key + " " + d.source + " " + d.reason).toLowerCase().includes(search.value.toLowerCase())) continue;
          const entry = make("div", null, "knoxel-candidate");
          entry.append(row(
            (d.included ? "Shown" : "Omitted") + " · " + d.key,
            d.source + " · " + d.reason + " · " + d.score.toFixed(3),
            () => candidate(d.key),
          ));
          const id = aliases.get(d.key)?.record_id;
          if (id != null) entry.append(knoxelLink(id));
          list.append(entry);
        }
      };
      search.oninput = redraw;
      order.onchange = redraw;
      if (b.prompt === "needs_appraisal") {
        const { events, omitted } = await readBuild("needs_events");
        const eligible = events.filter((event) => event.axes.length);
        const sources = make("div");
        sources.append(make("p", omitted + " earlier window entries omitted. Links open the current record.", "inv-note"));
        for (const event of events) {
          const item = make("div");
          const who = event.speaker ? " · " + event.speaker : "";
          const meaning = event.axes.length ? "New · " + event.axes.join(", ") : "Context only";
          item.append(knoxelLink(event.record_id), make("small", " v" + event.revision + " · " +
            event.time.slice(0, 16).replace("T", " ") + " · " + event.kind + who + " · " + meaning));
          sources.append(item);
        }
        paper.append(fold(eligible.length + " eligible of " + events.length + " experiences", sources, true));
      }
      paper.append(search, order, list);
      redraw();
    } else if (state.tab === "Sources") {
      paper.append(searchBox());
      for (const s of b.sources) paper.append(row(s.path, compact(s.digest), () => source(s)));
      const observations = await readBuild("observations");
      for (const obs of observations) {
        const receipt = fold("Build observation " + obs.id + " · " + stamp(obs.utc), tree(obs.receipt));
        receipt.append(action("Inspect this render", () => openBuild(b.id, obs.id)));
        paper.append(receipt);
      }
    } else if (state.tab === "Attempts") {
      const attempts = await readBuild("attempts");
      if (!attempts.length) paper.append(make("p", "This build has no recorded model attempt."));
      for (const a of attempts) {
        const card = make("section", undefined, "card");
        card.append(
          make("h3", a.status + " · " + compact(a.id)),
          make(
            "small",
            (a.seconds ?? "—") + " s · " + (a.usage?.prompt_tokens ?? "—") + " provider input tokens",
          ),
        );
        if (a.diagnostic) card.append(make("pre", a.diagnostic, "notice"));
        card.append(realityCheckButton("call", a.id, b.prompt.replaceAll("_", " ") + " · " + a.status + " call " + compact(a.id)));
        card.append(fold("Model answer", raw(a.response)), fold("HTTP deliveries", tree(a.posts)));
        for (const post of a.posts)
          card.append(
            action("Provider response · " + (post.status_code ?? "interrupted"), async () => {
              let body = await read("delivery", { key: post.post_id });
              try {
                body = JSON.parse(body);
              } catch {
                /* Some error responses contain plain text. */
              }
              inspect(make("h2", "HTTP delivery"), raw(body ?? "No response body was received."));
            }),
          );
        paper.append(card);
      }
    } else if (state.tab === "Compare") await comparison(paper);
    else if (state.tab === "Playground") await editor(paper);
    else
      paper.append(
        action("Download exact request body", async () =>
          download(compact(b.id) + "-request.json", await readBuild("wire_raw")),
        ),
        raw(await readBuild("wire")),
      );
  }
  function makePlaces(line, places, outline) {
    const block = make("div");
    block.append(raw(line));
    for (const n of new Set(places))
      block.append(action("Message " + (n + 1), () => outline[n].card.scrollIntoView({ block: "start" })));
    return block;
  }
  async function candidate(key) {
    const c = await readBuild("candidate", { key }),
      d = state.build.decisions.find((x) => x.key === key);
    inspect(
      make("h2", key),
      make("p", d.reason + " · score " + d.score.toFixed(3)),
      make("h3", "Projected text"),
      raw(c.text),
      fold("Selection features", tree(c.features)),
      fold("Captured record revision", tree(c.record)),
      fold("Citation permissions", raw(c.citation_fields)),
    );
    if (c.record_id !== null)
      $("details").append(knoxelLink(c.record_id, "Current knoxel #" + c.record_id), " · ",
        action("Uses in captured prompts", () => openRecord(c.record_id)));
  }
  async function spanDetails(span) {
    if (span.keys.length === 1) await candidate(span.keys[0]);
    else inspect(make("h2", span.source), ...span.keys.map((k) => action(k, () => candidate(k))));
    $("details").prepend(make("div", "Render rule · " + span.rule, "tag"));
    if (span.rule === "instruction" || span.rule === "frame block" || span.rule === "source heading") {
      const spec = await readBuild("spec");
      const rule =
        (spec.instructions || []).find((block) => block.source === span.source) ||
        (spec.sources || []).find((s) => s.source === span.source);
      if (rule) $("details").append(make("h3", "Resolved recipe"), tree(rule));
    }
    const file = state.build.sources.find((s) =>
      span.site
        ? s.path === span.site.path
        : s.path.endsWith(span.rule === "print_field_group" ? "/display_fields.py" : "/presentation.py"),
    );
    if (file)
      $("details").append(action("View rendering code", () => source(file, span.site?.line || 0, span.rule)));
  }
  async function origin(message, position, literal) {
    const result = await readBuild("origin", { message, position, key: literal });
    inspect(make("h2", Array.from(literal).length + " characters in message " + (message + 1)), raw(literal));
    const box = $("details");
    const marker = root.querySelector("#m" + message + "-" + position);
    if (marker) {
      const url = new URL(location.href);
      url.hash = route("agents", {
        agent: state.build.prompt,
        build: state.build.id,
        observation: state.build.observation,
        mark: marker.id,
      });
      const link = make("a", "Link to this occurrence");
      link.href = url.href;
      box.append(link);
    }
    for (const record of result.records || []) {
      const line = make("p");
      line.append(knoxelLink(record.id, "Knoxel " + record.id),
        record.contains ? " contains this literal in the captured revision." : " has a projected view. Its captured content does not contain this literal.");
      box.append(line);
    }
    for (const warning of result.warnings) box.append(make("p", warning, "notice"));
    if (!result.witnesses.length)
      box.append(
        make(
          "p",
          "No tagged return covers this occurrence in the recording. Inspect the captured input or search the checkout.",
          "notice",
        ),
      );
    for (const w of result.witnesses) {
      const heading = w.category === "render_field" ? "Field formatter" : "Section formatter";
      const s = state.build.sources.find((f) => f.path === w.site.path && f.digest === w.digest);
      box.append(
        row(w.site.symbol, heading + " · " + w.site.path + ":" + w.site.line, () =>
          s ? source(s, w.site.line) : currentSource(w.site.path, w.site.line),
        ),
      );
      if (w.caller) box.append(make("small", "Called by " + w.caller.symbol + " · line " + w.caller.line));
    }
    for (const s of result.spans)
      for (const key of s.keys) box.append(row(key, s.rule + " · " + s.source, () => candidate(key)));
    const line = Array.from(state.build.messages[message].text)
      .slice(Math.max(0, position - 25), position)
      .join("")
      .split("\n")
      .pop()
      .trimStart();
    box.append(searchBox(line || literal));
  }
  function searchBox(initial = "") {
    const wrap = make("div", undefined, "card"),
      f = make("input"),
      results = make("div");
    f.type = "search";
    f.placeholder = "Search Python in this checkout";
    f.value = initial;
    const go = async () => {
      const rows = await read("search", { key: f.value });
      results.replaceChildren(
        ...rows.map((r) => row(r.path + ":" + r.line, r.code.trim(), () => currentSource(r.path, r.line))),
      );
      if (!rows.length) results.append(make("small", "No source matches."));
    };
    f.onkeydown = (e) => {
      if (e.key === "Enter") go().catch((err) => report(err.message, true));
    };
    wrap.append(f, action("Search repository", go), results);
    return wrap;
  }
  async function currentSource(path, line) {
    showSource(await read("current", { key: path }), line);
  }
  async function source(file, line = 0, symbol = "") {
    showSource(await readBuild("source", { key: file.digest, file: file.path }), line, symbol);
  }
  function showSource(s, line = 0, symbol = "") {
    const dialog = $("source");
    if (!dialog.open) dialog.showModal();
    $("sourceTitle").textContent = s.path;
    const version = s.versions.at(-1),
      meta = $("sourceMeta");
    meta.replaceChildren(make("code", s.local_path));
    const missing = !version?.commit_hash;
    if (missing)
      meta.append(make("div", "Commit unavailable. Showing the current checkout when available.", "notice"));
    else {
      meta.append(make("p", "HEAD " + version.commit_hash + " · " + version.state));
      if (version.state !== "committed")
        meta.append(
          make("div", "Working-tree source was captured. HEAD alone cannot reproduce these bytes.", "notice"),
        );
    }
    if (s.changed) meta.append(make("div", "The checkout differs from the captured source.", "notice"));
    const locationNote = make("small");
    meta.append(locationNote);
    const draw = (body) => {
      const code = $("sourceCode");
      code.replaceChildren();
      if (body == null) {
        code.textContent = "File unavailable.";
        return;
      }
      const lines = body.split(/\r?\n/);
      let focus = line;
      locationNote.textContent = "";
      if (line && s.archived && body !== s.archived) {
        const captured = s.archived.split(/\r?\n/)[line - 1];
        if (lines[line - 1] !== captured) {
          const matches = [];
          lines.forEach((text, i) => {
            if (text === captured) matches.push(i + 1);
          });
          focus = matches.length === 1 ? matches[0] : 0;
          locationNote.textContent = focus
            ? "The captured line now appears at line " + focus + "."
            : "The captured line has no unique match in this revision.";
        }
      }
      if (!focus && symbol) focus = lines.findIndex((text) => text.includes("def " + symbol + "(")) + 1;
      lines.forEach((text, i) => {
        const span = make("span", String(i + 1).padStart(4) + "   " + text, i + 1 === focus ? "focus" : "");
        code.append(span);
      });
      code.querySelector(".focus")?.scrollIntoView({ block: "center" });
    };
    $("sourceControls").replaceChildren();
    if (s.archived != null) $("sourceControls").append(action("Captured source", () => draw(s.archived)));
    if (s.current != null) $("sourceControls").append(action("Current checkout", () => draw(s.current)));
    if (version?.commit_hash)
      $("sourceControls").append(
        action("Committed source", async () => {
          try {
            draw(await readBuild("commit", { key: s.digest, file: s.path }));
          } catch (error) {
            meta.append(make("p", error.message, "notice"));
            draw(s.current ?? s.archived);
          }
        }),
      );
    if (navigator.clipboard)
      $("sourceControls").append(
        action("Copy location", () => navigator.clipboard.writeText(s.local_path + (line ? ":" + line : ""))),
      );
    draw(missing ? (s.current ?? s.archived) : s.archived);
  }

  async function comparison(paper) {
    const b = state.build,
      base = state.compare;
    paper.append(
      action("Use this build as baseline", () => {
        pinBuild(b);
        return renderBuild();
      }),
    );
    if (!base) {
      paper.append(make("p", "Pin a baseline, then open a second build."));
      return;
    }
    paper.append(make("h3", compact(base.id) + " → " + compact(b.id)));
    const diff = await readBuild("compare", { key: base.id });
    if (!diff.same_input)
      paper.append(make("p", "The builds use different captured invocations or messages.", "notice"));
    const old = new Set(base.decisions.filter((d) => d.included).map((d) => d.key));
    const now = new Set(b.decisions.filter((d) => d.included).map((d) => d.key));
    const gained = [...now].filter((k) => !old.has(k)),
      lost = [...old].filter((k) => !now.has(k));
    paper.append(
      make(
        "p",
        nf(base.budget.estimated_tokens) +
          " → " +
          nf(b.budget.estimated_tokens) +
          " estimated tokens · " +
          gained.length +
          " added · " +
          lost.length +
          " removed",
      ),
      fold("Selection changes", raw({ added: gained, removed: lost })),
    );
    const pre = make("pre", undefined, "data");
    for (const line of diff.lines)
      pre.append(make("span", line + "\n", line.startsWith("+") ? "add" : line.startsWith("-") ? "del" : ""));
    paper.append(diff.lines.length ? pre : make("p", "The rendered messages are identical."));
  }
  report("Reading captured prompt…");
  const [build, permissions] = await Promise.all([
    read("build", { build: id, observation: params.get("observation") || 0 }),
    read("status"),
  ]);
  if (signal.aborted) return;
  state.build = build;
  state.status = permissions;
  const against = params.get("against") || sessionStorage.getItem(pinKey);
  if (against) {
    try {
      state.compare = await read("build", { build: against });
    } catch (error) {
      if (error.name === "AbortError") throw error;
      if (params.get("against")) throw error;
      sessionStorage.removeItem(pinKey);
    }
    if (params.has("against")) state.tab = "Compare";
  }
  report("");
  await renderBuild();
  if (params.has("candidate")) await candidate(params.get("candidate"));
  const marker = params.get("mark");
  if (marker && /^m[0-9]+-[0-9]+$/.test(marker)) {
    const match = root.querySelector("#" + marker);
    match?.scrollIntoView({ block: "center" });
    match?.click();
  }
}
