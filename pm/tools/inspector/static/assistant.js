// One temporary conversation follows the operator across tabs of this mounted ghost.
import { api, make, route, pretty } from "./investigation-ui.js";
import { renderAnswer } from "./assistant-markdown.js";

function context() {
  const [path, args] = location.hash.slice(2).split("?");
  const [section, key] = path.split("/");
  const params = new URLSearchParams(args);
  const tab = section || "overview";
  const chat = document.querySelector("[data-chat-id][aria-pressed=true]");
  const node = params.get("node") || "";
  const record =
    Number(
      node.startsWith("k:")
        ? node.slice(2)
        : tab === "record"
          ? key
          : chat?.dataset.chatId || params.get("record"),
    ) || null;
  const cycles = (params.get("tick") || (tab === "cycle" ? key : "") || "")
    .split(",")
    .map(Number)
    .filter((n) => Number.isSafeInteger(n) && n > 0);
  const chatTick = document.querySelector('.chat-cycle-head a[href^="#/profiler"]');
  if (chatTick) cycles.push(Number(new URLSearchParams(chatTick.hash.split("?")[1]).get("tick")));
  const selected = document.querySelector(
    ".gx-details section, .pr-evidence-body, .chat-paper, .inv-pane:last-of-type, #page .grid",
  );
  const excerpt = selected?.innerText || document.querySelector("#page").innerText;
  const selection = [
    location.hash.slice(0, 4000),
    excerpt.slice(0, 4800),
    excerpt.length > 4800 ? "(Visible text excerpt only)" : "",
  ].join("\n");
  return {
    tab,
    record,
    cycles,
    node,
    selection,
    span: params.get("span") || "",
    call: params.get("call") || "",
    build: params.get("build") || "",
    study: params.get("study") || "",
  };
}

function destination(target) {
  if (target.view === "record") return "#/record/" + target.record;
  const query = {
    lineage: target.view === "relations" && target.records.length ? 1 : undefined,
    tick: target.cycles.join(","),
    record: target.record,
    records: target.records.join(","),
    span: target.span,
    call: target.call,
    agent: target.agent,
    node: target.node,
  };
  if (target.view === "profiler" && !target.cycles.length) query.unassigned = 1;
  return route(target.view, query);
}

export function installAssistant(home) {
  if (new URLSearchParams(location.search).has("knoxel_panel")) return;
  const toggle = make("button", "Ask debugger", "ask-toggle");
  toggle.setAttribute("aria-expanded", "false");
  toggle.setAttribute("aria-controls", "ask-panel");
  document.querySelector("#tabs").append(toggle);
  const panel = make("aside", null, "ask-panel");
  panel.id = "ask-panel";
  panel.hidden = true;
  const head = make("div", null, "ask-head"),
    close = make("button", "Close"),
    reset = make("button", "New chat");
  head.append(make("h2", "Debugger assistant"), reset, close);
  const scope = make("div", null, "ask-scope"),
    thread = make("div", null, "ask-thread");
  thread.setAttribute("role", "log");
  const form = make("form"),
    input = make("textarea"),
    send = make("button", "Send"),
    stop = make("button", "Stop");
  input.placeholder = "Ask about this selection…";
  input.rows = 3;
  input.maxLength = 16000;
  input.setAttribute("aria-label", "Question for debugger");
  const progress = make("div", null, "ask-progress"),
    controls = make("div", null, "ask-actions");
  progress.setAttribute("role", "status");
  controls.append(make("small", "Enter to send · Shift + Enter for a line"), stop, send);
  stop.type = "button";
  send.type = "submit";
  stop.hidden = true;
  form.append(progress, input, controls);
  panel.append(head, scope, thread, form);
  document.body.append(panel);
  const history = [];
  let active = null;
  function show(visible) {
    panel.hidden = !visible;
    toggle.setAttribute("aria-expanded", String(visible));
    if (visible) {
      updateScope();
      input.focus();
      thread.scrollTop = thread.scrollHeight;
    } else toggle.focus({ preventScroll: true });
  }
  toggle.onclick = () => show(panel.hidden);
  close.onclick = () => show(false);
  panel.onkeydown = (e) => {
    if (e.key === "Escape") show(false);
  };
  function updateScope() {
    if (panel.hidden) return;
    const c = context();
    scope.textContent = [
      home.companion_name,
      pretty(c.tab),
      c.cycles.length ? "Cycle " + c.cycles.join(", ") : "",
      c.record ? "#" + c.record : c.span ? "Selected operation" : "",
    ]
      .filter(Boolean)
      .join("  /  ");
  }
  function welcome() {
    thread.replaceChildren(
      make("strong", "Investigate this ghost"),
      make(
        "p",
        home.configured
          ? "Each question includes your current selection. The configured model can read evidence and open debugger views. Chat lasts until you reload."
          : "No model configured. Start the debugger with --config config.yaml to ask questions.",
      ),
    );
    if (!home.configured) return;
    for (const text of [
      "What led to the selected decision? Show the evidence.",
      "Find where “nothing dramatic” first appeared in prompts and replies.",
      "Show the latest intention and its predecessors.",
      "Which inputs reached action selection in this cycle?",
    ]) {
      const example = make("button", text);
      example.onclick = () => {
        input.value = text;
        input.focus();
      };
      thread.append(example);
    }
  }
  welcome();
  send.disabled = input.disabled = !home.configured;
  reset.onclick = () => {
    history.length = 0;
    welcome();
    progress.textContent = "";
    input.value = "";
    input.focus();
  };
  window.addEventListener("hashchange", updateScope);
  document.addEventListener("click", () => requestAnimationFrame(updateScope));
  input.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!active) form.requestSubmit();
    }
  };
  stop.onclick = async () => {
    if (!active) return;
    const id = active;
    try {
      const data = await api("api/assistant/cancel", {}, undefined, { request_id: id });
      if (active === id) progress.textContent = data.cancelled ? "Stopping…" : "Question is no longer active";
    } catch (error) {
      progress.textContent = error.message;
    }
  };
  form.onsubmit = async (e) => {
    e.preventDefault();
    const question = input.value.trim();
    if (!question || active || !home.configured) return;
    const id =
      crypto.randomUUID?.() ||
      "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (c) =>
        (Number(c) ^ (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (Number(c) / 4)))).toString(16),
      );
    active = id;
    updateScope();
    const evidence = context(),
      start = location.hash;
    if (thread.querySelector(":scope > strong")) thread.replaceChildren();
    thread.append(make("div", question, "ask-question"), make("small", scope.textContent));
    thread.scrollTop = thread.scrollHeight;
    input.value = "";
    send.hidden = true;
    stop.hidden = false;
    reset.disabled = true;
    progress.textContent = "Connecting to the configured model…";
    let timer;
    async function poll() {
      try {
        const data = await api("api/assistant/status", { id });
        if (active === id && data.stage !== "Idle")
          progress.textContent = [data.stage, ...data.tools.slice(-2).map(pretty)].join(" · ");
      } catch (error) {
        if (active === id) progress.textContent = "Cannot read progress. " + error.message;
      }
      if (active === id) timer = setTimeout(poll, 1200);
    }
    timer = setTimeout(poll, 750);
    try {
      const result = await api("api/assistant/ask", {}, undefined, {
        request_id: id,
        question,
        context: evidence,
        history,
      });
      history.push({ question, answer: result.answer });
      const turn = make("div", null, "ask-answer");
      turn.append(make("strong", result.model), renderAnswer(result.answer));
      if (result.tools.length) {
        const detail = make("details");
        detail.append(
          make("summary", result.tools.length + " tool calls"),
          make("small", result.tools.map(pretty).join(" → ")),
        );
        turn.append(detail);
      }
      for (const target of result.targets) {
        const a = make("a", target.label);
        a.href = destination(target);
        a.onclick = () => {
          if (innerWidth < 1200) show(false);
        };
        turn.append(a);
      }
      thread.append(turn);
      if (result.navigate && result.targets.length && location.hash === start && !panel.hidden) {
        location.hash = destination(result.targets[0]);
        if (innerWidth < 1200) show(false);
      }
    } catch (error) {
      thread.append(make("p", error.message, "ask-error"));
      if (!input.value) input.value = question;
    } finally {
      active = null;
      clearTimeout(timer);
      progress.textContent = "";
      reset.disabled = false;
      send.hidden = false;
      stop.hidden = true;
      thread.scrollTop = thread.scrollHeight;
      if (!panel.hidden) {
        updateScope();
        input.focus({ preventScroll: true });
      }
    }
  };
}
