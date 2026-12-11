import { api, fold, make, message, route } from "./investigation-ui.js";

// Each dropdown follows the terminal attempt of one case replay. Builds can be shared by multiple samples.
export function openReplayComparison(section, nodes, selection, signal) {
  const versions = nodes.filter((v) => v.samples.some((s) => s.attempt_id && s.source_build));
  const dialog = make("dialog", null, "inv-drawer replay-comparison");
  dialog.setAttribute("aria-label", "Compare replay calls");
  const close = make("button", "Close comparison");
  close.onclick = () => dialog.close();
  dialog.onclose = () => dialog.remove();
  const toolbar = make("div", null, "replay-controls");
  const capture = make("select");
  const captureLabel = make("label", "Captured input ");
  captureLabel.append(capture);
  const permalink = make("a", "Link to this comparison");
  const display = make("select");
  display.add(new Option("Full prompt", "prompt"));
  display.add(new Option("Model output", "output"));
  if (selection.view === "output") display.value = "output";
  const displayLabel = make("label", "Show ");
  displayLabel.append(display);
  toolbar.append(captureLabel, displayLabel, permalink);
  const input = make("div");
  const columns = make("div", null, "inv-prompt-columns");
  dialog.append(close, make("h2", "Compare replay calls"),
    make("p", "Start with the same incoming message on both sides. Choose a later model call to inspect a repair.", "inv-note"),
    toolbar, input, columns);
  section.append(dialog);
  dialog.showModal();
  const sides = [];
  let revision = 0;
  let captureKey = selection.capture;
  function updateLink() {
    permalink.href = route("optimization", { study: selection.study, agent: selection.agent, review: selection.review,
      before: sides[0].version.value, after: sides[1].version.value, replay: "1",
      capture: capture.value, view: display.value, leftCall: sides[0].call.value, rightCall: sides[1].call.value });
  }
  function showCall(side) {
    const call = side.calls[Number(side.call.value)];
    if (!call) return;
    const wire = JSON.parse(call.request_body);
    const messages = make("div");
    for (const [index, msg] of wire.messages.entries()) {
      messages.append(make("h5", (index + 1) + " · " + msg.role),
        make("pre", typeof msg.content === "string" ? msg.content : JSON.stringify(msg.content, null, 2)));
    }
    const output = make("section");
    output.append(make("h4", "Model output"));
    const response = call.response;
    let formatted = response;
    if (response) {
      try { formatted = JSON.stringify(JSON.parse(response), null, 2); }
      catch { /* Rejected answers and Markdown-wrapped replies retain their original text. */ }
    }
    output.append(make("pre", formatted ?? "No response text was recorded."));
    if (formatted !== response) output.append(fold("Exact response text", make("pre", response)));
    if (display.value === "output") {
      side.paper.replaceChildren(output);
      if (call.diagnostic) side.paper.append(fold("Validation diagnostic", make("pre", call.diagnostic)));
    } else {
      side.paper.replaceChildren(messages);
    }
    side.paper.scrollTop = 0;
    updateLink();
  }
  async function loadCases(preferredCalls = []) {
    const epoch = ++revision;
    const [left, right] = sides.map((s) => versions.find((v) => v.id === s.version.value));
    const matches = left.samples.filter((e) => e.source_build && e.attempt_id &&
      right.samples.some((r) => r.source_build === e.source_build && r.attempt_id));
    capture.replaceChildren(...matches.map((e) => new Option(e.title, e.source_build)));
    if (matches.some((e) => e.source_build === captureKey)) capture.value = captureKey;
    captureKey = capture.value;
    capture.disabled = !matches.length;
    input.replaceChildren();
    for (const side of sides) {
      side.retries.textContent = "";
      side.calls = [];
      side.call.replaceChildren();
      side.call.disabled = true;
      message(matches.length ? "Loading recorded calls…" : "These versions have no shared recorded input.", side.paper);
    }
    if (!matches.length) { permalink.removeAttribute("href"); return; }
    const events = [left, right].map((v) => v.samples.find((e) => e.source_build === captureKey && e.attempt_id));
    try {
      const [source, ...chains] = await Promise.all([
        api("api/studio", { op: "event", record: events[0].id, study: selection.study }, signal),
        ...events.map((e) => api("api/studio", { op: "replay_calls", key: e.attempt_id }, signal))
      ]);
      if (epoch !== revision || !dialog.open || signal.aborted) return;
      const stimulus = JSON.parse(source).source_text;
      if (stimulus) input.append(fold("Incoming message", make("pre", stimulus), true));
      for (const [i, side] of sides.entries()) {
        side.calls = chains[i];
        for (const [index, call] of side.calls.entries())
          side.call.add(new Option((index + 1) + " of " + side.calls.length + " · " + call.status, index));
        const preferred = preferredCalls[i];
        side.call.selectedIndex = preferred != null && side.call.options[preferred] ? Number(preferred) : 0;
        const repairs = side.calls.length - 1;
        side.retries.textContent = repairs ? repairs + (repairs === 1 ? " retry" : " retries") : "First call only";
        side.retries.classList.toggle("inv-retries", repairs > 0);
        side.call.disabled = false;
        showCall(side);
      }
    } catch (error) {
      if (epoch === revision && dialog.open && !signal.aborted)
        for (const side of sides) message(error.message, side.paper);
    }
  }
  for (const [i, name] of ["Before", "After"].entries()) {
    const pane = make("section"), controls = make("div", null, "replay-controls");
    const versionLabel = make("label", name + " "), version = make("select");
    version.setAttribute("aria-label", name + " version");
    for (const v of versions) version.add(new Option("V" + v.number + " · " + v.title, v.id));
    const id = i === 0 ? selection.before : selection.after;
    if (versions.some((v) => v.id === id)) version.value = id;
    version.onchange = () => loadCases();
    versionLabel.append(version);
    const callLabel = make("label", "Model call "), call = make("select");
    call.setAttribute("aria-label", name + " model call");
    callLabel.append(call);
    const retries = make("span");
    controls.append(versionLabel, callLabel, retries);
    const paper = make("article", null, "inv-prompt-messages");
    paper.tabIndex = 0;
    const side = {version, call, paper, retries, calls: []};
    sides.push(side);
    call.onchange = () => showCall(side);
    pane.append(controls, paper);
    columns.append(pane);
  }
  display.onchange = () => sides.forEach(showCall);
  capture.onchange = () => { captureKey = capture.value; loadCases(); };
  loadCases([selection.leftCall, selection.rightCall]);
}
