// The scroll window and selected evidence belong to one ghost and one visit to Chat.
import { api, count, link, make, route } from "./investigation-ui.js";

const dayFormat = new Intl.DateTimeFormat(undefined, { weekday: "short", day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

function storyDay(timestamp) {
  if (!timestamp) return "Undated";
  return dayFormat.format(new Date(timestamp.slice(0, 10) + "T12:00:00Z"));
}

function messageBubble(turn, companion, selected, expanded, search) {
  const outgoing = turn.speaker === companion;
  const group = make("div", null, "chat-message" + (outgoing ? " sent" : ""));
  const bubble = make("button", null, "chat-bubble " + (outgoing ? "outgoing" : "incoming"));
  bubble.type = "button";
  bubble.dataset.chatId = turn.id;
  bubble.setAttribute("aria-pressed", String(selected));
  const byline = make("span", null, "chat-byline");
  const time = make("time", turn.timestamp?.slice(11, 16) || "");
  if (turn.timestamp) time.dateTime = turn.timestamp;
  time.title = [turn.timestamp, turn.wall_at && "Recorded " + turn.wall_at].filter(Boolean).join(" · ");
  byline.append(make("strong", turn.speaker), time);
  const words = make("span", null, "chat-words");
  words.id = "chat-words-" + turn.id;
  const lower = turn.text.toLocaleLowerCase();
  const needle = search.toLocaleLowerCase();
  let start = 0;
  let match = needle ? lower.indexOf(needle) : -1;
  while (match >= 0) {
    words.append(turn.text.slice(start, match), make("mark", turn.text.slice(match, match + needle.length)));
    start = match + needle.length;
    match = lower.indexOf(needle, start);
  }
  words.append(turn.text.slice(start));
  bubble.append(byline, words);
  group.append(bubble);
  if (!search && (turn.text.length > 600 || turn.text.split("\n").length > 8)) {
    const show = expanded.has(turn.id);
    words.classList.toggle("chat-preview", !show);
    const more = make("button", show ? "Collapse message" : "Read full message", "chat-disclosure");
    more.setAttribute("aria-controls", words.id);
    more.setAttribute("aria-expanded", String(show));
    more.onclick = () => {
      const folded = expanded.delete(turn.id);
      if (!folded) expanded.add(turn.id);
      words.classList.toggle("chat-preview", folded);
      more.textContent = folded ? "Read full message" : "Collapse message";
      more.setAttribute("aria-expanded", String(!folded));
    };
    group.append(more);
  }
  return group;
}

function readableEvidence(text, className) {
  const paragraph = make("p", text, className);
  if (text.length <= 550 && text.split("\n").length <= 7) return paragraph;
  const details = make("details", null, "chat-long-evidence");
  const preview = make("span", text, "chat-evidence-preview");
  preview.setAttribute("aria-hidden", "true");
  const toggle = make("span", "Read full text", "chat-text-toggle");
  const summary = make("summary");
  summary.append(preview, toggle);
  details.append(summary, paragraph);
  details.ontoggle = () => { toggle.textContent = details.open ? "Collapse text" : "Read full text"; };
  return details;
}

function evidenceGroup(title, records, open) {
  const group = make("details", null, "chat-evidence-group");
  group.open = open;
  group.append(make("summary", title + " (" + count(records.length) + ")"));
  for (const record of records) {
    const item = make("article");
    const reference = link("#" + record.id, "record/" + record.id, {});
    item.append(make("strong", record.label), reference, readableEvidence(record.text, "chat-summary"));
    group.append(item);
  }
  return group;
}

class Conversation {
  constructor(params, signal) {
    this.signal = signal;
    this.rows = [];
    this.revision = "";
    this.selected = null;
    this.openRecord = Number(params.get("record"));
    this.expanded = new Set();
    this.hasOlder = false;
    this.entity = params.get("entity") || "";
    this.shell = make("div", null, "split-view chat-shell");
    this.conversation = make("section", null, "pane chat-conversation");
    this.evidence = make("aside", null, "pane chat-evidence");
    this.shell.append(this.conversation, this.evidence);

    this.scroller = make("div", null, "chat-scroll");
    this.scroller.tabIndex = 0;
    this.scroller.setAttribute("role", "region");
    this.scroller.setAttribute("aria-label", "Conversation history");
    // Only the small status line announces changes. Prepending 40 older bubbles should be silent.
    this.scroller.setAttribute("aria-live", "off");
    this.stream = make("div", null, "chat-stream");
    this.scroller.append(this.stream);
    this.historyButton = make("button", "↑ Earlier messages", "chat-history");
    this.historyButton.type = "button";
    this.historyButton.onclick = () => this.load("older");
    this.latest = make("button", "Jump to latest ↓", "chat-latest");
    this.latest.type = "button";
    this.latest.hidden = true;
    this.latest.onclick = () => this.toLatest();
    this.scroller.onscroll = () => {
      this.latest.hidden = this.nearLatest();
      if (this.hasOlder && this.scroller.scrollTop < 48 && !this.request) this.load("older");
    };
    const heading = make("div", null, "chat-heading");
    this.status = make("span", "", "muted chat-count");
    this.status.setAttribute("role", "status");
    heading.append(make("h1", "Public conversation"), this.status);
    const filters = make("div", null, "chat-filters");
    this.speakers = make("select");
    this.speakers.setAttribute("aria-label", "Foreign entity");
    this.speakers.onchange = () => {
      this.entity = this.speakers.value;
      this.filter();
    };
    this.search = make("input");
    this.search.type = "search";
    this.search.placeholder = "Find speech or speaker";
    this.search.setAttribute("aria-label", "Search all public messages");
    this.search.value = params.get("text") || "";
    this.search.oninput = () => {
      clearTimeout(this.searchTimer);
      this.request?.abort();
      this.searchTimer = setTimeout(() => this.filter(), 160);
    };
    filters.append(this.speakers, this.search);
    const toolbar = make("div", null, "chat-toolbar");
    toolbar.append(heading, filters);
    this.conversation.append(toolbar, this.scroller, this.latest);
    this.stream.onclick = (event) => {
      const bubble = event.target.closest("[data-chat-id]");
      if (bubble) this.select(Number(bubble.dataset.chatId), true);
    };
    this.back = make("button", "← Conversation", "chat-back");
    this.back.onclick = () => {
      this.shell.classList.remove("show-chat-evidence");
      this.stream.querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
    };
    this.paper = make("div", null, "chat-paper");
    this.evidence.append(this.back, this.paper);
    this.paper.append(make("h2", "Message evidence"));
    this.refreshTimer = setInterval(() => {
      if (!document.hidden && !document.querySelector("dialog[open]") && !this.request) {
        this.load(this.revision ? "refresh" : "filter");
      }
    }, 10000);
    signal.addEventListener("abort", () => {
      clearInterval(this.refreshTimer);
      clearTimeout(this.searchTimer);
    }, { once: true });
  }

  nearLatest() {
    return this.scroller.scrollHeight - this.scroller.clientHeight - this.scroller.scrollTop < 24;
  }

  toLatest() {
    this.scroller.scrollTop = this.scroller.scrollHeight;
    this.latest.hidden = true;
  }

  filter() {
    const url = route("chat", { entity: this.entity, text: this.search.value.trim() });
    history.replaceState(null, "", url);
    this.load("filter");
  }

  async load(mode) {
    if (this.signal.aborted) return;
    if (mode === "older" && (!this.hasOlder || !this.rows.length)) return;
    this.request?.abort();
    const request = new AbortController();
    this.request = request;
    const signal = AbortSignal.any([this.signal, request.signal]);
    const args = { entity: this.entity, text: this.search.value.trim() };
    if (mode === "filter" && this.openRecord) args.from = this.openRecord;
    if (mode === "older") args.before = this.rows[0].id;
    if (mode === "refresh") {
      args.from = this.rows[0]?.id;
      args.revision = this.revision;
    }
    if (mode === "older") this.historyButton.textContent = "Loading earlier messages…";
    if (mode === "filter") this.status.textContent = "Finding messages…";
    try {
      const page = await api("api/chat/page", args, signal);
      if (signal.aborted || page.unchanged) return;
      if (mode === "older" && !page.reset && page.revision !== this.revision) {
        await this.load("refresh");
        return;
      }
      const scrollerTop = this.scroller.getBoundingClientRect().top;
      const wasFollowing = this.nearLatest();
      const inspectingLatest = this.rows.length && this.selected === this.rows.at(-1).id;
      const anchor = [...this.stream.querySelectorAll("[data-chat-id]")].find((bubble) =>
        bubble.getBoundingClientRect().bottom > scrollerTop);
      const anchorOffset = anchor ? anchor.getBoundingClientRect().top - scrollerTop : 0;
      this.rows = mode === "older" && !page.reset ? [...page.rows, ...this.rows] : page.rows;
      this.hasOlder = page.has_older;
      this.revision = page.revision;
      this.speakers.replaceChildren(new Option("All speakers", ""));
      for (const speaker of page.speakers) {
        if (speaker !== page.companion) this.speakers.add(new Option(speaker + " & " + page.companion, speaker));
      }
      this.speakers.value = this.entity;
      const suffix = args.text ? (page.total === 1 ? " match" : " matches") : (page.total === 1 ? " message" : " messages");
      this.status.textContent = count(page.total) + suffix;
      this.renderRows(page.companion);
      if (mode === "filter" || (mode === "refresh" && wasFollowing)) {
        this.toLatest();
      } else {
        const restored = anchor && this.stream.querySelector('[data-chat-id="' + anchor.dataset.chatId + '"]');
        if (restored) this.scroller.scrollTop += restored.getBoundingClientRect().top - scrollerTop - anchorOffset;
        else this.toLatest();
        this.latest.hidden = this.nearLatest();
      }
      if (this.openRecord && this.rows.some(row=>row.id === this.openRecord)) {
        this.select(this.openRecord, false);
        this.stream.querySelector('[data-chat-id="'+this.openRecord+'"]')?.scrollIntoView({block:"center"});
        this.openRecord=0;
      } else if (mode === "refresh" && wasFollowing && inspectingLatest && this.rows.length && this.rows.at(-1).id !== this.selected) {
        this.select(this.rows.at(-1).id, false);
      } else if (!this.rows.some((row) => row.id === this.selected)) {
        if (this.rows.length) this.select(this.rows.at(-1).id, false);
        else {
          this.selected = null;
          this.detailsRequest?.abort();
          this.paper.replaceChildren(make("h2", "Message evidence"), make("p", "Select a message to inspect its cycle."));
        }
      }
    } catch (error) {
      if (!signal.aborted) this.status.textContent = "Could not load messages · " + error.message;
    } finally {
      if (this.request === request) {
        this.request = null;
        this.historyButton.textContent = "↑ Earlier messages";
      }
    }
  }

  renderRows(companion) {
    const fragment = document.createDocumentFragment();
    this.historyButton.hidden = !this.hasOlder;
    fragment.append(this.historyButton);
    let previousDay = null;
    for (const turn of this.rows) {
      const day = storyDay(turn.timestamp);
      if (day !== previousDay) fragment.append(make("h2", day, "chat-day"));
      previousDay = day;
      fragment.append(messageBubble(turn, companion, this.selected === turn.id, this.expanded, this.search.value.trim()));
    }
    if (!this.rows.length) fragment.append(make("p", this.search.value ? "No messages match this search." : "No public messages in this conversation.", "chat-empty"));
    this.stream.replaceChildren(fragment);
  }

  async select(recordId, openPane) {
    this.selected = recordId;
    history.replaceState(null, "", route("chat",{entity:this.entity,text:this.search.value.trim(), record:recordId}));
    for (const el of this.stream.querySelectorAll("[data-chat-id]")) {
      el.setAttribute("aria-pressed", String(Number(el.dataset.chatId) === recordId));
    }
    if (openPane) {
      this.shell.classList.add("show-chat-evidence");
      if (this.back.offsetWidth) this.back.focus({ preventScroll: true });
    }
    const turn = this.rows.find((row) => row.id === recordId);
    this.detailsRequest?.abort();
    this.detailsRequest = new AbortController();
    const signal = AbortSignal.any([this.signal, this.detailsRequest.signal]);
    const title = make("h2", "Message evidence");
    const source = make("div", null, "chat-source");
    source.append(make("strong", turn.speaker), link("Record #" + recordId, "record/" + recordId, {}));
    this.paper.replaceChildren(title, source, make("p", "Reading recorded cycle…", "muted"));
    this.evidence.scrollTop = 0;
    try {
      const data = await api("api/chat/evidence", { record: recordId }, signal);
      if (signal.aborted) return;
      this.paper.replaceChildren(title, source);
      if (!data.cycle) {
        const unavailable = data.recorded_tick == null ? "This message has no recorded cycle." :
          "Recorded at cycle " + data.recorded_tick + ". This ghost has no accepted workspace broadcast for that tick.";
        this.paper.append(make("p", unavailable, "muted"));
        return;
      }
      const cycle = data.cycle;
      const head = make("div", null, "chat-cycle-head");
      head.append(make("h3", "Cycle " + cycle.tick + " · " + cycle.slot), link("Open in profiler →", "profiler", { tick: cycle.tick }));
      this.paper.append(head,link("Trace in Cycle flow →","flow",{tick:cycle.tick,record:recordId,trace:"Neighbors"}));
      if (cycle.summary) this.paper.append(readableEvidence(cycle.summary, "chat-summary"));
      const appraisal = cycle.records.filter((row) => row.group === "appraisal");
      const decisions = cycle.records.filter((row) => row.group === "decision");
      const percepts = cycle.records.filter((row) => row.group === "percept");
      if (appraisal.length) this.paper.append(evidenceGroup("Appraisal", appraisal, true));
      if (decisions.length) this.paper.append(evidenceGroup("Decisions and routing", decisions, true));
      if (percepts.length) this.paper.append(evidenceGroup("Codelet percepts", percepts, false));
      if (cycle.codelets.length) {
        const runs = make("details", null, "chat-evidence-group");
        runs.append(make("summary", "Codelet runs (" + count(cycle.codelets.length) + ")"));
        for (const run of cycle.codelets) {
          const item = make("article");
          item.append(make("strong", run.codelet), make("p", "Wave " + run.wave + " · " + run.status + " · score " + run.score));
          runs.append(item);
        }
        this.paper.append(runs);
      }
      this.paper.append(link("Full cycle record →", "cycle/" + cycle.tick, {}));
    } catch (error) {
      if (!signal.aborted) this.paper.replaceChildren(title, source, make("p", "Could not read cycle · " + error.message));
    }
  }
}

export async function renderChat(root, params, signal) {
  const chat = new Conversation(params, signal);
  root.replaceChildren(chat.shell);
  await chat.load("filter");
}
