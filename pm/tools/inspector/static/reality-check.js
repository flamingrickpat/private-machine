import { api, link, make } from "./investigation-ui.js";

// Keep each conversation with the evidence that opened it, including when a study refreshes.
const conversations = new Map();
const homeSettings = new Map();

function inlineText(element, text) {
  for (const token of text.split(/(\*\*[^*\n]+?\*\*|`[^`\n]+?`)/g)) {
    if (token.startsWith("**") && token.endsWith("**") && token.length > 4) {
      const strong = make("strong");
      inlineText(strong, token.slice(2, -2));
      element.append(strong);
    } else if (token.startsWith("`") && token.endsWith("`") && token.length > 2) {
      element.append(make("code", token.slice(1, -1)));
    } else element.append(document.createTextNode(token));
  }
}

// Model text can contain quoted HTML, commands or evidence from the original prompt.
// Construct a small set of reading elements directly and preserve all other text literally.
function answerBody(text) {
  const body = make("div", null, "reality-answer");
  let paragraph = null, list = null, fence = null;
  for (const line of text.split(/\r?\n/)) {
    if (fence) {
      if (/^\s*```\s*$/.test(line)) fence = null;
      else fence.append(document.createTextNode(line + "\n"));
      continue;
    }
    if (/^\s*```/.test(line)) {
      paragraph = list = null;
      fence = make("code");
      const pre = make("pre");
      pre.append(fence);
      body.append(pre);
      continue;
    }
    if (!line.trim()) { paragraph = list = null; continue; }
    const heading = /^#{1,6}\s+(.+)$/.exec(line);
    if (heading) {
      paragraph = list = null;
      const title = make("h3");
      inlineText(title, heading[1]);
      body.append(title);
      continue;
    }
    const bullet = /^\s*([-*+]|\d+\.)\s+(.+)$/.exec(line);
    if (bullet) {
      paragraph = null;
      const tag = /\d/.test(bullet[1]) ? "ol" : "ul";
      if (list?.localName !== tag) {
        list = make(tag);
        if (tag === "ol") list.start = parseInt(bullet[1], 10);
        body.append(list);
      }
      const item = make("li");
      inlineText(item, bullet[2]);
      list.append(item);
      continue;
    }
    list = null;
    if (!paragraph) {
      paragraph = make("p");
      body.append(paragraph);
    } else paragraph.append(document.createTextNode(" "));
    inlineText(paragraph, line);
  }
  return body;
}

export function realityCheckButton(kind, key, label) {
  const holder = make("span", null, "reality-action");
  const button = make("button", "Reality check");
  button.type = "button";
  button.setAttribute("aria-haspopup", "dialog");
  button.title = "Ask questions about " + label;
  holder.append(button);
  button.onclick = () => openConversation(kind, key, label, button);
  return holder;
}

function openConversation(kind, key, label, opener, session = null) {
  const home = location.pathname + location.search;
  const identity = JSON.stringify([home, kind, key]);
  let chat = conversations.get(identity);
  if (!chat) {
    chat = new RealityConversation(kind, key, label);
    conversations.set(identity, chat);
  }
  return chat.open(opener, home, session);
}

export async function renderSavedReviews(root, params, signal) {
  const { reviews } = await api("api/reality/history", {}, signal);
  const page = make("section", null, "home-overview");
  page.append(link("Overview", "", {}), make("h1", "Saved reviews"));
  const list = make("div", null, "sheet");
  page.append(list);
  root.replaceChildren(page);
  const selectedId = params.get("id");
  const targetNames = { study: "Optimization run", build: "Compiled prompt", call: "Model call" };
  let selected = null;
  for (const review of reviews) {
    const target = targetNames[review.target.kind] + " · " + review.target.key.slice(0, 12);
    const row = link("", "reviews", { id: review.session_id });
    row.className = "list-row";
    row.append(make("strong", review.title), make("small", [target, review.model,
      new Date(review.updated_utc).toLocaleString(), review.turn_count + (review.turn_count === 1 ? " turn" : " turns")].join(" · ")));
    if (selectedId === review.session_id) {
      selected = { review, target, row };
      row.onclick = event => {
        event.preventDefault();
        openConversation(review.target.kind, review.target.key, target, row, review.session_id);
      };
    }
    list.append(row);
  }
  if (selected) {
    const { review, target, row } = selected;
    await openConversation(review.target.kind, review.target.key, target, row, review.session_id);
  } else if (selectedId) list.prepend(make("p", "This conversation could not be found in this ghost."));
  else if (!reviews.length) list.append(make("p", "Open Reality check on a prompt, model call, or optimization run and ask a question. Your conversation will appear here."));
}

class RealityConversation {
  constructor(kind, key, label) {
    this.kind = kind;
    this.key = key;
    this.session = null;
    this.configured = false;
    this.loading = false;
    this.pending = false;
    this.starting = false;
    this.sending = false;
    this.ending = false;
    this.dialog = make("dialog", null, "inv-drawer reality-chat");
    const title = make("h2", "Reality check");
    this.dialog.setAttribute("aria-label", "Reality check for " + label);
    const close = make("button", "Close");
    close.onclick = () => this.dialog.close();
    const head = make("header");
    const context = make("div");
    context.append(title, make("div", label, "reality-target"));
    head.append(context, close);
    const history = make("label", "Saved conversations ", "reality-history");
    this.history = make("select");
    this.history.onchange = () => this.loadSession(this.history.value);
    history.append(this.history);
    this.model = make("small");
    this.messages = make("div", null, "reality-messages");
    this.messages.setAttribute("role", "log");
    this.messages.setAttribute("aria-label", "Conversation");
    this.messages.setAttribute("aria-relevant", "additions");
    this.messages.tabIndex = 0;
    this.status = make("div", "", "reality-status");
    this.status.setAttribute("role", "status");
    this.retry = make("button", "Retry connection");
    this.retry.type = "button";
    this.retry.hidden = true;
    this.retry.onclick = () => this.loadHistory();
    const feedback = make("div", null, "reality-feedback");
    feedback.append(this.status, this.retry);
    const form = make("form");
    const field = make("label", "Your question");
    this.input = make("textarea");
    this.input.rows = 2;
    this.input.maxLength = 16000;
    this.input.placeholder = "Ask about the selected evidence…";
    field.append(this.input);
    const actions = make("div", null, "reality-controls");
    this.reset = make("button", "New conversation");
    this.reset.type = "button";
    this.reset.onclick = () => this.restart();
    this.send = make("button", "Send");
    this.send.type = "submit";
    this.input.oninput = () => this.sync();
    this.input.onkeydown = event => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing) {
        event.preventDefault();
        form.requestSubmit();
      }
    };
    this.send.title = "Send question (Ctrl+Enter or ⌘+Enter)";
    form.onsubmit = event => {
      event.preventDefault();
      this.ask();
    };
    actions.append(this.model, this.reset, this.send);
    form.append(field, actions);
    this.dialog.append(head, history, this.messages, feedback, form);
    this.onNavigate = () => this.dialog.close();
    this.dialog.onclose = () => {
      window.removeEventListener("hashchange", this.onNavigate);
      clearTimeout(this.poll);
      this.dialog.remove();
      if (this.opener?.isConnected) this.opener.focus();
    };
    this.sync();
  }

  async open(opener, home, session = null) {
    this.opener = opener;
    if (!this.dialog.open) {
      document.body.append(this.dialog);
      this.dialog.showModal();
      window.addEventListener("hashchange", this.onNavigate);
      if (this.session) this.input.focus();
    }
    try {
      if (!homeSettings.has(home)) homeSettings.set(home, api("api/home", {}));
      this.configured = (await homeSettings.get(home)).configured;
    } catch (error) {
      homeSettings.delete(home);
      this.status.textContent = error.message;
      return;
    }
    if (!this.sending && !this.starting && !this.ending && !this.loading) await this.loadHistory(session);
  }

  sync() {
    const busy = this.loading || this.starting || this.ending;
    this.send.disabled = !this.configured || !this.session || busy || this.sending || this.pending || !this.input.value.trim();
    this.reset.disabled = !this.configured || busy;
    this.history.disabled = busy || this.sending || !this.history.options.length;
    this.input.disabled = !this.configured;
    this.messages.setAttribute("aria-busy", String(busy || this.sending || this.pending));
  }

  appendMessage(speaker, text, utc, answer = false) {
    const row = make("section", null, "reality-turn");
    const byline = make("div", null, "reality-byline");
    byline.append(make("strong", speaker));
    if (utc) {
      const time = make("time", new Date(utc).toLocaleString());
      time.dateTime = utc;
      byline.append(time);
    }
    row.append(byline, answer ? answerBody(text) : make("p", text));
    this.messages.append(row);
    return row;
  }

  reveal(row) {
    this.messages.scrollTop += row.getBoundingClientRect().top - this.messages.getBoundingClientRect().top;
  }

  async listReviews() {
    const { reviews } = await api("api/reality/history", { kind: this.kind, key: this.key });
    const options = reviews.map(review => {
      const time = new Date(review.updated_utc).toLocaleString();
      const turns = review.turn_count + (review.turn_count === 1 ? " turn" : " turns");
      return new Option(review.title + " · " + time + " · " + turns, review.session_id);
    });
    this.history.replaceChildren(...options);
    if (reviews.some(review => review.session_id === this.session)) this.history.value = this.session;
    return reviews;
  }

  async loadHistory(session = null) {
    clearTimeout(this.poll);
    this.loading = true;
    this.retry.hidden = true;
    this.status.textContent = "Reading saved conversations…";
    this.sync();
    try {
      const reviews = await this.listReviews();
      if (reviews.length) {
        if (session) this.history.value = session;
        await this.loadSession(this.history.value);
      }
      else if (this.configured) await this.start();
      else this.status.textContent = "No saved conversations. Open this ghost with a model configuration to ask questions.";
    } catch (error) {
      this.status.textContent = "Could not read the conversations. " + error.message;
      this.retry.hidden = false;
    } finally {
      this.loading = false;
      this.sync();
    }
  }

  async loadSession(id, preservePosition = false) {
    clearTimeout(this.poll);
    const changed = this.session !== id;
    const following = this.messages.scrollHeight - this.messages.scrollTop - this.messages.clientHeight < 20;
    const oldScroll = this.messages.scrollTop;
    this.loading = true;
    this.sync();
    try {
      const saved = await api("api/reality/session", { id });
      if (changed) this.input.value = "";
      this.session = id;
      this.model.textContent = saved.model;
      this.messages.replaceChildren();
      let latest = this.appendMessage("Selected evidence", saved.overview);
      this.pending = false;
      for (const turn of saved.turns) {
        latest = this.appendMessage("You", turn.question, turn.started_utc);
        if (turn.status === "completed") latest = this.appendMessage(turn.model, turn.answer, turn.finished_utc, true);
        else if (turn.status === "pending") this.pending = true;
        else latest = this.appendMessage(turn.status, turn.diagnostic || turn.status, turn.finished_utc);
      }
      if (preservePosition && !following) this.messages.scrollTop = oldScroll;
      else this.reveal(latest);
      this.status.textContent = this.pending ? "Waiting for " + saved.model + "…" : this.readOnlyNotice();
      this.retry.hidden = true;
      if (this.pending && this.dialog.open) this.poll = setTimeout(() => this.loadSession(id, true), 2600);
    } catch (error) {
      this.status.textContent = "Could not read this conversation. " + error.message;
      this.retry.hidden = false;
      this.session = null;
    } finally {
      this.loading = false;
      this.sync();
    }
  }

  readOnlyNotice() {
    return this.configured ? "" : "Saved conversation. Open this ghost with a model configuration to continue.";
  }

  async start() {
    if (this.starting || this.session) return;
    this.starting = true;
    this.status.textContent = "Opening the selected evidence…";
    this.retry.hidden = true;
    this.sync();
    try {
      const session = await api("api/reality/start", {}, undefined, { kind: this.kind, key: this.key });
      this.session = session.session_id;
      this.model.textContent = session.model;
      this.messages.replaceChildren();
      this.appendMessage("Selected evidence", session.overview);
      await this.listReviews();
      this.status.textContent = "";
      if (this.dialog.open) this.input.focus();
    } catch (error) {
      this.status.textContent = "Could not open this evidence. " + error.message;
      this.retry.hidden = false;
    } finally {
      this.starting = false;
      this.sync();
    }
  }

  async ask() {
    const question = this.input.value.trim();
    if (!question || !this.session || !this.configured || this.loading || this.pending || this.sending || this.ending) return;
    const session = this.session;
    this.sending = true;
    this.input.value = "";
    this.reveal(this.appendMessage("You", question));
    this.status.textContent = "Waiting for " + this.model.textContent + "…";
    this.sync();
    try {
      const requestId = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
      const reply = await api("api/reality/ask", {}, undefined, { session_id: session, request_id: requestId, question });
      if (this.session !== session) return;
      const following = this.messages.scrollHeight - this.messages.scrollTop - this.messages.clientHeight < 20;
      const row = this.appendMessage(this.model.textContent, reply.answer, reply.finished_utc, true);
      if (following) this.reveal(row);
      this.status.textContent = "";
      try {
        await this.listReviews();
        if (this.session === session && !this.ending) await this.loadSession(session, true);
      } catch (error) {
        this.status.textContent = "The answer arrived. Could not refresh the saved conversations list. " + error.message;
      }
    } catch (error) {
      if (this.session !== session) return;
      this.status.textContent = "The question did not receive an answer. " + error.message;
      if (!this.input.value) this.input.value = question;
    } finally {
      if (this.session === session) {
        this.sending = false;
        this.sync();
      }
    }
  }

  async restart() {
    if (!this.configured || this.ending || this.loading || this.starting) return;
    clearTimeout(this.poll);
    this.ending = true;
    this.sync();
    try {
      if (this.session) await api("api/reality/close", {}, undefined, { session_id: this.session });
      this.session = null;
      this.sending = false;
      this.pending = false;
      this.messages.replaceChildren();
      this.model.textContent = "";
      this.input.value = "";
      await this.start();
    } catch (error) {
      this.status.textContent = "Could not close the current conversation. " + error.message;
    } finally {
      this.ending = false;
      this.sync();
    }
  }
}
