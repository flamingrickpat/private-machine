// Web chat page. It polls the loopback API and renders message text only
// through textContent, so a message can never become markup or script.
"use strict";

const NAME_KEY = "pm.web_chat.name";
// gen changes at each login, so a poll that started before it is discarded.
const state = { session: null, name: "", lastId: 0, lastDate: "", typing: null, timer: null,
                polling: false, again: false, gen: 0, images: [] };
// Matches WEB_CHAT_MAX_IMAGES and WEB_CHAT_MAX_IMAGE_BYTES in pm/constants.py.
// The server checks the same limits; these give an early, clear message.
const MAX_IMAGES = 6;
const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
// A 1024-square RGBA PNG fits the upload limit even for noisy photographs.
const UPLOAD_PREVIEW_EDGE = 1024;
const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif"];
const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function dateLabel(date) {
  return date.toLocaleDateString(undefined, { weekday: "long", year: "numeric", month: "long", day: "numeric" });
}

function nearBottom() {
  const box = $("messages");
  return box.scrollHeight - box.scrollTop - box.clientHeight < 80;
}

function scrollDown() {
  const box = $("messages");
  box.scrollTop = box.scrollHeight;
}

function addMessage(message) {
  const box = $("messages");
  const when = new Date(message.timestamp);
  const day = when.toDateString();
  if (day !== state.lastDate) {
    box.insertBefore(el("div", "date", dateLabel(when)), state.typing);
    state.lastDate = day;
  }
  const mine = !message.from_companion && message.speaker === state.name;
  const row = el("div", "row " + (mine ? "mine" : "other") + (message.from_companion ? " companion" : ""));
  const bubble = el("div", "bubble");
  if (!mine) bubble.appendChild(el("div", "speaker", message.speaker));
  if (message.images.length) {
    const strip = el("div", "images");
    message.images.forEach((imageId) => {
      const img = el("img");
      img.src = "/api/media/" + message.id + "/" + encodeURIComponent(imageId);
      img.alt = "image";
      img.addEventListener("click", () => openViewer(img.src));
      strip.appendChild(img);
    });
    bubble.appendChild(strip);
  }
  if (message.text) bubble.appendChild(el("div", "text", message.text));
  bubble.appendChild(el("div", "time", when.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })));
  bubble.title = when.toLocaleString();
  row.appendChild(bubble);
  box.insertBefore(row, state.typing);
}

function openViewer(src) {
  const viewer = el("div", "viewer");
  const img = el("img");
  img.src = src;
  viewer.appendChild(img);
  viewer.addEventListener("click", () => viewer.remove());
  document.body.appendChild(viewer);
}

function renderAttachments() {
  const box = $("attachments");
  box.replaceChildren();
  state.images.forEach((image, index) => {
    const chip = el("div", "chip");
    const img = el("img");
    img.src = image.url;
    img.alt = image.name;
    img.title = image.resized ? image.name + " (resized for upload)" : image.name;
    const remove = el("button", "", "×");
    remove.type = "button";
    remove.title = "Remove";
    remove.addEventListener("click", () => { state.images.splice(index, 1); renderAttachments(); });
    chip.append(img, remove);
    box.appendChild(chip);
  });
  box.hidden = state.images.length === 0;
}

async function attachment(file) {
  const resized = file.size > MAX_IMAGE_BYTES;
  let url;
  if (resized) {
    const bitmap = await createImageBitmap(file);
    try {
      const scale = Math.min(1, UPLOAD_PREVIEW_EDGE / Math.max(bitmap.width, bitmap.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      const context = canvas.getContext("2d");
      context.imageSmoothingQuality = "high";
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      url = canvas.toDataURL("image/png");
      if (!url.startsWith("data:image/png;base64,")) throw new Error("could not resize this image");
    } finally {
      bitmap.close();
    }
  } else {
    url = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(file);
    });
  }
  return { name: file.name || "pasted image", media_type: resized ? "image/png" : file.type,
           resized, url, data_b64: url.slice(url.indexOf(",") + 1) };
}

// Keep paste order while decoding one large file at a time. Enter waits for this queue.
let pendingImages = Promise.resolve();

function addFiles(files) {
  const selected = Array.from(files);
  const gen = state.gen;
  pendingImages = pendingImages.then(() => prepareImages(selected, gen));
}

async function prepareImages(files, gen) {
  for (const file of files) {
    if (gen !== state.gen || shutdownRequested) return;
    if (!file || !IMAGE_TYPES.includes(file.type)) {
      $("status").textContent = "Only PNG, JPEG, WebP, or GIF images.";
      continue;
    }
    if (state.images.length >= MAX_IMAGES) {
      $("status").textContent = "At most " + MAX_IMAGES + " images per message.";
      break;
    }
    try {
      const image = await attachment(file);
      if (gen !== state.gen || shutdownRequested) return;
      state.images.push(image);
      renderAttachments();
    } catch (error) {
      $("status").textContent = "Unable to attach " + file.name + ". " + error.message;
    }
  }
}

let shutdownRequested = false;
let shutdownFinished = false;

function setThinking(thinking) {
  if (shutdownRequested) {
    state.typing.hidden = true;
    $("status").textContent = shutdownFinished ? "PM shut down." : "Shutting down?";
    $("status").classList.remove("thinking");
    return;
  }
  const companion = state.session.companion_name;
  state.typing.hidden = !thinking;
  $("status").textContent = thinking ? companion + " is thinking…" : "logged in as " + state.name;
  $("status").classList.toggle("thinking", thinking);
}

async function poll() {
  clearTimeout(state.timer);
  if (shutdownFinished) return;
  if (state.polling) { state.again = true; return; }
  state.polling = true;
  const gen = state.gen;
  try {
    const response = await fetch("/api/messages?after=" + state.lastId, { cache: "no-store" });
    if (!response.ok) throw new Error("HTTP " + response.status);
    const page = await response.json();
    if (shutdownFinished || gen !== state.gen) return;
    const stick = state.lastId === 0 || nearBottom();
    page.messages.forEach(addMessage);
    state.lastId = page.last_id;
    setThinking(page.thinking);
    if (stick && (page.messages.length || page.thinking)) scrollDown();
  } catch (error) {
    if (shutdownRequested) return;
    $("status").textContent = "Connection lost. Retrying…";
  } finally {
    state.polling = false;
    if (!shutdownFinished && !$("chat").hidden) {
      if (state.again) { state.again = false; poll(); }
      else state.timer = setTimeout(poll, state.session.poll_ms);
    }
  }
}

async function shutdown() {
  if (shutdownRequested || !window.confirm("Shut down PM?")) return;
  shutdownRequested = true;
  $("shutdown").disabled = true;
  $("send").disabled = true;
  $("attach").disabled = true;
  $("text").disabled = true;
  $("logout").disabled = true;
  setThinking(false);
  try {
    const response = await fetch("/control/shutdown?after=" + state.lastId, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    shutdownFinished = true;
    clearTimeout(state.timer);
    result.messages.filter((message) => message.id > state.lastId).forEach(addMessage);
    state.lastId = result.last_id;
    setThinking(false);
    scrollDown();
  } catch (error) {
    shutdownRequested = false;
    $("shutdown").disabled = false;
    $("send").disabled = false;
    $("attach").disabled = false;
    $("text").disabled = false;
    $("logout").disabled = false;
    $("status").textContent = "Shutdown request failed: " + error.message;
  }
}

async function send(event) {
  event.preventDefault();
  if (shutdownRequested || $("send").disabled) return;
  const gen = state.gen;
  const box = $("text");
  $("send").disabled = true;
  try {
    await pendingImages;
    if (shutdownRequested || gen !== state.gen) return;
    const text = box.value.trim();
    if (!text && !state.images.length) return;
    const attached = new Set(state.images);
    const images = state.images.map((image) => ({ media_type: image.media_type, data_b64: image.data_b64, name: image.name }));
    const response = await fetch("/api/messages", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: state.name, text: text, images: images }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    if (gen !== state.gen) return;
    if (box.value.trim() === text) box.value = "";
    state.images = state.images.filter((image) => !attached.has(image));
    renderAttachments();
    resize();
    scrollDown();
    poll();
  } catch (error) {
    $("status").textContent = "Not sent: " + error.message;
  } finally {
    $("send").disabled = shutdownRequested;
    box.focus();
  }
}

function resize() {
  const box = $("text");
  box.style.height = "auto";
  box.style.height = Math.min(box.scrollHeight, 160) + "px";
}

function showChat() {
  $("login").hidden = true;
  $("chat").hidden = false;
  const companion = state.session.companion_name;
  $("companion-name").textContent = companion;
  $("avatar").textContent = companion.slice(0, 1).toUpperCase();
  document.title = companion;
  $("text").focus();
  poll();
}

function showLogin() {
  $("chat").hidden = true;
  $("login").hidden = false;
  $("login-hint").textContent = "Chat with " + state.session.companion_name + ".";
  $("login-name").value = state.name || state.session.user_name;
  $("login-name").focus();
}

async function start() {
  state.session = await (await fetch("/api/session", { cache: "no-store" })).json();
  state.typing = el("div", "typing", state.session.companion_name + " is thinking…");
  state.typing.hidden = true;
  $("messages").appendChild(state.typing);

  $("login-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const name = $("login-name").value.trim();
    if (name === state.session.companion_name) {
      $("login-error").textContent = "This name belongs to the companion.";
      return;
    }
    if (!name) return;
    localStorage.setItem(NAME_KEY, name);
    state.name = name;
    // Rebuild the list, so the left and right sides follow the new name.
    $("messages").replaceChildren(state.typing);
    state.lastId = 0;
    state.lastDate = "";
    state.gen += 1;
    showChat();
  });
  $("logout").addEventListener("click", () => {
    clearTimeout(state.timer);
    state.gen += 1;
    state.images = [];
    renderAttachments();
    showLogin();
  });
  $("shutdown").hidden = !state.session.can_shutdown;
  $("shutdown").addEventListener("click", shutdown);
  $("composer").addEventListener("submit", send);
  $("attach").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", () => { addFiles($("file").files); $("file").value = ""; });
  $("text").addEventListener("paste", (event) => {
    const files = [...event.clipboardData.items].filter((item) => item.kind === "file").map((item) => item.getAsFile());
    if (files.length) { event.preventDefault(); addFiles(files); }
  });
  const chat = $("chat");
  chat.addEventListener("dragover", (event) => { event.preventDefault(); chat.classList.add("dropping"); });
  chat.addEventListener("dragleave", (event) => { if (event.target === chat || !chat.contains(event.relatedTarget)) chat.classList.remove("dropping"); });
  chat.addEventListener("drop", (event) => {
    event.preventDefault();
    chat.classList.remove("dropping");
    addFiles(event.dataTransfer.files);
  });
  $("text").addEventListener("input", resize);
  $("text").addEventListener("keydown", (event) => {
    // Enter sends. Shift+Enter adds a line. An IME composition keeps Enter.
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) send(event);
  });

  state.name = localStorage.getItem(NAME_KEY) || "";
  if (state.name) showChat(); else showLogin();
}

start();
