import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// build_notebook.py embeds validated choices here, including the complete graphs.
const presets = JSON.parse("[]");
const hub = "https://huggingface.co/";
const downloadUrl = "/atelier/models/download";
const inspectUrl = "/atelier/models/inspect";
const unexpected = "Received an unexpected response from Atelier Models.";
const confidential = /https?:\/\/|\bhf_[a-z0-9]{12,}|\bbearer\s/i;

function message(value, fallback) {
  return typeof value === "string" && value.trim() && !confidential.test(value) ? value : fallback;
}

function segment(value) {
  return typeof value === "string" && /^\w[\w.-]{0,179}$/.test(value)
    && !value.includes("..") && !value.endsWith(".") && !confidential.test(value);
}

// Validate the raw link before the browser normalizes path segments.
function fromLink(url) {
  if (typeof url !== "string" || !url.startsWith(hub)) return null;
  const [owner, name, action, revision, ...parts] = url.slice(hub.length).split("/");
  if (action !== "resolve" || ![owner, name, revision, ...parts].every(segment)) return null;
  const file = parts.join("/");
  if (!file.endsWith(".safetensors") || file.length > 1024) return null;
  return { repo: `${owner}/${name}`, revision, file };
}

// Accept the two public copy formats only in the manual field. The request
// validator, server and manifests still require a canonical /resolve/ URL.
function copiedLink(value) {
  const raw = value.trim().replace(/\?download=true$/, "");
  // Only a file name may start with hf_. fromLink still refuses token-like ones.
  if (/\bhf_/i.test(raw.slice(0, raw.lastIndexOf("/")))) return null;
  const canonical = raw.replace(/^(https:\/\/huggingface\.co\/[^/]+\/[^/]+\/)blob\//, "$1resolve/");
  return fromLink(canonical) ? canonical : null;
}

function validEntry(entry) {
  if (!segment(entry?.type)) return false;
  const keys = Object.keys(entry);
  if ("url" in entry) return keys.length === 2 && !!fromLink(entry.url);
  const { repo, revision, file, size, sha256 } = entry;
  return keys.every(k => ["repo", "revision", "file", "type", "size", "sha256"].includes(k))
    && typeof repo === "string" && repo.split("/").length === 2 && repo.split("/").every(segment)
    && segment(revision) && typeof file === "string" && file.length <= 1024
    && file.endsWith(".safetensors") && file.split("/").every(segment)
    && (size === undefined || (Number.isSafeInteger(size) && size > 0))
    && (sha256 === undefined || (typeof sha256 === "string" && /^[a-f0-9]{64}$/i.test(sha256)));
}

function newRequestId() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
}

function validRequestId(value) {
  return typeof value === "string" && /^[0-9a-f]{32}$/.test(value);
}

async function request(api, path, entry, { signal, requestId } = {}) {
  const timeout = AbortSignal.timeout(path.endsWith("/state") ? 15000 : 75000);
  const options = { signal: signal ? AbortSignal.any([signal, timeout]) : timeout };
  if (path === downloadUrl || path === inspectUrl) {
    if (!validEntry(entry)) throw new Error("The link, file or folder is invalid.");
    options.method = "POST";
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify({ entry, request_id: requestId });
  }
  let response, data;
  try {
    response = await api.fetchApi(path, options);
    data = await response.json();
  } catch {
    signal?.throwIfAborted();
    if (!response || timeout.aborted) throw new Error("Check your connection to ComfyUI.");
  }
  if (!response.ok) {
    const error = new Error(message(data?.error, `Request rejected (HTTP ${response.status}).`));
    error.status = response.status;
    throw error;
  }
  const expected = path === downloadUrl ? 202 : 200;
  if (response.status !== expected || !data || typeof data !== "object") throw new Error(unexpected);
  return data;
}

export async function handleDownload(entry, api, onChange = () => {}, requestId = newRequestId()) {
  if (!validRequestId(requestId)) throw new Error("The request ID is invalid.");
  const result = await request(api, downloadUrl, entry, { requestId });
  if (result.status !== "running" || !Number.isSafeInteger(result.job) || result.job < 1
      || result.request_id !== requestId) throw new Error(unexpected);
  onChange(result);
  return result;
}

function pause(signal, delay) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", cancel);
      resolve();
    }, delay);
    function cancel() {
      clearTimeout(timer);
      reject(signal.reason);
    }
    signal?.addEventListener("abort", cancel, { once: true });
  });
}

class TransferChanged extends Error {}

function checkState(state) {
  if (!validRequestId(state.session_id) || !["idle", "running", "done", "error"].includes(state.status)
      || (state.status !== "idle" && (!Number.isSafeInteger(state.job) || state.job < 1
        || !validRequestId(state.request_id)))) {
    throw new Error(unexpected);
  }
}

// Both identifiers must stay stable between transfer status checks.
export async function followDownload(api, job, onChange = () => {}, signal) {
  let requestId;
  for (let poll = 0; ; poll++) {
    signal?.throwIfAborted();
    const state = await request(api, "/atelier/models/state", undefined, { signal });
    signal?.throwIfAborted();
    checkState(state);
    if (job != null && (job !== state.job || state.status === "idle"
        || (requestId && requestId !== state.request_id))) {
      throw new TransferChanged("The transfer changed. Check its status in Atelier Models.");
    }
    onChange(state);
    if (state.status !== "running") return state;
    job = state.job;
    requestId = state.request_id;
    signal?.throwIfAborted();
    // The engine reports the first block immediately, then samples every 300 ms.
    await pause(signal, poll < 2 ? 350 : 800);
  }
}

export async function refreshModels(app) {
  try {
    let failed = false;
    const result = await app.extensionManager.command.execute("Comfy.RefreshNodeDefinitions", {
      errorHandler: () => { failed = true; },
    });
    // Some frontends run the command without returning confirmation.
    if (!failed && result !== false) return result === true ? true : null;
  } catch {
    // The legacy API may still work if the command is missing or refused.
  }
  try {
    return await app.refreshComboInNodes() === true;
  } catch {
    return false;
  }
}

const styles = `
.atelier-models {
  --surface: var(--comfy-menu-bg, Canvas);
  --line: color-mix(in srgb, currentColor 24%, transparent);
  --tint: color-mix(in srgb, currentColor 6%, transparent);
  background: var(--surface); color: var(--fg-color, CanvasText);
  padding: 12px; font-size: 13px; line-height: 1.45; overflow-wrap: anywhere;
}
.atelier-models * { box-sizing: border-box; min-width: 0; }
.atelier-models [hidden] { display: none; }
.atelier-models :is(h2,h3,p,fieldset) { margin: 0; padding: 0; border: 0; }
.atelier-models h2 { font-size: 1.15em; font-weight: 650; }
.atelier-models :is(h3,summary) { font-weight: 600; font-size: 1.05em; }
.atelier-models header {
  position: sticky; top: 0; z-index: 1; background: var(--surface);
  max-height: 42vh; overflow-y: auto; padding-block: 9px;
  border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums;
}
.atelier-models :is(summary,button:enabled) { cursor: pointer; }
.atelier-models :is(section,details) { margin-top: 14px; }
.atelier-models header details { margin-top: 6px; font-size: .94em; }
.atelier-models header summary { font-size: 1em; font-weight: 500; }
.atelier-models header ol { list-style: none; margin: 6px 0 0; padding: 0; }
.atelier-models header li { padding-block: 4px; border-bottom: 1px solid var(--line); }
.atelier-models article {
  margin-top: 9px; border: 1px solid var(--line); border-radius: 9px; padding: 10px;
}
.atelier-models :is(a,label,.controls,progress,small,p:not(:empty)) { display: block; margin-top: 5px; }
.atelier-models small { font-size: .93em; opacity: .85; }
.atelier-models a { color: inherit; text-decoration: underline; text-underline-offset: 3px; }
.atelier-models :is(input,select,progress) { width: 100%; }
.atelier-models :is(input,select,button) {
  font: inherit; color: inherit; border: 1px solid var(--line);
  padding: 6px 9px; border-radius: 7px; background: var(--tint);
}
.atelier-models option { color: var(--fg-color, CanvasText); background: var(--surface); }
.atelier-models .controls { display: flex; flex-wrap: wrap; gap: 6px; }
.atelier-models button { flex: 1 1 auto; }
.atelier-models :is(section,header,div) > button:not(.controls > button) { margin-top: 6px; }
.atelier-models button.primary { color: var(--surface); background: var(--fg-color, CanvasText); font-weight: 600; }
.atelier-models button[aria-pressed=true] { border-color: currentColor; font-weight: 650; }
.atelier-models .versions { display: grid; }
.atelier-models .versions button { text-align: start; }
.atelier-models :is(a,button:enabled,summary):hover { text-decoration: underline; }
.atelier-models :focus-visible { outline: 2px solid var(--fg-color, CanvasText); outline-offset: 2px; }
.atelier-models button:disabled { opacity: .55; }
.atelier-models .warning { border-inline-start: 3px solid var(--error-text, currentColor); padding-inline-start: 7px; }
`;

function node(tag, text = "", className = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = className;
  return el;
}

function button(label, action, className) {
  const el = node("button", label, className);
  el.type = "button";
  el.addEventListener("click", event => {
    // Cached files may verify before the second click. Keyboard events send 0.
    if (event.detail > 1) return;
    action();
  });
  return el;
}

function field(title, control) {
  const label = node("label", title);
  label.append(control);
  return label;
}

function live(text) {
  const el = node("p", text);
  el.setAttribute("role", "status");
  return el;
}

function folders(types, title) {
  const select = node("select");
  for (const type of ["", ...types]) {
    const option = node("option", type || title);
    option.value = type;
    select.append(option);
  }
  return select;
}

function modelLink(repo) {
  const link = node("a", "Model card, license and terms");
  link.href = hub + repo;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

const number = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

function bytes(value) {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${number.format(value)} ${units[unit]}`;
}

function measurement({ current, total, speed }) {
  const parts = Number.isSafeInteger(total) && total > 0 && current <= total
    ? [`${Math.floor(100 * current / total)}%`, `${bytes(current)} / ${bytes(total)}`]
    : [bytes(current), "size unconfirmed"];
  if (Number.isFinite(speed) && speed >= 0) parts.push(bytes(speed) + "/s");
  return parts.join(" · ");
}

// Each response includes the history of the current transfer only.
// Terminal states repeat counters without measuring a new speed.
function transferReadings(events) {
  if (!Array.isArray(events)) return [];
  const phases = new Map();
  for (const event of events.slice(-32)) {
    if (event?.status !== "running") continue;
    const { current, total } = event;
    if (!Number.isSafeInteger(current) || current < 0
        || !Number.isSafeInteger(total) || total <= 0 || current > total) continue;
    const phase = event.message === "Saving to Drive…" ? "Saving to Drive" : "Downloading";
    if (!phases.has(phase)) phases.set(phase, new Map());
    phases.get(phase).set(current, event);
  }
  const rows = [];
  for (const [phase, points] of phases) {
    const list = node("ol");
    list.setAttribute("aria-label", phase);
    for (const point of [...points.values()].slice(-4)) list.append(node("li", measurement(point)));
    rows.push(node("small", phase), list);
  }
  return rows;
}

function progressInfo(state, bar, info) {
  const { current, total } = state;
  const known = Number.isSafeInteger(total) && total > 0;
  bar.hidden = state.status !== "running";
  if (bar.hidden) {
    info.textContent = state.status === "done" && known && current === total
      ? `100% · ${bytes(total)}` : "";
    return;
  }
  const measured = Number.isSafeInteger(current) && current >= 0;
  if (measured && known && current <= total) {
    bar.max = total;
    bar.value = current;
  } else {
    bar.removeAttribute("value");
  }
  info.textContent = measured ? measurement(state) : "Waiting for the first reading";
  if (known && current === total) info.textContent += " · Awaiting verification";
  bar.setAttribute("aria-valuetext", info.textContent);
}

function guidedChoices(form, types, batches, install, setBusy) {
  const section = node("section");
  const tasks = node("div", "", "controls");
  const versions = node("div", "", "controls versions");
  const preview = node("div");
  const space = node("small");
  let free, total;

  function updateSpace(value) {
    free = value;
    space.textContent = "Keep an extra 4 MiB free on disk.";
    space.className = "";
    if (Number.isFinite(free) && total + 4 * 1024 ** 2 > free) {
      space.textContent = "A fresh install with a 4 MiB margin exceeds free disk space. "
        + "Free up space unless files are already installed.";
      space.className = "warning";
    }
  }

  async function open(preset, result) {
    if (form.disabled || !result.isConnected) return;
    setBusy({ action: true });
    result.textContent = "Opening workflow…";
    try {
      // Frontend 1.61.21: clean graph, restore view, null creates a new temporary
      // workflow. A filename can instead bind the graph to an existing tab.
      const loaded = await app.loadGraphData(structuredClone(preset.workflow), true, true, null);
      if (!loaded) throw new Error();
      result.textContent = "Opened in a tab inside ComfyUI. Check model availability and fill in the inputs before Run.";
    } catch {
      result.textContent = "Could not open the workflow. Check ComfyUI and try again.";
    } finally {
      setBusy({ action: false });
    }
  }

  function show(preset) {
    const { files, workflow } = preset;
    const card = node("article");
    preview.replaceChildren(card);
    const image = workflow.nodes.some(n => n.type === "LoadImage");
    const text = workflow.nodes.some(n => n.type.includes("TextEncode"));
    const input = image ? (text ? "an image and text" : "an image") : "text";
    card.append(node("strong", preset.name), node("p", preset.description),
      node("p", "Start with " + input + "."), node("p", preset.requirements));
    if (!files.length || !files.every(f => validEntry(f) && types.includes(f.type))) {
      card.append(live("Required files unavailable. Check this workshop version."));
      return;
    }
    total = files.reduce((sum, file) => sum + file.size, 0);
    updateSpace(free);
    const count = files.length === 1 ? "1 file" : `${files.length} files`;
    card.append(node("p", `${count} · ${bytes(total)} (${number.format(total)} bytes)`), space);
    for (const repo of new Set(files.map(f => f.repo))) {
      const link = modelLink(repo);
      link.textContent += " · " + repo;
      card.append(link);
    }
    if (!batches.has(preset)) {
      const batch = { preset, next: 0, result: live(), warnings: node("div") };
      batch.start = button("Install all files", () => {
        if (form.disabled || !batch.start.isConnected) return;
        if (batch.next === files.length) {
          batch.next = 0;
          batch.warnings.replaceChildren();
        }
        batch.active = true;
        install(files[batch.next], batch.result, batch);
      }, "primary");
      batches.set(preset, batch);
    }
    const batch = batches.get(preset);
    const controls = node("div", "", "controls");
    const result = live();
    controls.append(batch.start, button("Open workflow", () => open(preset, result)));
    if (files.length > 1) {
      card.append(node("small", "Closing the sidebar pauses the installation after this file. "
        + "Reopen Atelier Models and click Resume installation to continue."));
    }
    card.append(controls, batch.result, batch.warnings,
      node("small", "Open a tab inside ComfyUI without running it. Install the files before using Run."), result);
  }

  function option(group, label, action) {
    const el = button(label, () => {
      if (form.disabled || !el.isConnected) return;
      for (const other of group.children) other.setAttribute("aria-pressed", String(other === el));
      action();
    });
    el.setAttribute("aria-pressed", "false");
    group.append(el);
  }

  const uses = [["create", "Create image"], ["edit", "Edit image"], ["video", "Make video"]];
  for (const [task, title] of uses) {
    const options = presets.filter(p => p.task === task);
    if (!options.length) continue;
    option(tasks, title, () => {
      preview.replaceChildren();
      versions.replaceChildren(node("small", "Choose a model and version"));
      for (const preset of options) option(versions, preset.name, () => show(preset));
    });
  }
  section.append(node("h3", "What would you like to do?"), tasks, versions, preview);
  form.append(section);
  return updateSpace;
}

function choices(form, prepared, selection, types, install, inspect, setBusy) {
  function actions(entry) {
    const box = node("div");
    const result = live();
    const controls = node("div", "", "controls");
    const name = entry.file || fromLink(entry.url).file;
    const start = button("Install", () => install(entry, result), "primary");
    start.setAttribute("aria-label", "Install " + name);
    if (entry.size) {
      box.append(node("p", bytes(entry.size)));
    } else {
      const check = button("Check size", () => inspect(entry, result));
      check.setAttribute("aria-label", "Check size of " + name);
      controls.append(check);
    }
    controls.append(start);
    box.append(result, controls);
    return box;
  }

  function card(entry) {
    const el = node("article");
    el.append(node("strong", entry.file), node("small", `${entry.repo} · ${entry.revision}`),
      node("p", "Folder · " + entry.type), modelLink(entry.repo), actions(entry));
    return el;
  }

  if (selection.length) prepared.append(...selection.map(card));
  else prepared.append(node("small", "No files were prepared for this notebook."));
  const advanced = node("section");
  advanced.append(node("h3", "Advanced · Install individual files"));
  form.append(prepared, advanced);

  const manual = node("details");
  const input = node("input");
  input.type = "url";
  input.autocomplete = "off";
  input.spellcheck = false;
  input.placeholder = "https://huggingface.co/…";
  const folder = folders(types, "Choose a folder");
  folder.required = true;
  const preview = node("div");
  function previewLink() {
    const url = copiedLink(input.value);
    const spec = fromLink(url);
    preview.replaceChildren();
    if (!spec) {
      if (input.value.trim()) preview.append(live("Invalid link. Copy a public /resolve/ or /blob/ file link."));
      if (/[?#@]|\bhf_|\bbearer\s/i.test(input.value)) input.value = "";
      return;
    }
    preview.append(modelLink(spec.repo));
    if (types.includes(folder.value)) {
      preview.append(actions({ url, type: folder.value }));
    } else {
      const disabled = node("button", "Install", "primary");
      disabled.disabled = true;
      preview.append(disabled);
    }
  }
  input.addEventListener("input", previewLink);
  folder.addEventListener("change", previewLink);
  manual.append(node("summary", "Direct Hugging Face link"),
    node("small", "Paste a Hugging Face /resolve/ or /blob/ .safetensors link. "
      + "Only the optional ?download=true suffix is accepted. Never paste credentials."),
    field("File link", input), field("Folder (required)", folder), preview);
  advanced.append(manual);

  const catalog = node("details");
  const search = node("input");
  search.type = "search";
  search.placeholder = "File or repository";
  const type = folders(types, "All folders");
  const count = live();
  const list = node("div");
  const more = button("Show more", () => show(false));
  const controls = node("div");
  controls.hidden = true;
  controls.append(field("Search", search), field("Folder", type), count, list, more);

  let models = [];
  let shown = 0;
  function show(reset = true) {
    const query = search.value.trim().toLowerCase();
    const matches = models.filter(m => (!type.value || m.type === type.value)
      && `${m.repo} ${m.file}`.toLowerCase().includes(query));
    if (reset) {
      list.replaceChildren();
      shown = 0;
    }
    const batch = matches.slice(shown, shown + 12);
    list.append(...batch.map(card));
    shown += batch.length;
    more.hidden = shown === matches.length;
    count.textContent = matches.length ? `${shown} of ${matches.length}` : "No results. Try different filters.";
  }
  search.addEventListener("input", () => show());
  type.addEventListener("change", () => show());

  const notice = live();
  const load = button("Show catalog", async () => {
    if (form.disabled) return;
    setBusy({ catalog: true });
    notice.textContent = "Loading catalog…";
    try {
      const data = await request(api, "/atelier/models/catalog");
      if (!Array.isArray(data.models)) throw new Error(unexpected);
      models = data.models.filter(m => validEntry(m) && m.repo && types.includes(m.type));
      notice.textContent = "";
      controls.hidden = false;
      load.hidden = true;
      show();
    } catch (error) {
      notice.textContent = error.message + " Retry or use a direct link.";
      manual.open = true;
    } finally {
      setBusy({ catalog: false });
    }
  });
  catalog.append(node("summary", "ComfyUI-Manager catalog"),
    node("small", "Browse the full catalog. Check compatibility and any other files each model needs."),
    notice, load, controls);
  advanced.append(catalog);
}

function createPanel() {
  const root = node("section", "", "atelier-models");
  root.lang = "en";
  const free = node("strong");
  const header = node("header");
  const status = live("Connecting to ComfyUI…");
  const bar = node("progress");
  bar.hidden = true;
  bar.setAttribute("aria-label", "Bytes transferred");
  const info = node("p");
  const details = node("details");
  const readings = node("div");
  details.append(node("summary", "Transfer details"), readings);
  details.hidden = true;
  const resume = button("Resume tracking", () => { if (!busy.action && !resume.hidden) track(); });
  const retry = button("Refresh lists", () => refresh());
  const stop = button("Stop after this file", pauseBatch);
  const queue = node("p");
  resume.hidden = retry.hidden = stop.hidden = true;
  const form = node("fieldset");
  form.setAttribute("aria-label", "Install a model");
  const prepared = node("section");
  prepared.append(node("h3", "Prepared selection"),
    node("small", "A coding agent can help you choose files and build a private notebook from models.json. "
      + "Your choices appear here for you to install."));
  form.append(prepared);
  header.append(queue, status, bar, info, stop, resume, retry, details);
  root.append(node("style", styles), node("h2", "Atelier Models"), free,
    node("small", "Check free GPU memory (VRAM) in Colab. Leave room for processing as well as the model."),
    header, form);

  let initialized = false;
  let updateSpace;
  let monitor;
  const busy = { action: false, tracking: false, catalog: false };
  const batches = new Map();
  let checking;
  let target;
  let lastRefresh;
  let verified;
  const unconfirmed = "Installation request unconfirmed.";

  // Reopening can resume tracking before the catalog finishes loading.
  function setBusy(changes) {
    Object.assign(busy, changes);
    form.disabled = busy.action || busy.tracking || busy.catalog;
  }

  function disk(value) {
    free.textContent = Number.isFinite(value) && value >= 0
      ? `${bytes(value)} free on disk` : "Free disk space unknown";
    updateSpace?.(value);
  }

  function announce(text, warning = false) {
    status.className = warning ? "warning" : "";
    if (status.textContent !== text) status.textContent = text;
  }

  function showReadings(events) {
    const rows = transferReadings(events);
    details.hidden = !rows.length;
    readings.replaceChildren(...rows);
  }

  function pauseBatch() {
    const batch = checking || target?.batch;
    if (!batch?.active) return;
    batch.active = false;
    batch.start.textContent = "Resume installation";
    stop.hidden = true;
    queue.textContent += " · Remaining files paused";
  }

  function disconnected(error) {
    pauseBatch();
    if (error instanceof TransferChanged) showReadings();
    bar.hidden = true;
    info.textContent = "";
    if (target && !target.settled) target.result.textContent = unconfirmed;
    announce((target && !target.settled ? unconfirmed + " " : "") + error.message, true);
    resume.hidden = false;
    setBusy({ tracking: true });
  }

  async function inspect(entry, result) {
    if (form.disabled) return;
    setBusy({ action: true });
    result.textContent = "Checking size…";
    try {
      const { size, free } = await request(api, inspectUrl, entry);
      if (!Number.isSafeInteger(size) || size <= 0) throw new Error(unexpected);
      disk(free);
      result.textContent = bytes(size) + (size > free ? " · Exceeds free disk space" : "");
    } catch (error) {
      result.textContent = error.message;
    } finally {
      setBusy({ action: false });
    }
  }

  function resetBatch(batch) {
    batch.next = 0;
    batch.last = null;
    batch.start.textContent = "Install all files";
    batch.result.textContent = "The session changed. Install all files to check them again.";
    batch.warnings.replaceChildren();
  }

  async function install(entry, result, batch) {
    if (form.disabled || !result.isConnected) return;
    if (batch?.next) {
      // Re-check even when the sidebar stayed open during a restart. Only
      // the same terminal job can vouch for a previously verified prefix.
      checking = batch;
      setBusy({ action: true });
      announce("Checking the previous transfer…");
      try {
        const state = await request(api, "/atelier/models/state");
        checkState(state);
        if (!batch.active || !root.isConnected) {
          pauseBatch();
          announce("Installation paused. Click Resume installation to continue.");
          return;
        }
        if (state.status === "running") {
          pauseBatch();
          track();
          return;
        }
        const last = batch.last;
        if (!last || state.session_id !== last.session_id || state.job !== last.job
            || state.request_id !== last.request_id || state.status !== last.status) {
          resetBatch(batch);
          entry = batch.preset.files[0];
        }
      } catch (error) {
        pauseBatch();
        announce(error.message + " Click Resume installation to retry.", true);
        return;
      } finally {
        checking = null;
        setBusy({ action: false });
      }
    }
    submitFile(entry, result, batch);
  }

  async function submitFile(entry, result, batch) {
    // Keep the request in the panel even if the POST response is lost.
    if (target && !target.batch) target.result.textContent = "";
    target = { requestId: newRequestId(), result, file: entry.file || fromLink(entry.url).file,
      batch, index: batch?.next };
    queue.textContent = batch
      ? `${batch.preset.name} · File ${batch.next + 1} of ${batch.preset.files.length}` : "";
    stop.hidden = !batch || batch.next + 1 === batch.preset.files.length;
    setBusy({ action: true, tracking: false });
    resume.hidden = retry.hidden = true;
    info.textContent = "";
    showReadings();
    result.textContent = "Starting…";
    announce("Requesting installation…");
    try {
      const { job } = await handleDownload(entry, api, undefined, target.requestId);
      target.job = job;
      result.textContent = "Installing…";
      if (root.isConnected) track();
      else pauseBatch();
    } catch (error) {
      pauseBatch();
      target.refusal = error.status >= 400 && error.status < 500 ? error.message : null;
      if (!target.refusal || error.status === 409) {
        disconnected(error);
      } else {
        target.settled = true;
        result.textContent = error.message;
        announce(error.message, true);
      }
    } finally {
      setBusy({ action: false });
    }
  }

  function matchesTarget(state) {
    return !target || (!target.refusal && state.status !== "idle"
      && target.requestId === state.request_id && (target.job == null || target.job === state.job));
  }

  function showState(state) {
    if (!initialized) {
      if (!Array.isArray(state.types) || !Array.isArray(state.selection)) throw new Error(unexpected);
      const types = state.types.filter(segment);
      const selection = state.selection.filter(m => validEntry(m) && m.repo && types.includes(m.type));
      if (presets.length) updateSpace = guidedChoices(form, types, batches, install, setBusy);
      choices(form, prepared, selection, types, install, inspect, setBusy);
      initialized = true;
    }
    disk(state.free);
    // The server retains its last transfer until restart. A fresh session
    // cannot inherit any verified prefix, including for a different version.
    for (const batch of batches.values()) {
      if (!batch.next) continue;
      const last = batch.last;
      if (state.status === "idle" || state.session_id !== last.session_id || state.job < last.job
          || (state.job === last.job && state.request_id !== last.request_id)) {
        if (target?.batch === batch) {
          pauseBatch();
          target.settled = true;
          target.refusal = "The session changed.";
          queue.textContent = "";
        }
        resetBatch(batch);
      }
    }
    // A definitive refusal does not replace the last transfer known to the server.
    if (target?.settled && !target.refusal && !matchesTarget(state)) {
      target = null;
      queue.textContent = "";
    }
    if (!matchesTarget(state)) {
      pauseBatch();
      if (!target.settled) target.result.textContent = unconfirmed;
      const observed = {
        idle: "No transfer in progress.",
        running: "Another transfer is in progress.",
        done: "Another transfer finished.",
        error: "Another transfer failed.",
      };
      announce((target.settled ? target.refusal : unconfirmed) + " " + observed[state.status], true);
      if (state.status === "running") {
        progressInfo(state, bar, info);
        showReadings(state.events);
      } else {
        bar.hidden = true;
        info.textContent = "";
        showReadings();
        resume.hidden = !!target.settled;
      }
      return;
    }
    progressInfo(state, bar, info);
    showReadings(state.status === "idle" ? [] : state.events);
    if (target) {
      target.job = state.job;
      target.settled = state.status !== "running";
      if (target.batch && target.settled) {
        const { session_id, job, request_id, status } = state;
        target.batch.last = { session_id, job, request_id, status };
      }
      if (!target.settled) target.result.textContent = "Installing…";
    }
    const file = target && !target.batch ? target.file + " · " : "";
    if (state.status === "running") {
      announce(file + message(state.message, "Downloading…"));
    } else if (state.status === "error") {
      pauseBatch();
      const reason = message(state.message, "Installation failed. Check the file and try again.");
      if (target) target.result.textContent = reason;
      announce(file + reason, true);
    } else if (state.status === "done" && !target?.batch) {
      verified = file + message(state.message, "Model verified and installed.");
      if (target) target.result.textContent = "Installed and verified";
      announce(verified);
    } else if (state.status === "idle") {
      announce("Ready to install.");
    }
  }

  function finishFile(state) {
    const { batch, index, result } = target;
    const count = batch.preset.files.length;
    // Reopening the panel can report the same completed job again.
    if (batch.next === index) {
      batch.next++;
      const notice = message(state.message, "");
      if (notice.includes("Drive") && !notice.endsWith("Drive copy verified.")) {
        batch.warnings.append(node("small", `File ${index + 1} · ${notice}`, "warning"));
      }
    }
    result.textContent = count === 1 ? "File verified." : `${batch.next} of ${count} files verified.`;
    if (batch.next === count) {
      batch.active = false;
      batch.start.textContent = "Verify installation";
      queue.textContent = batch.preset.name;
      stop.hidden = true;
      verified = result.textContent;
      return true;
    }
    if (batch.active && root.isConnected) {
      submitFile(batch.preset.files[batch.next], result, batch);
    } else {
      pauseBatch();
      announce(result.textContent + " Resume installation when ready.");
      setBusy({ tracking: false });
    }
    return false;
  }

  async function refresh() {
    if (busy.action) return;
    setBusy({ action: true });
    retry.hidden = true;
    announce(verified + " Refreshing lists…");
    lastRefresh.ok = await refreshModels(app);
    setBusy({ action: false });
    showRefresh();
  }

  function showRefresh() {
    retry.hidden = lastRefresh.ok === true;
    if (lastRefresh.ok === null) {
      announce(verified + " List refresh requested without confirmation.");
    } else {
      announce(verified + (lastRefresh.ok ? " Lists refreshed." : " List refresh unconfirmed."),
        !lastRefresh.ok);
    }
  }

  async function track() {
    monitor?.abort();
    monitor = new AbortController();
    const { signal } = monitor;
    setBusy({ tracking: true });
    resume.hidden = retry.hidden = true;
    try {
      const state = await followDownload(api, undefined, next => {
        if (!root.isConnected) {
          pauseBatch();
          monitor.abort();
        } else showState(next);
      }, signal);
      if (signal.aborted) return;
      if (state.status === "done" && matchesTarget(state)) {
        if (target?.batch && !finishFile(state)) return;
        if (lastRefresh?.job !== state.job || lastRefresh.requestId !== state.request_id) {
          lastRefresh = { job: state.job, requestId: state.request_id };
          await refresh();
        } else {
          showRefresh();
        }
      }
      setBusy({ tracking: false });
    } catch (error) {
      if (!signal.aborted) disconnected(error);
    }
  }

  return {
    render(container) {
      if (root.parentNode === container) return;
      pauseBatch();
      container.replaceChildren(root);
      if (!busy.action) track();
    },
    destroy() {
      pauseBatch();
      monitor?.abort();
      root.remove();
    },
  };
}

app.registerExtension({
  name: "Atelier.Models",
  setup() {
    let panel;
    app.extensionManager.registerSidebarTab({
      type: "custom",
      id: "atelier-models",
      title: "Atelier Models",
      tooltip: "Choose and install models in ComfyUI",
      icon: "icon-[lucide--download]",
      render(container) {
        panel ??= createPanel();
        panel.render(container);
      },
      destroy() {
        panel?.destroy();
      },
    });
  },
});
