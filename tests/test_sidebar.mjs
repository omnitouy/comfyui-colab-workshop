import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

// Load the original module. Mock only the two modules supplied by ComfyUI.
const scripts = {
  "../../scripts/app.js": "export const app = { registerExtension(ext) { this.extension = ext; } }",
  "../../scripts/api.js": "export const api = {}",
};
const hooks = registerHooks({
  resolve(specifier, context, next) {
    if (!Object.hasOwn(scripts, specifier)) return next(specifier, context);
    return { shortCircuit: true, url: "data:text/javascript," + encodeURIComponent(scripts[specifier]) };
  },
});
const { app } = await import("../../scripts/app.js");
const { api } = await import("../../scripts/api.js");
const sidebar = await import("../colab/extension/web/models.js");
hooks.deregister();

const entry = {
  repo: "neutral-example/sample-collection", revision: "main",
  file: "batch/sample.safetensors", type: "checkpoints",
};
const url = `https://huggingface.co/${entry.repo}/resolve/main/${entry.file}`;
const direct = { url, type: "vae" };
const accepted = { status: "running", job: 17, request_id: "a".repeat(32) };
const idle = { status: "idle", job: 0, request_id: null, selection: [], types: ["checkpoints", "vae"], free: 4096 };
const running = { ...idle, ...accepted, current: 50, total: 200, speed: 10, message: "Transfer" };
const done = { ...running, current: 200, status: "done", message: "Model verified." };

function fakeApi(...replies) {
  const calls = [];
  return {
    calls,
    async fetchApi(path, options = {}) {
      calls.push({ path, ...options });
      const reply = await replies.shift();
      if (typeof reply === "function") return reply(calls);
      if (reply instanceof Error) throw reply;
      if (reply instanceof Response) return reply;
      return Response.json(reply);
    },
  };
}

function posted(calls) {
  return calls.filter(c => c.path.endsWith("/download")).map(c => JSON.parse(c.body));
}

function forRequest(state, index = -1, status = 200) {
  return calls => Response.json({ ...state, request_id: posted(calls).at(index).request_id }, { status });
}

const accept = forRequest(accepted, -1, 202);

test("one click submits one entry with a unique opaque ID confirmed by the server", async () => {
  const ids = new Set();
  for (const model of [direct, { ...entry, size: 12, sha256: "a".repeat(64) }]) {
    const client = fakeApi(accept);
    const events = [];
    const result = await sidebar.handleDownload(model, client, event => events.push(event));
    const { request_id } = posted(client.calls)[0];
    assert.match(request_id, /^[0-9a-f]{32}$/);
    ids.add(request_id);
    assert.deepEqual(result, { ...accepted, request_id });
    assert.deepEqual(events, [result]);
    assert.equal(client.calls.length, 1);
    const [request] = client.calls;
    assert.equal(request.path, "/atelier/models/download");
    assert.equal(request.method, "POST");
    assert.equal(request.headers["Content-Type"], "application/json");
    assert.deepEqual(JSON.parse(request.body), { entry: model, request_id });
  }
  assert.equal(ids.size, 2);
});

test("explicit HTTP refusal and unreadable responses never expose the raw body", async () => {
  const client = fakeApi(
    Response.json({ error: "Folder rejected." }, { status: 403 }),
    new Response("internal detail", { status: 500 }),
    Response.json(accepted),
    Response.json({ status: "done" }, { status: 202 }),
    Response.json(accepted, { status: 202 }),
    Response.json({ status: "running", job: 17 }, { status: 202 }),
    new Error("internal detail"),
  );
  await assert.rejects(sidebar.handleDownload(entry, client), /Folder rejected/);
  await assert.rejects(sidebar.handleDownload(entry, client), /500/);
  await assert.rejects(sidebar.handleDownload(entry, client), /unexpected/);
  await assert.rejects(sidebar.handleDownload(entry, client), /unexpected/);
  await assert.rejects(sidebar.handleDownload(entry, client), /unexpected/);
  await assert.rejects(sidebar.handleDownload(entry, client), /unexpected/);
  await assert.rejects(sidebar.handleDownload(entry, client), /connection/i);
});

test("send nothing for an unsafe link, an extra field or a missing folder", async () => {
  const client = fakeApi(Response.json(accepted, { status: 202 }));
  for (const invalid of [
    undefined, { url }, { ...direct, type: "../vae" }, { ...entry, extra: "forbidden" },
    { ...entry, size: Number.MAX_SAFE_INTEGER + 1 },
    { ...entry, repo: "other/a/../b" }, { ...entry, file: "a%2fb.safetensors" },
    ...[url + "?a=b", url + "#x", url.replace(".co/", ".co.invalid/"),
      url.replace("https://", "https://x@"), url.replace("/resolve/", "/blob/"),
      url.replace("/batch/", "/../")].map(url => ({ ...direct, url })),
  ]) {
    await assert.rejects(sidebar.handleDownload(invalid, client), /invalid/);
  }
  for (const id of ["", "a".repeat(33), url, [accepted.request_id]]) {
    await assert.rejects(sidebar.handleDownload(entry, client, undefined, id), /invalid/);
  }
  assert.equal(client.calls.length, 0);
});

test("tracking distinguishes progress from verified completion and then stops", async t => {
  assert.equal(typeof sidebar.followDownload, "function");
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const client = fakeApi({ ...running, current: 200 }, done);
  const changes = [];
  const result = sidebar.followDownload(client, 17, state => changes.push(state.status));
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(changes, ["running"]);
  t.mock.timers.tick(1000);
  assert.deepEqual(await result, done);
  assert.deepEqual(changes, ["running", "done"]);
  assert.deepEqual(client.calls.map(c => c.path), ["/atelier/models/state", "/atelier/models/state"]);
});

test("failure, job change or closure ends tracking", async t => {
  assert.equal(typeof sidebar.followDownload, "function");
  const failure = { ...running, status: "error", message: "Incomplete file." };
  assert.deepEqual(await sidebar.followDownload(fakeApi(failure), 17), failure);
  const client = fakeApi({ ...done, job: 18 }, idle, { status: "surprise" });
  await assert.rejects(sidebar.followDownload(client, 17), /transfer/i);
  await assert.rejects(sidebar.followDownload(client, 17), /transfer/i);
  await assert.rejects(sidebar.followDownload(client), /unexpected/);
  for (const request_id of [undefined, url, "0".repeat(33), 42]) {
    await assert.rejects(sidebar.followDownload(fakeApi({ ...done, request_id })), /unexpected/);
  }

  t.mock.timers.enable({ apis: ["setTimeout"] });
  const controller = new AbortController();
  const active = fakeApi(running, done);
  const result = sidebar.followDownload(active, 17, undefined, controller.signal);
  await new Promise(resolve => setImmediate(resolve));
  controller.abort();
  t.mock.timers.tick(5000);
  await assert.rejects(result, { name: "AbortError" });
  assert.equal(active.calls.length, 1);
});

test("prefer the native command and fall back when missing, rejected or throwing", async () => {
  assert.equal(typeof sidebar.refreshModels, "function");
  const calls = [];
  const host = {
    extensionManager: { command: { async execute(id) { calls.push(id); return true; } } },
    refreshComboInNodes() { calls.push("fallback"); return true; },
  };
  assert.equal(await sidebar.refreshModels(host), true);
  assert.deepEqual(calls, ["Comfy.RefreshNodeDefinitions"]);
  host.extensionManager.command.execute = async id => { calls.push(id); };
  assert.equal(await sidebar.refreshModels(host), null);
  assert.deepEqual(calls, Array(2).fill("Comfy.RefreshNodeDefinitions"));
  for (const execute of [
    undefined, async () => false, async () => { throw new Error(); },
    (_, options) => options.errorHandler(new Error()),
  ]) {
    host.extensionManager.command.execute = execute;
    assert.equal(await sidebar.refreshModels(host), true);
  }
  assert.deepEqual(calls.slice(2), Array(4).fill("fallback"));
  host.refreshComboInNodes = async () => false;
  assert.equal(await sidebar.refreshModels(host), false);
  host.refreshComboInNodes = async () => {};
  assert.equal(await sidebar.refreshModels(host), false);
  assert.equal(await sidebar.refreshModels({}), false);
});

// Minimal DOM to exercise rendering and real event handlers without a browser.
class Element extends EventTarget {
  children = [];
  value = "";
  text = "";
  constructor(tag) {
    super();
    this.tag = tag;
  }
  set innerHTML(_) { throw new Error("HTML forbidden"); }
  set textContent(value) { this.text = String(value); this.children = []; }
  get textContent() { return this.text + this.children.map(c => c.textContent).join(" "); }
  get isConnected() { return this.tag === "host" || !!this.parentNode?.isConnected; }
  setAttribute(key, value) { this[key] = value; }
  removeAttribute(key) { delete this[key]; }
  append(...children) {
    for (const child of children) {
      child.remove();
      child.parentNode = this;
      this.children.push(child);
    }
  }
  remove() {
    if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(c => c !== this);
    this.parentNode = null;
  }
  replaceChildren(...children) {
    for (const child of [...this.children]) child.remove();
    this.text = "";
    this.append(...children);
  }
  all(tag) {
    if (this.hidden || this.tag === "style") return [];
    return [...(this.tag === tag ? [this] : []), ...this.children.flatMap(c => c.all(tag))];
  }
  get visible() {
    return this.hidden || this.tag === "style" ? "" : this.text + this.children.map(c => c.visible).join(" ");
  }
  button(text) {
    const button = this.all("button").find(c => c.text === text);
    assert.ok(button, `Missing button ${text} in ${this.visible}`);
    return button;
  }
  fire(name, value, detail = 1) {
    if (value !== undefined) this.value = value;
    this.dispatchEvent(new CustomEvent(name, { detail }));
  }
}

const flush = () => new Promise(resolve => setImmediate(resolve));

async function openPanel(t, ...replies) {
  assert.equal(typeof app.extension?.setup, "function");
  const host = new Element("host");
  const client = fakeApi(...replies);
  api.fetchApi = client.fetchApi;
  let tab;
  const calls = [];
  app.extensionManager = {
    registerSidebarTab(value) { tab = value; },
    command: { execute(id) { calls.push(id); return true; } },
  };
  app.refreshComboInNodes = () => false;
  await app.extension.setup();
  t.after(() => {
    tab?.destroy();
    delete globalThis.document;
  });
  assert.equal(tab.type, "custom");
  assert.ok(tab.id && tab.tooltip && tab.icon);
  assert.equal(tab.title, "Atelier Models");
  assert.equal(tab.icon, "icon-[lucide--download]");
  assert.equal(typeof tab.destroy, "function");
  assert.equal(client.calls.length, 0);
  globalThis.document = { createElement: tag => new Element(tag) };
  tab.render(host);
  await flush();
  return { tab, host, client, calls };
}

test("the Atelier Models section declares English as its language", async t => {
  const { host } = await openPanel(t, idle);
  const panel = host.all("section").find(section => section.className === "atelier-models");
  assert.ok(panel);
  assert.equal(panel.lang, "en");
});

test("opening starts no transfer, selection is per file and double clicks are blocked", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const a = { ...entry, size: 200 };
  const b = { ...entry, file: "other.safetensors" };
  const { host, client, calls, tab } = await openPanel(t,
    { ...idle, selection: [a, b] }, accept,
    forRequest(running), forRequest({ ...running, current: 200 }), forRequest(done), forRequest(done),
  );
  tab.render(host);
  assert.deepEqual(client.calls.map(c => c.path), ["/atelier/models/state"]);
  assert.match(host.visible, /Prepared selection/);
  assert.match(host.visible, /200 B/);
  assert.match(host.visible, /VRAM/);
  const buttons = host.all("button").filter(b => b.text === "Install");
  assert.equal(buttons.length, 2);
  buttons[1].fire("click");
  buttons[0].fire("click");
  await flush();
  assert.equal(client.calls.length, 3);
  assert.deepEqual(posted(client.calls)[0].entry, b);
  assert.match(host.visible, /25\s*%/);
  assert.match(host.visible, /50 B.*200 B.*10 B\/s/);
  assert.equal(host.all("fieldset")[0].disabled, true);
  t.mock.timers.tick(1000);
  await flush();
  assert.equal(calls.length, 0);
  assert.match(host.visible, /verification/i);
  t.mock.timers.tick(1000);
  await flush();
  assert.match(host.visible, /Model verified/);
  assert.match(host.visible, /100\s*%.*200 B/);
  assert.equal(host.all("fieldset")[0].disabled, false);
  buttons[1].fire("click", undefined, 2);
  await flush();
  assert.equal(client.calls.length, 5);
  tab.destroy();
  tab.render(host);
  await flush();
  t.mock.timers.tick(5000);
  await flush();
  assert.equal(client.calls.length, 6);
  assert.deepEqual(calls, ["Comfy.RefreshNodeDefinitions"]);
});

test("on-demand catalog with combined filters, safe model cards and size checks without installing", async t => {
  const b = { ...entry, file: "other.safetensors", type: "vae" };
  const { host, client } = await openPanel(t, idle, {
    models: [entry, b, { ...entry, repo: "x?<y>/z" }],
  }, { size: 120, free: 500 });
  host.button("Show catalog").fire("click");
  await flush();
  assert.equal(client.calls[1].path, "/atelier/models/catalog");
  assert.equal(host.all("article").length, 2);
  const filter = host.all("input").find(i => i.type === "search");
  filter.fire("input", "OTHER");
  assert.equal(host.all("article").length, 1);
  const folder = host.all("select").at(-1);
  folder.fire("change", "checkpoints");
  assert.match(host.visible, /No results/);
  filter.fire("input", "NEUTRAL");
  const [article] = host.all("article");
  const [link] = article.all("a");
  assert.equal(link.href, "https://huggingface.co/" + entry.repo);
  assert.match(link.rel, /noreferrer/);
  article.button("Check size").fire("click");
  await flush();
  assert.equal(client.calls.length, 3);
  assert.equal(client.calls[2].path, "/atelier/models/inspect");
  assert.deepEqual(JSON.parse(client.calls[2].body), { entry });
  assert.match(host.visible, /120 B/);
  assert.match(host.visible, /500 B/);
  assert.doesNotMatch(host.visible, /Exceeds free disk space/);
});

test("size check warns when a file exceeds the available disk space", async t => {
  const { host } = await openPanel(t, { ...idle, selection: [entry] }, { size: 501, free: 500 });
  host.button("Check size").fire("click");
  await flush();
  assert.match(host.visible, /501 B · Exceeds free disk space/);
});

test("reopening during catalog loading keeps installation and inspection locked", async t => {
  const catalog = Promise.withResolvers();
  const { host, client, tab } = await openPanel(t, { ...idle, selection: [entry] },
    catalog.promise, idle, { size: 120, free: 500 });
  host.button("Show catalog").fire("click");
  assert.equal(host.all("fieldset")[0].disabled, true);
  host.button("Install").fire("click");
  tab.destroy();
  tab.render(host);
  await flush();
  assert.equal(host.all("fieldset")[0].disabled, true);
  host.button("Check size").fire("click");
  assert.deepEqual(client.calls.map(c => c.path), [
    "/atelier/models/state", "/atelier/models/catalog", "/atelier/models/state",
  ]);
  catalog.resolve({ models: [] });
  await flush();
  assert.equal(host.all("fieldset")[0].disabled, false);
  host.button("Check size").fire("click");
  await flush();
  assert.match(host.visible, /120 B/);
});

test("catalog failure keeps a transfer detected on reopening locked", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const catalog = Promise.withResolvers();
  const { host, client, calls, tab } = await openPanel(t, { ...idle, selection: [entry] },
    catalog.promise, running, done);
  host.button("Show catalog").fire("click");
  tab.destroy();
  tab.render(host);
  await flush();
  assert.match(host.visible, /25%/);
  catalog.resolve(new Error());
  await flush();
  assert.equal(host.all("fieldset")[0].disabled, true);
  host.button("Install").fire("click");
  t.mock.timers.tick(500);
  await flush();
  assert.equal(posted(client.calls).length, 0);
  assert.equal(host.all("fieldset")[0].disabled, false);
  assert.deepEqual(calls, ["Comfy.RefreshNodeDefinitions"]);
});

test("direct links still work without the catalog and require an explicit folder", async t => {
  const { host, client, calls } = await openPanel(t, idle,
    Response.json({ error: "Catalog unavailable." }, { status: 502 }),
    Response.json({ error: "Access denied." }, { status: 403 }),
    accept, forRequest({ ...running, status: "error", message: "Incomplete file." }),
  );
  host.button("Show catalog").fire("click");
  await flush();
  assert.match(host.visible, /Catalog unavailable/);
  assert.match(host.visible, /Direct Hugging Face link/);
  assert.match(host.visible, /File link/);
  assert.match(host.visible, /Folder \(required\)/);
  const input = host.all("input").find(i => i.type === "url");
  for (const suffix of ["?x=y", "?download=true"]) {
    input.fire("input", url + suffix);
    assert.equal(input.value, "");
    assert.equal(host.all("a").length, 0);
  }
  input.fire("input", url);
  assert.equal(host.all("a")[0].href, "https://huggingface.co/" + entry.repo);
  assert.equal(host.button("Install").disabled, true);
  host.all("select")[0].fire("change", "vae");
  host.button("Check size").fire("click");
  await flush();
  assert.match(host.visible, /Access denied/);
  host.button("Install").fire("click");
  await flush();
  assert.deepEqual(JSON.parse(client.calls[2].body), { entry: direct });
  assert.deepEqual(posted(client.calls)[0].entry, direct);
  assert.match(host.visible, /Incomplete file/);
  assert.equal(calls.length, 0);
});

test("reopen during transfer, lose connection, resume and refresh manually without another POST", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { host, client, calls, tab } = await openPanel(t,
    { ...running, total: 0 }, new Error("internal detail"), done, done,
  );
  assert.equal(host.all("progress").length, 1);
  assert.doesNotMatch(host.visible, /%/);
  assert.match(host.visible, /50 B/);
  tab.destroy();
  t.mock.timers.tick(5000);
  await flush();
  assert.equal(client.calls.length, 1);
  tab.render(host);
  await flush();
  assert.match(host.visible, /connection/);
  assert.doesNotMatch(host.visible, /internal detail/);
  app.extensionManager.command.execute = id => { calls.push(id); return false; };
  host.button("Resume tracking").fire("click");
  await flush();
  assert.match(host.visible, /Model verified/);
  assert.match(host.visible, /List refresh unconfirmed/);
  tab.destroy();
  tab.render(host);
  await flush();
  assert.equal(calls.length, 1);
  app.extensionManager.command.execute = id => { calls.push(id); return true; };
  const retry = host.button("Refresh lists");
  retry.fire("click");
  retry.fire("click");
  await flush();
  assert.deepEqual(calls, Array(2).fill("Comfy.RefreshNodeDefinitions"));
  assert.ok(client.calls.every(c => c.path === "/atelier/models/state"));
  assert.match(host.visible, /lists refreshed/i);
});

test("a command returning nothing allows manual confirmation without automatic retry", async t => {
  const { host, client, calls, tab } = await openPanel(t, { ...idle, selection: [entry] },
    accept, forRequest(done), forRequest(done));
  app.extensionManager.command.execute = async id => { calls.push(id); };
  app.refreshComboInNodes = async () => { calls.push("fallback"); return true; };
  host.button("Install").fire("click");
  await flush();
  assert.deepEqual(calls, ["Comfy.RefreshNodeDefinitions"]);
  assert.match(host.visible, /Installed and verified/);
  assert.match(host.visible, /List refresh requested without confirmation/);
  assert.equal(host.all("header")[0].all("p")[0].className, "");
  assert.doesNotMatch(host.visible, /Lists refreshed/);
  tab.destroy();
  tab.render(host);
  await flush();
  assert.deepEqual(calls, ["Comfy.RefreshNodeDefinitions"]);
  assert.match(host.visible, /List refresh requested without confirmation/);
  app.extensionManager.command.execute = async id => { calls.push(id); return true; };
  host.button("Refresh lists").fire("click");
  await flush();
  assert.deepEqual(calls, Array(2).fill("Comfy.RefreshNodeDefinitions"));
  assert.match(host.visible, /Lists refreshed/);
  assert.equal(host.all("button").some(b => b.text === "Refresh lists"), false);
  assert.equal(posted(client.calls).length, 1);
});

test("a lost POST response allows only status tracking to resume", async t => {
  const { host, client, calls } = await openPanel(t, { ...idle, selection: [entry] },
    new Error("internal detail"), forRequest(done));
  const start = host.button("Install");
  start.fire("click");
  await flush();
  assert.match(host.visible, /connection/);
  start.fire("click");
  host.button("Resume tracking").fire("click");
  await flush();
  assert.equal(client.calls.filter(c => c.method === "POST").length, 1);
  assert.deepEqual(calls, ["Comfy.RefreshNodeDefinitions"]);
  assert.match(host.visible, /Model verified/);
  assert.doesNotMatch(host.visible, /connection/);
});

test("when A finishes and B never arrives, tracking and reopening leave B unconfirmed and allow retry", async t => {
  const b = { ...entry, file: "other.safetensors" };
  const { host, calls, client, tab } = await openPanel(t, { ...idle, selection: [entry, b] },
    accept, forRequest(done), new Error(), forRequest(done, 0), forRequest(done, 0),
    forRequest({ ...accepted, job: 18 }, -1, 202), forRequest({ ...done, job: 18 }));
  const [first, second] = host.all("article");
  first.button("Install").fire("click");
  await flush();
  assert.match(first.visible, /Installed and verified/);
  second.button("Install").fire("click");
  await flush();
  host.button("Resume tracking").fire("click");
  await flush();
  for (const reopen of [false, true]) {
    if (reopen) {
      tab.destroy();
      tab.render(host);
      await flush();
    }
    const header = host.all("header")[0].visible;
    assert.match(header, /Installation request unconfirmed/);
    assert.match(header, /another transfer/i);
    assert.doesNotMatch(header, /sample|verified|100%|refreshed/i);
    assert.doesNotMatch(second.visible, /Installed and verified/);
    assert.equal(host.all("fieldset")[0].disabled, false);
    assert.equal(calls.length, 1);
    assert.equal(posted(client.calls).length, 2);
  }
  second.button("Install").fire("click");
  await flush();
  assert.match(second.visible, /Installed and verified/);
  assert.doesNotMatch(host.visible, /unconfirmed/);
  assert.equal(new Set(posted(client.calls).map(p => p.request_id)).size, 3);
  assert.equal(calls.length, 2);
});

for (const conflict of [false, true]) {
  test("another window is active after " + (conflict ? "a 409 conflict" : "a lost POST"), async t => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const reply = conflict ? Response.json({ error: "Operation in progress." }, { status: 409 }) : new Error();
    const { host, client, calls, tab } = await openPanel(t, { ...idle, selection: [entry] },
      reply, running, running, done, accept, forRequest(done));
    host.button("Install").fire("click");
    await flush();
    host.button("Resume tracking").fire("click");
    await flush();
    assert.match(host.visible, /Installation request unconfirmed/);
    assert.match(host.visible, /another transfer.*25%/i);
    assert.equal(host.all("fieldset")[0].disabled, true);
    tab.destroy();
    tab.render(host);
    await flush();
    t.mock.timers.tick(500);
    await flush();
    assert.match(host.visible, /Installation request unconfirmed/);
    assert.doesNotMatch(host.visible, /verified|refreshed|100%/i);
    assert.equal(calls.length, 0);
    assert.equal(posted(client.calls).length, 1);
    assert.equal(host.all("fieldset")[0].disabled, false);
    host.button("Install").fire("click");
    await flush();
    assert.match(host.visible, /Installed and verified/);
    assert.equal(posted(client.calls).length, 2);
    assert.equal(calls.length, 1);
  });
}

test("reopening finds the matching request if the POST response was lost on close", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const lost = Promise.withResolvers();
  const { host, client, calls, tab } = await openPanel(t, { ...idle, selection: [entry] },
    lost.promise, forRequest(running), forRequest(done));
  host.button("Install").fire("click");
  tab.destroy();
  lost.resolve(new Error());
  await flush();
  tab.render(host);
  await flush();
  assert.match(host.all("header")[0].visible, /sample\.safetensors.*25%/);
  t.mock.timers.tick(500);
  await flush();
  assert.match(host.all("article")[0].visible, /Installed and verified/);
  assert.equal(posted(client.calls).length, 1);
  assert.equal(calls.length, 1);
});

test("a request lost before receipt leaves the server idle and allows another click", async t => {
  const { host, client, calls } = await openPanel(t, { ...idle, selection: [entry] },
    new Error(), idle, accept, forRequest(done));
  host.button("Install").fire("click");
  await flush();
  host.button("Resume tracking").fire("click");
  await flush();
  assert.match(host.visible, /Installation request unconfirmed/);
  assert.equal(host.all("fieldset")[0].disabled, false);
  assert.equal(posted(client.calls).length, 1);
  host.button("Install").fire("click");
  await flush();
  assert.equal(calls.length, 1);
  assert.match(host.visible, /Installed and verified/);
});

test("same job number but a different request ID after the 202 response", async t => {
  const { host, client, calls } = await openPanel(t, { ...idle, selection: [entry] }, accept, done);
  host.button("Install").fire("click");
  await flush();
  assert.match(host.visible, /Installation request unconfirmed/);
  assert.doesNotMatch(host.visible, /verified|refreshed/i);
  assert.equal(calls.length, 0);
  assert.equal(posted(client.calls).length, 1);
});

test("a late tracking response does not refresh a closed tab", async t => {
  const late = Promise.withResolvers();
  const { tab, host, calls } = await openPanel(t, late.promise, idle);
  tab.destroy();
  tab.render(host);
  await flush();
  late.resolve(done);
  await flush();
  assert.match(host.visible, /Ready/);
  assert.doesNotMatch(host.visible, /verified/);
  assert.equal(calls.length, 0);
});

test("keep private link data out of errors and model card links", async t => {
  const error = `${url}?a=b`;
  const { host, calls } = await openPanel(t,
    { ...idle, selection: [entry, { ...entry, repo: "x@invalid/a" }] },
    Response.json({ error }, { status: 403 }),
  );
  assert.equal(host.all("a").length, 1);
  host.button("Install").fire("click");
  await flush();
  assert.match(host.visible, /403/);
  assert.doesNotMatch(host.visible, /https:|huggingface\.co|\?a=b/);
  assert.equal(calls.length, 0);
});

const block = {
  status: "running", current: 1_048_576, total: 4_895_612, speed: 2_097_152,
  message: "Downloading…",
};
const first = { ...block, current: 0, speed: 0 };
const full = { ...block, current: block.total };
const complete = {
  ...done, current: block.total, total: block.total, speed: 0,
  events: [first, block, block, full, { ...full, status: "done", speed: 0 }],
};

function transferDetails(host) {
  return host.all("details").find(el => el.all("summary")[0]?.textContent === "Transfer details");
}

test("reopening after a 403 offers neither resumption nor success for the previous transfer", async t => {
  const states = [complete, idle];
  const { host, client, calls, tab } = await openPanel(t, { ...complete, selection: [entry] },
    Response.json({ error: "Origin rejected." }, { status: 403 }), ...states,
    accept, forRequest(done));
  host.button("Install").fire("click");
  await flush();
  for (let i = 0; i < states.length; i++) {
    tab.destroy();
    tab.render(host);
    await flush();
    assert.equal(client.calls.length, 3 + i);
    assert.equal(client.calls.at(-1).path, "/atelier/models/state");
    assert.match(host.all("article")[0].visible, /Origin rejected/);
    assert.match(host.all("header")[0].visible, /Origin rejected/);
    assert.doesNotMatch(host.visible, /unconfirmed|Resume tracking|verified|100%|refreshed/i);
    assert.equal(transferDetails(host), undefined);
    assert.equal(host.all("fieldset")[0].disabled, false);
    assert.equal(calls.length, 1);
    assert.equal(posted(client.calls).length, 1);
  }
  host.button("Install").fire("click");
  await flush();
  assert.match(host.all("article")[0].visible, /Installed and verified/);
  assert.doesNotMatch(host.visible, /Origin rejected/);
  assert.equal(posted(client.calls).length, 2);
});

test("the 21% sample survives reopening even when polling jumps from 0 to 100%", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { host, client, calls, tab } = await openPanel(t,
    { ...running, ...first, events: [first] }, complete, complete);
  assert.match(host.all("progress")[0]["aria-valuetext"], /^0%/);
  assert.doesNotMatch(host.visible, /21%/);
  t.mock.timers.tick(800);
  await flush();
  assert.deepEqual(calls, ["Comfy.RefreshNodeDefinitions"]);
  assert.equal(host.all("progress").length, 0);
  const details = transferDetails(host);
  assert.ok(details, "Missing server readings after completion");
  assert.ok(!details.open);
  details.open = true;
  assert.match(details.visible, /21%.*1 MiB.*4\.67 MiB.*2 MiB\/s/);
  assert.equal(details.visible.match(/21%/g).length, 1);
  assert.equal(details.visible.match(/100%/g).length, 1);
  const beforeClose = details.visible;
  tab.destroy();
  tab.render(host);
  await flush();
  assert.equal(transferDetails(host).visible, beforeClose);
  assert.equal(transferDetails(host).open, true);
  assert.equal(calls.length, 1);
  assert.equal(client.calls.length, 3);
});

test("a new transfer clears the previous readings immediately even if tracking fails", async t => {
  const pending = Promise.withResolvers();
  const { host, calls } = await openPanel(t, { ...complete, selection: [entry] },
    forRequest({ ...accepted, job: 18 }, -1, 202), pending.promise);
  assert.ok(transferDetails(host));
  host.button("Install").fire("click");
  await flush();
  assert.equal(transferDetails(host), undefined);
  assert.doesNotMatch(host.visible, /21%/);
  pending.resolve(new Error("offline"));
  await flush();
  assert.match(host.visible, /connection/);
  assert.equal(transferDetails(host), undefined);
  assert.equal(calls.length, 1);
});

test("a job change during tracking removes stale readings", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const next = { ...done, job: 18, events: [{ ...block, current: 25, total: 100 }] };
  const { host, calls } = await openPanel(t, { ...running, ...block, events: [block] }, next, next);
  assert.match(transferDetails(host).visible, /21%/);
  t.mock.timers.tick(800);
  await flush();
  assert.match(host.visible, /transfer changed/);
  assert.equal(transferDetails(host), undefined);
  assert.equal(calls.length, 0);
  host.button("Resume tracking").fire("click");
  await flush();
  assert.match(transferDetails(host).visible, /25%/);
  assert.doesNotMatch(host.visible, /21%/);
  assert.equal(calls.length, 1);
});

test("failure retains readings for each phase without arbitrary text or false success", async t => {
  const copy = { ...block, message: "Saving to Drive…", speed: 512 };
  const failure = {
    ...running, status: "error", message: "Incomplete file.",
    events: [null, { ...block, message: "private detail" }, { ...block, message: url },
      full, copy, copy, { ...copy, status: "error", speed: 0 },
      { ...block, current: -1 }, { ...block, current: block.total + 1 },
      { ...block, current: "123" }, { ...block, total: -1 }],
  };
  const { host, calls } = await openPanel(t, failure);
  assert.match(host.visible, /Incomplete file/);
  assert.doesNotMatch(host.visible, /private detail|https:|verified|refreshed/);
  const details = transferDetails(host);
  assert.ok(details);
  assert.match(details.visible, /Downloading.*21%.*2 MiB\/s.*Saving to Drive.*21%.*512 B\/s/);
  assert.equal(details.all("li").length, 3);
  assert.equal(calls.length, 0);
});

test("keep only a few readings and never invent samples missing from the server", async t => {
  const events = Array.from({ length: 32 }, (_, i) => ({
    ...block, current: 2 * i + 1, total: 100, speed: 100,
  }));
  const { host } = await openPanel(t, { ...done, events });
  const details = transferDetails(host);
  assert.ok(details);
  const samples = details.all("li");
  assert.ok(samples.length > 1 && samples.length <= 4);
  assert.match(samples.at(-1).visible, /63%/);
  for (const sample of samples) {
    const percent = Number(sample.visible.match(/(\d+)%/)[1]);
    assert.ok(events.some(e => e.current === percent));
  }
});

test("poll early blocks quickly, return to normal intervals and stop when the container disappears", async t => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const active = { ...running, ...block, events: [first, block] };
  const { host, tab, client, calls } = await openPanel(t,
    { ...running, ...first, events: [first] }, active, active, complete, complete);
  t.mock.timers.tick(350);
  await flush();
  assert.match(host.all("progress")[0]["aria-valuetext"], /^21%/);
  const details = transferDetails(host);
  assert.ok(details);
  details.open = true;
  t.mock.timers.tick(350);
  await flush();
  assert.equal(transferDetails(host).open, true);
  assert.equal(transferDetails(host).visible.match(/21%/g).length, 1);
  t.mock.timers.tick(799);
  await flush();
  assert.equal(client.calls.length, 3);
  host.replaceChildren();
  t.mock.timers.tick(1000);
  await flush();
  assert.equal(calls.length, 0);
  const count = client.calls.length;
  t.mock.timers.tick(5000);
  await flush();
  assert.equal(client.calls.length, count);
  tab.render(host);
  await flush();
  assert.match(transferDetails(host).visible, /21%/);
  assert.equal(calls.length, 1);
});
