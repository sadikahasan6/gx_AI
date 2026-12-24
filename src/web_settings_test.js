// Behavioral test for the web chat settings token handling.
// Usage: node web_settings_test.js <page.html>
//
// Loads the main <script> of the embedded chat page, runs it in a Node `vm`
// context with a small fake DOM, localStorage, and fetch, then checks:
//   1. A saved token is loaded into the settings input and sent as
//      `Authorization: Bearer <token>` by apiFetch.
//   2. Clearing the input and clicking Save removes the saved token, and
//      apiFetch then sends no Authorization header.
//   3. Saving a token again stores it and apiFetch sends it again.
//
// The stub fetch follows the server rule: /v1/* returns 401 unless the
// Authorization header matches SERVER_TOKEN.

'use strict';

const fs = require('node:fs');
const vm = require('node:vm');

const SERVER_TOKEN = 'secret-token';
const html = fs.readFileSync(process.argv[2], 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
if (scripts.length === 0) {
  console.error('no <script> block found in page');
  process.exit(1);
}
const mainScript = scripts[scripts.length - 1];

const storage = new Map();
const fetchCalls = [];

function makeClassList() {
  const set = new Set();
  return {
    add: (...names) => names.forEach((n) => set.add(n)),
    remove: (...names) => names.forEach((n) => set.delete(n)),
    toggle: (name, force) => {
      const on = force === undefined ? !set.has(name) : !!force;
      if (on) set.add(name);
      else set.delete(name);
      return on;
    },
    contains: (name) => set.has(name),
  };
}

function makeEl(id) {
  const listeners = {};
  const el = {
    id,
    style: {},
    dataset: {},
    className: '',
    textContent: '',
    value: '',
    type: 'password',
    title: '',
    src: '',
    alt: '',
    disabled: false,
    scrollTop: 0,
    scrollHeight: 0,
    children: [],
    classList: makeClassList(),
    addEventListener: (event, fn) => {
      (listeners[event] = listeners[event] || []).push(fn);
    },
    removeEventListener: () => {},
    dispatchEvent: () => true,
    appendChild: (child) => {
      el.children.push(child);
      return child;
    },
    querySelectorAll: () => [],
    querySelector: () => null,
    setAttribute: () => {},
    getAttribute: () => null,
    focus: () => {},
    click: () => {
      (listeners.click || []).forEach((fn) => fn({ currentTarget: el, target: el }));
    },
    requestSubmit: () => {},
  };
  Object.defineProperty(el, 'firstChild', { get: () => ({ style: {} }) });
  Object.defineProperty(el, 'innerHTML', { get: () => '', set: () => {} });
  return el;
}

const elements = new Map();
function getEl(id) {
  if (!elements.has(id)) elements.set(id, makeEl(id));
  return elements.get(id);
}

const localStorage = {
  getItem: (key) => (storage.has(key) ? storage.get(key) : null),
  setItem: (key, value) => {
    storage.set(key, String(value));
  },
  removeItem: (key) => {
    storage.delete(key);
  },
};

const document = {
  getElementById: getEl,
  querySelector: (selector) => getEl('selector:' + selector),
  querySelectorAll: () => [],
  createElement: (tag) => makeEl('created:' + tag + ':' + elements.size + ':' + Math.random()),
  documentElement: makeEl('html'),
  addEventListener: () => {},
};

const window = {
  innerWidth: 1200,
  matchMedia: () => ({ matches: false, addEventListener: () => {} }),
  addEventListener: () => {},
};

const navigator = {
  platform: 'Linux',
  userAgent: 'test',
  clipboard: { writeText: () => Promise.resolve() },
};

function response(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  };
}

async function fetchStub(url, opts) {
  const options = opts || {};
  const headers = Object.assign({}, options.headers || {});
  fetchCalls.push({ url, method: options.method || 'GET', headers });
  const auth = headers['Authorization'] || headers['authorization'] || '';
  const authorized = auth === 'Bearer ' + SERVER_TOKEN;
  if (url === '/health') return response(200, { status: 'ok' });
  if (url.startsWith('/v1/') && !authorized) return response(401, { error: { message: 'Unauthorized.' } });
  if (url === '/v1/models') return response(200, { object: 'list', data: [{ id: 'gx_ai-local' }] });
  if (url === '/v1/history') return response(200, { id: 's1', messages: [] });
  if (url === '/v1/sessions') return response(200, { current: 's1', sessions: [] });
  return response(200, { ok: true });
}

const sandbox = {
  document,
  window,
  navigator,
  localStorage,
  fetch: fetchStub,
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
  console,
};
const context = vm.createContext(sandbox);

function fail(message) {
  console.error('FAIL: ' + message);
  console.error('fetch calls: ' + JSON.stringify(fetchCalls));
  console.error('storage: ' + JSON.stringify([...storage.entries()]));
  process.exit(1);
}
function check(cond, message) {
  if (!cond) fail(message);
}

const settle = async () => {
  for (let i = 0; i < 10; i += 1) await new Promise((resolve) => setImmediate(resolve));
};

function lastModelsCall() {
  const calls = fetchCalls.filter((c) => c.url === '/v1/models');
  return calls.length ? calls[calls.length - 1] : null;
}

(async () => {
  // Pretend a token was saved in an earlier visit.
  storage.set('gx_api_token', SERVER_TOKEN);

  vm.runInContext(mainScript, context, { filename: 'chat_page.js' });
  await settle();

  const input = getEl('apiTokenInput');
  const saveBtn = getEl('saveTokenBtn');
  const toast = getEl('toast');

  // 1. Saved token is put in the settings input and sent by apiFetch.
  check(input.value === SERVER_TOKEN, 'settings input should show the saved token, got ' + JSON.stringify(input.value));
  const firstModels = lastModelsCall();
  check(firstModels !== null, 'page should call /v1/models on load');
  check(firstModels.headers.Authorization === 'Bearer ' + SERVER_TOKEN,
    'load call should send the saved token, got ' + JSON.stringify(firstModels.headers));

  const withToken = await vm.runInContext("apiFetch('/v1/models')", context);
  check(withToken.status === 200, 'apiFetch with saved token should get 200, got ' + withToken.status);
  check(lastModelsCall().headers.Authorization === 'Bearer ' + SERVER_TOKEN,
    'apiFetch should send Authorization: Bearer <saved token>');
  console.log('PASS saved token is shown in settings and sent by apiFetch');

  // 2. Clearing the token removes it, and apiFetch sends no Authorization header.
  input.value = '';
  saveBtn.click();
  await settle();
  check(!storage.has('gx_api_token'), 'token should be removed from storage after saving an empty input');
  check(toast.textContent === 'API token cleared', 'toast should say the token was cleared, got ' + JSON.stringify(toast.textContent));

  const withoutToken = await vm.runInContext("apiFetch('/v1/models')", context);
  check(withoutToken.status === 401, 'apiFetch without a token should get 401, got ' + withoutToken.status);
  const clearedModels = lastModelsCall();
  check(clearedModels.headers.Authorization === undefined,
    'cleared token must not be sent, got ' + JSON.stringify(clearedModels.headers));
  check(!Object.keys(clearedModels.headers).some((k) => k.toLowerCase() === 'authorization'),
    'no Authorization header should be present after clearing the token');
  console.log('PASS removed token stays out of storage and request headers');

  // 3. Saving a token again (with spaces around it) trims, stores, and sends it.
  input.value = '  ' + SERVER_TOKEN + '  ';
  saveBtn.click();
  await settle();
  check(storage.get('gx_api_token') === SERVER_TOKEN, 'saved token should be trimmed, got ' + JSON.stringify(storage.get('gx_api_token')));
  check(toast.textContent === 'API token saved', 'toast should say the token was saved, got ' + JSON.stringify(toast.textContent));

  const savedAgain = await vm.runInContext("apiFetch('/v1/models')", context);
  check(savedAgain.status === 200, 'apiFetch with re-saved token should get 200, got ' + savedAgain.status);
  check(lastModelsCall().headers.Authorization === 'Bearer ' + SERVER_TOKEN,
    're-saved token should be sent, got ' + JSON.stringify(lastModelsCall().headers));
  console.log('PASS settings Save stores the token and apiFetch sends it');
})().catch((err) => {
  console.error('FAIL exception: ' + (err && err.stack ? err.stack : err));
  process.exit(1);
});
