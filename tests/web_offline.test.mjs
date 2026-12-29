import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash, webcrypto } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('../web/sw.js', import.meta.url), 'utf8');
const scope = 'https://example.test/trial/';
const shell = {'index.html':'home', 'app.js':'code'};
const pack = {'runtime/ort.wasm':'binary', 'models/pose.onnx':'pose', 'models/read.onnx':'read'};
const release = {...shell, ...pack};

function storage() {
  const stores = new Map();
  return {
    keys: async () => [...stores.keys()],
    has: async name => stores.has(name),
    delete: async name => stores.delete(name),
    async open(name) {
      if (!stores.has(name)) stores.set(name, new Map());
      const entries = stores.get(name);
      return {
        keys: async () => [...entries.keys()].map(url => new Request(url)),
        match: async key => entries.get(key.url || key)?.clone(),
        put: async (key, value) => entries.set(key.url || key, value),
        delete: async key => entries.delete(key.url || key),
      };
    },
  };
}

function worker(caches = storage(), version = 'first', assets = release) {
  const listeners = {};
  const calls = [];
  const remote = {...assets};
  const files = Object.fromEntries(Object.entries(assets).map(([name, bytes]) => [name, {
    size:bytes.length, sha256:createHash('sha256').update(bytes).digest('hex'),
  }]));
  runInNewContext(source, {
    VERSION:version, RELEASE:{files, pack:Object.keys(pack)}, caches,
    crypto:webcrypto, URL, Response, Headers, AbortController,
    self:{
      registration:{scope}, clients:{claim:async () => {}},
      addEventListener(name, fn) { listeners[name] = fn; },
    },
    async fetch(url) {
      const key = url.slice(scope.length);
      calls.push(key);
      if (!(key in remote)) throw new Error('offline');
      return new Response(remote[key], {headers:{'Content-Encoding':'gzip'}});
    },
  });
  const send = (name, attrs = {}) => {
    let reply;
    const respond = promise => { reply = promise; };
    listeners[name]({...attrs, waitUntil:respond, respondWith:respond});
    return reply;
  };
  return {
    calls, remote,
    install: () => send('install'),
    activate: () => send('activate'),
    request: (path, method = 'GET') => send('fetch', {
      request:{url:scope + path, method, mode:'navigate'},
    }),
    async query(data, callback) {
      let result;
      const port = {
        postMessage(message) {
          if (message.progress) callback?.(message.progress, port);
          else result = message;
        },
        close() {},
      };
      await send('message', {data, ports:[port]});
      return result;
    },
  };
}

test('installation fetches only the shell and intercepts only known app GET requests', async () => {
  const app = worker();
  await app.install();
  await app.activate();
  assert.deepEqual(app.calls, Object.keys(shell));
  const status = await app.query('status');
  assert.equal(status.shellReady, true);
  assert.equal(status.modelsReady, false);
  assert.equal(await (await app.request('?from=blog')).text(), 'home');
  assert.equal(app.request('unrelated'), undefined);
  assert.equal(app.request('index.html', 'POST'), undefined);
});

test('reject corrupt bytes, resume with verified files, then work offline', async () => {
  const app = worker();
  await app.install();
  app.remote['models/pose.onnx'] = 'fake';
  assert.ok((await app.query('models')).error);
  assert.equal((await app.query('status')).modelsReady, false);
  app.remote['models/pose.onnx'] = 'pose';
  app.calls.length = 0;
  const progress = [];
  assert.equal((await app.query('models', p => progress.push(p))).modelsReady, true);
  assert.deepEqual(app.calls, ['models/pose.onnx', 'models/read.onnx']);
  assert.equal(progress.at(-1).loaded, 14);
  assert.equal(progress.at(-1).total, 14);
  for (const key in app.remote) delete app.remote[key];
  const cached = await app.query('models', () => assert.fail('no download progress on cache hits'));
  assert.equal(cached.modelsReady, true);
  const runtime = await app.request('runtime/ort.wasm');
  assert.equal(runtime.headers.get('Content-Encoding'), null);
  assert.equal(runtime.headers.get('Content-Type'), 'application/wasm');
  assert.equal(await runtime.text(), 'binary');
  assert.equal(await (await app.request('models/read.onnx')).text(), 'read');
});

test('cancelling the pack leaves the manual editor installed and a retry can finish', async () => {
  const app = worker();
  await app.install();
  const cancelled = await app.query('models', (_, port) => port.onmessage({data:'cancel'}));
  assert.ok(cancelled.error);
  assert.equal((await app.query('status')).shellReady, true);
  assert.equal((await app.query('status')).modelsReady, false);
  assert.equal(await (await app.request('app.js')).text(), 'code');
  assert.equal((await app.query('models')).modelsReady, true);
});

test('a retry also repairs evicted shell files without fetching the model pack again', async () => {
  const caches = storage();
  const app = worker(caches);
  await app.install();
  await app.query('models');
  const name = (await caches.keys()).find(key => key.includes(':shell:'));
  await (await caches.open(name)).delete(scope + 'app.js');
  const prior = await app.query('status');
  assert.equal(prior.shellReady, false);
  assert.equal(prior.modelsReady, true);
  app.calls.length = 0;
  const repaired = await app.query('models');
  assert.equal(repaired.shellReady, true);
  assert.equal(repaired.modelsReady, true);
  assert.deepEqual(app.calls, ['app.js']);
});

test('a failed update keeps the current build intact and the next version reuses weights', async () => {
  const caches = storage();
  const first = worker(caches);
  await first.install();
  await first.query('models');
  const next = worker(caches, 'second', {...release, 'index.html':'new', 'models/read.onnx':'new2'});
  delete next.remote['models/read.onnx'];
  await assert.rejects(next.install(), /offline/);
  assert.equal(await (await first.request('')).text(), 'home');
  assert.equal(await (await first.request('models/read.onnx')).text(), 'read');
  next.remote['models/read.onnx'] = 'new2';
  next.calls.length = 0;
  await next.install();
  assert.deepEqual(next.calls, [...Object.keys(shell), 'models/read.onnx']);
  assert.equal(await (await first.request('')).text(), 'home');
  assert.equal(await (await first.request('models/read.onnx')).text(), 'read');
  await next.activate();
  assert.equal(await (await next.request('')).text(), 'new');
  assert.equal(await (await next.request('models/read.onnx')).text(), 'new2');
  assert.equal((await next.query('status')).modelsReady, true);
});
