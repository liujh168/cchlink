// scripts/build_web.py prefixes VERSION and the SHA-256 manifest RELEASE.
const scope = new URL(self.registration.scope);
const prefix = 'cchlink:' + scope.href + ':';
const shellName = prefix + 'shell:' + VERSION;
const packName = prefix + 'recognition';
const pack = RELEASE.pack;
const shell = Object.keys(RELEASE.files).filter(path => !pack.includes(path));
const marker = new URL('__recognition_ready__', scope).href;
const urlFor = path => new URL(path, scope).href;

// The running worker and an installing update can safely share unchanged weights.
const keyFor = path => pack.includes(path)
  ? urlFor(path) + '?sha256=' + RELEASE.files[path].sha256
  : urlFor(path);

async function download(path, progress, signal) {
  const {size, sha256} = RELEASE.files[path];
  const response = await fetch(urlFor(path), {cache:'no-store', redirect:'error', signal});
  if (response.status !== 200 || !response.body) throw new Error('资源下载失败：' + path);
  const bytes = new Uint8Array(size);
  const reader = response.body.getReader();
  let offset = 0;
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    if (offset + value.length > size) {
      await reader.cancel();
      throw new Error('资源长度不匹配：' + path);
    }
    bytes.set(value, offset);
    offset += value.length;
    progress?.(value.length);
  }
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const hash = Array.from(digest, b => b.toString(16).padStart(2, '0')).join('');
  if (offset !== size || hash !== sha256) throw new Error('资源校验失败：' + path);
  // The fetch body has already been decompressed. Keep security headers including CSP.
  const headers = new Headers(response.headers);
  headers.delete('Content-Encoding');
  headers.delete('Transfer-Encoding');
  headers.delete('Vary');
  headers.set('Content-Length', String(size));
  if (path.endsWith('.wasm')) headers.set('Content-Type', 'application/wasm');
  if (/\.m?js$/.test(path)) headers.set('Content-Type', 'text/javascript; charset=utf-8');
  return new Response(bytes, {headers});
}

async function prepare(name, files, signal, progress) {
  const cache = await caches.open(name);
  const present = new Set((await cache.keys()).map(req => req.url));
  if (files.every(path => present.has(keyFor(path))) &&
      (name !== packName || present.has(marker))) return;
  const total = files.reduce((n, path) => n + RELEASE.files[path].size, 0);
  let loaded = 0;
  function advance(count) {
    loaded += count;
    progress?.({loaded, total});
  }
  // Limit peak memory on phones. A failed file never invalidates its verified siblings.
  for (const path of files) {
    if (signal?.aborted) throw signal.reason;
    const key = keyFor(path);
    if (present.has(key)) advance(RELEASE.files[path].size);
    else await cache.put(key, await download(path, advance, signal));
  }
  if (name === packName && !present.has(marker)) await cache.put(marker, new Response('ready'));
}

async function install() {
  try {
    await prepare(shellName, shell);
    // When upgrading an offline installation, stage the new pack before activating.
    if (await caches.has(packName) && await (await caches.open(packName)).match(marker)) {
      await prepare(packName, pack);
    }
  } catch (error) {
    await caches.delete(shellName);
    throw error;
  }
}

self.addEventListener('install', event => event.waitUntil(install()));
// Do not skipWaiting: keep in-progress games on their original application version.
self.addEventListener('activate', event => event.waitUntil((async () => {
  for (const name of await caches.keys()) {
    if (name.startsWith(prefix + 'shell:') && name !== shellName) await caches.delete(name);
  }
  if (await caches.has(packName)) {
    const cache = await caches.open(packName);
    const keep = new Set([marker, ...pack.map(keyFor)]);
    for (const key of await cache.keys()) if (!keep.has(key.url)) await cache.delete(key);
  }
  await self.clients.claim();
})()));

async function serve(path) {
  const cache = await caches.open(pack.includes(path) ? packName : shellName);
  const key = keyFor(path);
  const hit = await cache.match(key);
  if (hit) return hit;
  const response = await download(path);
  await cache.put(key, response.clone()).catch(() => {});
  return response;
}

self.addEventListener('fetch', event => {
  const {request} = event;
  if (request.method !== 'GET' || !request.url.startsWith(scope.href)) return;
  let path = new URL(request.url).pathname.slice(scope.pathname.length);
  if (!path && request.mode === 'navigate') path = 'index.html';
  if (Object.hasOwn(RELEASE.files, path)) event.respondWith(serve(path));
});

async function complete(name, files) {
  if (!await caches.has(name)) return false;
  const cache = await caches.open(name);
  const present = new Set((await cache.keys()).map(req => req.url));
  return files.every(path => present.has(keyFor(path)));
}

self.addEventListener('message', event => {
  const port = event.ports[0];
  if (!port || !['status', 'models'].includes(event.data)) return;
  const controller = new AbortController();
  port.onmessage = message => {
    if (message.data === 'cancel') controller.abort();
  };
  event.waitUntil((async () => {
    try {
      if (event.data === 'models') {
        // Repair missing shell assets too, even if this tab hasn't requested them yet.
        await prepare(shellName, shell, controller.signal);
        await prepare(packName, pack, controller.signal, p => port.postMessage({progress:p}));
      }
      port.postMessage({
        shellReady: await complete(shellName, shell),
        modelsReady: await complete(packName, pack),
      });
    } catch (error) {
      port.postMessage({error: error.name === 'QuotaExceededError'
        ? '设备空间不足，请腾出空间后重试。'
        : '离线资源未就绪，请检查网络和设备空间后重试。'});
    } finally {
      port.close();
    }
  })());
});
