import assert from 'node:assert/strict';
import test from 'node:test';

async function browser(t, state) {
  const calls = [];
  const active = {
    state:'activated',
    postMessage(action, [port]) {
      calls.push(action);
      port.postMessage({shellReady:true, modelsReady:action === 'models'});
      port.close();
    },
  };
  const registration = state === 'installed'
    ? {active}
    : {installing:new EventTarget()};
  const sw = Object.assign(new EventTarget(), {
    controller:null,
    register:async () => registration,
  });
  for (const [key, value] of [['navigator', {serviceWorker:sw}], ['window', new EventTarget()]]) {
    const old = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, {configurable:true, value});
    t.after(() => {
      if (old) Object.defineProperty(globalThis, key, old);
      else delete globalThis[key];
    });
  }
  const app = await import('../web/offline.js?test=' + encodeURIComponent(t.name));
  function claim() {
    sw.controller = registration.active = active;
    registration.installing = null;
    sw.dispatchEvent(new Event('controllerchange'));
  }
  t.after(claim); // Also clear the control timeout if an assertion failed.
  return {app, sw, calls, claim};
}

test('a first install waits for control before requesting models', async t => {
  const {app, calls, claim} = await browser(t, 'installing');
  const reports = [];
  const init = app.initOffline(status => reports.push(status));
  const download = app.ensureModels();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, []);
  claim();
  await Promise.all([init, download]);
  assert.deepEqual(calls, ['status', 'models']);
  assert.equal(reports.at(-1).modelsReady, true);
});

test('cancelling during installation releases the UI without aborting shared setup',
  {timeout:2000}, async t => {
    const {app, calls, claim} = await browser(t, 'installing');
    const init = app.initOffline(() => {});
    const task = new AbortController();
    const download = app.ensureModels(null, task.signal);
    await new Promise(resolve => setImmediate(resolve));
    task.abort();
    await assert.rejects(download, {name:'AbortError'});
    assert.deepEqual(calls, []);
    claim();
    await init;
    await app.ensureModels();
    assert.deepEqual(calls, ['status', 'models']);
  });

test('an activated worker bypassed by a hard refresh reports recovery immediately',
  {timeout:2000}, async t => {
    const {app, calls} = await browser(t, 'installed');
    await assert.rejects(app.ensureModels(), /正常刷新页面/);
    assert.deepEqual(calls, []);
  });
