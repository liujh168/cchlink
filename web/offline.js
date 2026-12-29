// The two ONNX files and the pinned ORT Web 1.22.0 WebGPU/WASM runtime.
export const MODEL_BYTES = 64_080_015;

let report = () => {};
let registration, starting;
let snapshot = {shellReady:false, modelsReady:false};
let revision = 0;

function publish(status = snapshot) {
  snapshot = {
    shellReady: status.shellReady,
    modelsReady: status.modelsReady,
    updateAvailable: !!registration?.waiting,
  };
  report({...snapshot});
}

function query(action, onProgress, signal) {
  const worker = navigator.serviceWorker?.controller;
  if (!worker) throw new Error('离线识别需要 HTTPS 和支持服务工作线程的浏览器。');
  const {port1, port2} = new MessageChannel();
  let timer;
  let abort;
  return new Promise((resolve, reject) => {
    abort = () => {
      port1.postMessage('cancel');
      reject(new DOMException('已取消下载', 'AbortError'));
    };
    if (signal?.aborted) return abort();
    signal?.addEventListener('abort', abort, {once:true});
    const watch = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        port1.postMessage('cancel');
        reject(new Error('下载超时，请检查网络后重试。'));
      }, action === 'models' ? 90000 : 8000);
    };
    port1.onmessage = ({data}) => {
      if (data.progress) {
        watch();
        onProgress?.(data.progress);
      } else if (data.error) reject(new Error(data.error));
      else resolve(data);
    };
    watch();
    worker.postMessage(action, [port2]);
  }).finally(() => {
    clearTimeout(timer);
    signal?.removeEventListener('abort', abort);
    port1.close();
  });
}

async function refresh() {
  const current = ++revision;
  try {
    const status = await query('status');
    if (current === revision) publish(status);
  } catch {
    if (current === revision) publish({shellReady:false, modelsReady:false});
  }
}

function observeUpdate() {
  const worker = registration.installing;
  worker?.addEventListener('statechange', () => {
    if (worker.state === 'installed' || worker.state === 'activated') publish();
  });
}

function waitForControl() {
  if (navigator.serviceWorker.controller) return;
  // A hard reload can bypass an already active worker. It won't claim this
  // document again, unlike a first installation that is still activating.
  if (registration.active?.state === 'activated' && !registration.installing) {
    throw new Error('离线程序已安装，请正常刷新页面后再试。');
  }
  return new Promise((resolve, reject) => {
    const installing = registration.installing;
    const timer = setTimeout(failed, 45000);
    function cleanup() {
      clearTimeout(timer);
      navigator.serviceWorker.removeEventListener('controllerchange', controlled);
      installing?.removeEventListener('statechange', stateChanged);
    }
    function controlled() {
      cleanup();
      resolve();
    }
    function failed() {
      cleanup();
      reject(new Error('离线程序未能安装，请检查网络及浏览器的存储权限。'));
    }
    function stateChanged() {
      if (installing.state === 'redundant') failed();
    }
    navigator.serviceWorker.addEventListener('controllerchange', controlled);
    installing?.addEventListener('statechange', stateChanged);
  });
}

async function start() {
  if (!navigator.serviceWorker) throw new Error('此浏览器不支持离线安装，请使用 HTTPS 打开。');
  const sw = navigator.serviceWorker;
  const script = new URL('./sw.js', import.meta.url);
  try {
    registration = await sw.register(script, {updateViaCache:'none'});
  } catch (error) {
    // An installed worker can continue to serve the app even if the update check failed.
    registration = await sw.getRegistration();
    if (!registration?.active || !sw.controller) throw error;
  }
  registration.onupdatefound = observeUpdate;
  observeUpdate();
  await waitForControl();
  sw.addEventListener('controllerchange', refresh);
  window.addEventListener('pageshow', refresh);
  await refresh();
}

async function ready() {
  starting ??= start().catch(error => {
    starting = undefined;
    publish({shellReady:false, modelsReady:false});
    throw error;
  });
  return starting;
}

export async function initOffline(onChange) {
  report = onChange;
  publish();
  // Manual setup remains usable while installation is in progress or unavailable.
  await ready().catch(() => {});
}

export async function ensureModels(onProgress, signal) {
  // Cancel only this caller. Keep the shared installation alive for a retry.
  if (signal) {
    let cancel;
    try {
      await new Promise((resolve, reject) => {
        cancel = () => reject(new DOMException('已取消下载', 'AbortError'));
        if (signal.aborted) return cancel();
        signal.addEventListener('abort', cancel, {once:true});
        ready().then(resolve, reject);
      });
    } finally {
      signal.removeEventListener('abort', cancel);
    }
  } else await ready();
  const status = await query('models', onProgress, signal);
  ++revision;
  publish(status);
  if (!status.modelsReady) throw new Error('识别包未完成，请重试。');
}
