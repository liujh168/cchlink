// A single warm worker for the open document. Abort and idle expiry release
// the entire WASM heap and both model sessions, including GPU allocations.
let worker, idle, pending;
let preferGPU = true;
const abortError = () => new DOMException('识别已取消', 'AbortError');
const checked = new WeakMap();
const invalidFile = () => new Error('请选择有效的 JPG、PNG、WebP、HEIC 或 AVIF 图片。');

function checkSize(width, height) {
  if (!width || !height) throw invalidFile();
  if (width * height > 32000000) throw new Error('图片超过 3200 万像素，请缩小后重试。');
  return {width, height};
}

// Check encoded dimensions before creating an object URL or decoding the file.
// Do not trust an extension or a browser-provided MIME string as the format.
function jpegSize(data) {
  let pos = 2;
  while (pos + 4 <= data.byteLength && data.getUint8(pos) === 255) {
    while (pos < data.byteLength && data.getUint8(pos) === 255) ++pos;
    if (pos + 3 > data.byteLength) break;
    const marker = data.getUint8(pos++);
    if (marker === 0xd9 || marker === 0xda) break;
    const length = data.getUint16(pos);
    if (length < 2 || pos + length > data.byteLength) break;
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) {
      if (length < 8) break;
      return checkSize(data.getUint16(pos + 5), data.getUint16(pos + 3));
    }
    pos += length; // Skip EXIF (including embedded thumbnails) and other markers.
  }
  throw invalidFile();
}

function tag(data, at) {
  return String.fromCharCode(...new Uint8Array(data.buffer, at, 4));
}

// HEIF and AVIF store spatial extents in meta/iprp/ipco/ispe boxes. Walk only
// that path so compressed pixels or EXIF strings cannot impersonate a header.
function heifSize(data) {
  let largest;
  function visit(start, end, level) {
    for (let pos = start; pos + 8 <= end;) {
      let size = data.getUint32(pos) || end - pos;
      const type = tag(data, pos + 4);
      let body = pos + 8;
      if (size === 1) {
        if (body + 8 > end || data.getUint32(body) !== 0) throw invalidFile();
        size = data.getUint32(body + 4);
        body += 8;
      }
      if (pos + size < body || pos + size > end) throw invalidFile();
      if (type === ['meta', 'iprp', 'ipco', 'ispe'][level]) {
        if (type === 'ispe') {
          if (body + 12 > pos + size) throw invalidFile();
          const dims = checkSize(data.getUint32(body + 4), data.getUint32(body + 8));
          if (!largest || dims.width * dims.height > largest.width * largest.height) largest = dims;
        } else {
          visit(body + (type === 'meta' ? 4 : 0), pos + size, level + 1);
        }
      }
      pos += size;
    }
  }
  visit(0, data.byteLength, 0);
  if (!largest) throw invalidFile();
  return largest;
}

async function encodedSize(file) {
  const data = new DataView(await file.slice(0, 32).arrayBuffer());
  if (data.byteLength < 24) throw invalidFile();
  if (data.getUint16(0) === 0xffd8) return jpegSize(new DataView(await file.arrayBuffer()));
  if (data.getUint32(0) === 0x89504e47 && data.getUint32(4) === 0x0d0a1a0a &&
      data.getUint32(8) === 13 && tag(data, 12) === 'IHDR') {
    return checkSize(data.getUint32(16), data.getUint32(20));
  }
  if (tag(data, 0) === 'RIFF' && tag(data, 8) === 'WEBP' && data.byteLength >= 30) {
    const codec = tag(data, 12);
    if (codec === 'VP8X') {
      const u24 = i => data.getUint16(i, true) + (data.getUint8(i + 2) << 16);
      return checkSize(1 + u24(24), 1 + u24(27));
    }
    if (codec === 'VP8L' && data.getUint8(20) === 47) {
      const size = data.getUint32(21, true);
      return checkSize(1 + (size & 16383), 1 + ((size >>> 14) & 16383));
    }
    if (codec === 'VP8 ') {
      return checkSize(data.getUint16(26, true) & 16383, data.getUint16(28, true) & 16383);
    }
  }
  if (tag(data, 4) === 'ftyp' && /^(?:avi[fs]|hei[cxmsf]|hev[cxms]|mif1|msf1)$/.test(tag(data, 8))) {
    return heifSize(new DataView(await file.arrayBuffer()));
  }
  throw invalidFile();
}

export async function validatePhoto(file) {
  if (!(file instanceof Blob) || !file.size || file.size > 20 * 1024 ** 2)
    throw new Error('请选择 20 MB 以内的图片。');
  if (file.type && !/^(?:image\/(?:jpeg|jpg|pjpeg|png|webp|avif|hei[cf](?:-sequence)?)|application\/octet-stream)$/i.test(file.type))
    throw invalidFile();
  if (!checked.has(file)) checked.set(file, Object.freeze(await encodedSize(file)));
  return checked.get(file);
}

function dispose() {
  clearTimeout(idle);
  worker?.terminate();
  worker = null;
}

async function decode(file, signal, preview) {
  let source, url;
  const canvas = document.createElement('canvas');
  try {
    // Reuse the full-resolution image already displayed by the caller, so
    // orientation matches the preview and a 32 MP photo needs only one decode.
    if (preview?.complete && preview.naturalWidth && preview.currentSrc?.startsWith('blob:')) {
      source = preview;
    } else if (typeof createImageBitmap === 'function') {
      try { source = await createImageBitmap(file, {imageOrientation: 'from-image'}); }
      catch { /* Browser image elements support more codecs on some phones. */ }
    }
    if (!source) {
      source = new Image();
      url = URL.createObjectURL(file);
      source.src = url;
      await source.decode();
    }
    if (signal.aborted) throw abortError();
    const w = source.naturalWidth || source.width;
    const h = source.naturalHeight || source.height;
    checkSize(w, h);
    // Bound mobile canvas/readback memory, keeping ordinary screenshots at 1:1.
    const scale = Math.min(1, 2560 / Math.max(w, h), Math.sqrt(4194304 / (w * h)));
    const width = canvas.width = Math.max(1, Math.round(w * scale));
    const height = canvas.height = Math.max(1, Math.round(h * scale));
    const context = canvas.getContext('2d', {willReadFrequently: true});
    context.imageSmoothingQuality = 'high';
    context.drawImage(source, 0, 0, width, height);
    const {data} = context.getImageData(0, 0, width, height);
    return {data, width, height};
  } catch (error) {
    if (signal.aborted) throw abortError();
    throw new Error('无法读取图片，请换一张清晰的 JPG 或 PNG 图片。', {cause: error});
  } finally {
    if (source !== preview) source?.close?.();
    if (url) URL.revokeObjectURL(url);
    canvas.width = canvas.height = 0;
  }
}

function run(image, signal, onProgress) {
  return new Promise((resolve, reject) => {
    clearTimeout(idle);
    worker ??= new Worker(new URL('./inference-worker.js', import.meta.url), {type: 'module'});
    let timer, runningGPU = false;
    const finish = (result, error) => {
      clearTimeout(timer);
      signal.removeEventListener('abort', cancel);
      worker.onmessage = worker.onerror = worker.onmessageerror = null;
      if (error) {
        dispose();
        reject(error);
      } else {
        idle = setTimeout(dispose, 60000);
        resolve(result);
      }
    };
    const cancel = () => finish(null, abortError());
    signal.addEventListener('abort', cancel, {once: true});
    worker.onerror = worker.onmessageerror = () => {
      if (runningGPU) finish({retryWasm: true});
      else finish(null, new Error('识别组件无法启动，请检查离线资源后重试。'));
    };
    worker.onmessage = ({data}) => {
      if (data.progress) {
        runningGPU = data.gpu;
        onProgress(data.progress);
      } else if (data.retryWasm) {
        finish({retryWasm: true});
      } else if (data.error) {
        finish(null, new Error(data.error));
      } else {
        finish(data.result);
      }
    };
    // A stalled driver can also leave session.run() pending indefinitely.
    timer = setTimeout(() => {
      if (runningGPU) finish({retryWasm: true});
      else finish(null, new Error('本机识别超时，请重试或手动摆子。'));
    }, preferGPU ? 45000 : 90000);
    try {
      worker.postMessage({image, preferGPU}, [image.data.buffer]);
    } catch (error) {
      finish(null, error);
    }
  });
}

export async function recognize(file, {signal, preview, onProgress = () => {}} = {}) {
  if (signal?.aborted) throw abortError();
  pending?.abort();
  const job = pending = new AbortController();
  const cancel = () => job.abort();
  signal?.addEventListener('abort', cancel, {once: true});
  try {
    onProgress('正在读取图片…');
    await validatePhoto(file);
    for (;;) {
      if (job.signal.aborted) throw abortError();
      const image = await decode(file, job.signal, preview);
      if (job.signal.aborted) throw abortError();
      const result = await run(image, job.signal, onProgress);
      if (!result.retryWasm) return result;
      // Start a fresh, CPU-only runtime after any GPU initialization or run
      // failure. No decoded frame is retained while the models are running.
      dispose();
      preferGPU = false;
      onProgress('图形加速不可用，正在切换到 WASM…');
    }
  } finally {
    signal?.removeEventListener('abort', cancel);
    if (pending === job) pending = null;
  }
}

if (typeof window !== 'undefined') window.addEventListener('pagehide', () => {
  pending?.abort();
  dispose();
});
