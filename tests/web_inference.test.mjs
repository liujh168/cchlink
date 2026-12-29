import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {validatePhoto} from '../web/inference.js';
import {
  BoardGeometryError, decodeBoard, detectOrientation, locateCorners, poseInput, rectify
} from '../web/vision.js';

function png(width, height) {
  const header = Buffer.alloc(24);
  header.set(Buffer.from('89504e470d0a1a0a0000000d49484452', 'hex'));
  header.writeUInt32BE(width, 16);
  header.writeUInt32BE(height, 20);
  return new Blob([header], {type: 'image/png'});
}

test('accept sizes from real photo headers, reject active content and forged types', async () => {
  const example = await readFile(new URL('../web/example.webp', import.meta.url));
  const {width, height} = await validatePhoto(new Blob([example], {type: 'image/webp'}));
  assert.ok(width > 0 && height > 0);
  await assert.rejects(validatePhoto(new Blob([example], {type: 'image/svg+xml'})));
  await assert.rejects(validatePhoto(new Blob(['<svg xmlns="http://www.w3.org/2000/svg"/>'], {type: 'image/png'})));
  await assert.rejects(validatePhoto(new Blob([])), /20 MB/);
  await assert.rejects(validatePhoto(png(20000, 20000)), /3200/);
  assert.deepEqual(await validatePhoto(png(8000, 4000)), {width: 8000, height: 4000});
});

test('skip JPEG thumbnail headers inside EXIF and bound the main dimensions', async () => {
  const thumbnail = Buffer.from('ffd8ffe1000c457869660000ffc00008ffc000080804b0032003', 'hex');
  const main = await validatePhoto(new Blob([thumbnail], {type: 'image/jpeg'}));
  assert.deepEqual(main, {width: 800, height: 1200});
  thumbnail.writeUInt16BE(50000, 21);
  await assert.rejects(validatePhoto(new Blob([thumbnail])), /3200/);
  thumbnail.writeUInt16BE(0, 4);
  await assert.rejects(validatePhoto(new Blob([thumbnail])), /有效/);
});

test('AVIF and HEIF spatial extents are checked before decoding', async () => {
  function box(tag, ...chunks) {
    const data = Buffer.concat([Buffer.alloc(4), Buffer.from(tag), ...chunks]);
    data.writeUInt32BE(data.length, 0);
    return data;
  }
  const dims = Buffer.alloc(12);
  dims.writeUInt32BE(1080, 4);
  dims.writeUInt32BE(1350, 8);
  function photo(brand) {
    const ftyp = box('ftyp', Buffer.from(brand), Buffer.alloc(4), Buffer.from('mif1'));
    const meta = box('meta', Buffer.alloc(4), box('iprp', box('ipco', box('ispe', dims))));
    return new Blob([ftyp, meta]);
  }
  for (const brand of ['avif', 'heic', 'mif1']) {
    assert.deepEqual(await validatePhoto(photo(brand)), {width: 1080, height: 1350});
  }
  await assert.rejects(validatePhoto(photo('mp42')));
  dims.writeUInt32BE(60000, 8);
  await assert.rejects(validatePhoto(photo('heic')), /3200/);
});

test('non-square training input uses (height / 2, width / 2) as the center', () => {
  const image = {width: 400, height: 500, data: new Uint8ClampedArray(400 * 500 * 4)};
  image.data[(200 * 400 + 250) * 4] = 255;
  const input = poseInput(image);
  assert.equal(input[128 * 256 + 128], Math.fround((255 - 123.675) / 58.395));
  const scores = new Float32Array(4 * 512);
  for (let i = 0; i < 4; ++i) scores[i * 512 + 256] = 1;
  const corners = locateCorners(image, scores, scores);
  assert.deepEqual(corners, Array.from({length: 4}, () => [250, 200]));
  assert.throws(() => rectify(image, corners), BoardGeometryError);
  assert.throws(() => rectify(image, [[0,0],[0,1],[1,0],[1,1]]), BoardGeometryError);
  scores[90] = NaN;
  assert.throws(() => locateCorners(image, scores, scores), /无效/);
});

test('decode in photo order, independently from whose pieces are at the bottom', () => {
  const symbols = '....k....' + '.'.repeat(72) + '....K...x';
  const scores = new Float32Array(90 * 16);
  for (let i = 0; i < 90; ++i) scores[i * 16 + '.xKABNRCPkabnrcp'.indexOf(symbols[i])] = 1;
  const points = [[50,50],[400,50],[400,450],[50,450]];
  assert.deepEqual(decodeBoard(scores, points), {image_symbols: symbols, orientation: 'red_bottom'});
  assert.deepEqual(decodeBoard(scores, points.reverse()), {
    image_symbols: [...symbols].reverse().join(''), orientation: 'red_top'
  });
  assert.equal(detectOrientation('x'.repeat(90)), 'unknown');
  assert.equal(detectOrientation('...a.b...' + '.'.repeat(81)), 'red_bottom');
});

// Exercise the actual client/worker protocol without requiring a display or GPU.
async function fakeBrowser(t, reply) {
  const originals = new Map();
  function substitute(key, value) {
    originals.set(key, globalThis[key]);
    globalThis[key] = value;
  }
  const events = new EventTarget();
  const workers = [];
  substitute('window', events);
  substitute('document', {
    createElement: () => ({getContext: () => ({
      drawImage() {},
      getImageData: () => ({data: new Uint8ClampedArray(4)}),
    })}),
  });
  substitute('createImageBitmap', async (file, options) => {
    assert.equal(options.imageOrientation, 'from-image');
    return {width: 3000, height: 4000, close() {}};
  });
  substitute('Worker', class {
    constructor() { workers.push(this); }
    postMessage({preferGPU, image}) {
      this.preferGPU = preferGPU;
      this.image = image;
      queueMicrotask(() => reply(this));
    }
    terminate() { this.stopped = true; }
  });
  t.after(() => {
    events.dispatchEvent(new Event('pagehide'));
    for (const [key, value] of originals) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  const {recognize} = await import('../web/inference.js?' + encodeURIComponent(t.name));
  return {workers, recognize};
}

test('a failed GPU worker is discarded and retried with WASM and EXIF-correct axes', async t => {
  const {workers, recognize} = await fakeBrowser(t, w => {
    w.onmessage({data: w.preferGPU ? {retryWasm: true} : {result: {device: 'WASM'}}});
  });
  const result = await recognize(png(4000, 3000));
  assert.equal(result.device, 'WASM');
  assert.deepEqual(workers.map(w => w.preferGPU), [true, false]);
  assert.equal(workers[0].stopped, true);
  assert.ok(workers[1].image.height > workers[1].image.width);
  assert.ok(workers[1].image.height <= 2560);
});

test('reuse the EXIF-correct preview at its natural resolution and retain it on error', async t => {
  const {workers, recognize} = await fakeBrowser(t, w => {
    w.onmessage({data: {error: '无法定位棋盘四角'}});
  });
  const preview = {complete: true, currentSrc: 'blob:test', naturalWidth: 675, naturalHeight: 930,
    width: 50, height: 50};
  await assert.rejects(recognize(png(930, 675), {preview}), /无法定位/);
  assert.equal(workers[0].image.width, 675);
  assert.equal(workers[0].image.height, 930);
  assert.equal(workers[0].stopped, true);
  assert.equal(preview.currentSrc, 'blob:test');
});

test('a driver crash during GPU execution retries exactly once, then surfaces WASM failure', async t => {
  const {workers, recognize} = await fakeBrowser(t, w => {
    w.onmessage({data: {gpu: w.preferGPU, progress: '识别中'}});
    w.onerror();
  });
  await assert.rejects(recognize(png(3000, 4000)), /识别组件/);
  assert.deepEqual(workers.map(w => w.preferGPU), [true, false]);
  assert.ok(workers.every(w => w.stopped));
});

test('cancellation releases the active worker before another picture can finish', async t => {
  const controller = new AbortController();
  const {workers, recognize} = await fakeBrowser(t, () => controller.abort());
  const run = () => recognize(png(3000, 4000), {signal: controller.signal});
  await assert.rejects(run(), {name: 'AbortError'});
  await assert.rejects(run(), {name: 'AbortError'});
  assert.equal(workers.length, 1);
  assert.equal(workers[0].stopped, true);
});
