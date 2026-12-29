import * as ort from './runtime/ort.webgpu.min.mjs';
import {poseInput, locateCorners, rectify, layoutInput, decodeBoard, BoardGeometryError} from './vision.js';

// Run single-threaded in this dedicated worker even without cross-origin isolation.
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL('./runtime/', import.meta.url).href;
const models = ['4_v6-0301.onnx', 'nano_v3-0319.onnx'];
const sessions = [];

async function runModel(index, values, dims, gpu) {
  const url = new URL('./models/' + models[index], import.meta.url);
  // ORT intentionally assigns some shape operations to CPU on WebGPU.
  const options = {executionProviders: [gpu ? 'webgpu' : 'wasm'], logSeverityLevel: 3};
  const session = sessions[index] ??= await ort.InferenceSession.create(url.href, options);
  const input = new ort.Tensor('float32', values, dims);
  return session.run({input});
}

self.onmessage = async ({data: {image, preferGPU}}) => {
  const gpu = preferGPU && !!self.navigator.gpu;
  const device = gpu ? 'WebGPU' : 'WASM';
  const progress = message => self.postMessage({progress: message, gpu});
  const start = performance.now();
  try {
    progress(device + ' · 正在定位棋盘…');
    const pose = await runModel(0, poseInput(image), [1, 3, 256, 256], gpu);
    const corners = locateCorners(image, pose.simcc_x.data, pose.simcc_y.data);
    progress(device + ' · 正在识别棋子…');
    const {width, height} = image;
    const crop = rectify(image, corners);
    image = null;
    const layout = await runModel(1, layoutInput(crop), [1, 3, 315, 280], gpu);
    const result = decodeBoard(layout.output.data, corners);
    self.postMessage({result: {
      ...result, corners, width, height, device, elapsed_ms: Math.round(performance.now() - start)
    }});
  } catch (error) {
    if (error instanceof BoardGeometryError) {
      self.postMessage({error: error.message});
    } else if (gpu) {
      self.postMessage({retryWasm: true});
    } else {
      self.postMessage({error: '无法完成本机识别，请检查识别包或手动摆子。'});
    }
  }
};
