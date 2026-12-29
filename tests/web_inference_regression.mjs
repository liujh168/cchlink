// Run from the project root after building the PWA. No photos leave this machine.
// node tests/web_inference_regression.mjs dist/runtime .venv/Scripts/python.exe
import {spawn} from 'node:child_process';
import {readFile} from 'node:fs/promises';
import {createInterface} from 'node:readline';
import {resolve, sep} from 'node:path';
import {pathToFileURL} from 'node:url';
import {once} from 'node:events';
import {poseInput, locateCorners, rectify, layoutInput, decodeBoard} from '../web/vision.js';
import {validatePhoto} from '../web/inference.js';
import BoardState from '../scripts/board_state.js';

const runtime = pathToFileURL(resolve(process.argv[2] || 'node_modules/onnxruntime-web/dist') + sep);
const ort = await import(new URL('ort.webgpu.min.mjs', runtime));
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = runtime.href;
const sessions = [];
for (const name of ['4_v6-0301.onnx', 'nano_v3-0319.onnx']) {
  const weights = await readFile('data/models/theone1006/' + name);
  sessions.push(await ort.InferenceSession.create(weights, {executionProviders: ['wasm']}));
}

// Use Pillow to give identical input pixels to both implementations. The Web
// side performs all geometry, normalization, both sessions and decoding in JS.
const decoder = String.raw`
import base64, csv, json
import numpy as np
from PIL import Image, ImageOps
from src.fen.rules import detect_orientation
from src.fen.fen_builder import EMPTY_IDX, FEN_TO_IDX
from src.recognition.theone import TheOne

native = TheOne(device='cpu')
for group in ('real_manifest', 'external_trial'):
    with open('evaluation/' + group + '.csv', encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            with Image.open(row['path']) as source:
                rgba = ImageOps.exif_transpose(source).convert('RGB').convert('RGBA')
            result = native.read(np.array(rgba)[:, :, :3].copy())
            inverted = result.corners[:2,1].sum() > result.corners[2:,1].sum()
            symbols = result.raw_symbols[::-1] if inverted else result.raw_symbols
            orientation = detect_orientation([FEN_TO_IDX.get(s, EMPTY_IDX) for s in symbols])
            print(json.dumps(dict(
                group=group, path=row['path'], expected=row['expected_fen'],
                width=rgba.width, height=rgba.height, native=result.fen or '',
                corners=result.corners.tolist(), symbols=symbols, orientation=orientation,
                rgba=base64.b64encode(rgba.tobytes()).decode('ascii'),
            )), flush=True)
`;
const proc = spawn(process.argv[3] || 'python', ['-B', '-c', decoder],
  {stdio: ['ignore', 'pipe', 'inherit']});
const exit = once(proc, 'close');
const groups = {};
for await (const line of createInterface({input: proc.stdout, crlfDelay: Infinity})) {
  const row = JSON.parse(line);
  const dims = await validatePhoto(new Blob([await readFile(row.path)]));
  if (dims.width * dims.height !== row.width * row.height) throw new Error('Wrong encoded image size');
  const image = {width: row.width, height: row.height, data: Buffer.from(row.rgba, 'base64')};
  const pose = await sessions[0].run({input: new ort.Tensor('float32', poseInput(image), [1, 3, 256, 256])});
  const corners = locateCorners(image, pose.simcc_x.data, pose.simcc_y.data);
  const input = new ort.Tensor('float32', layoutInput(rectify(image, corners)), [1, 3, 315, 280]);
  const {output} = await sessions[1].run({input});
  const board = decodeBoard(output.data, corners);
  const editor = new BoardState(board);
  // The Python model scores an empty board as an exact layout. Both editors
  // wait for an explicit side orientation before exporting that layout.
  if (board.orientation === 'unknown') {
    if (editor.fen !== '') throw new Error('Unconfirmed orientation exported a FEN');
    const inverted = corners[0][1] + corners[1][1] > corners[2][1] + corners[3][1];
    editor.setOrientation(inverted ? 'red_top' : 'red_bottom');
  }
  const {fen} = editor;
  const group = groups[row.group] ??= {total: 0, correct: 0, sameAsPython: 0, sameCorners: 0};
  group.total++;
  if (fen === row.expected) group.correct++;
  if (JSON.stringify(corners) === JSON.stringify(row.corners)) group.sameCorners++;
  else {
    console.error(row.path, 'Corner mismatch', corners, row.corners);
    process.exitCode = 1;
  }
  if (board.image_symbols === row.symbols && board.orientation === row.orientation && fen === row.native) {
    group.sameAsPython++;
  } else {
    console.error(row.path, board.orientation, fen, 'vs', row.orientation, row.native);
    process.exitCode = 1;
  }
}
const [code] = await exit;
for (const session of sessions) await session.release();
console.table(groups);
if (code !== 0 || groups.real_manifest?.total !== 25 || groups.external_trial?.total !== 13)
  throw new Error('Regression images incomplete');
