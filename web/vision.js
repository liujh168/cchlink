// Pixel transforms for the two ONNX models in src/recognition/theone.py.
// Input coordinates always refer to the EXIF-oriented photo.
const LABELS = '.xKABNRCPkabnrcp';
const MEAN = [123.675, 116.28, 103.53];
const STD = [58.395, 57.12, 57.375];
const ADVISORS = new Set([3, 5, 13, 21, 23]);
const ELEPHANTS = new Set([2, 6, 18, 22, 26, 38, 42]);

export class BoardGeometryError extends Error {}

function orientationScore(symbols) {
  let score = 0, reds = 0, blacks = 0, redRows = 0, blackRows = 0;
  for (let i = 0; i < 90; ++i) {
    const piece = symbols[i];
    if (piece === '.' || piece === 'x') continue;
    const row = Math.floor(i / 9);
    const red = piece === piece.toUpperCase();
    if (red) {
      reds++;
      redRows += row;
    } else {
      blacks++;
      blackRows += row;
    }
    // For either color, test palace/advisor/elephant positions relative to its own side.
    const home = red ? 89 - i : i;
    switch (piece.toLowerCase()) {
      case 'k': score += home < 27 && home % 9 >= 3 && home % 9 <= 5 ? 6 : -6; break;
      case 'a': score += ADVISORS.has(home) ? 2 : -1; break;
      case 'b': score += ELEPHANTS.has(home) ? 2 : -1; break;
    }
  }
  if (reds && blacks) score += redRows / reds > blackRows / blacks ? 3 : -3;
  return score;
}

export function detectOrientation(symbols) {
  const margin = orientationScore(symbols) - orientationScore([...symbols].reverse());
  return Math.abs(margin) < 2 ? 'unknown' : margin > 0 ? 'red_bottom' : 'red_top';
}

function argmax(scores, start, length) {
  let best = 0;
  for (let i = 0; i < length; i++) {
    if (!Number.isFinite(scores[start + i])) throw new Error('模型输出无效，请重试。');
    if (scores[start + i] > scores[start + best]) best = i;
  }
  return best;
}

// OpenCV's warpAffine and warpPerspective use a 1/32 pixel interpolation table.
// Coordinates outside the source are padded with black, including partial edge pixels.
function sample(image, x32, y32, rgb, dest) {
  const {width, height, data} = image;
  if (!(x32 > -32 && y32 > -32 && x32 < width * 32 && y32 < height * 32)) return;
  const x = x32 >> 5, y = y32 >> 5;
  const dx = x32 & 31, dy = y32 & 31;
  const a = (32 - dx) * (32 - dy), b = dx * (32 - dy);
  const c = (32 - dx) * dy, d = dx * dy;
  const stride = width * 4;
  const offset = y * stride + x * 4;
  for (let k = 0; k < 3; ++k) {
    const p = offset + k;
    const sum = (x >= 0 && y >= 0 ? data[p] * a : 0) +
      (x + 1 < width && y >= 0 ? data[p + 4] * b : 0) +
      (x >= 0 && y + 1 < height ? data[p + stride] * c : 0) +
      (x + 1 < width && y + 1 < height ? data[p + stride + 4] * d : 0);
    rgb[dest + k] = (sum + 512) >> 10;
  }
}

function normalize(rgb) {
  const area = rgb.length / 3;
  const input = new Float32Array(rgb.length);
  for (let c = 0; c < 3; ++c) {
    for (let p = 0; p < area; ++p) input[c * area + p] = (rgb[p * 3 + c] - MEAN[c]) / STD[c];
  }
  return input;
}

export function poseInput(image) {
  // The training code uses (height/2, width/2), including for non-square photos.
  const {width, height} = image;
  const step = 32 * 1.25 * Math.max(width, height) / 256;
  const rgb = new Uint8Array(256 * 256 * 3);
  for (let y = 0; y < 256; ++y) {
    const sy = Math.round((y - 128) * step + width * 16);
    for (let x = 0; x < 256; ++x) {
      const sx = Math.round((x - 128) * step + height * 16);
      sample(image, sx, sy, rgb, 3 * (256 * y + x));
    }
  }
  return normalize(rgb);
}

export function locateCorners({width, height}, x, y) {
  const step = 1.25 * Math.max(width, height) / 256;
  const coordinate = (scores, i, center) =>
    Math.fround((argmax(scores, i * 512, 512) / 2 - 128) * step + center);
  return [0, 1, 3, 2].map(i => [coordinate(x, i, height / 2), coordinate(y, i, width / 2)]);
}

// Inverse homography from a unit square to the four clockwise model corners.
function projection(points) {
  let area2 = 0, sign = 0;
  for (let i = 0; i < 4; ++i) {
    const [x, y] = points[i], [u, v] = points[(i + 1) % 4], [s, t] = points[(i + 2) % 4];
    const cross = (u - x) * (t - v) - (v - y) * (s - u);
    if (!cross || (sign && Math.sign(cross) !== sign)) return null;
    sign = Math.sign(cross);
    area2 += x * v - y * u;
  }
  if (Math.abs(area2) < 8) return null;
  const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = points;
  const dx = x0 - x1 + x2 - x3, dy = y0 - y1 + y2 - y3;
  const det = (x1 - x2) * (y3 - y2) - (x3 - x2) * (y1 - y2);
  const g = (dx * (y3 - y2) - dy * (x3 - x2)) / det;
  const h = (dy * (x1 - x2) - dx * (y1 - y2)) / det;
  return [x1 - x0 + g * x1, x3 - x0 + h * x3, x0,
          y1 - y0 + g * y1, y3 - y0 + h * y3, y0, g, h];
}

function roundEven(n) {
  const floor = Math.floor(n);
  return n - floor === 0.5 ? floor + (floor & 1) : Math.round(n);
}

// Only sample the 400x450 center crop of the 450x500 perspective-corrected board.
// Destination corners before the 25 px crop are (50, 50) ... (400, 450).
export function rectify(image, corners) {
  const matrix = projection(corners);
  if (!matrix) throw new BoardGeometryError('无法定位棋盘四角，请裁去多余背景或手动摆子。');
  const [a, b, c, d, e, f, g, h] = matrix;
  const crop = new Uint8Array(400 * 450 * 3);
  for (let y = 0; y < 450; ++y) {
    const v = (y - 25) / 400;
    for (let x = 0; x < 400; ++x) {
      const u = (x - 25) / 350;
      const scale = 32 / (g * u + h * v + 1);
      const sx = roundEven((a * u + b * v + c) * scale);
      const sy = roundEven((d * u + e * v + f) * scale);
      sample(image, sx, sy, crop, (400 * y + x) * 3);
    }
  }
  return crop;
}

// Both axes shrink by 7/10. Match cv2.resize's 11-bit linear weights and
// intermediate rounding for 8-bit color images, before converting to float.
const coords = Array.from({length: 315}, (_, i) => {
  const source = Math.fround((i + 0.5) * 10 / 7 - 0.5);
  const index = Math.floor(source);
  const weight = roundEven((source - index) * 2048);
  return [index, 2048 - weight, weight];
});

export function layoutInput(crop) {
  const rgb = new Uint8Array(280 * 315 * 3);
  const stride = 400 * 3;
  let output = 0;
  for (let y = 0; y < 315; ++y) {
    const [row, top, bottom] = coords[y];
    for (let x = 0; x < 280; ++x) {
      const [column, left, right] = coords[x];
      const base = row * stride + column * 3;
      for (let k = 0; k < 3; ++k) {
        const p = base + k, q = p + stride;
        const a = (crop[p] * left + crop[p + 3] * right) >> 4;
        const b = (crop[q] * left + crop[q + 3] * right) >> 4;
        rgb[output++] = (((a * top) >> 16) + ((b * bottom) >> 16) + 2) >> 2;
      }
    }
  }
  return normalize(rgb);
}

export function decodeBoard(scores, corners) {
  let raw = '';
  for (let i = 0; i < 90; ++i) raw += LABELS[argmax(scores, i * 16, 16)];
  // The model's first edge may be at the bottom of the image. The editor
  // always expects image order, regardless of where the red side is.
  const inverted = corners[0][1] + corners[1][1] > corners[2][1] + corners[3][1];
  const symbols = inverted ? [...raw].reverse().join('') : raw;
  return {image_symbols: symbols, orientation: detectOrientation(symbols)};
}
