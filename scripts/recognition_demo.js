'use strict';

const el = id => document.getElementById(id);
const models = {cchlink: '四模型融合', theone: '整盘 ONNX'};
const samples = [...document.querySelectorAll('[data-sample]')];
const names = {
  K:'红帅', A:'红仕', B:'红相', N:'红马', R:'红车', C:'红炮', P:'红兵',
  k:'黑将', a:'黑士', b:'黑象', n:'黑马', r:'黑车', c:'黑炮', p:'黑卒',
  '.':'空位', x:'待确认'
};
const glyphs = {N:'馬',R:'車',n:'馬',r:'車',c:'砲',x:'?'};
const otherModel = model => model === 'theone' ? 'cchlink' : 'theone';
const locationName = i => '第 ' + (Math.floor(i / 9) + 1) + ' 行第 ' + (i % 9 + 1) + ' 列';
const points = [];
let state, current, selected = 0, request, comparison, toastTimer, copiedTimer;
let zoomScale = 1;
const modalOpen = () => !!document.querySelector('dialog[open]');

function toast(message) {
  clearTimeout(toastTimer);
  el('toast').textContent = message;
  el('toast').hidden = false;
  toastTimer = setTimeout(() => { el('toast').hidden = true; }, 2600);
}

function showTab(tab) {
  el('workspace').dataset.tab = tab;
  for (const button of document.querySelectorAll('button[data-tab]')) {
    button.setAttribute('aria-pressed', button.dataset.tab === tab);
  }
}

function drawLines() {
  const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  let commands = '';
  for (let x = 150; x < 850; x += 100) commands += 'M' + x + ' 50v400m0 100v400';
  for (let y = 150; y < 950; y += 100) commands += 'M50 ' + y + 'h800';
  for (const row of [2, 3, 6, 7]) {
    const cols = row === 2 || row === 7 ? [1, 7] : [0, 2, 4, 6, 8];
    for (const col of cols) {
      for (const dx of [-1, 1]) {
        if (col + dx < 0 || col + dx > 8) continue;
        for (const dy of [-1, 1]) {
          const x = 50 + 100 * col + dx * 21;
          const y = 50 + 100 * row + dy * 8;
          commands += 'M' + x + ' ' + y + 'h' + (-13 * dx) + 'v' + (13 * dy);
        }
      }
    }
  }
  path.setAttribute('d', commands);
  el('lines').append(path);
}

function stone(s) {
  const piece = document.createElement('span');
  piece.className = 'stone' + (s !== s.toLowerCase() ? ' red' : '');
  piece.textContent = glyphs[s] || names[s].slice(1);
  return piece;
}

function setupBoard() {
  drawLines();
  for (let i = 0; i < 90; i++) {
    const point = document.createElement('button');
    point.className = 'point';
    point.tabIndex = i ? -1 : 0;
    point.onclick = () => editPoint(state.imageIndex(i));
    point.onfocus = () => {
      for (const p of points) p.tabIndex = p === point ? 0 : -1;
    };
    point.onkeydown = event => {
      const delta = {ArrowUp:-9, ArrowDown:9, ArrowLeft:-1, ArrowRight:1}[event.key];
      if (!delta) return;
      event.preventDefault();
      if ((delta === -1 && i % 9 === 0) || (delta === 1 && i % 9 === 8)) return;
      points[i + delta]?.focus();
    };
    el('points').append(point);
    points.push(point);
  }
  for (const symbol of 'KABNRCPkabnrcp') {
    const choice = document.createElement('button');
    choice.className = 'choice';
    choice.dataset.piece = symbol;
    choice.setAttribute('aria-label', names[symbol]);
    choice.title = names[symbol];
    choice.append(stone(symbol));
    choice.onclick = () => finishEdit(state.edit(selected, symbol));
    el('palette').append(choice);
  }
}

function drawPieces() {
  // Button indices are screen positions. Selection and all model data use image order.
  points.forEach((point, view) => {
    const i = state.imageIndex(view);
    const s = state.cells[i];
    const diff = state.differences.includes(i);
    const resolved = state.isResolved(i);
    const edited = s !== state.original[i];
    point.classList.toggle('unknown', s === 'x');
    point.classList.toggle('changed', edited);
    point.classList.toggle('diff', diff && !resolved);
    point.classList.toggle('resolved', resolved);
    const note = diff ? (resolved ? '，已核对' : '，模型有分歧') : edited ? '，已修改' : '';
    point.setAttribute('aria-label', locationName(view) + '，' + names[s] + note);
    point.dataset.index = i;
    if (point.dataset.symbol !== s) {
      point.dataset.symbol = s;
      point.replaceChildren();
      if (s !== '.') point.append(stone(s));
    }
  });
}

function fitFen() {
  if (CSS.supports('field-sizing', 'content')) return;
  const field = el('fen');
  field.style.height = 'auto';
  field.style.height = (field.scrollHeight + 2) + 'px';
}

function resetCopy() {
  clearTimeout(copiedTimer);
  el('copy').querySelector('span').textContent = '复制 FEN';
  el('copy').querySelector('use').setAttribute('href', '#i-copy');
}

function pending() {
  const unknown = state.cells.flatMap((s,i) => s === 'x' ? [i] : []);
  const differences = state.differences.filter(i => !state.isResolved(i));
  return unknown.length ? unknown : differences;
}

function updateReview() {
  const messages = [];
  const needsDirection = state.orientation === 'unknown';
  if (needsDirection) messages.push('请先设置原图红方在上还是在下');
  if (state.unknownCount) messages.push(state.unknownCount + ' 个问号待确认，请补子或清空');
  if (state.other) {
    const total = state.differences.length;
    const done = state.differences.filter(i => state.isResolved(i)).length;
    if (!total) messages.push('两模型的 90 个交点一致');
    else if (done === total) messages.push(total + ' 处分歧已全部核对');
    else messages.push('共 ' + total + ' 处分歧，已核对 ' + done + ' 处');
  }
  el('review').hidden = !messages.length;
  el('review').classList.toggle('attention', needsDirection || state.unknownCount > 0);
  el('reviewText').textContent = messages.join(' · ');
  el('nextPoint').hidden = !pending().length;
  el('nextPoint').textContent = state.unknownCount ? '核对问号' : '查看分歧';
  el('compare').querySelector('span').textContent = comparison ? '对照中…' : state.other ? '已对照' : '模型对照';
  el('compare').disabled = !!(state.other || comparison);
}

function render() {
  drawPieces();
  el('viewLabel').textContent = state.flipped ? '已翻转' : '原图视角';
  el('flip').querySelector('span').textContent = state.flipped ? '还原' : '翻转';
  el('flip').title = state.flipped ? '回到原图视角' : '翻转视角，不改变 FEN';
  el('undo').disabled = !state.canUndo;
  el('orientation').value = state.orientation;
  el('fen').value = state.fen;
  el('fen').placeholder = state.orientation === 'unknown' ? '请先确认原图红方位置' : '请先核对问号标记的交点';
  el('copy').disabled = !state.fen;
  resetCopy();
  fitFen();
  updateReview();
  const reds = state.cells.filter(s => /[A-Z]/.test(s)).length;
  const blacks = state.cells.filter(s => /[kabnrcp]/.test(s)).length;
  el('stats').textContent = (state.dirty ? '已修改　·　' : '') + '红方 ' + reds + ' 子　黑方 ' + blacks + ' 子';
}

function showCrop(i) {
  const image = el('rectified');
  const canvas = el('crop');
  const grid = current.grid;
  canvas.hidden = !grid || !image.naturalWidth;
  el('cropLabel').textContent = '原图 · ' + locationName(i);
  if (canvas.hidden) return;
  const x = grid.cols[i % 9], y = grid.rows[Math.floor(i / 9)];
  const size = 1.3 * Math.min((grid.cols[8] - grid.cols[0]) / 8, (grid.rows[9] - grid.rows[0]) / 9);
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(image, x - size/2, y - size/2, size, size, 0, 0, canvas.width, canvas.height);
}

function editPoint(i) {
  if (request) return;
  selected = i;
  const s = state.cells[i];
  el('editTitle').textContent = '当前 · ' + names[s];
  showCrop(i);
  el('suggestion').hidden = !state.differences.includes(i);
  if (!el('suggestion').hidden) {
    const other = state.other[i];
    el('predictions').textContent = models[current.backend] + '：' + names[state.original[i]] +
      '　' + models[otherModel(current.backend)] + '：' + names[other];
    el('keep').disabled = s === 'x';
    el('adopt').disabled = other === 'x' || s === other;
    el('adopt').textContent = other === 'x' ? '对方未识别' : '采纳' + names[other];
  }
  for (const choice of el('palette').children) {
    choice.setAttribute('aria-pressed', choice.dataset.piece === s);
  }
  el('remove').querySelector('span').textContent = s === 'x' ? '确认为空位' : '清空此格';
  el('remove').disabled = s === '.' && el('suggestion').hidden;
  el('editor').showModal();
}

function finishEdit(changed) {
  el('editor').close();
  if (changed) render();
}

function undo() {
  if (!request && state?.undo()) {
    render();
    if (!el('viewer').open) toast('已撤销上一步');
  }
}

function flip() {
  if (request || !state) return;
  state.flip();
  render();
  if (el('viewer').open) el('viewerTitle').textContent = el('viewLabel').textContent;
}

el('remove').onclick = () => finishEdit(state.edit(selected, '.'));
el('adopt').onclick = () => finishEdit(state.adopt(selected));
el('keep').onclick = () => finishEdit(state.keep(selected));
el('undo').onclick = undo;
el('flip').onclick = el('viewFlip').onclick = flip;
el('orientation').onchange = event => {
  if (state.setOrientation(event.target.value)) render();
};
el('nextPoint').onclick = () => {
  const remaining = pending();
  const next = remaining.find(i => i > selected) ?? remaining[0];
  if (next === undefined) return;
  showTab('result');
  points[state.viewIndex(next)].focus();
  editPoint(next);
};

async function recognize(file, backend, signal) {
  if (!file || !file.size || file.size > 20 * 1024 ** 2) throw new Error('请选择 20 MB 以内的图片');
  const response = await fetch('/recognize', {
    method:'POST', headers:{'X-Backend': backend}, body:file, signal
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '识别失败，请换一张清晰的棋盘图片');
  return data;
}

function showError(error) {
  el('notice').textContent = error instanceof TypeError ?
    '无法连接本机识别服务，请检查服务后重试。' : error.message;
  el('notice').hidden = false;
}

function loading(busy) {
  el('loading').hidden = !busy;
  el('workspace').setAttribute('aria-busy', busy);
  for (const target of document.querySelectorAll('.panel, .fen, .review')) target.inert = busy;
  el('backend').disabled = busy;
  if (busy) el('notice').hidden = true;
}

// Commit the new preview and the new board together. Failed requests leave edits intact.
async function loadImage(source, label, sample = null, backend = el('backend').value) {
  if (modalOpen()) return;
  if (state?.canUndo && !confirm('重新识别将清除当前修改和撤销记录。确定继续吗？')) {
    el('backend').value = current.backend;
    return;
  }
  request?.abort();
  if (comparison) {
    comparison.abort();
    comparison = null;
    updateReview();
  }
  const task = request = new AbortController();
  loading(true);
  try {
    const file = await source(task.signal);
    const result = await recognize(file, backend, task.signal);
    if (task !== request) return;
    const board = new BoardState(result);
    const url = URL.createObjectURL(file);
    if (current) URL.revokeObjectURL(current.url);
    current = {file, label, sample, backend, url, grid: result.grid};
    state = board;
    selected = -1;
    el('preview').src = url;
    el('preview').hidden = el('board').hidden = false;
    el('emptySource').hidden = el('emptyResult').hidden = true;
    el('original').src = result.original;
    el('rectified').src = result.rectified;
    el('status').textContent = models[backend] + ' · ' + result.status;
    document.querySelector('.local').textContent = result.device ?
      '本机 · ' + result.device + ' · ' + result.elapsed_ms + ' ms' : '本机识别';
    el('sourceName').textContent = label;
    el('sourceName').title = label;
    el('backend').value = backend;
    for (const button of samples) button.setAttribute('aria-pressed', button.dataset.sample === sample);
    for (const id of ['zoomBoard','zoomSource','openImage','steps','flip','orientation']) el(id).disabled = false;
    showTab('result');
    render();
  } catch (error) {
    if (task !== request) return;
    if (current) el('backend').value = current.backend;
    showError(error);
  } finally {
    if (task === request) {
      request = null;
      loading(false);
    }
  }
}

el('preview').onload = () => {
  const image = el('preview');
  el('fileInfo').textContent = image.naturalWidth + ' × ' + image.naturalHeight + ' px　·　可拖入新图';
};
el('preview').onerror = () => {
  el('fileInfo').textContent = '此格式不支持原图预览';
};
el('compare').onclick = async () => {
  if (!state || state.other || request || comparison) return;
  const task = comparison = new AbortController();
  updateReview();
  el('notice').hidden = true;
  try {
    const result = await recognize(current.file, otherModel(current.backend), task.signal);
    if (comparison !== task) return;
    state.setComparison(result);
    if (!el('editor').open) selected = -1;
  } catch (error) {
    if (task === comparison) showError(error);
  } finally {
    if (task === comparison) {
      comparison = null;
      render();
    }
  }
};

el('backend').onchange = event => {
  if (current) loadImage(() => current.file, current.label, current.sample, event.target.value);
  else sampleImage();
};
el('choose').onclick = () => el('file').click();
el('file').onchange = event => {
  const file = event.target.files[0];
  if (file) loadImage(() => file, file.name);
  event.target.value = '';
};
function sampleImage(button = samples[1]) {
  const id = button.dataset.sample;
  loadImage(async signal => {
    const response = await fetch('/sample/' + id, {signal});
    if (!response.ok) throw new Error('未找到示例图片');
    return response.blob();
  }, '示例 · ' + button.textContent, id);
}
for (const button of samples) button.onclick = () => sampleImage(button);
for (const button of document.querySelectorAll('button[data-tab]')) {
  button.onclick = () => showTab(button.dataset.tab);
}

function pastedFile(file) {
  loadImage(() => file, '粘贴的截图');
}
document.addEventListener('paste', event => {
  if (modalOpen()) return;
  const file = [...event.clipboardData.files].find(f => f.type.startsWith('image/'));
  if (file) {
    event.preventDefault();
    pastedFile(file);
  } else toast('剪贴板中没有图片');
});
el('paste').onclick = async () => {
  try {
    const items = await navigator.clipboard.read();
    for (const item of items) {
      const type = item.types.find(t => t.startsWith('image/'));
      if (type) return pastedFile(await item.getType(type));
    }
    toast('剪贴板中没有图片');
  } catch {
    toast('请按 Ctrl / ⌘ + V 粘贴截图，或选择图片');
  }
};

document.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  if (!modalOpen()) el('dragMask').hidden = false;
});
document.addEventListener('dragleave', event => {
  if (!event.relatedTarget) el('dragMask').hidden = true;
});
document.addEventListener('drop', event => {
  event.preventDefault();
  el('dragMask').hidden = true;
  if (modalOpen()) return;
  const file = [...event.dataTransfer.files].find(f => f.type.startsWith('image/'));
  if (!file) return toast('请拖入棋盘图片');
  loadImage(() => file, file.name);
});

el('copy').onclick = async () => {
  const value = state?.fen;
  if (!value) return;
  try {
    await navigator.clipboard.writeText(value);
    if (state.fen !== value) return;
    resetCopy();
    el('copy').querySelector('span').textContent = '已复制';
    el('copy').querySelector('use').setAttribute('href','#i-check');
    copiedTimer = setTimeout(resetCopy, 1900);
  } catch {
    el('fen').select();
    toast('已选中 FEN，请按 Ctrl / ⌘ + C 复制');
  }
};

// Zoom uses the live board so editing and rotating also work in the enlarged view.
function sizeViewer() {
  const viewport = el('zoomContent').parentElement;
  const boardMode = el('zoomImage').hidden;
  const target = boardMode ? el('board') : el('zoomImage');
  const ratio = boardMode ? 0.9 : el('preview').naturalWidth / el('preview').naturalHeight;
  target.style.width = Math.floor(Math.min(viewport.clientWidth, viewport.clientHeight * ratio) * zoomScale) + 'px';
  el('smaller').disabled = zoomScale <= 1;
  el('bigger').disabled = zoomScale >= 3;
}

function view(boardMode) {
  zoomScale = 1;
  el('viewFlip').hidden = !boardMode;
  el('zoomImage').hidden = boardMode;
  el('viewerTitle').textContent = boardMode ? el('viewLabel').textContent : '输入原图';
  if (boardMode) el('zoomContent').append(el('board'));
  else el('zoomImage').src = current.url;
  el('viewer').showModal();
  sizeViewer();
  el('zoomContent').parentElement.scrollTo(0,0);
}
el('viewer').onclose = () => {
  if (el('zoomImage').hidden) {
    el('board').style.removeProperty('width');
    el('boardFrame').append(el('board'));
  }
};
el('bigger').onclick = () => {zoomScale += 0.5; sizeViewer();};
el('smaller').onclick = () => {zoomScale -= 0.5; sizeViewer();};
el('fit').onclick = () => {zoomScale = 1; sizeViewer();};
el('zoomBoard').onclick = () => view(true);
el('zoomSource').onclick = el('openImage').onclick = () => view(false);
el('steps').onclick = () => el('details').showModal();
el('help').onclick = () => el('guide').showModal();
for (const button of document.querySelectorAll('[data-close]')) {
  button.onclick = () => button.closest('dialog').close();
}
for (const dialog of document.querySelectorAll('dialog')) {
  dialog.addEventListener('click', event => {
    const r = dialog.getBoundingClientRect();
    if (event.target === dialog && (event.clientX < r.left || event.clientX > r.right ||
        event.clientY < r.top || event.clientY > r.bottom)) dialog.close();
  });
}
document.addEventListener('keydown', event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z' &&
      !event.shiftKey && (!modalOpen() || (el('viewer').open && !el('editor').open))) {
    event.preventDefault();
    undo();
  }
});
window.addEventListener('resize', () => {
  fitFen();
  if (el('viewer').open) sizeViewer();
});
const initialBackend = location.hash.slice(1);
if (Object.hasOwn(models, initialBackend)) el('backend').value = initialBackend;
if (/Mac/.test(navigator.platform)) document.querySelector('kbd').textContent = '⌘ V';
setupBoard();
sampleImage();
