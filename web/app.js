import {recognize, validatePhoto} from './inference.js';
import {ensureModels, initOffline, MODEL_BYTES} from './offline.js';
import {checkBoard, linksFor, pieceName} from './handoff.js';

const $ = id => document.getElementById(id);
const glyph = {R:'車', N:'馬', r:'車', n:'馬', c:'砲', x:'?'};
const points = [];
const dialogOpen = () => !!document.querySelector('dialog[open]');
const opening = ['r.bakabnr','.........','.cn....c.','p.p.p.p.p','.........',
  '.........','P.P.P.P.P','.C..C....','.........','RNBAKABNR'].join('');
const blank = () => new BoardState({image_symbols: '.'.repeat(90), orientation:'red_bottom'});
let board = new BoardState({image_symbols:opening, orientation:'red_bottom'});
let turn = null, selected = 0, photo, task, toastTimer, installEvent;
let packReady = false, handPlaced = false;

function toast(message) {
  clearTimeout(toastTimer);
  $('toast').textContent = message;
  $('toast').hidden = false;
  toastTimer = setTimeout(() => $('toast').hidden = true, 2900);
}

function notice(message = '') {
  $('notice').textContent = message;
  $('notice').hidden = !message;
}

function stone(symbol) {
  const span = document.createElement('span');
  span.className = 'stone' + (/[A-Z]/.test(symbol) ? ' red' : '');
  span.textContent = glyph[symbol] || pieceName(symbol).slice(1);
  return span;
}

function drawGrid() {
  let d = '';
  for (let x = 150; x < 850; x += 100) d += 'M' + x + ' 50v400m0 100v400';
  for (let y = 150; y < 950; y += 100) d += 'M50 ' + y + 'h800';
  for (const row of [2,3,6,7]) {
    for (const col of row === 2 || row === 7 ? [1,7] : [0,2,4,6,8]) {
      for (const dx of [-1,1]) for (const dy of [-1,1]) {
        if (col + dx < 0 || col + dx > 8) continue;
        d += 'M' + (50 + col*100 + dx*21) + ' ' + (50 + row*100 + dy*8)
          + 'h' + (-dx*13) + 'v' + (dy*13);
      }
    }
  }
  $('lines').setAttribute('d', d);
}

function focusPoint(index) {
  for (const p of points) p.tabIndex = -1;
  points[index].tabIndex = 0;
  points[index].focus({preventScroll:true});
}

function setupEditor() {
  drawGrid();
  for (let i = 0; i < 90; i++) {
    const p = document.createElement('button');
    p.tabIndex = i ? -1 : 0;
    p.className = 'point';
    p.onclick = () => {
      if (task) return;
      selected = board.imageIndex(i);
      const symbol = board.cells[selected];
      $('editTitle').textContent = '第 ' + (Math.floor(i/9)+1) + ' 行 ' + (i%9+1) + ' 列 · ' + pieceName(symbol);
      $('clearPoint').disabled = symbol === '.';
      $('clearPoint').textContent = symbol === 'x' ? '确认为空位' : '清空此格';
      for (const b of $('palette').children) b.setAttribute('aria-pressed', b.dataset.piece === symbol);
      $('editor').showModal();
    };
    p.onkeydown = event => {
      const delta = {ArrowLeft:-1,ArrowRight:1,ArrowUp:-9,ArrowDown:9}[event.key];
      if (!delta) return;
      event.preventDefault();
      if (!points[i+delta] || (Math.abs(delta) === 1 && Math.floor((i+delta)/9) !== Math.floor(i/9))) return;
      focusPoint(i+delta);
    };
    points.push(p);
    $('points').append(p);
  }
  for (const symbol of 'KABNRCPkabnrcp') {
    const button = document.createElement('button');
    button.dataset.piece = symbol;
    button.setAttribute('aria-label', pieceName(symbol));
    button.append(stone(symbol));
    button.onclick = () => edit(symbol);
    $('palette').append(button);
  }
}

function edit(symbol) {
  board.edit(selected, symbol);
  $('editor').close();
  render();
  focusPoint(board.viewIndex(selected));
}

function route() {
  const error = checkBoard(board);
  const urls = linksFor(board, turn);
  $('warning').hidden = !error;
  $('warning').textContent = error;
  $('red').setAttribute('aria-pressed', turn === 'w');
  $('black').setAttribute('aria-pressed', turn === 'b');
  $('hint').textContent = !turn ? '请先选择轮到哪方走' : error ? '请先核对棋盘' :
    (turn === 'w' ? '红方走' : '黑方走') + ' · 只传递局面，不发送图片';
  for (const target of ['desk','book']) {
    const link = $(target);
    link.setAttribute('aria-disabled', !urls);
    if (urls) link.href = urls[target];
    else link.removeAttribute('href');
  }
}

function fitFen() {
  const area = $('fen');
  area.style.height = 'auto';
  area.style.height = area.scrollHeight + 2 + 'px';
}

function render() {
  points.forEach((p, i) => {
    const j = board.imageIndex(i);
    const s = board.cells[j];
    const changed = s !== board.original[j];
    p.classList.toggle('unknown', s === 'x');
    p.classList.toggle('changed', changed && !handPlaced);
    p.setAttribute('aria-label', '第 ' + (Math.floor(i/9)+1) + ' 行第 ' + (i%9+1) + ' 列，'
      + pieceName(s) + (changed ? '，已修改' : ''));
    if (p.dataset.symbol !== s) {
      p.dataset.symbol = s;
      p.replaceChildren();
      if (s !== '.') p.append(stone(s));
    }
  });
  $('modified').textContent = board.dirty ? '已修改' : '';
  $('flip').querySelector('span').textContent = board.flipped ? '还原' : '翻转';
  $('undo').disabled = !board.canUndo;
  $('orientation').value = board.orientation;
  const reds = board.cells.filter(s => /[A-Z]/.test(s)).length;
  const blacks = board.cells.filter(s => /[kabnrcp]/.test(s)).length;
  $('count').textContent = '红 ' + reds + ' 子　黑 ' + blacks + ' 子';
  $('fen').value = board.fen;
  $('copy').disabled = !board.fen;
  fitFen();
  route();
}

function resetBoard(next, title, description, manual) {
  board = next;
  handPlaced = manual;
  turn = null;
  $('boardTitle').textContent = title;
  $('info').textContent = description;
  render();
}

function undo() {
  if (!task && board.undo()) render();
}
$('undo').onclick = undo;
$('clearPoint').onclick = () => edit('.');
$('flip').onclick = () => {board.flip();render();};
$('orientation').onchange = e => {board.setOrientation(e.target.value);render();};
$('red').onclick = () => {turn = 'w';route();};
$('black').onclick = () => {turn = 'b';route();};
$('copy').onclick = async () => {
  if (!board.fen) return;
  try {
    await navigator.clipboard.writeText(board.fen);
    toast('已复制布局 FEN');
  } catch {
    $('fen').select();
    toast('已选中布局，请手动复制');
  }
};
document.addEventListener('keydown', event => {
  if (!dialogOpen() && (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z' && !event.shiftKey) {
    event.preventDefault();
    undo();
  }
});
window.addEventListener('resize', fitFen);

function confirmReset() {
  return !board.canUndo || confirm('继续会清除当前棋盘的修改和撤销记录。是否继续？');
}
function begin(phase) {
  notice();
  task = new AbortController();
  $('progressBox').hidden = false;
  $('progress').removeAttribute('value');
  $('phase').textContent = phase;
  $('viewer').inert = $('actions').inert = true;
  for (const id of ['drop','shoot','paste','sample','retry','manual','download']) $(id).disabled = true;
  return task.signal;
}

function finish() {
  task = null;
  $('progressBox').hidden = true;
  $('viewer').inert = $('actions').inert = false;
  for (const id of ['drop','shoot','paste','sample','retry','manual','download']) $(id).disabled = false;
}
$('cancel').onclick = () => task?.abort();

function manual() {
  if (task || !confirmReset()) return;
  notice();
  resetBoard(blank(), '手动摆子', '点击交点放置棋子', true);
}
$('manual').onclick = manual;

async function run(withImage) {
  if (task || (withImage && (!photo || !confirmReset()))) return;
  const signal = begin('正在检查识别包…');
  try {
    await ensureModels(({loaded,total}) => {
      if (signal.aborted) return;
      $('progress').value = loaded/total;
      $('phase').textContent = '下载识别包　' + (loaded/1e6).toFixed(1) + ' / ' + (total/1e6).toFixed(1) + ' MB';
    }, signal);
    if (signal.aborted) return;
    if (!withImage) return toast('识别包已就绪，可离线使用');
    $('progress').removeAttribute('value');
    const result = await recognize(photo.file, {
      signal, preview: $('thumbnail'), onProgress: message => { $('phase').textContent = message; }
    });
    if (signal.aborted) return;
    resetBoard(new BoardState(result),'识别棋盘',result.device + ' · ' + result.elapsed_ms + ' ms',false);
  } catch (error) {
    if (!signal.aborted) notice(error.message + (withImage ? ' 可重试或照图手动摆子。' : ''));
  } finally { finish(); }
}

function requestRecognition() {
  if (packReady) run(true);
  else $('packDialog').showModal();
}
$('retry').onclick = requestRecognition;
$('accept').onclick = () => { $('packDialog').close(); run(true); };
$('skip').onclick = () => { $('packDialog').close(); manual(); };
$('download').onclick = () => { $('offlineDialog').close(); run(false); };
$('viewImage').onclick = () => { $('photo').src = photo.url; $('photoDialog').showModal(); };

async function loadImage(source, label) {
  if (task || dialogOpen()) return;
  const signal = begin('正在读取图片…');
  let url;
  try {
    const file = await source();
    await validatePhoto(file);
    if (signal.aborted) return;
    const image = new Image();
    image.src = url = URL.createObjectURL(file);
    try { await image.decode(); }
    catch { throw new Error('浏览器无法打开这张图片，请换用 JPG 或 PNG。'); }
    if (signal.aborted || !confirmReset()) return;
    if (photo) URL.revokeObjectURL(photo.url);
    $('photo').removeAttribute('src');
    photo = {file, url};
    $('thumbnail').src = url;
    $('filename').textContent = label;
    $('sampleRow').hidden = true;
    $('preview').hidden = false;
    resetBoard(blank(),'手动摆子','点击交点放置棋子',true);
  } catch (error) {
    if (!signal.aborted) notice(error.message);
    return;
  } finally {
    if (url && url !== photo?.url) URL.revokeObjectURL(url);
    finish();
  }
  requestRecognition();
}
$('drop').onclick = () => $('file').click();
$('shoot').onclick = () => $('camera').click();
for (const id of ['file','camera']) $(id).onchange = e => {
  const file = e.target.files[0];
  if (file) loadImage(() => file, file.name);
  e.target.value = '';
};
$('sample').onclick = () => loadImage(async () => {
  const r = await fetch('./example.webp');
  if (!r.ok) throw new Error('示例图片未就绪');
  return r.blob();
}, '中炮对屏风马');
$('paste').onclick = async () => {
  try {
    for (const item of await navigator.clipboard.read()) {
      const type = item.types.find(t => t.startsWith('image/'));
      if (type) return loadImage(() => item.getType(type), '粘贴的截图');
    }
    toast('剪贴板中没有图片');
  } catch { toast('请按 Ctrl / ⌘ + V，或直接选择图片'); }
};
document.addEventListener('paste', e => {
  if (dialogOpen() || task) return;
  const file = [...e.clipboardData.files].find(f => f.type.startsWith('image/'));
  if (file) { e.preventDefault(); loadImage(() => file,'粘贴的截图'); }
});
document.addEventListener('dragover', e => {
  if (!e.dataTransfer.types.includes('Files')) return;
  e.preventDefault();
  if (!dialogOpen() && !task) $('drag').hidden = false;
});
document.addEventListener('dragleave', e => {if (!e.relatedTarget) $('drag').hidden = true;});
document.addEventListener('drop', e => {
  e.preventDefault();
  $('drag').hidden = true;
  const file = e.dataTransfer.files[0];
  if (file) loadImage(() => file,file.name);
});

for (const close of document.querySelectorAll('[data-close]')) close.onclick = () => close.closest('dialog').close();
$('expand').onclick = () => { $('bigBoard').append($('board')); $('boardDialog').showModal(); };
$('boardDialog').onclose = () => $('boardHolder').append($('board'));
$('offline').onclick = () => $('offlineDialog').showModal();
$('help').onclick = () => $('instructions').showModal();
window.addEventListener('beforeinstallprompt', event => {
  event.preventDefault();
  installEvent = event;
});
$('install').onclick = async () => {
  if (!installEvent) {
    $('instructions').showModal();
    $('instructions').scrollTop = $('instructions').scrollHeight;
    return;
  }
  const prompt = installEvent;
  installEvent = null;
  await prompt.prompt();
};
window.addEventListener('appinstalled', () => $('install').hidden = true);
$('install').hidden = matchMedia('(display-mode: standalone)').matches || !!navigator.standalone;

setupEditor();
render();
for (const el of document.querySelectorAll('.size')) el.textContent = (MODEL_BYTES/1e6).toFixed(1) + ' MB';
initOffline(({shellReady,modelsReady,updateAvailable}) => {
  packReady = modelsReady;
  const ready = shellReady && modelsReady;
  $('dot').classList.toggle('ready',ready);
  $('network').textContent = ready ? '可离线识别' : '离线管理';
  $('offlineState').textContent = ready ? '识别包已就绪，可离线识别。' :
    shellReady ? '已保存棋盘编辑工具，可以离线手动摆子。' : '离线资源尚未就绪。请联网下载，或手动摆子。';
  $('versionInfo').hidden = !updateAvailable;
  $('versionInfo').textContent = '新版本已就绪。请先复制当前布局，关闭所有识别窗口后重新打开应用。';
  $('download').hidden = ready;
});
