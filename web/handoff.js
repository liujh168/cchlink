// Keep exports compatible with both destinations. BoardState stores image order.
const base = 'https://jqxq.liujh168.com/';
const labels = {K:'帅',A:'仕',B:'相',N:'马',R:'车',C:'炮',P:'兵',
  k:'将',a:'士',b:'象',n:'马',r:'车',c:'炮',p:'卒'};

export function pieceName(s) {
  if (s === '.') return '空位';
  if (s === 'x') return '待确认';
  return (s === s.toLowerCase() ? '黑' : '红') + labels[s];
}

export function checkBoard(board) {
  if (board.unknownCount) return '还有 ' + board.unknownCount + ' 处待确认，点问号补子或清空';
  if (board.orientation === 'unknown') return '请先确认原图中红方的位置';
  const cells = [...board.cells];
  if (board.orientation === 'red_top') cells.reverse();
  const counts = {};
  for (const piece of cells) {
    if (piece === '.') continue;
    const max = /k/i.test(piece) ? 1 : /p/i.test(piece) ? 5 : 2;
    counts[piece] = (counts[piece] || 0) + 1;
    if (counts[piece] > max) return pieceName(piece) + '最多可摆 ' + max + ' 枚';
  }
  for (const king of ['K','k']) {
    const i = cells.indexOf(king);
    if (i < 0) return '请在棋盘上放置' + pieceName(king);
    if (i % 9 < 3 || i % 9 > 5 || (king === 'K' ? i < 63 : i >= 27))
      return '请核对红方位置和' + pieceName(king) + '的九宫位置';
  }
  return '';
}

export function linksFor(board, turn) {
  if (!['w','b'].includes(turn) || checkBoard(board)) return null;
  const fen = board.fen + ' ' + turn + ' - - 0 1';
  const fragment = '#' + new URLSearchParams({fen});
  return { desk: base + fragment, book: base + 'wenpu/' + fragment, fen };
}
