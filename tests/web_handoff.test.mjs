import assert from 'node:assert/strict';
import test from 'node:test';
import BoardState from '../scripts/board_state.js';
import {checkBoard, linksFor, pieceName} from '../web/handoff.js';

const layout = '4k4/9/9/9/4P4/9/9/9/9/1R2K4';
const cells = '....k....' + '.'.repeat(27) + '....P....' + '.'.repeat(36) + '.R..K....';
const opening = [
  'rnbakabnr', '.........', '.c.....c.', 'p.p.p.p.p', '.........',
  '.........', 'P.P.P.P.P', '.C.....C.', '.........', 'RNBAKABNR',
].join('');

function position(image_symbols = cells, orientation = 'red_bottom') {
  return new BoardState({image_symbols, orientation});
}

function blocked(board, message) {
  assert.match(checkBoard(board), message);
  for (const turn of ['w', 'b']) assert.equal(linksFor(board, turn), null);
}

for (const orientation of ['red_bottom', 'red_top']) {
  test('pass the chosen turn and oriented position to both apps: ' + orientation, () => {
    const image = orientation === 'red_bottom' ? cells : [...cells].reverse().join('');
    const board = position(image, orientation);
    for (const turn of ['w', 'b']) {
      const links = linksFor(board, turn);
      const expected = layout + ' ' + turn + ' - - 0 1';
      assert.equal(links.fen, expected);
      for (const [target, path] of [['desk', '/'], ['book', '/wenpu/']]) {
        const url = new URL(links[target]);
        assert.equal(url.origin, 'https://jqxq.liujh168.com');
        assert.equal(url.pathname, path);
        assert.equal(url.search, '');
        assert.ok(url.hash.startsWith('#fen='));
        // Both destinations use URLSearchParams and decode exactly once.
        assert.deepEqual([...new URLSearchParams(url.hash.slice(1))], [['fen', expected]]);
      }
      board.flip();
      assert.deepEqual(linksFor(board, turn), links);
      assert.equal(board.fen, layout);
      assert.equal(board.cells.join(''), image);
    }
  });
}

test('no implicit turn even for the starting position, but the layout can be copied', () => {
  const board = position(opening);
  assert.equal(checkBoard(board), '');
  for (const turn of [undefined, null, '', 'r', 'black', 'w&fen=other']) {
    assert.equal(linksFor(board, turn), null);
  }
  assert.equal(board.fen, 'rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR');
});

test('an empty manual board, missing kings and both palace boundaries block links', () => {
  blocked(position('.'.repeat(90)), /红帅/);
  for (const [king, name, outside] of [['K', /红帅/, [58, 83, 87]], ['k', /黑将/, [31, 2, 6]]]) {
    const board = position(cells.replace(king, '.'));
    blocked(board, name);
    for (const index of outside) {
      board.edit(index, king);
      blocked(board, /九宫/);
      board.undo();
    }
  }
  blocked(position(cells, 'red_top'), /九宫/);
});

test('excess pieces are rejected by color and kind, undo restores both links', () => {
  const board = position(opening);
  for (const symbol of 'KABNRCPkabnrcp') {
    board.edit(9, symbol);
    assert.ok(checkBoard(board).includes(pieceName(symbol)));
    blocked(board, /最多/);
    board.undo();
    assert.ok(linksFor(board, 'w')?.desk);
    assert.ok(linksFor(board, 'b')?.book);
  }
});

test('unresolved cells and orientation block export, edits and undo recompute the FEN', () => {
  const board = position('xx' + cells.slice(2), 'unknown');
  blocked(board, /2 处待确认/);
  board.edit(0, '.');
  blocked(board, /1 处待确认/);
  board.edit(1, '.');
  blocked(board, /红方的位置/);
  board.setOrientation('red_bottom');
  assert.equal(linksFor(board, 'b').fen, layout + ' b - - 0 1');
  board.edit(82, 'N');
  assert.equal(linksFor(board, 'b').fen, layout.replace('R', 'N') + ' b - - 0 1');
  board.undo();
  assert.equal(linksFor(board, 'b').fen, layout + ' b - - 0 1');
  board.undo();
  blocked(board, /红方的位置/);
});
