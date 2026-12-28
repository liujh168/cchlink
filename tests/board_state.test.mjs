// Run with node --test tests/board_state.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import BoardState from '../scripts/board_state.js';

// real_022_screen_midgame_red_top.png: the red rook is at the top right of the image.
const image = [
  '..BAKAB.R', '.........', '..N.C....', 'P.P.NrP.P', '.R.......',
  '..p.C.p..', 'p......cp', '.cn.b.n..', '....a....', '.rbak....',
].join('');
const fen = '4kabr1/4a4/2n1b1nc1/pc6p/2p1C1p2/7R1/P1PrN1P1P/4C1N2/9/R1BAKAB2';
const blank = '.'.repeat(90);
const result = (image_symbols = image, orientation = 'red_top') => ({ image_symbols, orientation });

test('the same position from both sides exports the same standard FEN', () => {
  for (const photo of [result(), result([...image].reverse().join(''), 'red_bottom')]) {
    const board = new BoardState(photo);
    assert.equal(board.cells.join(''), photo.image_symbols);
    assert.equal(board.fen, fen);
    board.flip();
    assert.equal(board.fen, fen);
    assert.equal(board.canUndo, false);
    assert.equal(board.dirty, false);
    for (let i = 0; i < 90; i++) {
      assert.equal(board.viewIndex(i), 89 - i);
      assert.equal(board.imageIndex(board.viewIndex(i)), i);
    }
  }
});

test('editing the rotated view, clearing and undoing use image coordinates', () => {
  const board = new BoardState(result());
  board.flip();
  assert.equal(board.imageIndex(81), 8);
  board.edit(board.imageIndex(81), 'N');
  assert.equal(board.fen, fen.replace('/R1', '/N1'));
  board.flip();
  board.edit(8, '.');
  assert.equal(board.fen, fen.replace('/R1', '/2'));
  board.edit(0, 'r');
  assert.ok(board.fen.endsWith('/2BAKAB1r'));
  assert.equal(board.dirty, true);
  board.undo();
  board.undo();
  assert.equal(board.cells[8], 'N');
  board.undo();
  assert.equal(board.fen, fen);
  assert.equal(board.dirty, false);
  assert.equal(board.undo(), false);
});

test('both orientation and every unknown cell must be resolved before export', () => {
  const board = new BoardState(result('x'.repeat(2) + blank.slice(2), 'unknown'));
  board.setComparison(result('xR' + blank.slice(2)));
  assert.equal(board.unknownCount, 2);
  assert.equal(board.keep(1), false);
  assert.equal(board.adopt(1), true);
  assert.equal(board.fen, '');
  board.edit(0, '.');
  assert.equal(board.unknownCount, 0);
  assert.equal(board.fen, '');
  board.setOrientation('red_top');
  assert.equal(board.fen, '9/9/9/9/9/9/9/9/9/7R1');
  board.setOrientation('red_bottom');
  assert.equal(board.fen, '1R7/9/9/9/9/9/9/9/9/9');
  assert.equal(board.cells[1], 'R');
  board.undo();
  assert.equal(board.orientation, 'red_top');
  board.undo();
  assert.equal(board.fen, '');
  board.undo();
  board.setOrientation('red_top');
  assert.equal(board.unknownCount, 1);
  assert.equal(board.fen, '');
});

test('comparison preserves edits, compares originals, and only adopts the targeted cell', () => {
  const board = new BoardState(result('RPNC' + blank.slice(4)));
  board.edit(0, 'B');
  board.edit(3, 'A');
  const edited = board.fen;
  board.setComparison(result('B.xC' + blank.slice(4), 'red_bottom'));
  assert.equal(board.fen, edited);
  assert.deepEqual(board.differences, [0, 1, 2]);
  assert.equal(board.isResolved(0), true);
  assert.equal(board.adopt(2), false);
  board.adopt(1);
  assert.equal(board.cells.slice(0, 4).join(''), 'B.NA');
  assert.equal(board.isResolved(1), true);
  board.flip();
  board.undo();
  assert.equal(board.fen, edited);
  assert.equal(board.isResolved(1), false);
  assert.equal(board.flipped, true);
  board.undo();
  board.undo();
  assert.equal(board.isResolved(0), false);
  assert.equal(board.canUndo, false);
  assert.deepEqual(board.differences, [0, 1, 2]);
});

test('keeping or reselecting a piece confirms a difference without changing the FEN', () => {
  const board = new BoardState(result());
  board.setComparison(result(image));
  assert.deepEqual(board.differences, []);
  board.setComparison(result(image.replace('R', 'N')));
  assert.equal(board.keep(8), true);
  assert.equal(board.keep(8), false);
  assert.equal(board.dirty, false);
  assert.equal(board.fen, fen);
  board.undo();
  assert.equal(board.isResolved(8), false);
  assert.equal(board.edit(8, 'R'), true);
  assert.equal(board.isResolved(8), true);
  board.adopt(8);
  assert.equal(board.cells[8], 'N');
  board.undo();
  assert.equal(board.isResolved(8), true);
  assert.equal(board.cells[8], 'R');
});

test('bad input cannot overwrite a valid draft or comparison', () => {
  assert.throws(() => new BoardState(result('')));
  assert.throws(() => new BoardState(result('z'.repeat(90))));
  const board = new BoardState(result());
  board.setComparison(result(image));
  assert.throws(() => board.setComparison(result('bad')));
  assert.throws(() => board.edit(90, '.'));
  assert.throws(() => board.edit(2, 'x'));
  assert.throws(() => board.setOrientation('red_left'));
  assert.equal(board.other.join(''), image);
  assert.equal(board.fen, fen);
  assert.equal(board.canUndo, false);
});
