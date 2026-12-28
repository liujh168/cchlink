// Always store intersections in image order. Only the view and FEN transform coordinates.
class BoardState {
  #history = [];
  #draft;
  #initialOrientation;

  constructor(result) {
    this.original = BoardState.#readCells(result);
    BoardState.#checkOrientation(result.orientation);
    this.#initialOrientation = result.orientation;
    this.#draft = { cells: this.original, orientation: result.orientation, reviewed: new Set() };
    this.flipped = false;
    this.other = null;
    this.differences = [];
  }

  static #readCells(result) {
    const symbols = result?.image_symbols;
    if (typeof symbols !== 'string' || !/^[KABNRCPkabnrcp.x]{90}$/.test(symbols)) {
      throw new Error('识别结果缺少有效的 90 个交点，请重新识别。');
    }
    return Object.freeze([...symbols]);
  }

  static #checkOrientation(value) {
    if (!['red_top', 'red_bottom', 'unknown'].includes(value)) {
      throw new Error('无效的原图朝向');
    }
  }

  static #checkIndex(i) {
    if (!Number.isInteger(i) || i < 0 || i >= 90) throw new RangeError('无效的交点位置');
  }

  get cells() { return this.#draft.cells; }
  get orientation() { return this.#draft.orientation; }
  get unknownCount() { return this.cells.filter(s => s === 'x').length; }
  get canUndo() { return this.#history.length > 0; }

  get dirty() {
    return this.orientation !== this.#initialOrientation ||
      this.cells.some((s, i) => s !== this.original[i]);
  }

  get fen() {
    if (this.orientation === 'unknown' || this.unknownCount) return '';
    const standard = this.orientation === 'red_top' ? [...this.cells].reverse() : this.cells;
    return standard.join('').match(/.{9}/g)
      .map(row => row.replace(/\.+/g, empty => String(empty.length)))
      .join('/');
  }

  viewIndex(i) {
    BoardState.#checkIndex(i);
    return this.flipped ? 89 - i : i;
  }

  imageIndex(i) {
    return this.viewIndex(i); // A half turn is its own inverse.
  }

  flip() {
    this.flipped = !this.flipped;
  }

  setComparison(result) {
    this.other = BoardState.#readCells(result);
    this.differences = this.original.flatMap((s, i) => s === this.other[i] ? [] : [i]);
  }

  isResolved(i) {
    return this.differences.includes(i) && this.#draft.reviewed.has(i);
  }

  // Snapshots exclude the model results and the view, so undo never resets either.
  #commit(changes) {
    this.#history.push(this.#draft);
    this.#draft = { ...this.#draft, ...changes };
    return true;
  }

  setOrientation(value) {
    BoardState.#checkOrientation(value);
    return value !== this.orientation && this.#commit({ orientation: value });
  }

  edit(i, symbol) {
    BoardState.#checkIndex(i);
    if (typeof symbol !== 'string' || !/^[KABNRCPkabnrcp.]$/.test(symbol)) {
      throw new Error('请选择棋子或清空交点');
    }
    if (this.cells[i] === symbol && (!this.differences.includes(i) || this.isResolved(i))) {
      return false;
    }
    const cells = [...this.cells];
    cells[i] = symbol;
    const reviewed = new Set(this.#draft.reviewed).add(i);
    return this.#commit({ cells: Object.freeze(cells), reviewed });
  }

  keep(i) {
    BoardState.#checkIndex(i);
    return this.differences.includes(i) && this.cells[i] !== 'x' && this.edit(i, this.cells[i]);
  }

  adopt(i) {
    BoardState.#checkIndex(i);
    return this.differences.includes(i) && this.other[i] !== 'x' && this.edit(i, this.other[i]);
  }

  undo() {
    if (!this.canUndo) return false;
    this.#draft = this.#history.pop();
    return true;
  }
}

if (typeof module !== 'undefined') module.exports = BoardState;
