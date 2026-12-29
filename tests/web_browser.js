// For the Playwright CLI: run-code --filename=tests/web_browser.js
// Use a fresh testing session, pointed at a static build with service workers enabled.
async page => {
  const origin = new URL(page.url()).origin;
  const ctx = page.context();
  const issues = [];
  const errors = [];
  const network = req => {
    if (!['http:', 'https:'].includes(new URL(req.url()).protocol)) return;
    if (req.method() !== 'GET' || new URL(req.url()).origin !== origin)
      issues.push(req.method() + ' ' + req.url().split('?')[0]);
  };
  ctx.on('request', network);
  page.on('pageerror', e => errors.push(e.message));
  const el = id => page.locator('#' + id);
  const check = (cond, what) => { if (!cond) throw Error(what); };
  const sample = 'r1bakabnr/9/1cn4c1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C4/9/RNBAKABNR';
  async function recognizeExample() {
    await el('sample').click();
    await page.waitForFunction(() => document.querySelector('#packDialog').open ||
      document.querySelector('#boardTitle').textContent === '识别棋盘' ||
      !document.querySelector('#notice').hidden, undefined, {timeout:100000});
    if (await el('packDialog').isVisible()) await el('accept').click();
    await el('progressBox').waitFor({state:'hidden',timeout:180000});
    check(!(await el('notice').isVisible()), await el('notice').textContent());
    check(await el('boardTitle').textContent() === '识别棋盘','not recognized');
    check(await el('fen').inputValue() === sample, 'wrong example FEN');
    return el('info').innerText();
  }
  const checkSelection = async () => {
    for (const [side, turn] of [['black','b'],['red','w']]) {
      await el(side).click();
      for (const [id,path] of [['desk','/'],['book','/wenpu/']]) {
        const url = new URL(await el(id).getAttribute('href'));
        check(url.origin === 'https://jqxq.liujh168.com' && url.pathname === path,
          'bad target ' + id);
        check(new URLSearchParams(url.hash.slice(1)).get('fen') === sample + ' ' + turn + ' - - 0 1', 'bad FEN');
      }
    }
  };
  try {
    await page.reload();
    for (const [width,height] of [[320,680],[390,844],[768,1024],[1366,864]]) {
      await page.setViewportSize({width,height});
      check(await page.evaluate(() => document.body.scrollWidth <= innerWidth), 'overflow ' + width);
    }
    await checkSelection();
    const first = await recognizeExample();
    check(await el('desk').getAttribute('href') === null,'stale turn');
    check(await el('network').textContent() === '可离线识别','not offline ready');
    // Observe this page's copy operation without modifying the OS clipboard.
    await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', {
      configurable:true, value:{writeText:async text => { window.copiedFen = text; }},
    }));
    await el('copy').click();
    check(await page.evaluate(() => window.copiedFen) === sample, 'wrong clipboard value');
    await page.evaluate(() => {delete navigator.clipboard; delete window.copiedFen;});
    await checkSelection();
    await el('flip').click();
    check(await el('fen').inputValue() === sample,'flip changed FEN');
    await el('expand').click();
    await page.locator('#points button').first().click();
    await el('clearPoint').click();
    await page.locator('#boardDialog [data-close]').click();
    check(await el('fen').inputValue() !== sample,'edit missing');
    await el('undo').click();
    check(await el('fen').inputValue() === sample,'undo failed');
    await el('manual').click();
    check(await el('desk').getAttribute('href') === null,'empty desk');
    for (const [index,symbol] of [[4,'k'],[84,'K']]) {
      await page.locator('#points button').nth(index).click();
      await page.locator('#palette [data-piece="' + symbol + '"]').click();
    }
    await el('black').click();
    check(!!(await el('book').getAttribute('href')), 'manual export');
    await page.setViewportSize({width:390,height:844});
    await ctx.setOffline(true);
    await page.reload({waitUntil:'domcontentloaded'});
    await page.getByText('可离线识别',{exact:true}).waitFor({timeout:15000});
    const offline = await recognizeExample();
    await checkSelection();
    check(!errors.length,'page errors ' + errors.join(' / '));
    check(!issues.length,'network: ' + issues.join(' / '));
    return {origin,first,offline,errors,unexpectedRequests:issues};
  } finally {
    await ctx.setOffline(false);
    ctx.off('request', network);
  }
}
