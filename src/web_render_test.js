// Behavioral test for image and SVG rendering in the chat page.
// The Zig test injects this script after the page script and reads the result
// from document.title ('GX_RENDER_PASS' or 'GX_RENDER_FAIL ...').
(function(){
  'use strict';
  const failures = [];
  function check(cond, msg){ if (!cond) failures.push(msg); }
  function render(md){ const el = document.createElement('div'); renderMarkdown(el, md); return el; }
  function fence(lang, body){ return '```' + lang + '\n' + body + '\n```'; }
  const closeScript = '</scr' + 'ipt>';

  // ---- Good Markdown images: placeholder first, image only after click ----
  // Use a local closed port for clicked URLs so the test makes no outside request.
  const IMG = 'https://127.0.0.1:9/pic.png';
  const cImg = render('Before ![logo](' + IMG + ') after');
  const ph = cImg.querySelector('button.chat-image-placeholder');
  check(cImg.querySelectorAll('img').length === 0, 'image: img created before click');
  check(cImg.querySelectorAll('a').length === 0, 'image: link created before click');
  check(!!ph, 'image: no placeholder button');
  if (ph) {
    check(ph.type === 'button', 'image: placeholder is not type=button');
    check(ph.textContent.includes(IMG), 'image: placeholder does not show the URL: ' + ph.textContent);
    check(ph.textContent.includes('logo'), 'image: placeholder does not show the alt text: ' + ph.textContent);
    check(ph.textContent.includes('Load image'), 'image: placeholder label missing: ' + ph.textContent);
    check(!ph.hasAttribute('src') && !ph.hasAttribute('srcset') && !ph.hasAttribute('onclick'), 'image: placeholder has unexpected attributes');
  }
  check(cImg.textContent.includes('Before') && cImg.textContent.includes('after'), 'image: surrounding text lost');
  check(cImg.textContent.includes('![') === false, 'image: Markdown source left as text');

  if (ph) ph.click();
  const img = cImg.querySelector('img.chat-image');
  const link = cImg.querySelector('a.chat-image-link');
  check(cImg.querySelectorAll('img').length === 1, 'image: click did not load one img, got ' + cImg.querySelectorAll('img').length);
  check(!!img, 'image: no img element after click');
  check(!!link, 'image: no link element after click');
  check(cImg.querySelectorAll('.chat-image-placeholder').length === 0, 'image: placeholder stayed after click');
  if (img) {
    check(img.getAttribute('src') === IMG, 'image: wrong src');
    check(img.alt === 'logo', 'image: wrong alt');
    check(img.referrerPolicy === 'no-referrer', 'image: wrong referrerPolicy');
    const attrNames = [...img.attributes].map(a => a.name.toLowerCase());
    check(attrNames.every(n => ['src', 'alt', 'class', 'decoding', 'referrerpolicy'].includes(n)),
      'image: unexpected attributes: ' + attrNames.join(','));
  }
  if (link) {
    check(link.getAttribute('href') === IMG, 'image: wrong link href');
    check(link.target === '_blank', 'image: wrong link target');
    check(link.rel === 'noopener noreferrer', 'image: wrong link rel');
    check(link.contains(img), 'image: link does not wrap the img');
  }
  check(cImg.textContent.includes('Before') && cImg.textContent.includes('after'), 'image: surrounding text lost after click');

  const qUrl = 'https://127.0.0.1:9/a.png?size=2&v=3';
  const cQuery = render('![pic](' + qUrl + ')');
  check(cQuery.querySelectorAll('img').length === 0, 'image: query URL loaded before click');
  const qPh = cQuery.querySelector('button.chat-image-placeholder');
  check(!!qPh && qPh.textContent.includes(qUrl), 'image: https URL with query was blocked or hidden');
  if (qPh) qPh.click();
  check(cQuery.querySelectorAll('img.chat-image').length === 1, 'image: query URL did not load after click');

  const cList = render('- ![icon](https://127.0.0.1:9/icon.png) item');
  check(cList.querySelectorAll('img').length === 0, 'image: list item image loaded before click');
  const listPh = cList.querySelector('li button.chat-image-placeholder');
  check(!!listPh && listPh.textContent.includes('https://127.0.0.1:9/icon.png'), 'image: list item placeholder missing or wrong');
  if (listPh) listPh.click();
  check(!!cList.querySelector('li img.chat-image'), 'image: list item image not rendered after click');

  const cTwo = render('![a](https://127.0.0.1:9/a.png) and ![b](https://127.0.0.1:9/b.png)');
  const phs = cTwo.querySelectorAll('button.chat-image-placeholder');
  check(phs.length === 2, 'image: expected two placeholders, got ' + phs.length);
  check(cTwo.querySelectorAll('img').length === 0, 'image: two images loaded before click');
  if (phs.length === 2) {
    phs[0].click();
    check(cTwo.querySelectorAll('img').length === 1, 'image: first click should load one image');
    check(cTwo.querySelectorAll('button.chat-image-placeholder').length === 1, 'image: second placeholder should stay after first click');
    phs[1].click();
    check(cTwo.querySelectorAll('img').length === 2, 'image: second click should load the other image');
    check(cTwo.querySelectorAll('button.chat-image-placeholder').length === 0, 'image: placeholders left after both clicks');
  }

  // ---- Blocked image URLs ----
  const blocked = [
    'http://example.com/a.png',
    'javascript:alert(1)',
    'data:image/svg+xml;base64,AAAA',
    'https://user:pw@example.com/a.png',
    '/a.png',
    '//example.com/a.png',
    'ftp://example.com/a.png',
    'https://example.com/a.png "title"'
  ];
  for (const url of blocked) {
    const md = '![x](' + url + ')';
    const el = render(md);
    check(el.querySelectorAll('img').length === 0, 'blocked url made an image: ' + url);
    check(el.querySelectorAll('a').length === 0, 'blocked url made a link: ' + url);
    check(el.querySelectorAll('.chat-image-placeholder').length === 0, 'blocked url made a placeholder: ' + url);
    check(el.textContent === md, 'blocked url changed the text: ' + url);
  }
  const rawHtml = render('<img src="https://example.com/a.png" onerror="alert(1)"> and <a href="https://example.com">x</a>');
  check(rawHtml.querySelectorAll('img, a, .chat-image-placeholder').length === 0, 'raw HTML made elements');
  check(rawHtml.textContent.includes('<img') && rawHtml.textContent.includes('<a '), 'raw HTML text was changed');

  // ---- Good SVG: shapes, gradient, text, prefixed ids ----
  const goodSvg = '<svg viewBox="0 0 20 20" xmlns="http://www.w3.org/2000/svg">'
    + '<defs><linearGradient id="grad"><stop offset="0" stop-color="#f00"/><stop offset="1" stop-color="#00f"/></linearGradient></defs>'
    + '<rect id="box" x="1" y="1" width="18" height="18" fill="url(#grad)"/>'
    + '<text x="4" y="12" font-size="8">Hi</text></svg>';
  const cGood = render(fence('svg', goodSvg));
  const goodEl = cGood.querySelector('.svg-block .svg-body svg');
  check(!!goodEl, 'good svg: no svg element');
  if (goodEl) {
    check(goodEl.namespaceURI === 'http://www.w3.org/2000/svg', 'good svg: wrong namespace');
    check(/^gxsvg\d+-box$/.test(goodEl.querySelector('rect').id), 'good svg: rect id not prefixed');
    const fill = goodEl.querySelector('rect').getAttribute('fill') || '';
    check(/^url\(#gxsvg\d+-grad\)$/.test(fill), 'good svg: gradient reference not rewritten: ' + fill);
    check(goodEl.querySelectorAll('stop').length === 2, 'good svg: stops lost');
    check(goodEl.querySelector('text') && goodEl.querySelector('text').textContent === 'Hi', 'good svg: text lost');
  }
  const head = cGood.querySelector('.svg-block .code-head');
  check(!!head && head.textContent.includes('svg') && !!head.querySelector('button.code-copy'), 'good svg: header or copy button missing');

  const noNs = render(fence('svg', '<svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="8" fill="#0a0"/></svg>'));
  check(!!noNs.querySelector('.svg-block svg circle'), 'good svg: drawing without xmlns was rejected');

  // ---- Malicious SVG: strip scripts, handlers, styles, links, outside URLs ----
  const evilSvg = [
    '<svg viewBox="0 0 100 60" width="200" height="120" id="root" onload="window.__svg_pwned=1" xmlns="http://www.w3.org/2000/svg">',
    '<defs><linearGradient id="g"><stop offset="0" stop-color="#f00"/><stop offset="1" stop-color="#00f"/></linearGradient></defs>',
    '<scr' + 'ipt>window.__svg_pwned = 1;' + closeScript,
    '<style>rect{background:url(https://evil.example/x)}</style>',
    '<rect id="r" class="cls" width="100" height="60" fill="url(#g)" onclick="alert(1)" onmouseover="alert(2)" style="background:url(https://evil.example)"/>',
    '<rect id="ext" x="0" y="0" width="5" height="5" fill="url(https://evil.example/f.svg#a)" filter="url(https://evil.example/f.svg#f)"/>',
    '<a href="javascript:alert(1)" xlink:href="https://evil.example/x"><circle cx="50" cy="30" r="20" fill="#fff"/></a>',
    '<image href="https://evil.example/x.png" width="10" height="10"/>',
    '<use href="https://evil.example/x.svg#a"/>',
    '<foreignObject width="10" height="10"><div xmlns="http://www.w3.org/1999/xhtml">bad</div></foreignObject>',
    '<set attributeName="onload" to="alert(1)"/>',
    '<text x="10" y="52" font-size="12" onclick="alert(3)">Hi</text>',
    '</svg>'
  ].join('\n');
  const cEvil = render(fence('svg', evilSvg));
  const evilEl = cEvil.querySelector('.svg-block .svg-body svg');
  check(!!evilEl, 'svg strip: no svg element');
  check(cEvil.querySelectorAll('.code-block').length === 0, 'svg strip: valid SVG fell back to code');
  check(window.__svg_pwned === undefined, 'svg strip: script ran');
  if (evilEl) {
    check(evilEl.namespaceURI === 'http://www.w3.org/2000/svg', 'svg strip: wrong namespace');
    check(evilEl.getAttribute('viewBox') === '0 0 100 60', 'svg strip: viewBox lost');
    check(evilEl.getAttribute('width') === '200', 'svg strip: width lost');
    check(/^gxsvg\d+-root$/.test(evilEl.id), 'svg strip: root id not prefixed: ' + evilEl.id);

    const rect = [...evilEl.querySelectorAll('rect')].find(e => /^gxsvg\d+-r$/.test(e.id));
    check(!!rect, 'svg strip: rect missing or id not prefixed');
    if (rect) {
      check(rect.getAttribute('width') === '100' && rect.getAttribute('height') === '60', 'svg strip: rect size lost');
      check(/^url\(#gxsvg\d+-g\)$/.test(rect.getAttribute('fill') || ''), 'svg strip: local gradient not rewritten');
      check(!rect.hasAttribute('onclick') && !rect.hasAttribute('onmouseover'), 'svg strip: event handler kept');
      check(!rect.hasAttribute('style'), 'svg strip: style attribute kept');
      check(!rect.hasAttribute('class'), 'svg strip: class attribute kept');
    }
    const extRect = [...evilEl.querySelectorAll('rect')].find(e => /^gxsvg\d+-ext$/.test(e.id));
    check(!!extRect, 'svg strip: second rect missing');
    if (extRect) {
      check(!extRect.hasAttribute('fill'), 'svg strip: outside fill URL kept');
      check(!extRect.hasAttribute('filter'), 'svg strip: outside filter URL kept');
    }
    check(evilEl.querySelectorAll('stop').length === 2, 'svg strip: gradient stops lost');
    check(evilEl.querySelectorAll('circle').length === 0, 'svg strip: child of link element kept');
    const textEl = evilEl.querySelector('text');
    check(!!textEl && textEl.textContent === 'Hi', 'svg strip: text lost');
    check(!!textEl && !textEl.hasAttribute('onclick'), 'svg strip: text event handler kept');

    const forbidden = [...evilEl.querySelectorAll('*')].map(e => e.localName)
      .filter(n => ['script', 'style', 'a', 'image', 'use', 'foreignobject', 'set', 'animate', 'div'].includes(n));
    check(forbidden.length === 0, 'svg strip: forbidden elements kept: ' + forbidden.join(','));
    check(!evilEl.textContent.includes('__svg_pwned'), 'svg strip: script text kept');
    check(!evilEl.textContent.includes('background:url'), 'svg strip: style text kept');

    const badAttrs = [];
    for (const el of [evilEl, ...evilEl.querySelectorAll('*')]) {
      for (const at of [...el.attributes]) {
        const n = at.name.toLowerCase();
        if (n.startsWith('on') || n === 'style' || n === 'href' || n === 'xlink:href' || n === 'class') badAttrs.push(n);
        if (/javascript:/i.test(at.value)) badAttrs.push('js:' + n);
        if (/url\s*\(/i.test(at.value) && !/^url\(#gxsvg\d+-[A-Za-z_][A-Za-z0-9_-]*\)$/.test(at.value)) badAttrs.push('url:' + n);
      }
    }
    check(badAttrs.length === 0, 'svg strip: bad attributes kept: ' + badAttrs.join(','));
  }

  // ---- Bad SVG falls back to a code block ----
  const badCases = [
    ['malformed', '<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"></svg>', '<rect'],
    ['doctype', '<!DOCTYPE svg [<!ENTITY x "y">]><svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"/></svg>', 'DOCTYPE'],
    ['script-only', '<svg xmlns="http://www.w3.org/2000/svg"><scr' + 'ipt>alert(1)' + closeScript + '</svg>', 'alert(1)'],
    ['wrong-root', '<div xmlns="http://www.w3.org/1999/xhtml">hi</div>', 'div'],
    ['only-forbidden', '<svg xmlns="http://www.w3.org/2000/svg"><foreignObject><p xmlns="http://www.w3.org/1999/xhtml">x</p></foreignObject></svg>', 'foreignObject'],
    ['empty', '<svg xmlns="http://www.w3.org/2000/svg"></svg>', 'svg'],
    ['not-xml', 'hello world', 'hello world']
  ];
  for (const [name, body, expected] of badCases) {
    const el = render(fence('svg', body));
    check(el.querySelectorAll('.svg-block').length === 0, 'fallback ' + name + ': svg block shown');
    check(el.querySelectorAll('svg').length === 0, 'fallback ' + name + ': svg element shown');
    const pre = el.querySelector('.code-block pre code');
    check(!!pre, 'fallback ' + name + ': no code block');
    check(!!pre && pre.textContent.includes(expected), 'fallback ' + name + ': source text missing');
    const badHead = el.querySelector('.code-block .code-head');
    check(!!badHead && badHead.textContent.toLowerCase().includes('svg') && !!badHead.querySelector('button.code-copy'),
      'fallback ' + name + ': header or copy button missing');
  }
  const bigSvg = '<svg xmlns="http://www.w3.org/2000/svg">' + '<rect width="1" height="1"/>'.repeat(350) + '</svg>';
  check(bigSvg.length > 8000, 'big svg test input is not over the size limit');
  const cBig = render(fence('svg', bigSvg));
  check(cBig.querySelectorAll('.code-block').length === 1 && cBig.querySelectorAll('svg').length === 0, 'fallback big: not a code block');

  const manySvg = '<svg xmlns="http://www.w3.org/2000/svg">' + '<rect/>'.repeat(410) + '</svg>';
  check(manySvg.length < 8000, 'many svg test input is over the size limit');
  const cMany = render(fence('svg', manySvg));
  check(cMany.querySelectorAll('.code-block').length === 1 && cMany.querySelectorAll('svg').length === 0, 'fallback many-elements: not a code block');

  // ---- Other formatting still works ----
  const cOther = render('`inline` **bold**\n\n' + fence('js', 'const a = 1;') + '\n\n- one\n- two');
  check(cOther.querySelectorAll('strong').length === 1, 'format: bold lost');
  check([...cOther.querySelectorAll('code')].filter(e => !e.closest('.code-block')).length === 1, 'format: inline code lost');
  check(cOther.querySelectorAll('.code-block').length === 1 && cOther.querySelectorAll('.svg-block').length === 0, 'format: js code block lost');
  check(cOther.querySelectorAll('li').length === 2, 'format: list lost');

  document.title = failures.length ? 'GX_RENDER_FAIL ' + failures.join(' ; ') : 'GX_RENDER_PASS';
})();
