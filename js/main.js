/* main.js: 페이지 초기화 (툴바, 패널, 수식, 보이는 패널 감지) */
(function () {
  'use strict';

  const App = window.App;

  function initToolbar() {
    const sel = App.$('#preset');
    for (const [k, v] of Object.entries(App.PRESETS)) {
      const o = document.createElement('option');
      o.value = k;
      o.textContent = v.label;
      sel.appendChild(o);
    }
    const custom = document.createElement('option');
    custom.value = 'custom';
    custom.textContent = '사용자 정의';
    custom.disabled = true;
    sel.appendChild(custom);

    App.on(sel, 'change', () => { App.state.basePreset = sel.value; App.setPreset(sel.value); });
    App.on(App.$('#mode-add'), 'click', App.addMode);
    App.on(App.$('#mode-del'), 'click', App.removeMode);
    App.on(App.$('#mode-reset'), 'click', () => App.setPreset(App.state.basePreset));
    App.on(App.$('#reseed'), 'click', App.reseed);

    App.syncToolbar = function () {
      sel.value = App.state.preset;
      App.$('#mode-add').disabled = App.state.modes.length >= App.LIMITS.maxModes;
      App.$('#mode-del').disabled = App.state.modes.length <= 1;
    };
  }

  // 수식: $…$, $$…$$를 KaTeX로. ?test=1이면 오류를 모아 body에 기록한다.
  function renderMath() {
    const errors = [];
    App.renderMath(document.body, {
      throwOnError: !!App.params.test,
      errorCallback: (msg, err) => errors.push(msg + ' ' + (err && err.message ? err.message : err)),
    });
    if (App.params.test) {
      // 렌더되지 않고 남은 $ 찾기
      const walker = document.createTreeWalker(App.$('main'), NodeFilter.SHOW_TEXT);
      for (let n = walker.nextNode(); n; n = walker.nextNode()) {
        if (n.parentElement.closest('.katex, script, style, code, pre')) continue;
        if (n.nodeValue.includes('$')) errors.push('unrendered: ' + n.nodeValue.trim().slice(0, 60));
      }
      document.body.dataset.katexErrors = errors.length;
      window.__katexErrors = errors;
    }
  }

  function observePanels() {
    if (App.params.eager || !('IntersectionObserver' in window)) {
      App.panels.forEach(p => { p.visible = true; });
      return;
    }
    const io = new IntersectionObserver(entries => {
      for (const e of entries) {
        const p = App.panels.find(q => q.el === e.target);
        if (!p) continue;
        p.visible = e.isIntersecting;
        if (p.visible && p.dirty.size) setTimeout(App.schedule, 0);
        if (p.visible && p.needsDraw) { p.needsDraw = false; App.requestDraw(p); } // 화면 밖에서 미뤄 둔 그리기
      }
    }, { rootMargin: '300px 0px' });
    App.panels.forEach(p => io.observe(p.el));
  }

  function init() {
    if (App.params.present) document.body.classList.add('present');
    window.addEventListener('error', e => window.__errors.push('error: ' + e.message + ' @' + (e.filename || '').split('/').pop() + ':' + e.lineno));
    window.addEventListener('unhandledrejection', e => window.__errors.push('rejection: ' + (e.reason && e.reason.message ? e.reason.message : e.reason)));

    App.state.basePreset = App.params.preset || 'avoid2';
    App.setPreset(App.state.basePreset, true);
    App.resetModes1d();
    initToolbar();
    App.syncToolbar();

    for (const p of App.panels) {
      try {
        p.init();
      } catch (e) {
        App.panelError(p, e);
        p.deps = []; // 초기화에 실패한 패널은 계산 대상에서 뺀다
      }
    }
    try { renderMath(); } catch (e) { window.__errors.push('katex: ' + e.message); }
    observePanels();
    for (const p of App.panels) p.deps.forEach(k => p.dirty.add(k));
    App.schedule();
    document.body.dataset.ready = '1';
  }

  init();
})();
