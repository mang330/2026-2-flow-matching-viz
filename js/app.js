/* app.js: 화면 쪽 공통 상태, 프리셋, URL 파라미터, 갱신 스케줄러 (전역 이름 App) */
(function () {
  'use strict';

  const App = (window.App = window.App || {});

  // 모드 색 (회색 없음: 회색은 궤적·보조 요소용)
  App.COLORS = ['#D55E00', '#0072B2', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#882255', '#999933'];
  App.LIMITS = { center: 4.5, sMin: 0.1, sMax: 2, maxModes: 8 };
  App.SEED = 20261209;

  const ring8 = [];
  for (let k = 0; k < 8; k++) ring8.push({ x: 3 * Math.cos(k * Math.PI / 4), y: 3 * Math.sin(k * Math.PI / 4), s: 0.3 });
  App.PRESETS = {
    avoid2: { label: '장애물 회피 (2모드)', modes: [{ x: -2.5, y: 2.5, s: 0.5 }, { x: 2.5, y: 2.5, s: 0.5 }], obstacle: true },
    tri3: { label: '3모드', modes: [{ x: -2.5, y: 1.5, s: 0.6 }, { x: 2.5, y: 1.5, s: 0.6 }, { x: 0, y: -2.5, s: 0.6 }] },
    ring8: { label: '원형 8모드', modes: ring8 },
    single: { label: '단일 가우시안', modes: [{ x: 2, y: 1, s: 0.6 }] },
  };
  App.MODES1D = [{ x: -2, s: 0.4 }, { x: 2, s: 0.4 }];

  // ───────────── URL 파라미터 (잘못된 값은 조용히 무시) ─────────────
  function parseParams() {
    const q = new URLSearchParams(location.search), p = {};
    const num = (k, lo, hi) => {
      const v = parseFloat(q.get(k));
      return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : null;
    };
    const pick = (k, allowed) => (allowed.includes(q.get(k)) ? q.get(k) : null);
    p.preset = pick('preset', Object.keys(App.PRESETS));
    p.t = num('t', 0, 1);
    p.n = num('n', 1, 50);
    p.solver = pick('solver', ['euler', 'heun']);
    p.view = pick('view', ['lin', 'trig', 'both']);
    for (const k of ['present', 'eager', 'test', 'perf']) p[k] = q.get(k) === '1';
    return p;
  }
  App.params = parseParams();

  // 프로젝터 모드(?present=1)에서는 선을 굵게
  App.LW = App.params.present ? 1.5 : 1;

  // ───────────── 상태 ─────────────
  // modes: 2D 데이터 모드(모든 2D 패널 공유), modes1d: 패널 A의 1D 그림 전용,
  // preset: 현재 프리셋 이름(손으로 바꾸면 'custom'), basePreset: 툴바에서 마지막으로 고른 프리셋, seed: prior 표본 시드
  const state = (App.state = { modes: [], modes1d: [], preset: 'avoid2', basePreset: 'avoid2', seed: App.SEED, nextId: 0, nextId1d: 0 });
  App.version = { data: 0, data1d: 0, seed: 0 };

  function withIds(list, key) {
    return list.map(m => Object.assign({ id: state[key]++ }, m));
  }
  App.color = m => App.COLORS[m.id % App.COLORS.length];

  App.setPreset = function (name, silent) {
    if (!App.PRESETS[name]) return;
    state.preset = name;
    state.nextId = 0;
    state.modes = withIds(App.PRESETS[name].modes, 'nextId');
    if (!silent) App.dataChanged(false);
  };

  App.addMode = function () {
    if (state.modes.length >= App.LIMITS.maxModes) return;
    // 기존 모드와 겹치지 않는 자리를 시드 고정 난수로 고른다
    const r = FM.rng(state.seed + 31 * state.nextId);
    let best = null, bestD = -1;
    for (let i = 0; i < 40; i++) {
      const x = (r.uniform() * 2 - 1) * 3.6, y = (r.uniform() * 2 - 1) * 3.6;
      let d = Math.hypot(x, y) < 1.8 ? 0 : Infinity;
      for (const m of state.modes) d = Math.min(d, Math.hypot(x - m.x, y - m.y));
      if (d > bestD) { bestD = d; best = { x, y }; }
    }
    state.modes.push({ id: state.nextId++, x: best.x, y: best.y, s: 0.5 });
    state.preset = 'custom';
    App.dataChanged(false);
  };

  App.removeMode = function () {
    if (state.modes.length <= 1) return;
    state.modes.pop();
    state.preset = 'custom';
    App.dataChanged(false);
  };

  App.updateMode = function (id, patch, preview) {
    const m = state.modes.find(q => q.id === id);
    if (!m) return;
    const L = App.LIMITS;
    if (patch.x != null) m.x = Math.max(-L.center, Math.min(L.center, patch.x));
    if (patch.y != null) m.y = Math.max(-L.center, Math.min(L.center, patch.y));
    if (patch.s != null) m.s = Math.max(L.sMin, Math.min(L.sMax, patch.s));
    if (!preview) state.preset = 'custom'; // 손으로 바꾸면 더 이상 프리셋이 아니다
    App.dataChanged(preview);
  };

  App.resetModes1d = function () {
    state.nextId1d = 0;
    state.modes1d = withIds(App.MODES1D, 'nextId1d');
  };
  App.addMode1d = function () {
    if (state.modes1d.length >= 5) return;
    const used = state.modes1d.map(m => m.x);
    let x = 0, bestD = -1;
    for (let c = -3.5; c <= 3.5; c += 0.25) {
      const d = Math.min(...used.map(u => Math.abs(u - c)));
      if (d > bestD) { bestD = d; x = c; }
    }
    state.modes1d.push({ id: state.nextId1d++, x, s: 0.35 });
    App.data1dChanged(false);
  };
  App.removeMode1d = function () {
    if (state.modes1d.length <= 1) return;
    state.modes1d.pop();
    App.data1dChanged(false);
  };
  App.updateMode1d = function (id, patch, preview) {
    const m = state.modes1d.find(q => q.id === id);
    if (!m) return;
    if (patch.x != null) m.x = Math.max(-4, Math.min(4, patch.x));
    if (patch.s != null) m.s = Math.max(0.1, Math.min(1.5, patch.s));
    App.data1dChanged(preview);
  };

  App.reseed = function () {
    state.seed = (Math.imul(state.seed, 1103515245) + 12345) >>> 0; // 32비트 정수 연산으로 새 시드
    priorPool = null;
    dataCache.clear();
    App.version.seed++;
    App.invalidate('seed');
  };

  // ───────────── 파생 데이터 캐시 ─────────────
  let gmmCache = null, gmm1dCache = null, priorPool = null;
  const dataCache = new Map();

  // preview = true: 드래그 중(가벼운 미리보기만), false: 확정(무거운 계산 예약)
  App.dataChanged = function (preview) {
    gmmCache = null;
    dataCache.clear();
    App.version.data++;
    if (App.syncToolbar) App.syncToolbar();
    if (preview) App.preview('data'); else App.invalidate('data');
  };
  App.data1dChanged = function (preview) {
    gmm1dCache = null;
    App.version.data1d++;
    if (preview) App.preview('data1d'); else App.invalidate('data1d');
  };
  App.gmm = () => gmmCache || (gmmCache = FM.gmm(state.modes));
  App.gmm1d = () => gmm1dCache || (gmm1dCache = FM.gmm1d(state.modes1d));

  // prior 표본: 시드 고정 풀의 앞부분을 잘라 쓴다 → 개수를 늘려도 기존 표본은 그대로
  App.prior = function (n) {
    if (!priorPool) priorPool = FM.samplePrior(4000, FM.rng(state.seed));
    return priorPool.subarray(0, 2 * Math.min(n, 4000));
  };
  // 데이터 표본: 데이터·시드가 같으면 같은 표본 (모드를 끌면 같은 난수로 다시 뽑아 그림이 크게 출렁이지 않음)
  App.dataSamples = function (n) {
    const key = n;
    if (!dataCache.has(key)) dataCache.set(key, FM.sampleData(App.gmm(), n, FM.rng(state.seed + 1)));
    return dataCache.get(key);
  };

  // ───────────── 갱신 스케줄러 ─────────────
  // 패널 = { id, el, deps:[종류], preview(kind)?, compute(kinds, isStale), draw() }
  //   preview: 드래그 중 가벼운 미리보기 (동기, 화면에 보이는 패널만)
  //   compute: 무거운 계산 (async 가능). isStale()이 true면 중간에 그만둔다.
  //   draw   : 캐시로 다시 그리기
  // 진입점은 둘: App.preview(kind)(드래그 중), App.invalidate(kind)(확정).
  // 패널마다 세대 번호(gen)를 두어, 그 패널에 새 변경이 오면 진행 중인 그 패널의 계산만 버린다.
  App.panels = [];
  let running = false;

  App.registerPanel = function (p) {
    p.dirty = new Set();
    p.gen = 0;
    p.visible = !!App.params.eager;
    p.needsDraw = false;
    App.panels.push(p);
  };

  App.preview = function (kind) {
    for (const p of App.panels) {
      if (!p.visible || !p.deps.includes(kind) || !p.preview) continue; // 화면 밖 패널은 놓을 때 다시 계산
      try {
        const t0 = performance.now();
        p.preview(kind);
        App.perf(p.id + ' preview', performance.now() - t0);
      } catch (e) { App.panelError(p, e); }
    }
  };

  App.invalidate = function (kind) {
    for (const p of App.panels) {
      if (!p.deps.includes(kind)) continue;
      p.dirty.add(kind);
      p.gen++;
    }
    App.schedule();
  };

  App.schedule = function () {
    if (!running) setTimeout(runQueue, 0);
  };

  App.tick = () => new Promise(r => setTimeout(r, 0));
  // 테스트에서 계산이 끝났는지 확인용 (보이지 않는 lazy 패널의 대기는 세지 않음)
  App.busy = () => running || App.panels.some(p => p.dirty.size > 0 && (p.visible || !p.lazy));

  // 보이는 패널 먼저, 나머지는 이어서 미리 계산. 단 lazy 패널(검증 절)은 보일 때만 계산한다.
  function nextDirty() {
    const dirty = App.panels.filter(p => p.dirty.size && (p.visible || !p.lazy));
    return dirty.find(p => p.visible) || dirty[0] || null;
  }

  async function runQueue() {
    if (running) return;
    running = true;
    try {
      for (let p = nextDirty(); p; p = nextDirty()) {
        const gen = p.gen, kinds = Array.from(p.dirty);
        p.dirty.clear();
        const t0 = performance.now();
        try {
          await p.compute(kinds, () => gen !== p.gen);
          if (gen === p.gen) {
            App.perf(p.id + ' compute', performance.now() - t0);
            p.draw();
            p.needsDraw = false;
            p.el.dataset.rendered = '1';
            App.clearPanelError(p);
          } else {
            kinds.forEach(k => p.dirty.add(k)); // 새 변경이 와서 버려짐 → 다시 계산 대상
          }
        } catch (e) {
          App.panelError(p, e);
        }
        await App.tick(); // 패널 사이에 화면을 그릴 틈을 준다
      }
    } finally {
      running = false;
    }
  }

  // 가벼운 다시 그리기는 프레임당 한 번으로 모은다. 화면 밖 패널은 보일 때 그린다.
  const drawQueue = new Set();
  App.requestDraw = function (p) {
    if (!p.visible) { p.needsDraw = true; return; }
    if (drawQueue.size === 0) {
      requestAnimationFrame(() => {
        const list = Array.from(drawQueue);
        drawQueue.clear();
        for (const q of list) {
          try { q.draw(); } catch (e) { App.panelError(q, e); }
        }
      });
    }
    drawQueue.add(p);
  };

  // ───────────── 오류와 성능 표시 ─────────────
  window.__errors = window.__errors || [];
  App.panelError = function (p, e) {
    console.error(e);
    window.__errors.push((p ? p.id + ': ' : '') + (e && e.stack ? e.stack.split('\n').slice(0, 2).join(' | ') : String(e)));
    const box = p && p.el && p.el.querySelector('.panel-error');
    if (box) {
      box.textContent = '이 패널을 그리는 중 오류가 났습니다: ' + (e && e.message ? e.message : e);
      box.classList.add('show');
    }
  };
  App.clearPanelError = function (p) {
    const box = p && p.el && p.el.querySelector('.panel-error');
    if (box) box.classList.remove('show');
  };

  const perfLog = new Map();
  window.__perf = perfLog;
  App.perf = function (label, ms) {
    perfLog.set(label, ms);
    if (!App.params.perf) return;
    const box = document.getElementById('perf');
    if (!box) return;
    box.hidden = false;
    box.textContent = Array.from(perfLog, ([k, v]) => k.padEnd(22) + v.toFixed(1).padStart(7) + ' ms').join('\n');
  };

  // 수식 렌더링: 페이지 전체와 나중에 바뀌는 읽기값이 같은 매크로·설정을 쓰도록 한곳에 둔다
  App.MACROS = {
    '\\E': '\\mathbb{E}',
    '\\pdata': 'p_{\\mathrm{data}}',
    '\\prior': 'p_{\\mathrm{prior}}',
    '\\LFM': '\\mathcal{L}_{\\mathrm{FM}}',
    '\\LCFM': '\\mathcal{L}_{\\mathrm{CFM}}',
  };
  App.renderMath = function (el, extra) {
    if (!window.renderMathInElement) return;
    renderMathInElement(el, Object.assign({
      delimiters: [{ left: '$$', right: '$$', display: true }, { left: '$', right: '$', display: false }],
      throwOnError: false,
      strict: false, // 수식 안의 한글(\text{…})에 대한 경고 끄기
      macros: App.MACROS,
      ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option', 'canvas'],
    }, extra || {}));
  };

  // 작은 DOM 도우미
  App.$ = (sel, root) => (root || document).querySelector(sel);
  App.on = (el, ev, fn) => el.addEventListener(ev, fn);
  App.fmt = (x, d) => (Number.isFinite(x) ? x.toFixed(d == null ? 2 : d) : '–');
})();
