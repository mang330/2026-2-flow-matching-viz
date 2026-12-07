/* panel-d.js: 패널 D. 스케줄 비교 (linear vs cos/sin): 같은 도착점, 다른 길과 시간표 */
(function () {
  'use strict';

  const App = window.App, LIN = FM.SCHED.linear, TRIG = FM.SCHED.trig;
  const P = { id: 'panel-d', deps: ['data', 'seed'] };
  const NTRAJ = 30, STEPS = 100, NTAB = 300, STAB = 200;
  const COL = { linear: '#0b5cad', trig: '#c2410c' };
  const opt = { view: 'both', ticks: true, align: false, cond: true };
  const cache = { traj: null, table: null, curves: null, stale: false };
  let pl, plot1, plot2, plotted2 = null;

  // ───── 계산 ─────
  function computeTraj(steps) {
    const g = App.gmm(), x0 = App.prior(NTRAJ);
    cache.traj = {
      steps,
      linear: FM.integrate(g, LIN, x0, steps, 'rk4', true).frames,
      trig: FM.integrate(g, TRIG, x0, steps, 'rk4', true).frames,
      pair: [x0[0], x0[1]].concat(Array.from(App.dataSamples(300).subarray(0, 2))), // 조건부 경로 예시용 짝 하나
    };
  }

  // 표: 길이/현, 모양항, 시간표항, S (스케줄별 표본 300개, RK4 200스텝) + 도착점 최대 차이
  async function computeTable(stale) {
    const g = App.gmm(), x0 = App.prior(NTAB), row = {};
    for (const [name, sch] of [['linear', LIN], ['trig', TRIG]]) {
      const q = FM.straightness(g, sch, x0, STAB);
      row[name] = { S: q.S, shape: q.shape, timetable: q.timetable, lc: FM.lengthChord(q.frames, NTAB, STAB), end: q.frames.subarray(STAB * 2 * NTAB) };
      await App.tick();
      if (stale()) return false;
    }
    let gap = 0;
    for (let i = 0; i < 2 * NTAB; i++) gap = Math.max(gap, Math.abs(row.linear.end[i] - row.trig.end[i]));
    row.gap = gap;
    cache.table = row;
    return true;
  }

  // 그래프 ②: 두 스케줄의 SW₂–NFE (linear 곡선은 패널 C의 것을 재사용)
  async function computeCurves(stale) {
    const C = App.panelC, g = App.gmm(), x0 = App.prior(C.NS), out = {};
    for (const [name, sch] of [['linear', LIN], ['trig', TRIG]]) {
      if (name === 'linear' && C.linearCurves()) { out.linear = C.linearCurves(); continue; }
      const refPts = new Float64Array(2 * C.NS);
      for (let s = 0; s < C.NS; s += 250) { // 기준해도 250개씩 나눠 계산 (화면이 멈추지 않게)
        refPts.set(FM.integrate(g, sch, x0.subarray(2 * s, 2 * (s + 250)), 100, 'rk4'), 2 * s);
        await App.tick();
        if (stale()) return;
      }
      const ref = FM.sliceSorted(refPts, 32), cv = { euler: [], heun: [] };
      for (const [m, list] of [['euler', C.NE], ['heun', C.NH]]) {
        for (const N of list) {
          cv[m].push({ N, nfe: N * FM.NFE_PER_STEP[m], sw: FM.slicedW2(FM.integrate(g, sch, x0, N, m), ref) });
          await App.tick();
          if (stale()) return;
        }
      }
      out[name] = cv;
    }
    cache.curves = out;
  }

  // ───── 그리기 ─────
  function trajPath(fr, j, steps, color, lw, dash) {
    const p = pl, c = p.ctx, st = 2 * NTRAJ;
    c.strokeStyle = color; c.lineWidth = lw; c.setLineDash(dash || []);
    c.beginPath();
    c.moveTo(p.sx(fr[2 * j]), p.sy(fr[2 * j + 1]));
    for (let k = 1; k <= steps; k++) c.lineTo(p.sx(fr[k * st + 2 * j]), p.sy(fr[k * st + 2 * j + 1]));
    c.stroke();
    c.setLineDash([]);
  }

  // linear 궤적을 시각 τ에서 (프레임 사이 선형 보간으로) 읽기
  function linAt(fr, steps, j, tau) {
    const u = Math.min(steps, Math.max(0, tau * steps)), k = Math.min(steps - 1, Math.floor(u)), f = u - k, st = 2 * NTRAJ;
    return [fr[k * st + 2 * j] * (1 - f) + fr[(k + 1) * st + 2 * j] * f, fr[k * st + 2 * j + 1] * (1 - f) + fr[(k + 1) * st + 2 * j + 1] * f];
  }

  function draw() {
    const p = pl, c = p.ctx, T = cache.traj;
    p.clear('#fff');
    p.drawAxes();
    p.drawPrior();
    App.drawModes(p, { handles: false });
    if (T) {
      const show = opt.view === 'both' ? ['linear', 'trig'] : [opt.view === 'lin' ? 'linear' : 'trig'];
      if (opt.cond) { // 조건부 경로 예시: linear는 직선, cos/sin은 호
        const [x0, y0, xT, yT] = T.pair;
        for (const name of show) {
          const sch = name === 'linear' ? LIN : TRIG;
          c.strokeStyle = COL[name]; c.lineWidth = 2.4; c.globalAlpha = 0.45; c.setLineDash([2, 4]);
          c.beginPath();
          for (let k = 0; k <= 60; k++) {
            const t = k / 60, a = sch.a(t), b = sch.b(t), X = p.sx(a * x0 + b * xT), Y = p.sy(a * y0 + b * yT);
            if (k === 0) c.moveTo(X, Y); else c.lineTo(X, Y);
          }
          c.stroke(); c.setLineDash([]); c.globalAlpha = 1;
        }
      }
      for (const name of show) {
        const fr = T[name];
        c.globalAlpha = 0.85;
        for (let j = 0; j < NTRAJ; j++) trajPath(fr, j, T.steps, COL[name], 1.8);
        c.globalAlpha = 1;
        if (opt.ticks) { // 시간 눈금: t = 0, 0.1, …, 1 위치 (간격 = 그 구간의 평균 속력)
          const st = 2 * NTRAJ, every = T.steps / 10;
          for (let j = 0; j < NTRAJ; j++) {
            for (let k = 0; k <= T.steps; k += every) {
              const X = p.sx(fr[k * st + 2 * j]), Y = p.sy(fr[k * st + 2 * j + 1]);
              c.fillStyle = '#fff'; c.beginPath(); c.arc(X, Y, 3.4, 0, 2 * Math.PI); c.fill();
              c.fillStyle = COL[name]; c.beginPath(); c.arc(X, Y, 2.3, 0, 2 * Math.PI); c.fill();
            }
          }
        }
      }
      if (opt.align && opt.view !== 'lin') { // λ로 맞추기: λ(t)·x_lin(τ(t)) 를 점선으로 → trig 궤적과 겹침
        c.strokeStyle = '#111'; c.lineWidth = 1.4; c.setLineDash([5, 4]);
        for (let j = 0; j < NTRAJ; j++) {
          c.beginPath();
          for (let k = 0; k <= 80; k++) {
            const t = k / 80, L = FM.lambdaMap(TRIG, t), q = linAt(T.linear, T.steps, j, L.tau);
            const X = p.sx(L.lambda * q[0]), Y = p.sy(L.lambda * q[1]);
            if (k === 0) c.moveTo(X, Y); else c.lineTo(X, Y);
          }
          c.stroke();
        }
        c.setLineDash([]);
      }
      // 도착점 (두 스케줄이 같은 점)
      const st = 2 * NTRAJ, e = T.steps * st;
      for (let j = 0; j < NTRAJ; j++) {
        c.strokeStyle = '#111'; c.lineWidth = 1.5; c.fillStyle = '#fff';
        c.beginPath(); c.arc(p.sx(T.linear[e + 2 * j]), p.sy(T.linear[e + 2 * j + 1]), 3.6, 0, 2 * Math.PI); c.fill(); c.stroke();
      }
    }
    App.drawModes(p, { circles: false });
    const label = { both: 'linear + cos/sin', lin: 'linear', trig: 'cos/sin' }[opt.view];
    p.text(label, 10, 16, { px: true, size: 14, weight: 'bold', color: '#333' });
    drawTable();
    drawPlots();
  }

  function drawTable() {
    const t = cache.table, box = App.$('#d-table');
    if (!t) { box.innerHTML = '<p class="readout">계산 중…</p>'; return; }
    const f = (x, d) => App.fmt(x, d == null ? 3 : d);
    const row = (name, key, d) => '<tr><th>' + name + '</th><td>' + f(t.linear[key], d) + '</td><td>' + f(t.trig[key], d) + '</td></tr>';
    box.innerHTML = '<table class="data"' + (cache.stale ? ' style="opacity:.45"' : '') + '><thead><tr><th>지표 (표본 ' + NTAB + '개)</th><th style="color:' + COL.linear +
      '">linear</th><th style="color:' + COL.trig + '">cos/sin</th></tr></thead><tbody>' +
      row('길이/직선거리 (중앙값)', 'lc') +
      row('모양항: E[L² − |Δ|²]', 'shape') +
      row('시간표항: E∫(|v| − L)² dt', 'timetable') +
      row('직진성 S = 모양 + 시간표', 'S') +
      '</tbody></table><p class="readout">두 스케줄의 도착점 최대 차이(RK4×' + STAB + '): <b>' + t.gap.toExponential(1) + '</b></p>';
  }

  function plotLayout(extra) {
    return Object.assign({
      margin: { l: 58, r: 10, t: 56, b: 46 }, height: 300,
      font: { family: getComputedStyle(document.body).fontFamily, size: 13 },
      legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', font: { size: 12 } },
      paper_bgcolor: '#fff', plot_bgcolor: '#fff',
    }, extra);
  }

  function drawPlots() {
    if (!window.Plotly) return;
    // ① 등가 확산 계수: −f(s)와 g²(s) (확산 시계 s, 로그 축)
    if (!plot1.dataset.done) {
      const ss = [];
      for (let i = 0; i <= 98; i++) ss.push(0.01 + i * 0.01);
      const tr = [];
      for (const [name, sch] of [['linear', LIN], ['trig', TRIG]]) {
        const d = ss.map(s => FM.diffusion(sch, s));
        const lab = name === 'linear' ? 'linear' : 'cos/sin';
        tr.push({ x: ss, y: d.map(q => q.g2), mode: 'lines', name: lab + ' g<sup>2</sup>', line: { color: COL[name], width: 2.6 } });
        tr.push({ x: ss, y: d.map(q => -q.f), mode: 'lines', name: lab + ' −f', line: { color: COL[name], width: 2, dash: 'dash' } });
      }
      Plotly.react(plot1, tr, plotLayout({
        xaxis: { title: { text: '확산의 시각 s = 1 − t  (s = 0 데이터, s = 1 prior)' }, range: [0, 1] },
        yaxis: { type: 'log', exponentformat: 'power', title: { text: 'g<sup>2</sup>(s),  −f(s)' } },
      }), { displayModeBar: false, responsive: true });
      plot1.dataset.done = '1';
    }
    // ② 두 스케줄의 SW₂–NFE: 곡선이 새로 계산됐을 때만 다시 그린다 (그 외에는 흐림 정도만)
    const cv = cache.curves;
    if (!cv) return;
    plot2.style.opacity = cache.stale ? 0.4 : 1;
    if (plotted2 === cv) return;
    plotted2 = cv;
    const tr = [];
    for (const name of ['linear', 'trig']) {
      for (const m of ['euler', 'heun']) {
        const lab = (name === 'linear' ? 'linear' : 'cos/sin') + ' ' + (m === 'euler' ? 'Euler' : 'Heun');
        tr.push({ x: cv[name][m].map(q => q.nfe), y: cv[name][m].map(q => q.sw), mode: 'lines+markers', name: lab,
          line: { color: COL[name], width: 2.4, dash: m === 'euler' ? 'solid' : 'dash' }, marker: { size: 5, color: COL[name] } });
      }
    }
    Plotly.react(plot2, tr, plotLayout({
      xaxis: { type: 'log', title: { text: 'NFE' }, tickvals: [1, 2, 4, 8, 16, 32, 64] },
      yaxis: { type: 'log', exponentformat: 'power', title: { text: 'SW<sub>2</sub> (분포 오차)' } },
    }), { displayModeBar: false, responsive: true });
  }

  // ───── 패널 인터페이스 ─────
  P.compute = async function (kinds, stale) {
    computeTraj(STEPS);
    await App.tick();
    if (stale()) return;
    if (!(await computeTable(stale))) return;
    cache.stale = false;
    draw();
    await App.tick();
    if (stale()) return;
    await computeCurves(stale);
  };
  P.preview = function () {
    computeTraj(40);
    cache.stale = true;
    App.requestDraw(P);
  };
  P.draw = draw;

  P.init = function () {
    P.el = App.$('#panel-d');
    pl = new App.Plane(App.$('#d-canvas'), { xr: [-5, 5], yr: [-5, 5], aspect: 1, maxVh: 0.68 });
    pl.onResize = () => App.requestDraw(P);
    plot1 = App.$('#d-plot1');
    plot2 = App.$('#d-plot2');
    App.attachModeEditing(pl);
    if (App.params.view) opt.view = App.params.view;
    const btn = { lin: App.$('#d-v-lin'), trig: App.$('#d-v-trig'), both: App.$('#d-v-both') };
    const setView = v => {
      opt.view = v;
      for (const k in btn) btn[k].setAttribute('aria-pressed', k === v);
      App.requestDraw(P);
    };
    for (const k in btn) App.on(btn[k], 'click', () => setView(k));
    setView(opt.view);
    for (const [id, key] of [['d-ticks', 'ticks'], ['d-align', 'align'], ['d-cond', 'cond']]) {
      const el = App.$('#' + id);
      el.checked = opt[key];
      App.on(el, 'change', () => { opt[key] = el.checked; App.requestDraw(P); });
    }
  };

  P.debug = () => ({ view: opt.view, table: cache.table && { linear: cache.table.linear.S, trig: cache.table.trig.S, gap: cache.table.gap }, curves: cache.curves });
  App.registerPanel(P);
  App.panelD = P;
})();
