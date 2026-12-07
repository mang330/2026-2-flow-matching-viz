/* panel-c.js: 패널 C. 스텝 수와 solver: N-스텝 샘플, 스텝 경로, 분포 오차–NFE 그래프, x₀ 찍기 */
(function () {
  'use strict';

  const App = window.App, LIN = FM.SCHED.linear;
  const P = { id: 'panel-c', deps: ['data', 'seed'] };
  const NS = 1000, NPATH = 12, REF = 100;
  const NE = [1, 2, 3, 4, 6, 8, 12, 16, 25, 35, 50], NH = [1, 2, 3, 4, 6, 8, 12, 16, 25];
  const opt = { N: 2, solver: 'euler', paths: true, exact: true, ymetric: 'sw' };
  const cache = { ref: null, refSorted: null, refPaths: null, refOff: 0, cur: null, curPaths: null, curves: null, curvesStale: false, click: null, preview: false };
  const plotState = { curves: null, metric: null };
  let pl, plotEl, pendingCur = false, markerTimer = null;

  // ───── 계산 ─────
  // 기준해: 같은 노이즈에서 RK4로 정확히 푼 샘플 (= 데이터 분포의 표본). 250개씩 나눠 쉬어 가며 계산.
  async function computeRef(stale) {
    const g = App.gmm(), x0 = App.prior(NS), ref = new Float64Array(2 * NS), CH = 250;
    for (let s = 0; s < NS; s += CH) {
      ref.set(FM.integrate(g, LIN, x0.subarray(2 * s, 2 * (s + CH)), REF, 'rk4'), 2 * s);
      await App.tick();
      if (stale()) return false;
    }
    cache.ref = ref;
    cache.refSorted = FM.sliceSorted(ref, 32); // SW₂ 기준: 한 번만 사영·정렬해 재사용
    cache.refPaths = FM.integrate(g, LIN, x0.subarray(0, 2 * NPATH), REF, 'rk4', true).frames;
    cache.refOff = FM.offModeFraction(g, ref);
    return true;
  }

  // 현재 N, solver의 결과 (N·solver가 바뀔 때마다: 가벼움)
  function computeCur(n) {
    const g = App.gmm(), x0 = App.prior(n || NS);
    cache.cur = FM.integrate(g, LIN, x0, opt.N, opt.solver);
    cache.curPaths = FM.integrate(g, LIN, x0.subarray(0, 2 * NPATH), opt.N, opt.solver, true).frames;
    cache.curOff = FM.offModeFraction(g, cache.cur);
    cache.curOffCount = Math.round(cache.curOff * (cache.cur.length >> 1));
    const full = (cache.cur.length >> 1) === NS && cache.ref && !cache.preview;
    cache.curSW = full ? FM.slicedW2(cache.cur, cache.refSorted) : NaN;
    cache.curErr = full ? FM.endpointError(cache.cur, cache.ref) : NaN;
    if (cache.click) computeClick();
  }

  function computeClick() {
    const g = App.gmm(), p = Float64Array.from(cache.click.x0);
    cache.click.ref = FM.integrate(g, LIN, p, REF, 'rk4', true).frames;
    cache.click.cur = FM.integrate(g, LIN, p, opt.N, opt.solver, true).frames;
  }

  // 오차 곡선: 로그 간격 N마다 SW₂와 끝점 오차 (한 N씩 쉬어 가며, 새 변경이 오면 중단)
  async function computeCurves(stale) {
    const g = App.gmm(), x0 = App.prior(NS), out = { euler: [], heun: [] };
    for (const [m, list] of [['euler', NE], ['heun', NH]]) {
      for (const N of list) {
        const e = FM.integrate(g, LIN, x0, N, m);
        out[m].push({ N, nfe: N * FM.NFE_PER_STEP[m], sw: FM.slicedW2(e, cache.refSorted), err: FM.endpointError(e, cache.ref) });
        await App.tick();
        if (stale()) return;
      }
    }
    cache.curves = out;
    cache.curvesKey = App.version.data + ':' + App.version.seed; // 패널 D가 재사용할 수 있는지 판단용
    cache.curvesStale = false;
  }

  // N·solver 입력은 프레임당 한 번만 처리
  function scheduleCur() {
    if (pendingCur) return;
    pendingCur = true;
    requestAnimationFrame(() => {
      pendingCur = false;
      computeCur(cache.preview ? 300 : NS);
      App.requestDraw(P);
    });
  }

  // ───── 그리기 ─────
  function nearestMahal(g, x, y) {
    let best = 0, d = Infinity;
    for (let k = 0; k < g.K; k++) {
      const rx = x - g.mx[k], ry = y - g.my[k], q = (rx * rx + ry * ry) / g.s2[k];
      if (q < d) { d = q; best = k; }
    }
    return [best, d];
  }

  // “장애물 회피” 프리셋에서 고른 데이터면 데이터 평균 위치에 장애물 표식 (모드를 손으로 옮겨도 유지)
  function drawObstacle(p, g) {
    const [mx, my] = FM.dataMean(g), c = p.ctx;
    const x = p.sx(mx - 0.55), y = p.sy(my + 0.3), w = p.sx(mx + 0.55) - x, h = p.sy(my - 0.3) - y;
    c.fillStyle = 'rgba(90,90,96,.18)'; c.strokeStyle = '#6b6b73'; c.lineWidth = 1.5;
    c.fillRect(x, y, w, h); c.strokeRect(x, y, w, h);
    p.text('장애물', mx, my, { size: 12, color: '#444', align: 'center', weight: 'bold' });
  }

  function polyline(p, fr, n, j, steps, color, lw, dots, dash) {
    const c = p.ctx, st = 2 * n;
    c.strokeStyle = color; c.lineWidth = lw * App.LW; c.setLineDash(dash || []);
    c.beginPath();
    c.moveTo(p.sx(fr[2 * j]), p.sy(fr[2 * j + 1]));
    for (let k = 1; k <= steps; k++) c.lineTo(p.sx(fr[k * st + 2 * j]), p.sy(fr[k * st + 2 * j + 1]));
    c.stroke();
    c.setLineDash([]);
    if (dots) for (let k = 0; k <= steps; k++) p.dot(fr[k * st + 2 * j], fr[k * st + 2 * j + 1], 2.6, color);
  }

  function draw() {
    const p = pl, c = p.ctx, g = App.gmm();
    p.clear('#fff');
    p.drawAxes();
    p.drawPrior();
    App.drawModes(p, { handles: false });
    if (App.state.basePreset === 'avoid2' && g.K === 2) drawObstacle(p, g);
    const cur = cache.cur;
    if (cur) {
      const n = cur.length >> 1;
      for (let i = 0; i < n; i++) {
        const x = cur[2 * i], y = cur[2 * i + 1], [k, d2] = nearestMahal(g, x, y);
        if (d2 > 9) {
          const X = p.sx(x), Y = p.sy(y);
          c.strokeStyle = '#c62828'; c.lineWidth = 1.5 * App.LW; c.globalAlpha = 0.85;
          c.beginPath(); c.moveTo(X - 3, Y - 3); c.lineTo(X + 3, Y + 3); c.moveTo(X - 3, Y + 3); c.lineTo(X + 3, Y - 3); c.stroke();
          c.globalAlpha = 1;
        } else {
          p.dot(x, y, 2, App.color(App.state.modes[k]), 0.6);
        }
      }
    }
    if (opt.exact && cache.refPaths) for (let j = 0; j < NPATH; j++) polyline(p, cache.refPaths, NPATH, j, REF, '#8d8d95', 2);
    if (opt.paths && cache.curPaths) for (let j = 0; j < NPATH; j++) polyline(p, cache.curPaths, NPATH, j, opt.N, '#1d1d1f', 1.8, opt.N <= 25);
    if (cache.click && cache.click.ref) {
      polyline(p, cache.click.ref, 1, 0, REF, '#7b3fa0', 2.2, false, [6, 4]);
      polyline(p, cache.click.cur, 1, 0, opt.N, '#7b3fa0', 3, opt.N <= 25);
      p.ctx.strokeStyle = '#7b3fa0'; p.ctx.lineWidth = 2.5; p.ctx.fillStyle = '#fff';
      p.ctx.beginPath(); p.ctx.arc(p.sx(cache.click.x0[0]), p.sy(cache.click.x0[1]), 6, 0, 2 * Math.PI); p.ctx.fill(); p.ctx.stroke();
    }
    App.drawModes(p, { circles: false });
    const label = (opt.solver === 'euler' ? 'Euler' : 'Heun') + ', N = ' + opt.N + ' (NFE ' + opt.N * FM.NFE_PER_STEP[opt.solver] + ')';
    p.text(label, 10, 16, { px: true, size: 14, weight: 'bold', color: '#333' });
    readout();
    plot();
  }

  function readout() {
    const nfe = opt.N * FM.NFE_PER_STEP[opt.solver];
    const sw = Number.isFinite(cache.curSW) ? App.fmt(cache.curSW, 3) : '계산 중';
    const er = Number.isFinite(cache.curErr) ? App.fmt(cache.curErr, 3) : '계산 중';
    App.$('#c-read').innerHTML = '<b>' + (opt.solver === 'euler' ? 'Euler' : 'Heun') + '</b>, N = ' + opt.N + ' 스텝 · NFE ' + nfe +
      ' · 분포 오차 SW<sub>2</sub> = <b>' + sw + '</b> · 끝점 오차 ' + er;
    const off = 100 * (cache.curOff || 0), base = 100 * cache.refOff;
    let html = '모드 밖 샘플 <b>' + off.toFixed(1) + '%</b> (정확한 ODE: ' + base.toFixed(1) + '%)';
    if (cache.curOffCount <= 2 && cache.refOff > 0.002) {
      html += ' <span class="warn">기준보다 크게 낮음: 샘플이 한곳에 뭉친 상태(과소 분산)</span>';
    }
    App.$('#c-off').innerHTML = html;
  }

  // 현재 설정 표식: 곡선의 표본 N에 없어도 지금 계산한 값을 그대로 찍는다
  function markerXY() {
    const v = opt.ymetric === 'sw' ? cache.curSW : cache.curErr;
    return Number.isFinite(v) ? { x: [opt.N * FM.NFE_PER_STEP[opt.solver]], y: [v] } : { x: [], y: [] };
  }

  // 그래프: 곡선이나 y축이 바뀔 때만 통째로 다시 그리고, N·solver가 바뀌면 표식만 옮긴다
  function plot() {
    const cv = cache.curves;
    if (!cv || !window.Plotly) return;
    plotEl.style.opacity = cache.curvesStale ? 0.4 : 1;
    if (cache.preview) return; // 드래그 중에는 흐리게만
    if (plotState.curves === cv && plotState.metric === opt.ymetric) {
      // 표식만 옮기기: 슬라이더를 움직이는 동안에는 잠깐 기다렸다 한 번만 (restyle도 수십 ms가 든다)
      clearTimeout(markerTimer);
      markerTimer = setTimeout(() => {
        const m = markerXY();
        Plotly.restyle(plotEl, { x: [m.x], y: [m.y] }, [4]);
      }, 120);
      return;
    }
    const key = opt.ymetric;
    const line = (m, color, name) => ({
      x: cv[m].map(q => q.nfe), y: cv[m].map(q => q[key]), mode: 'lines+markers', name,
      line: { color, width: 2.5 }, marker: { size: 6, color },
      hovertemplate: name + ' N=%{text}<br>NFE %{x}<br>%{y:.4f}<extra></extra>', text: cv[m].map(q => q.N),
    });
    // 기울기 참고선: 각 곡선의 마지막 점(가장 많은 NFE)을 지나는 NFE^-1, NFE^-2
    const guide = (m, slope, color) => {
      const a = cv[m][cv[m].length - 1], xs = [2, 64];
      return { x: xs, y: xs.map(x => a[key] * Math.pow(x / a.nfe, -slope)), mode: 'lines', name: '기울기 −' + slope,
        line: { color, width: 1.2, dash: 'dot' }, hoverinfo: 'skip' };
    };
    const m = markerXY();
    const traces = [line('euler', '#0b5cad', 'Euler'), line('heun', '#c2410c', 'Heun'), guide('euler', 1, '#7aa6d6'), guide('heun', 2, '#e0a07a'),
      { x: m.x, y: m.y, mode: 'markers', name: '현재 설정', marker: { size: 15, color: 'rgba(0,0,0,0)', line: { color: '#111', width: 2.5 } }, hoverinfo: 'skip' }];
    Plotly.react(plotEl, traces, {
      margin: { l: 58, r: 10, t: 56, b: 46 }, height: 300,
      font: { family: getComputedStyle(document.body).fontFamily, size: 13 },
      xaxis: { type: 'log', title: { text: 'NFE (속도 평가 횟수)' }, tickvals: [1, 2, 4, 8, 16, 32, 64] },
      yaxis: { type: 'log', exponentformat: 'power', title: { text: key === 'sw' ? 'SW<sub>2</sub> (분포 오차)' : '끝점 오차' } },
      legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', font: { size: 12 } }, showlegend: true,
      paper_bgcolor: '#fff', plot_bgcolor: '#fff',
    }, { displayModeBar: false, responsive: true });
    plotState.curves = cv;
    plotState.metric = opt.ymetric;
  }

  // ───── 패널 인터페이스 ─────
  P.compute = async function (kinds, stale) {
    cache.preview = false;
    if (!(await computeRef(stale))) return;
    computeCur();
    draw();
    await App.tick();
    if (stale()) return;
    await computeCurves(stale);
  };
  P.preview = function () {
    cache.preview = true;
    cache.curvesStale = true;
    computeCur(300);
    App.requestDraw(P);
  };
  P.draw = draw;

  P.init = function () {
    P.el = App.$('#panel-c');
    pl = new App.Plane(App.$('#c-canvas'), { xr: [-5, 5], yr: [-5, 5], aspect: 1, maxVh: 0.68 });
    pl.onResize = () => App.requestDraw(P);
    plotEl = App.$('#c-plot');
    App.attachModeEditing(pl);
    pl.onClick = (x, y) => { // 초기 조건 바꾸기: 클릭한 점에서 출발
      cache.click = { x0: [x, y] };
      computeClick();
      App.requestDraw(P);
    };
    if (App.params.n != null) opt.N = Math.round(App.params.n);
    if (App.params.solver) opt.solver = App.params.solver;
    const nIn = App.$('#c-n'), nVal = App.$('#c-nv');
    nIn.value = opt.N; nVal.textContent = opt.N;
    App.on(nIn, 'input', () => { opt.N = +nIn.value; nVal.textContent = opt.N; scheduleCur(); });
    const bE = App.$('#c-euler'), bH = App.$('#c-heun');
    const setSolver = s => {
      opt.solver = s;
      bE.setAttribute('aria-pressed', s === 'euler');
      bH.setAttribute('aria-pressed', s === 'heun');
      scheduleCur();
    };
    App.on(bE, 'click', () => setSolver('euler'));
    App.on(bH, 'click', () => setSolver('heun'));
    bE.setAttribute('aria-pressed', opt.solver === 'euler');
    bH.setAttribute('aria-pressed', opt.solver === 'heun');
    for (const [id, key] of [['c-paths', 'paths'], ['c-exact', 'exact']]) {
      const el = App.$('#' + id);
      el.checked = opt[key];
      App.on(el, 'change', () => { opt[key] = el.checked; App.requestDraw(P); });
    }
    App.on(App.$('#c-metric'), 'change', e => { opt.ymetric = e.target.value; plot(); });
    App.on(App.$('#c-clear'), 'click', () => { cache.click = null; App.requestDraw(P); });
  };

  P.debug = () => ({ N: opt.N, solver: opt.solver, sw: cache.curSW, off: cache.curOff, curves: cache.curves, click: cache.click && cache.click.x0 });
  // 패널 D용: 현재 데이터로 계산된 linear 곡선이 있으면 돌려준다
  P.linearCurves = () => (cache.curves && cache.curvesKey === App.version.data + ':' + App.version.seed ? cache.curves : null);
  P.NE = NE; P.NH = NH; P.NS = NS;
  App.registerPanel(P);
  App.panelC = P;
})();
