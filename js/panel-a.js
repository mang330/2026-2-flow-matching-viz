/* panel-a.js: 패널 A. 직선 조건부 경로 vs 곡선 ODE 궤적 (왼쪽 1D 시공간, 오른쪽 2D 평면) */
(function () {
  'use strict';

  const App = window.App, LIN = FM.SCHED.linear;
  const P = { id: 'panel-a', deps: ['data', 'data1d', 'seed'] };
  const opt = { n1: 40, n2: 80, line1: true, ode1: true, line2: true, ode2: true, basin: true, color: 'mode' };
  const cache = { d1: null, d2: null, basin: null, basinStale: false, mass: null };
  const STEPS1 = 100, STEPS2 = 100;
  const BASIN = { G: 64, R: 3.5, steps: 40 };
  const Y1 = [-4.5, 4.5]; // 1D 그림의 위치 범위
  let pl1, pl2, heatCanvas;

  // ───── 색 도우미 ─────
  function hexRgb(hex) {
    const v = parseInt(hex.slice(1), 16);
    return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  }
  function darker(hex, f) {
    const [r, g, b] = hexRgb(hex);
    return 'rgb(' + Math.round(r * f) + ',' + Math.round(g * f) + ',' + Math.round(b * f) + ')';
  }
  // 시각 t의 색: viridis 계열 (t=0 노랑 → t=1 짙은 보라)
  const TSTOPS = [[253, 231, 37], [94, 201, 98], [33, 145, 140], [59, 82, 139], [68, 1, 84]];
  function timeColor(t) {
    const u = Math.max(0, Math.min(1, t)) * (TSTOPS.length - 1), i = Math.min(TSTOPS.length - 2, Math.floor(u)), f = u - i;
    const a = TSTOPS[i], b = TSTOPS[i + 1];
    return 'rgb(' + Math.round(a[0] + (b[0] - a[0]) * f) + ',' + Math.round(a[1] + (b[1] - a[1]) * f) + ',' + Math.round(a[2] + (b[2] - a[2]) * f) + ')';
  }

  // ───────────────────────── 1D 시공간 ─────────────────────────
  function assign1d(g, x) {
    let best = 0, bl = -Infinity;
    for (let k = 0; k < g.K; k++) {
      const r = x - g.m[k], l = Math.log(g.pi[k]) - 0.5 * Math.log(g.s2[k]) - 0.5 * r * r / g.s2[k];
      if (l > bl) { bl = l; best = k; }
    }
    return best;
  }

  function compute1d() {
    const g = App.gmm1d(), n = opt.n1, seed = App.state.seed;
    const rp = FM.rng(seed + 7), rd = FM.rng(seed + 8);
    const x0 = new Float64Array(n), x1 = new Float64Array(n);
    for (let i = 0; i < n; i++) x0[i] = rp.normal();
    for (let i = 0; i < n; i++) {
      let u = rd.uniform(), k = 0;
      while (k < g.K - 1 && u >= g.pi[k]) { u -= g.pi[k]; k++; }
      x1[i] = g.m[k] + Math.sqrt(g.s2[k]) * rd.normal();
    }
    const frames = FM.integrate1d(g, LIN, x0, STEPS1);

    // 교차 수: 직선은 양 끝 순서가 뒤집히면 교차, ODE는 어느 시각에서든 순서가 처음과 달라지면 교차
    let crossLine = 0, crossOde = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if ((x0[i] - x0[j]) * (x1[i] - x1[j]) < 0) crossLine++;
        const s0 = Math.sign(x0[i] - x0[j]);
        for (let k = 1; k <= STEPS1; k++) {
          if (Math.sign(frames[k * n + i] - frames[k * n + j]) !== s0) { crossOde++; break; }
        }
      }
    }
    const destLine = new Uint8Array(n);
    for (let i = 0; i < n; i++) destLine[i] = assign1d(g, x1[i]);

    // 시각별 밀도 p_t(x) 열지도 (열마다 최댓값으로 나눠 모양을 보이게)
    const NT = 120, NX = 120;
    if (!heatCanvas) { heatCanvas = document.createElement('canvas'); heatCanvas.width = NT; heatCanvas.height = NX; }
    const img = heatCanvas.getContext('2d').createImageData(NT, NX), col = new Float64Array(NX);
    for (let c = 0; c < NT; c++) {
      const co = FM.coeffs1d(g, LIN, c / (NT - 1));
      let mx = 0;
      for (let r = 0; r < NX; r++) {
        col[r] = FM.density1d(co, Y1[1] - (r + 0.5) / NX * (Y1[1] - Y1[0]));
        mx = Math.max(mx, col[r]);
      }
      for (let r = 0; r < NX; r++) {
        const q = 4 * (r * NT + c);
        img.data[q] = 40; img.data[q + 1] = 110; img.data[q + 2] = 190;
        img.data[q + 3] = Math.round(255 * 0.42 * Math.sqrt(col[r] / mx));
      }
    }
    heatCanvas.getContext('2d').putImageData(img, 0, 0);
    // 색은 계산 시점의 모드 목록으로 고정 (모드가 지워진 직후 다시 그려도 안전)
    cache.d1 = { n, x0, x1, frames, crossLine, crossOde, destLine, colors: App.state.modes1d.map(App.color) };
  }

  // 1D σ 손잡이: m + 2σ에 두되 그림 범위를 넘으면 m − 2σ로
  const sigmaHandle1d = m => (m.x + 2 * m.s < Y1[1] - 0.15 ? m.x + 2 * m.s : m.x - 2 * m.s);

  function draw1d() {
    const p = pl1, c = p.ctx, d = cache.d1;
    p.clear('#fff');
    if (!d) return;
    c.imageSmoothingEnabled = true;
    c.drawImage(heatCanvas, p.sx(0), 0, p.sx(1) - p.sx(0), p.h);
    // 시각 눈금
    c.strokeStyle = '#e4e1da'; c.lineWidth = 1;
    c.beginPath();
    for (const t of [0, 0.25, 0.5, 0.75, 1]) { c.moveTo(p.sx(t), 0); c.lineTo(p.sx(t), p.h); }
    c.stroke();
    const n = d.n;
    if (opt.line1) for (let i = 0; i < n; i++) p.seg(0, d.x0[i], 1, d.x1[i], d.colors[d.destLine[i]] || '#999', 1.4, 0.6);
    if (opt.ode1) {
      c.globalAlpha = 0.9; c.strokeStyle = '#1d1d1f'; c.lineWidth = 1.8 * App.LW;
      for (let i = 0; i < n; i++) {
        c.beginPath();
        c.moveTo(p.sx(0), p.sy(d.frames[i]));
        for (let k = 1; k <= STEPS1; k++) c.lineTo(p.sx(k / STEPS1), p.sy(d.frames[k * n + i]));
        c.stroke();
      }
      c.globalAlpha = 1;
    }
    // 1D 모드 손잡이: t=1 오른쪽에 m±σ 막대, 중심 원, σ 네모
    for (const m of App.state.modes1d) {
      const col = App.color(m), hx = p.sx(1.045);
      c.strokeStyle = col; c.lineWidth = 4;
      c.beginPath(); c.moveTo(hx, p.sy(m.x - m.s)); c.lineTo(hx, p.sy(m.x + m.s)); c.stroke();
      c.fillStyle = '#fff'; c.lineWidth = 2;
      c.beginPath(); c.arc(hx, p.sy(m.x), 5.5, 0, 2 * Math.PI); c.fill(); c.stroke();
      const sy = p.sy(sigmaHandle1d(m));
      c.beginPath(); c.rect(hx - 4, sy - 4, 8, 8); c.fill(); c.stroke();
    }
    p.text('t = 0 (prior)', 6, p.h - 10, { px: true, size: 12, color: '#555' });
    p.text('t = 1 (데이터)', p.sx(1) - 4, p.h - 10, { px: true, size: 12, color: '#555', align: 'right' });
  }

  function readout1d() {
    const d = cache.d1;
    App.$('#a-add1').disabled = App.state.modes1d.length >= 5;
    App.$('#a-del1').disabled = App.state.modes1d.length <= 1;
    if (!d) return;
    const pairs = d.n * (d.n - 1) / 2;
    App.$('#a-read1').innerHTML = '서로 교차하는 쌍 · 직선 경로: <b>' + d.crossLine + '</b> / ' + pairs +
      ' &nbsp;·&nbsp; ODE 궤적: <b class="' + (d.crossOde === 0 ? 'good' : 'warn') + '">' + d.crossOde + '</b> / ' + pairs;
  }

  function attach1dEditing() {
    pl1.drags.push({
      priority: 1,
      hit(px, py) {
        let best = null;
        const hx = pl1.sx(1.045);
        for (const m of App.state.modes1d) {
          const dc = Math.hypot(px - hx, py - pl1.sy(m.x)), dh = Math.hypot(px - hx, py - pl1.sy(sigmaHandle1d(m)));
          if (dh < 10 && (!best || dh < best.dist)) best = { dist: dh, id: m.id, kind: 'sigma' };
          if (dc < 11 && (!best || dc < best.dist)) best = { dist: dc, id: m.id, kind: 'center' };
        }
        return best;
      },
      start(t, y, h) { h.moved = false; },
      move(t, y, h) {
        const m = App.state.modes1d.find(q => q.id === h.id);
        if (!m) return;
        h.moved = true;
        if (h.kind === 'center') App.updateMode1d(h.id, { x: y }, true);
        else App.updateMode1d(h.id, { s: Math.abs(y - m.x) / 2 }, true);
      },
      end(h) { if (h.moved) App.updateMode1d(h.id, {}, false); },
    });
  }

  // ───────────────────────── 2D 평면 ─────────────────────────
  function compute2d(steps, nMax) {
    const g = App.gmm(), n = Math.min(opt.n2, nMax || Infinity);
    const x0 = App.prior(n), xT = App.dataSamples(Math.max(n, 300)).subarray(0, 2 * n);
    const { frames } = FM.integrate(g, LIN, x0, steps, 'rk4', true);
    const destLine = new Uint8Array(n), destOde = new Uint8Array(n), e = steps * 2 * n;
    for (let i = 0; i < n; i++) {
      destLine[i] = FM.assignMode(g, xT[2 * i], xT[2 * i + 1]);
      destOde[i] = FM.assignMode(g, frames[e + 2 * i], frames[e + 2 * i + 1]);
    }
    cache.d2 = { n, steps, x0, xT, frames, destLine, destOde, colors: App.state.modes.map(App.color) };
  }

  // 노이즈 공간 분할: prior 영역의 격자점을 ODE로 보내 도착 모드로 색칠 (행 묶음마다 쉬어 가며 계산)
  async function computeBasin(stale) {
    const g = App.gmm(), G = BASIN.G, R = BASIN.R, pts = new Float64Array(2 * G * G);
    const colors = App.state.modes.map(App.color);
    for (let r = 0; r < G; r++) {
      for (let c = 0; c < G; c++) {
        pts[2 * (r * G + c)] = -R + (c + 0.5) / G * 2 * R;
        pts[2 * (r * G + c) + 1] = R - (r + 0.5) / G * 2 * R;
      }
    }
    const dest = new Uint8Array(G * G), rows = 8;
    for (let r0 = 0; r0 < G; r0 += rows) {
      const sub = pts.subarray(2 * r0 * G, 2 * (r0 + rows) * G);
      const end = FM.integrate(g, LIN, sub, BASIN.steps, 'rk4');
      for (let i = 0; i < rows * G; i++) dest[r0 * G + i] = FM.assignMode(g, end[2 * i], end[2 * i + 1]);
      await App.tick();
      if (stale()) return;
    }
    const cv = document.createElement('canvas');
    cv.width = G; cv.height = G;
    const ctx = cv.getContext('2d'), img = ctx.createImageData(G, G);
    const mass = new Float64Array(g.K), edge = Math.exp(-R * R / 5);
    let tot = 0;
    for (let i = 0; i < G * G; i++) {
      const x = pts[2 * i], y = pts[2 * i + 1], rr = x * x + y * y, phi = Math.exp(-0.5 * rr);
      mass[dest[i]] += phi;
      tot += phi;
      const [cr, cg, cb] = hexRgb(colors[dest[i]]);
      img.data[4 * i] = cr; img.data[4 * i + 1] = cg; img.data[4 * i + 2] = cb;
      // 투명도는 prior 밀도를 따라가다가 반지름 R에서 정확히 0 (네모난 경계가 보이지 않게)
      img.data[4 * i + 3] = Math.round(255 * 0.55 * Math.max(0, (Math.exp(-rr / 5) - edge) / (1 - edge)));
    }
    ctx.putImageData(img, 0, 0);
    // 같은 배정 규칙으로 데이터 표본을 센 비율 (흐름이 prior를 데이터로 옮기면 두 비율이 표본 오차 안에서 같아야 한다)
    const ND = 20000, ds = App.dataSamples(ND), dataFrac = new Float64Array(g.K);
    for (let i = 0; i < ND; i++) dataFrac[FM.assignMode(g, ds[2 * i], ds[2 * i + 1])] += 1 / ND;
    for (let k = 0; k < g.K; k++) mass[k] /= tot;
    cache.basin = cv;
    cache.basinStale = false;
    cache.mass = { prior: mass, data: dataFrac, colors };
  }

  function draw2d() {
    const p = pl2, c = p.ctx, d = cache.d2;
    p.clear('#fff');
    p.drawAxes();
    if (opt.basin && cache.basin) {
      const R = BASIN.R;
      c.imageSmoothingEnabled = false; // 모드 색이 섞여 엉뚱한 색이 생기지 않도록
      c.globalAlpha = cache.basinStale ? 0.25 : 1;
      c.drawImage(cache.basin, p.sx(-R), p.sy(R), p.sx(R) - p.sx(-R), p.sy(-R) - p.sy(R));
      c.globalAlpha = 1;
      c.imageSmoothingEnabled = true;
    }
    p.drawPrior();
    App.drawModes(p, { handles: false });
    if (!d) return;
    const n = d.n, N = d.steps, col = k => d.colors[k] || '#999';
    if (opt.line2) {
      for (let i = 0; i < n; i++) p.seg(d.x0[2 * i], d.x0[2 * i + 1], d.xT[2 * i], d.xT[2 * i + 1], col(d.destLine[i]), 1.4, 0.45);
    }
    if (opt.ode2) {
      const fr = d.frames, st = 2 * n;
      if (opt.color === 'mode') {
        c.lineWidth = 1.8 * App.LW;
        for (let i = 0; i < n; i++) {
          c.strokeStyle = darker(col(d.destOde[i]), 0.7);
          c.beginPath();
          c.moveTo(p.sx(fr[2 * i]), p.sy(fr[2 * i + 1]));
          for (let k = 1; k <= N; k++) c.lineTo(p.sx(fr[k * st + 2 * i]), p.sy(fr[k * st + 2 * i + 1]));
          c.stroke();
        }
      } else {
        c.lineWidth = 2 * App.LW;
        for (let i = 0; i < n; i++) {
          for (let k = 0; k < N; k += 2) {
            const k2 = Math.min(N, k + 2);
            c.strokeStyle = timeColor((k + 1) / N);
            c.beginPath();
            c.moveTo(p.sx(fr[k * st + 2 * i]), p.sy(fr[k * st + 2 * i + 1]));
            c.lineTo(p.sx(fr[k2 * st + 2 * i]), p.sy(fr[k2 * st + 2 * i + 1]));
            c.stroke();
          }
        }
      }
      for (let i = 0; i < n; i++) p.dot(fr[N * st + 2 * i], fr[N * st + 2 * i + 1], 2.2, '#1d1d1f', 0.85);
    }
    for (let i = 0; i < n; i++) p.dot(d.x0[2 * i], d.x0[2 * i + 1], 1.9, '#7a7a7a', 0.9);
    App.drawModes(p, { circles: false });
  }

  function readout2d() {
    const m = cache.mass, box = App.$('#a-read2');
    if (!opt.basin) { box.textContent = '노이즈 공간 분할을 켜면 모드별 prior 질량을 보여 줍니다.'; return; }
    if (!m) { box.textContent = '노이즈 공간 분할을 계산하는 중…'; return; }
    const sw = k => '<i style="display:inline-block;width:10px;height:10px;border-radius:2px;background:' + m.colors[k] + '"></i>';
    const parts = [];
    for (let k = 0; k < m.prior.length; k++) parts.push(sw(k) + ' ' + (100 * m.prior[k]).toFixed(1) + '% / ' + (100 * m.data[k]).toFixed(1) + '%');
    box.innerHTML = '모드별 몫 · <b>노이즈 공간</b>(분할 면적×prior 밀도) / <b>데이터</b>(같은 규칙으로 센 표본 20,000개): ' + parts.join(' &nbsp; ');
  }

  // ───────────────────────── 패널 인터페이스 ─────────────────────────
  P.compute = async function (kinds, stale) {
    if (kinds.includes('data1d') || kinds.includes('seed') || !cache.d1) compute1d();
    if (kinds.includes('data') || kinds.includes('seed') || !cache.d2) {
      compute2d(STEPS2);
      if (!opt.basin) { cache.basin = cache.mass = null; return; } // 꺼져 있으면 옛 분할을 버린다(켤 때 새로 계산)
      cache.basinStale = true; // 새 분할이 나올 때까지 옛 분할은 흐리게
      draw2d();
      await App.tick();
      if (stale()) return;
      await computeBasin(stale);
    }
  };

  P.preview = function (kind) {
    if (kind === 'data1d') compute1d();
    if (kind === 'data') {
      compute2d(30, 60); // 드래그 중에는 표본·스텝을 줄인 미리보기
      cache.basinStale = true;
    }
    App.requestDraw(P);
  };

  P.draw = function () {
    draw1d();
    readout1d();
    draw2d();
    readout2d();
  };

  P.init = function () {
    P.el = App.$('#panel-a');
    pl1 = new App.Plane(App.$('#a-1d'), { xr: [-0.03, 1.09], yr: Y1, aspect: 1, maxVh: 0.55 });
    pl2 = new App.Plane(App.$('#a-2d'), { xr: [-5, 5], yr: [-5, 5], aspect: 1, maxVh: 0.55 });
    pl1.onResize = pl2.onResize = () => App.requestDraw(P);
    attach1dEditing();
    App.attachModeEditing(pl2);

    const bindRange = (id, key, after) => {
      const inp = App.$('#' + id), val = App.$('#' + id + 'v');
      App.on(inp, 'input', () => { opt[key] = +inp.value; val.textContent = inp.value; after(); });
    };
    bindRange('a-n1', 'n1', () => { compute1d(); App.requestDraw(P); });
    bindRange('a-n2', 'n2', () => { compute2d(STEPS2); App.requestDraw(P); });
    const bindCheck = (id, key, after) => {
      const inp = App.$('#' + id);
      App.on(inp, 'change', () => { opt[key] = inp.checked; (after || (() => App.requestDraw(P)))(); });
    };
    bindCheck('a-line1', 'line1');
    bindCheck('a-ode1', 'ode1');
    bindCheck('a-line2', 'line2');
    bindCheck('a-ode2', 'ode2');
    bindCheck('a-basin', 'basin', () => {
      // 이 패널만 다시 계산 (다른 패널까지 다시 계산할 필요 없음)
      if (opt.basin && (!cache.basin || cache.basinStale)) { P.dirty.add('data'); P.gen++; App.schedule(); }
      App.requestDraw(P);
    });
    const colMode = App.$('#a-col-mode'), colTime = App.$('#a-col-time');
    const setColor = v => {
      opt.color = v;
      colMode.setAttribute('aria-pressed', v === 'mode');
      colTime.setAttribute('aria-pressed', v === 'time');
      App.$('#a-time-legend').hidden = v !== 'time';
      App.requestDraw(P);
    };
    App.on(colMode, 'click', () => setColor('mode'));
    App.on(colTime, 'click', () => setColor('time'));
    App.on(App.$('#a-add1'), 'click', App.addMode1d);
    App.on(App.$('#a-del1'), 'click', App.removeMode1d);
  };

  App.registerPanel(P);
  App.panelA = P;
})();
