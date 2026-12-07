/* test.js: js/flow.js 단위 테스트. tests/test.html을 브라우저로 열면 결과가 보인다.
 * (1) tests/reference.py(numpy 독립 구현)가 만든 기대값과 대조
 * (2) 엔진 혼자서도 성립해야 하는 수학적 성질(자기 일관성)
 */
(function () {
  'use strict';

  const lines = [];
  let pass = 0, fail = 0;
  function check(name, ok, detail) {
    if (ok) pass++; else fail++;
    lines.push((ok ? 'PASS  ' : 'FAIL  ') + name + (detail ? '   [' + detail + ']' : ''));
  }
  const err = (a, b) => Math.abs(a - b) / Math.max(1, Math.abs(b)); // 큰 값은 상대, 작은 값은 절대 오차
  const fmt = x => (typeof x === 'number' ? x.toExponential(2) : String(x));
  function maxErr(A, B) { let m = 0; for (let i = 0; i < B.length; i++) m = Math.max(m, err(A[i], B[i])); return m; }

  const F = window.FIXTURES, S = FM.SCHED, G = {};
  for (const name in F.presets) G[name] = FM.gmm(F.presets[name]);

  function run(name, fn) {
    try { fn(); } catch (e) { check(name, false, 'exception: ' + e.message); }
  }

  // ───────────────────────── (1) 기준 구현과 대조 ─────────────────────────
  run('reference: velocity/posterior/density/score', () => {
    let ev = 0, ew = 0, ep = 0, es = 0;
    for (const c of F.cases) {
      const g = G[c.preset], co = FM.coeffs(g, S[c.sched], c.t);
      F.points.forEach(([x, y], i) => {
        const w = new Float64Array(g.K);
        const o = FM.velocityAt(co, x, y, { vx: 0, vy: 0, w });
        ev = Math.max(ev, err(o.vx, c.v[i][0]), err(o.vy, c.v[i][1]));
        for (let k = 0; k < g.K; k++) ew = Math.max(ew, Math.abs(w[k] - c.w[i][k]));
        ep = Math.max(ep, err(FM.logDensity(co, x, y), c.logp[i]));
        const dens = FM.density(co, x, y);
        if (dens > 1e-250) ep = Math.max(ep, err(Math.log(dens), c.logp[i]));
        const s = FM.score(co, x, y, {});
        es = Math.max(es, err(s.sx, c.score[i][0]), err(s.sy, c.score[i][1]));
      });
    }
    check('velocity v_t vs reference (' + F.cases.length * F.points.length + ' cases)', ev < 1e-9, fmt(ev));
    check('posterior w_k vs reference', ew < 1e-9, fmt(ew));
    check('log density vs reference', ep < 1e-9, fmt(ep));
    check('score vs reference', es < 1e-9, fmt(es));
  });

  run('reference: solvers', () => {
    let e = 0;
    for (const c of F.solve) {
      const end = FM.integrate(G[c.preset], S[c.sched], Float64Array.from(c.x0), c.N, c.method);
      e = Math.max(e, maxErr(end, c.end));
    }
    check('Euler/Heun/RK4 endpoints vs reference (' + F.solve.length + ' runs)', e < 1e-9, fmt(e));
  });

  run('reference: diffusion coefficients', () => {
    let e = 0;
    for (const c of F.diffusion) {
      const d = FM.diffusion(S[c.sched], c.s);
      e = Math.max(e, err(d.f, c.f), err(d.g2, c.g2));
    }
    check('f(s), g2(s): general formula vs per-schedule closed forms', e < 1e-9, fmt(e));
  });

  run('reference: single-Gaussian closed form', () => {
    let e = 0;
    const mode = F.presets.single[0];
    for (const c of F.gauss) {
      for (let i = 0; i < c.x0.length / 2; i++) {
        const p = FM.gaussClosed(mode, S[c.sched], c.t, c.x0[2 * i], c.x0[2 * i + 1]);
        e = Math.max(e, err(p[0], c.x[2 * i]), err(p[1], c.x[2 * i + 1]));
      }
    }
    check('gaussClosed vs reference', e < 1e-12, fmt(e));
  });

  run('reference: 1D', () => {
    let ev = 0, ep = 0;
    for (const c of F.oned) {
      const co = FM.coeffs1d(FM.gmm1d(c.modes), S[c.sched], c.t);
      c.x.forEach((x, i) => {
        ev = Math.max(ev, err(FM.velocity1d(co, x), c.v[i]));
        ep = Math.max(ep, err(Math.log(FM.density1d(co, x)), Math.log(c.p[i])));
      });
    }
    check('1D velocity vs reference (generic-d code with d=1)', ev < 1e-9, fmt(ev));
    check('1D density vs reference', ep < 1e-9, fmt(ep));
  });

  run('reference: Monte Carlo', () => {
    let e = 0;
    for (const c of F.mc) {
      const co = FM.coeffs(G[c.preset], S[c.sched], c.t), n = c.xT.length / 2;
      const r = FM.mcVelocity(co, c.x[0], c.x[1], Float64Array.from(c.xT), FM.makeMcBuffer(n));
      e = Math.max(e, err(r.vx, c.v[0]), err(r.vy, c.v[1]), err(r.ess, c.ess) / 10,
        err(r.sex, c.se[0]), err(r.sey, c.se[1]), err(r.spread, c.spread));
    }
    check('SNIS estimate, ESS, SE, spread vs reference', e < 1e-9, fmt(e));
  });

  run('reference: straightness', () => {
    let e = 0;
    for (const c of F.straight) {
      const n = c.x0.length / 2, r = FM.straightness(G[c.preset], S[c.sched], Float64Array.from(c.x0), c.N);
      e = Math.max(e, err(r.S, c.S), err(r.shape, c.shape), err(r.timetable, c.timetable),
        err(FM.lengthChord(r.frames, n, c.N), c.lengthChord));
    }
    check('S, shape, timetable, length/chord vs reference', e < 1e-9, fmt(e));
  });

  run('reference: metrics', () => {
    const v = FM.slicedW2(Float64Array.from(F.sw.A), Float64Array.from(F.sw.B), F.sw.nd);
    check('sliced W2 (32 directions) vs reference', err(v, F.sw.value) < 1e-12, fmt(err(v, F.sw.value)));
    const o = F.offmode[0];
    const f = FM.offModeFraction(G[o.preset], Float64Array.from(o.pts));
    check('off-mode fraction vs reference', f === o.frac, f + ' vs ' + o.frac);
  });

  // ───────────────────────── (2) 자기 일관성 ─────────────────────────
  const multi = ['avoid2', 'tri3', 'ring8', 'weighted'];
  const r = FM.rng(7);
  const X0 = FM.samplePrior(60, r);

  run('posterior normalisation and stability', () => {
    const g = FM.gmm([{ x: -2, y: 1, s: 0.1 }, { x: 2.5, y: -1, s: 0.1 }, { x: 0, y: 3, s: 0.1 }]);
    let ok = true, sumErr = 0;
    for (const t of [0, 0.5, 0.999, 1]) {
      const co = FM.coeffs(g, S.linear, t);
      for (const [x, y] of [[50, -50], [0, 0], [-40, 3], [1e3, 1e3]]) {
        const w = new Float64Array(3), o = FM.velocityAt(co, x, y, { vx: 0, vy: 0, w });
        ok = ok && isFinite(o.vx) && isFinite(o.vy);
        sumErr = Math.max(sumErr, Math.abs(w[0] + w[1] + w[2] - 1));
      }
    }
    check('log-sum-exp: finite velocity far from tiny modes (sigma=0.1)', ok);
    check('posterior sums to 1', sumErr < 1e-12, fmt(sumErr));
  });

  run('special values at t=0 and t=1', () => {
    let e = 0;
    for (const name of multi) {
      const g = G[name], [mx, my] = FM.dataMean(g);
      const l0 = FM.coeffs(g, S.linear, 0), l1 = FM.coeffs(g, S.linear, 1);
      const q0 = FM.coeffs(g, S.trig, 0), q1 = FM.coeffs(g, S.trig, 1);
      for (const [x, y] of F.points) {
        const o = { vx: 0, vy: 0 };
        FM.velocityAt(l0, x, y, o); e = Math.max(e, Math.abs(o.vx - (mx - x)), Math.abs(o.vy - (my - y)));
        FM.velocityAt(l1, x, y, o); e = Math.max(e, Math.abs(o.vx - x), Math.abs(o.vy - y));
        FM.velocityAt(q0, x, y, o); e = Math.max(e, Math.abs(o.vx - Math.PI / 2 * mx), Math.abs(o.vy - Math.PI / 2 * my));
        FM.velocityAt(q1, x, y, o); e = Math.max(e, Math.abs(o.vx), Math.abs(o.vy));
      }
    }
    check('v_0 = E[x_T]-x (linear), (pi/2)E[x_T] (trig); v_1 = x (linear), 0 (trig)', e < 1e-12, fmt(e));
  });

  run('few-step closed forms', () => {
    let e = 0;
    for (const name of multi) {
      const g = G[name], [mx, my] = FM.dataMean(g);
      const cases = [
        ['euler', 'linear', (x, i) => (i % 2 ? my : mx)],
        ['euler', 'trig', (x, i) => x + Math.PI / 2 * (i % 2 ? my : mx)],
        ['heun', 'linear', (x, i) => (i % 2 ? my : mx) + x / 2],
        ['heun', 'trig', (x, i) => x + Math.PI / 4 * (i % 2 ? my : mx)],
      ];
      for (const [m, s, want] of cases) {
        const end = FM.integrate(g, S[s], X0, 1, m);
        for (let i = 0; i < X0.length; i++) e = Math.max(e, Math.abs(end[i] - want(X0[i], i)));
      }
    }
    check('1 step: Euler-lin = E[x_T], Euler-trig = x0+(pi/2)E, Heun-lin = E+x0/2, Heun-trig = x0+(pi/4)E', e < 1e-12, fmt(e));
  });

  run('verification (i): single Gaussian', () => {
    const mode = F.presets.single[0], g = G.single;
    let e = 0;
    for (const s of ['linear', 'trig']) {
      const { frames } = FM.integrate(g, S[s], X0, 200, 'rk4', true);
      for (const i of [50, 100, 150, 200]) {
        for (let j = 0; j < X0.length / 2; j++) {
          const p = FM.gaussClosed(mode, S[s], i / 200, X0[2 * j], X0[2 * j + 1]);
          const q = i * X0.length + 2 * j;
          e = Math.max(e, Math.abs(frames[q] - p[0]), Math.abs(frames[q + 1] - p[1]));
        }
      }
    }
    check('RK4x200 trajectory = b_t m + s_t x0 (whole path, both schedules)', e < 1e-8, fmt(e));
  });

  run('verification (ii): Monte Carlo z-scores', () => {
    let zmax = 0, essMin = Infinity, cnt = 0;
    const rr = FM.rng(11);
    for (const name of ['avoid2', 'tri3', 'ring8']) {
      const g = G[name], xT = FM.sampleData(g, 200000, rr), buf = FM.makeMcBuffer(200000);
      for (const t of [0.3, 0.6, 0.85]) {
        const co = FM.coeffs(g, S.linear, t);
        const q0 = FM.samplePrior(5, rr), qT = FM.sampleData(g, 5, rr);
        for (let i = 0; i < 5; i++) {
          const x = co.a * q0[2 * i] + co.b * qT[2 * i], y = co.a * q0[2 * i + 1] + co.b * qT[2 * i + 1];
          const m = FM.mcVelocity(co, x, y, xT, buf), o = FM.velocityAt(co, x, y, { vx: 0, vy: 0 });
          zmax = Math.max(zmax, Math.abs(m.vx - o.vx) / m.sex, Math.abs(m.vy - o.vy) / m.sey);
          essMin = Math.min(essMin, m.ess);
          cnt++;
        }
      }
    }
    check('closed-form v vs SNIS mean: max z < 4.5 and ESS >= 100 (' + cnt + ' points, n=200k, linear)',
      zmax < 4.5 && essMin >= 100, 'z ' + zmax.toFixed(2) + ', ESS ' + Math.round(essMin));
    // 같은 검사를 trig 스케줄에서
    let ztrig = 0, essT = Infinity;
    const g = G.tri3, xT = FM.sampleData(g, 200000, rr), buf = FM.makeMcBuffer(200000);
    for (const t of [0.3, 0.6, 0.85]) {
      const co = FM.coeffs(g, S.trig, t), q0 = FM.samplePrior(5, rr), qT = FM.sampleData(g, 5, rr);
      for (let i = 0; i < 5; i++) {
        const x = co.a * q0[2 * i] + co.b * qT[2 * i], y = co.a * q0[2 * i + 1] + co.b * qT[2 * i + 1];
        const m = FM.mcVelocity(co, x, y, xT, buf), o = FM.velocityAt(co, x, y, { vx: 0, vy: 0 });
        ztrig = Math.max(ztrig, Math.abs(m.vx - o.vx) / m.sex, Math.abs(m.vy - o.vy) / m.sey);
        essT = Math.min(essT, m.ess);
      }
    }
    check('closed-form v vs SNIS mean on the trig schedule (15 points)', ztrig < 4.5 && essT >= 100, 'z ' + ztrig.toFixed(2) + ', ESS ' + Math.round(essT));
  });

  run('verification (iii): FM = PF-ODE', () => {
    let e = 0;
    for (const name of multi) {
      for (const s of ['linear', 'trig']) {
        for (const t of [0.05, 0.3, 0.7, 0.95]) {
          const co = FM.coeffs(G[name], S[s], t), a = co.a, b = co.b, da = co.da, db = co.db;
          for (const [x, y] of F.points) {
            const o = FM.velocityAt(co, x, y, { vx: 0, vy: 0 }), sc = FM.score(co, x, y, {});
            const k = a * a * (db / b - da / a);
            e = Math.max(e, err(o.vx, db / b * x + k * sc.sx), err(o.vy, db / b * y + k * sc.sy));
          }
        }
      }
    }
    check('v = (db/b) x + a^2 (db/b - da/a) grad log p_t', e < 1e-10, fmt(e));
  });

  run('verification (iv)-(vi)', () => {
    let e4 = 0, e5 = 0, e5p = 0;
    const slopes = [];
    for (const name of multi) {
      const g = G[name], [mx, my] = FM.dataMean(g);
      const one = FM.integrate(g, S.linear, X0, 1, 'euler');
      for (let i = 0; i < X0.length; i++) e4 = Math.max(e4, Math.abs(one[i] - (i % 2 ? my : mx)));
      const lin = FM.integrate(g, S.linear, X0, 400, 'rk4'), tri = FM.integrate(g, S.trig, X0, 400, 'rk4');
      e5 = Math.max(e5, maxErr(lin, tri));
      for (const t of [0.2, 0.5, 0.8]) {
        const L = FM.lambdaMap(S.trig, t);
        const xt = FM.integrate(g, S.trig, X0, 300, 'rk4', false, t);
        const xl = FM.integrate(g, S.linear, X0, 300, 'rk4', false, L.tau);
        for (let i = 0; i < X0.length; i++) e5p = Math.max(e5p, Math.abs(xt[i] - L.lambda * xl[i]));
      }
    }
    // (vi) 수렴 차수: 프리셋 + UI 범위 안의 무작위 데이터(σ ∈ [0.1, 2], K ≤ 8), 샘플별 기울기의 중앙값
    const datasets = multi.map(n => G[n]), rr = FM.rng(2024);
    for (let d = 0; d < 12; d++) {
      const K = 1 + Math.floor(rr.uniform() * 8), modes = [];
      for (let k = 0; k < K; k++) modes.push({ x: (rr.uniform() * 2 - 1) * 4.5, y: (rr.uniform() * 2 - 1) * 4.5, s: 0.1 * Math.pow(20, rr.uniform()) });
      datasets.push(FM.gmm(modes));
    }
    const X200 = FM.samplePrior(200, FM.rng(77));
    for (const g of datasets) {
      for (const s of ['linear', 'trig']) {
        const ref = FM.integrate(g, S[s], X200, 400, 'rk4');
        for (const m of ['euler', 'heun']) slopes.push([m, FM.convergenceOrder(g, S[s], X200, m, 20, ref)]);
      }
    }
    check('(iv) linear 1-step Euler lands every sample on E[x_T]', e4 < 1e-12, fmt(e4));
    check('(v) linear and trig endpoints coincide (RK4x400)', e5 < 1e-6, fmt(e5));
    check('(v) whole path: x_trig(t) = lambda(t) x_lin(tau(t))', e5p < 1e-6, fmt(e5p));
    const eu = slopes.filter(s => s[0] === 'euler').map(s => s[1]), he = slopes.filter(s => s[0] === 'heun').map(s => s[1]);
    const rng2 = v => Math.min(...v).toFixed(2) + '..' + Math.max(...v).toFixed(2);
    check('(vi) Euler order in [0.8, 1.3] (median per-sample slope, ' + eu.length + ' runs incl. random data)', eu.every(v => v > 0.8 && v < 1.3), rng2(eu));
    check('(vi) Heun order in [1.5, 2.3] (median per-sample slope, ' + he.length + ' runs incl. random data)', he.every(v => v > 1.5 && v < 2.3), rng2(he));
  });

  run('1D ordering', () => {
    const g1 = FM.gmm1d([{ x: -2, s: 0.4 }, { x: 2, s: 0.4 }]), n = 40, x0 = new Float64Array(n), rr = FM.rng(3);
    for (let i = 0; i < n; i++) x0[i] = rr.normal();
    x0.sort();
    const N = 200, fr = FM.integrate1d(g1, S.linear, x0, N);
    let ok = true;
    for (let i = 0; i <= N && ok; i++) for (let j = 1; j < n; j++) if (!(fr[i * n + j] > fr[i * n + j - 1])) { ok = false; break; }
    check('1D ODE trajectories keep their order at every t (no crossing)', ok);
  });

  run('S decomposition and Thm 5 identity', () => {
    let e = 0;
    for (const name of ['avoid2', 'ring8']) {
      for (const s of ['linear', 'trig']) {
        const q = FM.straightness(G[name], S[s], X0, 400);
        e = Math.max(e, Math.abs(q.S - (q.shape + q.timetable)) / q.S);
      }
    }
    check('S = shape + timetable (trapezoid, N=400)', e < 2e-4, fmt(e));
    const co = FM.coeffs(G.tri3, S.linear, 0.5), xT = FM.sampleData(G.tri3, 5000, FM.rng(5)), buf = FM.makeMcBuffer(5000);
    const m = FM.mcVelocity(co, 0.3, 0.8, xT, buf);
    let e2 = 0;
    for (const [fx, fy] of [[0, 0], [1.5, -2], [m.vx, m.vy], [-3, 4]]) {
      const want = m.spread + (fx - m.vx) ** 2 + (fy - m.vy) ** 2;
      e2 = Math.max(e2, Math.abs(FM.mcLoss(buf, fx, fy) - want) / want);
    }
    check('Thm 5: conditional loss = spread + |f - v_hat|^2', e2 < 1e-10, fmt(e2));
  });

  run('lambda map and compatibility', () => {
    const a = FM.lambdaMap(S.trig, 0), b = FM.lambdaMap(S.trig, 1), c = FM.lambdaMap(S.trig, 0.5);
    check('lambda(0) = lambda(1) = 1, tau(0) = 0, tau(1) = 1, lambda(1/2) = sqrt 2',
      Math.abs(a.lambda - 1) < 1e-15 && Math.abs(b.lambda - 1) < 1e-15 && a.tau === 0 && Math.abs(b.tau - 1) < 1e-15 &&
      Math.abs(c.lambda - Math.SQRT2) < 1e-15);
    let ok = true;
    for (let i = 1; i < 1000; i++) for (const s of ['linear', 'trig']) ok = ok && FM.diffusion(S[s], i / 1000).g2 > 0;
    check('compatibility: g2(s) > 0 on (0,1) for both schedules', ok);
    const d = FM.diffusion(S.trig, 0.4);
    check('trig is VP: g2 = -2f', Math.abs(d.g2 + 2 * d.f) < 1e-12, fmt(Math.abs(d.g2 + 2 * d.f)));
  });

  run('sampling', () => {
    const g = G.weighted, n = 40000, xs = FM.sampleData(g, n, FM.rng(9)), [mx, my] = FM.dataMean(g);
    let sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sx += xs[2 * i]; sy += xs[2 * i + 1]; }
    const z = Math.max(Math.abs(sx / n - mx), Math.abs(sy / n - my)) / (2.5 / Math.sqrt(n));
    check('sampleData mean matches dataMean (weighted mixture)', z < 4.5, 'z ' + z.toFixed(2));
    const g1 = FM.gmm([{ x: 1, y: -2, s: 0.7 }]), ys = FM.sampleData(g1, n, FM.rng(10));
    let vx = 0, vy = 0;
    for (let i = 0; i < n; i++) { vx += (ys[2 * i] - 1) ** 2; vy += (ys[2 * i + 1] + 2) ** 2; }
    const zv = Math.max(Math.abs(vx / n - 0.49), Math.abs(vy / n - 0.49)) / (0.49 * Math.sqrt(2 / n));
    check('sampleData variance = sigma^2 (single mode, sigma 0.7)', zv < 4.5, 'z ' + zv.toFixed(2));
    const a = FM.samplePrior(10, FM.rng(5)), b = FM.samplePrior(10, FM.rng(5));
    check('same seed reproduces the same samples', a.every((v, i) => v === b[i]));
  });

  // ───────────────────────── (3) 독립적인 수학적 성질 (M1 검토 반영) ─────────────────────────
  run('components and assignMode', () => {
    let e1 = 0, e2 = 0, mism = 0;
    const rr = FM.rng(31), h = 1e-5;
    for (const name of multi) {
      const g = G[name];
      for (const s of ['linear', 'trig']) {
        for (const t of [0.1, 0.45, 0.8]) {
          const co = FM.coeffs(g, S[s], t), cp = FM.coeffs(g, S[s], t + h), cm = FM.coeffs(g, S[s], t - h);
          for (let i = 0; i < 6; i++) {
            const x = (rr.uniform() * 2 - 1) * 4, y = (rr.uniform() * 2 - 1) * 4, c = FM.components(co, x, y);
            let sx = 0, sy = 0;
            for (let k = 0; k < g.K; k++) {
              sx += c.w[k] * c.vkx[k]; sy += c.w[k] * c.vky[k];
              // 성분 흐름 사상 b_t m_k + √c_k(t) z 의 시간 미분 (z는 이 점을 지나는 값으로 고정)
              const zx = (x - co.bmx[k]) / Math.sqrt(co.c[k]), zy = (y - co.bmy[k]) / Math.sqrt(co.c[k]);
              const px = cp.bmx[k] + Math.sqrt(cp.c[k]) * zx, mxp = cm.bmx[k] + Math.sqrt(cm.c[k]) * zx;
              const py = cp.bmy[k] + Math.sqrt(cp.c[k]) * zy, myp = cm.bmy[k] + Math.sqrt(cm.c[k]) * zy;
              e2 = Math.max(e2, err(c.vkx[k], (px - mxp) / (2 * h)), err(c.vky[k], (py - myp) / (2 * h)));
            }
            e1 = Math.max(e1, err(sx, c.vx), err(sy, c.vy));
          }
        }
      }
      const c1 = FM.coeffs(g, S.linear, 1);
      for (let i = 0; i < 400; i++) {
        const x = (rr.uniform() * 2 - 1) * 5, y = (rr.uniform() * 2 - 1) * 5, w = FM.components(c1, x, y).w;
        let am = 0;
        for (let k = 1; k < g.K; k++) if (w[k] > w[am]) am = k;
        if (am !== FM.assignMode(g, x, y)) mism++;
      }
    }
    check('components: sum_k w_k v_k = v', e1 < 1e-12, fmt(e1));
    check('components: v_k = d/dt of the component flow map b_t m_k + sqrt(c_k) z', e2 < 1e-6, fmt(e2));
    check('assignMode = argmax of the t=1 posterior', mism === 0, mism + ' mismatches');
  });

  run('continuity equation', () => {
    // ∂_t log p + ∇·v + v·∇log p = 0  (유한차분; log p는 density에서, 속도장과 독립적인 경로)
    let worst = 0;
    const rr = FM.rng(41), d = 1e-4;
    const lp = (g, s, t, x, y) => Math.log(FM.density(FM.coeffs(g, S[s], t), x, y));
    const sharp = FM.gmm([{ x: -2, y: 1, s: 0.1 }, { x: 2, y: 2, s: 0.15 }, { x: 0, y: -3, s: 0.3 }]);
    for (const g of [G.avoid2, G.ring8, G.weighted, sharp]) {
      for (const s of ['linear', 'trig']) {
        for (const t of [0.05, 0.3, 0.6, 0.9, 0.97]) {
          const co = FM.coeffs(g, S[s], t), q0 = FM.samplePrior(4, rr), qT = FM.sampleData(g, 4, rr);
          for (let i = 0; i < 4; i++) {
            const x = co.a * q0[2 * i] + co.b * qT[2 * i], y = co.a * q0[2 * i + 1] + co.b * qT[2 * i + 1];
            const o = FM.velocityAt(co, x, y, { vx: 0, vy: 0 }), sc = FM.score(co, x, y, {});
            const vxp = FM.velocityAt(co, x + d, y, { vx: 0, vy: 0 }).vx, vxm = FM.velocityAt(co, x - d, y, { vx: 0, vy: 0 }).vx;
            const vyp = FM.velocityAt(co, x, y + d, { vx: 0, vy: 0 }).vy, vym = FM.velocityAt(co, x, y - d, { vx: 0, vy: 0 }).vy;
            const dt = (lp(g, s, t + d, x, y) - lp(g, s, t - d, x, y)) / (2 * d);
            const div = (vxp - vxm) / (2 * d) + (vyp - vym) / (2 * d), adv = o.vx * sc.sx + o.vy * sc.sy;
            worst = Math.max(worst, Math.abs(dt + div + adv) / (Math.abs(dt) + Math.abs(div) + Math.abs(adv) + 1e-12));
          }
        }
      }
    }
    check('continuity equation residual (relative, finite differences, incl. sigma=0.1)', worst < 1e-5, fmt(worst));
  });

  run('1D quantile map', () => {
    // 1D에서 ODE 사상은 단조이므로 분위수 사상 F⁻¹(Φ(x0))와 같아야 한다
    const erfc = x => { // Numerical Recipes erfcc (상대오차 < 1.2e-7)
      const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
      const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
        t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
      return x >= 0 ? r : 2 - r;
    };
    const Phi = z => 0.5 * erfc(-z / Math.SQRT2);
    const modes = [{ x: -2, s: 0.4 }, { x: 1.5, s: 0.7, w: 2 }], g1 = FM.gmm1d(modes);
    const F = x => { let s = 0; for (let k = 0; k < g1.K; k++) s += g1.pi[k] * Phi((x - g1.m[k]) / Math.sqrt(g1.s2[k])); return s; };
    const x0 = Float64Array.from([-2.1, -1.2, -0.5, 0, 0.3, 0.9, 1.7, 2.4]);
    let e = 0;
    for (const s of ['linear', 'trig']) {
      const fr = FM.integrate1d(g1, S[s], x0, 400), n = x0.length;
      for (let i = 0; i < n; i++) {
        const u = Phi(x0[i]);
        let lo = -10, hi = 10;
        for (let it = 0; it < 80; it++) { const mid = 0.5 * (lo + hi); if (F(mid) < u) lo = mid; else hi = mid; }
        e = Math.max(e, Math.abs(fr[400 * n + i] - 0.5 * (lo + hi)));
      }
    }
    check('1D ODE map = quantile (optimal transport) map F^-1(Phi(x0)), both schedules', e < 1e-4, fmt(e));
  });

  run('single-Gaussian S closed form', () => {
    // x̃_t = b m + s_t x̃_0 이므로 Δ − v = (1 − ḃ) m + ((σ−1) − ṡ) x̃_0.  표본 모멘트로 쓴 정확한 식과 비교
    const mode = { x: 2, y: 1, s: 0.6 }, g = FM.gmm([mode]), sig = mode.s;
    let e = 0;
    for (const s of ['linear', 'trig']) {
      const sch = S[s], M = 20000;
      let A = 0, B = 0, C = 0;
      for (let i = 0; i <= M; i++) {
        const t = i / M, a = sch.a(t), b = sch.b(t), da = sch.da(t), db = sch.db(t);
        const st = Math.sqrt(a * a + b * b * sig * sig), ds = (a * da + b * db * sig * sig) / st;
        const w = (i === 0 || i === M ? 1 : i % 2 ? 4 : 2) / (3 * M), p = 1 - db, q = (sig - 1) - ds;
        A += w * p * p; B += w * q * q; C += w * p * q;
      }
      const n = X0.length / 2;
      let m2 = 0, dot = 0;
      for (let i = 0; i < n; i++) { m2 += X0[2 * i] ** 2 + X0[2 * i + 1] ** 2; dot += mode.x * X0[2 * i] + mode.y * X0[2 * i + 1]; }
      const want = A * (mode.x ** 2 + mode.y ** 2) + 2 * C * dot / n + B * m2 / n;
      e = Math.max(e, Math.abs(FM.straightness(g, sch, X0, 400).S - want) / want);
    }
    check('straightness S vs single-Gaussian closed form', e < 1e-4, fmt(e));
  });

  run('API contracts', () => {
    const co = FM.coeffs(G.tri3, S.linear, 0.5), big = FM.makeMcBuffer(3000);
    FM.mcVelocity(co, 0.2, 0.1, FM.sampleData(G.tri3, 3000, FM.rng(1)), big);
    const r = FM.mcVelocity(co, 0.2, 0.1, FM.sampleData(G.tri3, 500, FM.rng(2)), big); // 큰 버퍼를 작은 표본에 재사용
    const lossAtMean = FM.mcLoss(big, r.vx, r.vy);
    check('MC buffer reused with fewer samples: loss at v_hat = spread', Math.abs(lossAtMean - r.spread) < 1e-12 * Math.max(1, r.spread), fmt(Math.abs(lossAtMean - r.spread)));
    let threw = false;
    try { FM.mcVelocity(co, 0, 0, FM.sampleData(G.tri3, 10, FM.rng(3)), FM.makeMcBuffer(5)); } catch (_) { threw = true; }
    check('MC buffer smaller than the sample set throws', threw);
    threw = false;
    try { FM.gmm([]); } catch (_) { threw = true; }
    check('gmm() with no modes throws', threw);
    const A = FM.samplePrior(300, FM.rng(4)), B = FM.sampleData(G.avoid2, 300, FM.rng(5));
    check('slicedW2 with presorted reference = direct', FM.slicedW2(A, FM.sliceSorted(B, 32)) === FM.slicedW2(A, B, 32));
    const d0 = FM.diffusion(S.linear, 0), dT = FM.diffusion(S.trig, 0);
    check('diffusion at the data end s=0: g2 = 0 (up to rounding), finite f', Math.abs(d0.g2) < 1e-12 && Math.abs(dT.g2) < 1e-12 && isFinite(d0.f) && isFinite(dT.f), 'linear ' + d0.g2 + ', trig ' + dT.g2);
    const c1 = FM.coeffs(G.ring8, S.linear, 1);
    let e = 0;
    for (const [x, y] of [[1e3, -1e3], [50, 50], [-7, 0.3]]) {
      const o = FM.velocityAt(c1, x, y, { vx: 0, vy: 0 });
      e = Math.max(e, Math.abs(o.vx - x) / Math.abs(x), Math.abs(o.vy - y) / Math.abs(y));
    }
    check('linear v_1(x) = x exactly, even far from every mode', e < 1e-12, fmt(e));
  });

  lines.unshift((fail ? 'FAILED ' : 'ALL PASSED ') + pass + ' passed, ' + fail + ' failed', '');
  const out = document.getElementById('out');
  out.textContent = lines.join('\n');
  out.className = fail ? 'fail' : 'pass';
  document.title = (fail ? 'FAIL ' : 'PASS ') + pass + '/' + (pass + fail);
  document.body.dataset.pass = pass;
  document.body.dataset.fail = fail;
  document.body.dataset.done = '1';
})();
