/* flow.js: 계산 엔진 (화면과 무관한 순수 계산, 전역 이름은 FM 하나)
 *
 * 표기는 강의 Lecture 4 Part III의 flow 시계를 따른다. T = 1.
 *   t = 0: prior N(0, I),  t = 1: 데이터
 *   보간          x_t = a_t x_0 + b_t x_T
 *   조건부 속도    u_t = ȧ_t x_0 + ḃ_t x_T
 *   주변 속도      v_t(x) = E[u_t | x_t = x]
 *   생성 ODE       dx/dt = v_t(x),  x(0) ~ N(0, I)
 * 데이터는 등방 가우시안 혼합 p_data = Σ_k π_k N(m_k, σ_k² I).
 * 점 배열은 [x0, y0, x1, y1, ...] 꼴의 Float64Array로 주고받는다.
 */
(function () {
  'use strict';

  const FM = {};
  const HALF_PI = Math.PI / 2;

  // ─────────────────────────────── 난수 ───────────────────────────────
  // mulberry32: 시드가 같으면 항상 같은 수열 → 패널끼리 같은 표본을 쓰고, 새로고침해도 같은 그림.
  function rng(seed) {
    let s = seed >>> 0;
    let spare = null;
    function uniform() {
      s = (s + 0x6D2B79F5) >>> 0;
      let z = s;
      z = Math.imul(z ^ (z >>> 15), z | 1);
      z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
      return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
    }
    // Box–Muller: 균등 난수 두 개로 표준정규 두 개를 만든다.
    function normal() {
      if (spare !== null) { const v = spare; spare = null; return v; }
      let u = 0;
      while (u === 0) u = uniform();
      const r = Math.sqrt(-2 * Math.log(u)), th = 2 * Math.PI * uniform();
      spare = r * Math.sin(th);
      return r * Math.cos(th);
    }
    return { uniform, normal };
  }

  // ─────────────────────────────── 스케줄 ───────────────────────────────
  const SCHED = {
    // linear: x_t = (1−t) x_0 + t x_T,  u_t = x_T − x_0 (강의의 표준 스케줄)
    linear: { name: 'linear', a: t => 1 - t, b: t => t, da: () => -1, db: () => 1 },
    // cos/sin: a² + b² = 1 (확산 쪽에서 보면 variance preserving)
    trig: {
      name: 'trig',
      a: t => Math.cos(HALF_PI * t), b: t => Math.sin(HALF_PI * t),
      da: t => -HALF_PI * Math.sin(HALF_PI * t), db: t => HALF_PI * Math.cos(HALF_PI * t),
    },
  };

  // ─────────────────────────────── 데이터 (2D GMM) ───────────────────────────────
  // modes: [{x, y, s, w}]  (s = σ_k, w = 혼합 가중치; 생략하면 모두 같음)
  function gmm(modes) {
    const K = modes.length;
    const g = { K, pi: new Float64Array(K), mx: new Float64Array(K), my: new Float64Array(K), s2: new Float64Array(K) };
    let tot = 0;
    for (let k = 0; k < K; k++) {
      const m = modes[k];
      g.pi[k] = m.w == null ? 1 : m.w;
      tot += g.pi[k];
      g.mx[k] = m.x; g.my[k] = m.y; g.s2[k] = m.s * m.s;
    }
    if (!(K > 0 && tot > 0)) throw new Error('gmm: at least one mode with positive weight is required');
    for (let k = 0; k < K; k++) g.pi[k] /= tot;
    return g;
  }

  function dataMean(g) {
    let x = 0, y = 0;
    for (let k = 0; k < g.K; k++) { x += g.pi[k] * g.mx[k]; y += g.pi[k] * g.my[k]; }
    return [x, y];
  }

  function samplePrior(n, r) {
    const out = new Float64Array(2 * n);
    for (let i = 0; i < 2 * n; i++) out[i] = r.normal();
    return out;
  }

  // 성분 k를 확률 π_k로 고른 뒤 m_k + σ_k ε
  function sampleData(g, n, r) {
    const out = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) {
      let u = r.uniform(), k = 0;
      while (k < g.K - 1 && u >= g.pi[k]) { u -= g.pi[k]; k++; }
      const s = Math.sqrt(g.s2[k]);
      out[2 * i] = g.mx[k] + s * r.normal();
      out[2 * i + 1] = g.my[k] + s * r.normal();
    }
    return out;
  }

  // ─────────────────────────────── 시각 t의 상수 묶음 ───────────────────────────────
  // 성분 k가 주어지면 x_t | k ~ N(b m_k, c_k I),  c_k = a² + b² σ_k².
  // 결합 가우시안의 조건부 평균 (Lemma 6), r_k = x − b m_k:
  //   E[x_T | x, k] = m_k + (b σ_k² / c_k) r_k,   E[x_0 | x, k] = (a / c_k) r_k
  // 따라서 성분 속도 v_k(x) = ȧ E[x_0|x,k] + ḃ E[x_T|x,k] = ḃ m_k + γ_k r_k,
  //   γ_k = (a ȧ + b ḃ σ_k²) / c_k  (= ċ_k / 2c_k).
  // 점과 무관한 값은 여기서 한 번만 계산하고 점마다 재사용한다.
  function coeffs(g, sch, t) {
    const a = sch.a(t), b = sch.b(t), da = sch.da(t), db = sch.db(t), K = g.K;
    const co = {
      g, sch, t, a, b, da, db, K,
      c: new Float64Array(K), bmx: new Float64Array(K), bmy: new Float64Array(K),
      dbmx: new Float64Array(K), dbmy: new Float64Array(K), gam: new Float64Array(K),
      inv2c: new Float64Array(K), logn: new Float64Array(K), lw: new Float64Array(K),
    };
    for (let k = 0; k < K; k++) {
      const c = a * a + b * b * g.s2[k];
      co.c[k] = c;
      co.bmx[k] = b * g.mx[k]; co.bmy[k] = b * g.my[k];
      co.dbmx[k] = db * g.mx[k]; co.dbmy[k] = db * g.my[k];
      co.gam[k] = (a * da + b * db * g.s2[k]) / c;
      co.inv2c[k] = 0.5 / c;
      co.logn[k] = Math.log(g.pi[k]) - Math.log(c); // log π_k + 2D 가우시안 정규화 −log c_k (공통 상수 −log 2π 생략)
    }
    return co;
  }

  // 한 점의 주변 속도 v_t(x) = Σ_k w_k(x) v_k(x).
  // 사후확률 w_k(x) ∝ π_k N(x; b m_k, c_k I)는 log-sum-exp로 정규화한다(가장 큰 항을 빼고 exp).
  // out.w(길이 K 배열)가 있으면 사후확률도 적어 준다.
  function velocityAt(co, x, y, out) {
    const K = co.K, lw = co.lw;
    let mx = -Infinity;
    for (let k = 0; k < K; k++) {
      const rx = x - co.bmx[k], ry = y - co.bmy[k];
      const l = co.logn[k] - (rx * rx + ry * ry) * co.inv2c[k];
      lw[k] = l;
      if (l > mx) mx = l;
    }
    let z = 0, vx = 0, vy = 0;
    for (let k = 0; k < K; k++) {
      const e = Math.exp(lw[k] - mx);
      lw[k] = e;
      z += e;
      vx += e * (co.dbmx[k] + co.gam[k] * (x - co.bmx[k]));
      vy += e * (co.dbmy[k] + co.gam[k] * (y - co.bmy[k]));
    }
    out.vx = vx / z;
    out.vy = vy / z;
    if (out.w) for (let k = 0; k < K; k++) out.w[k] = lw[k] / z;
    return out;
  }

  function velocityBatch(co, xs, vs) {
    const o = { vx: 0, vy: 0 }, n = xs.length >> 1;
    for (let i = 0; i < n; i++) {
      velocityAt(co, xs[2 * i], xs[2 * i + 1], o);
      vs[2 * i] = o.vx;
      vs[2 * i + 1] = o.vy;
    }
  }

  // 패널 B 탐침용: 사후확률 w_k, 성분 속도 v_k, 그 가중 평균 v
  function components(co, x, y) {
    const K = co.K, w = new Float64Array(K), vkx = new Float64Array(K), vky = new Float64Array(K);
    const o = velocityAt(co, x, y, { vx: 0, vy: 0, w });
    for (let k = 0; k < K; k++) {
      vkx[k] = co.dbmx[k] + co.gam[k] * (x - co.bmx[k]);
      vky[k] = co.dbmy[k] + co.gam[k] * (y - co.bmy[k]);
    }
    return { w, vkx, vky, vx: o.vx, vy: o.vy };
  }

  // 주변 밀도 p_t(x) = Σ_k π_k N(x; b m_k, c_k I)
  function density(co, x, y) {
    let p = 0;
    for (let k = 0; k < co.K; k++) {
      const rx = x - co.bmx[k], ry = y - co.bmy[k];
      p += Math.exp(co.logn[k] - (rx * rx + ry * ry) * co.inv2c[k]);
    }
    return p / (2 * Math.PI);
  }

  // log p_t(x)를 log-sum-exp로 (density는 먼 점에서 0으로 언더플로할 수 있다)
  function logDensity(co, x, y) {
    const K = co.K, lw = co.lw;
    let mx = -Infinity;
    for (let k = 0; k < K; k++) {
      const rx = x - co.bmx[k], ry = y - co.bmy[k];
      lw[k] = co.logn[k] - (rx * rx + ry * ry) * co.inv2c[k];
      if (lw[k] > mx) mx = lw[k];
    }
    let s = 0;
    for (let k = 0; k < K; k++) s += Math.exp(lw[k] - mx);
    return mx + Math.log(s) - Math.log(2 * Math.PI);
  }

  // score ∇log p_t(x) = −Σ_k w_k(x) (x − b m_k) / c_k
  function score(co, x, y, out) {
    const K = co.K, w = new Float64Array(K);
    velocityAt(co, x, y, { vx: 0, vy: 0, w });
    let sx = 0, sy = 0;
    for (let k = 0; k < K; k++) {
      sx -= w[k] * (x - co.bmx[k]) / co.c[k];
      sy -= w[k] * (y - co.bmy[k]) / co.c[k];
    }
    out.sx = sx; out.sy = sy;
    return out;
  }

  // 데이터 끝(t = 1)에서 점이 속한 모드: argmax_k π_k N(x; m_k, σ_k² I)
  function assignMode(g, x, y) {
    let best = 0, bl = -Infinity;
    for (let k = 0; k < g.K; k++) {
      const rx = x - g.mx[k], ry = y - g.my[k];
      const l = Math.log(g.pi[k]) - Math.log(g.s2[k]) - 0.5 * (rx * rx + ry * ry) / g.s2[k];
      if (l > bl) { bl = l; best = k; }
    }
    return best;
  }

  // ─────────────────────────────── ODE solver ───────────────────────────────
  // dx/dt = v_t(x)를 t = 0 → 1까지 균일 격자 h = 1/N으로 적분한다.
  //   Euler: x ← x + h v(x, t)                                  NFE = N,   전역 오차 O(h)
  //   Heun : x̂ = x + h v(x, t),  x ← x + h/2 [v(x, t) + v(x̂, t+h)]   NFE = 2N,  전역 오차 O(h²)
  //   RK4  : 기준해(정확한 궤적의 대용)                         NFE = 4N,  전역 오차 O(h⁴)
  // record = true면 각 스텝 뒤 위치를 frames에 차례로 담아 { end, frames }를 돌려준다.
  // tEnd(기본 1)를 주면 t = 0 → tEnd까지만 적분한다 (검증용).
  function integrate(g, sch, x0, N, method, record, tEnd) {
    const T1 = tEnd == null ? 1 : tEnd;
    const n2 = x0.length, h = T1 / N;
    const x = Float64Array.from(x0);
    const k1 = new Float64Array(n2), k2 = new Float64Array(n2), k3 = new Float64Array(n2),
      k4 = new Float64Array(n2), tmp = new Float64Array(n2);
    const frames = record ? new Float64Array((N + 1) * n2) : null;
    if (record) frames.set(x, 0);
    for (let i = 0; i < N; i++) {
      const t0 = i * T1 / N, t1 = (i + 1) * T1 / N;
      velocityBatch(coeffs(g, sch, t0), x, k1);
      if (method === 'euler') {
        for (let j = 0; j < n2; j++) x[j] += h * k1[j];
      } else if (method === 'heun') {
        for (let j = 0; j < n2; j++) tmp[j] = x[j] + h * k1[j];
        velocityBatch(coeffs(g, sch, t1), tmp, k2);
        for (let j = 0; j < n2; j++) x[j] += 0.5 * h * (k1[j] + k2[j]);
      } else if (method === 'rk4') {
        const cm = coeffs(g, sch, (i + 0.5) * T1 / N);
        for (let j = 0; j < n2; j++) tmp[j] = x[j] + 0.5 * h * k1[j];
        velocityBatch(cm, tmp, k2);
        for (let j = 0; j < n2; j++) tmp[j] = x[j] + 0.5 * h * k2[j];
        velocityBatch(cm, tmp, k3);
        for (let j = 0; j < n2; j++) tmp[j] = x[j] + h * k3[j];
        velocityBatch(coeffs(g, sch, t1), tmp, k4);
        for (let j = 0; j < n2; j++) x[j] += (h / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]);
      } else {
        throw new Error('unknown method: ' + method);
      }
      if (record) frames.set(x, (i + 1) * n2);
    }
    return record ? { end: x, frames } : x;
  }

  const NFE_PER_STEP = { euler: 1, heun: 2, rk4: 4 };

  // ─────────────────────────────── 1D 판 (패널 A 시공간 그림) ───────────────────────────────
  // modes1d: [{x, s, w}]. 공식은 2D와 같고, 1D 가우시안 정규화가 −½ log c_k인 점만 다르다.
  function gmm1d(modes) {
    const K = modes.length;
    const g = { K, pi: new Float64Array(K), m: new Float64Array(K), s2: new Float64Array(K) };
    let tot = 0;
    for (let k = 0; k < K; k++) {
      g.pi[k] = modes[k].w == null ? 1 : modes[k].w;
      tot += g.pi[k];
      g.m[k] = modes[k].x; g.s2[k] = modes[k].s * modes[k].s;
    }
    for (let k = 0; k < K; k++) g.pi[k] /= tot;
    return g;
  }

  function coeffs1d(g, sch, t) {
    const a = sch.a(t), b = sch.b(t), da = sch.da(t), db = sch.db(t), K = g.K;
    const co = { a, b, da, db, K, bm: new Float64Array(K), dbm: new Float64Array(K), gam: new Float64Array(K),
      inv2c: new Float64Array(K), logn: new Float64Array(K), lw: new Float64Array(K) };
    for (let k = 0; k < K; k++) {
      const c = a * a + b * b * g.s2[k];
      co.bm[k] = b * g.m[k];
      co.dbm[k] = db * g.m[k];
      co.gam[k] = (a * da + b * db * g.s2[k]) / c;
      co.inv2c[k] = 0.5 / c;
      co.logn[k] = Math.log(g.pi[k]) - 0.5 * Math.log(c);
    }
    return co;
  }

  function velocity1d(co, x) {
    const K = co.K, lw = co.lw;
    let mx = -Infinity;
    for (let k = 0; k < K; k++) {
      const r = x - co.bm[k];
      lw[k] = co.logn[k] - r * r * co.inv2c[k];
      if (lw[k] > mx) mx = lw[k];
    }
    let z = 0, v = 0;
    for (let k = 0; k < K; k++) {
      const e = Math.exp(lw[k] - mx);
      z += e;
      v += e * (co.dbm[k] + co.gam[k] * (x - co.bm[k]));
    }
    return v / z;
  }

  function density1d(co, x) {
    let p = 0;
    for (let k = 0; k < co.K; k++) {
      const r = x - co.bm[k];
      p += Math.exp(co.logn[k] - r * r * co.inv2c[k]);
    }
    return p / Math.sqrt(2 * Math.PI);
  }

  // RK4로 1D 궤적들을 적분해 (N+1)×n 프레임을 돌려준다.
  function integrate1d(g, sch, x0, N) {
    const n = x0.length, h = 1 / N;
    const x = Float64Array.from(x0), frames = new Float64Array((N + 1) * n);
    frames.set(x, 0);
    for (let i = 0; i < N; i++) {
      const c0 = coeffs1d(g, sch, i / N), cm = coeffs1d(g, sch, (i + 0.5) / N), c1 = coeffs1d(g, sch, (i + 1) / N);
      for (let j = 0; j < n; j++) {
        const xj = x[j];
        const q1 = velocity1d(c0, xj);
        const q2 = velocity1d(cm, xj + 0.5 * h * q1);
        const q3 = velocity1d(cm, xj + 0.5 * h * q2);
        const q4 = velocity1d(c1, xj + h * q3);
        x[j] = xj + (h / 6) * (q1 + 2 * q2 + 2 * q3 + q4);
      }
      frames.set(x, (i + 1) * n);
    }
    return frames;
  }

  // ─────────────────────────────── 검증용 닫힌 해와 몬테카를로 ───────────────────────────────
  // 검증 (i): 데이터가 단일 가우시안 N(m, σ² I)이면 x̃_t = b_t m + s_t x̃_0,  s_t = √(a_t² + b_t² σ²).
  function gaussClosed(mode, sch, t, x0x, x0y) {
    const a = sch.a(t), b = sch.b(t), s = Math.sqrt(a * a + b * b * mode.s * mode.s);
    return [b * mode.x + s * x0x, b * mode.y + s * x0y];
  }

  // 검증 (ii): 자기정규화 중요도 표집 (SNIS). 닫힌 형태의 조건화 공식을 쓰지 않는 독립 추정.
  //   x_T^(i) ~ p_data,  가중치 ω_i ∝ N(x; b x_T^(i), a² I)  (= x_t | x_T 의 우도)
  //   x_0^(i) = (x − b x_T^(i)) / a,   u^(i) = ȧ x_0^(i) + ḃ x_T^(i)
  //   v̂ = Σ ω_i u^(i) / Σ ω_i,   ESS = (Σω)² / Σω²,   SE_j = √(Σ ω_i² (u_j^(i) − v̂_j)²) / Σω
  // buf = makeMcBuffer(n)에 가중치와 u^(i)를 남겨 두어 화살표 그리기와 손실 계산에 다시 쓴다.
  function makeMcBuffer(n) {
    return { n, w: new Float64Array(n), ux: new Float64Array(n), uy: new Float64Array(n), wsum: 0 };
  }

  function mcVelocity(co, x, y, xT, buf) {
    const n = xT.length >> 1, a = co.a, b = co.b;
    if (buf.w.length < n) throw new Error('mcVelocity: buffer smaller than the sample set');
    buf.n = n;
    buf.wsum = NaN;
    if (!(a > 1e-3)) return null; // t → 1이면 a → 0: 가중치가 퇴화해 정의되지 않는다
    const w = buf.w, ux = buf.ux, uy = buf.uy, inv2a2 = 0.5 / (a * a);
    let mx = -Infinity;
    for (let i = 0; i < n; i++) {
      const dx = x - b * xT[2 * i], dy = y - b * xT[2 * i + 1];
      const l = -(dx * dx + dy * dy) * inv2a2;
      w[i] = l;
      if (l > mx) mx = l;
      ux[i] = co.da * dx / a + co.db * xT[2 * i];
      uy[i] = co.da * dy / a + co.db * xT[2 * i + 1];
    }
    let s0 = 0, s1x = 0, s1y = 0, s2 = 0;
    for (let i = 0; i < n; i++) {
      const e = Math.exp(w[i] - mx);
      w[i] = e;
      s0 += e; s1x += e * ux[i]; s1y += e * uy[i]; s2 += e * e;
    }
    const vx = s1x / s0, vy = s1y / s0;
    let qx = 0, qy = 0, spread = 0;
    for (let i = 0; i < n; i++) {
      const ex = ux[i] - vx, ey = uy[i] - vy, e = w[i];
      qx += e * e * ex * ex;
      qy += e * e * ey * ey;
      spread += e * (ex * ex + ey * ey);
    }
    buf.wsum = s0;
    // spread = Σω‖u − v̂‖² / Σω: 이 점에서 조건부 속도가 평균 둘레로 퍼진 정도 (줄일 수 없는 손실)
    return { vx, vy, ess: s0 * s0 / s2, sex: Math.sqrt(qx) / s0, sey: Math.sqrt(qy) / s0, spread: spread / s0 };
  }

  // 후보 속도 f의 조건부 손실 Σω‖u − f‖² / Σω (Thm 5 시연). 항등식: = spread + ‖f − v̂‖².
  function mcLoss(buf, fx, fy) {
    let s = 0;
    for (let i = 0; i < buf.n; i++) {
      const dx = buf.ux[i] - fx, dy = buf.uy[i] - fy;
      s += buf.w[i] * (dx * dx + dy * dy);
    }
    return s / buf.wsum;
  }

  // ─────────────────────────────── 확산과의 대응 (강의 Part IV) ───────────────────────────────
  // 확산 시계 s = 1 − t (s = 0 데이터, s = 1 prior): α_s = b_{1−s}, σ_s = a_{1−s}.
  //   f(s) = α̇_s / α_s,   g²(s) = 2 σ_s² (σ̇_s/σ_s − α̇_s/α_s)
  // d/ds = −d/dt 이므로 α̇_s = −ḃ_{1−s}, σ̇_s = −ȧ_{1−s}.
  function diffusion(sch, s) {
    const t = 1 - s;
    const al = sch.b(t), sg = sch.a(t), dal = -sch.db(t), dsg = -sch.da(t);
    const f = dal / al;
    // g² = 2σ²(σ̇/σ − f)를 σ로 나누지 않는 꼴로 계산 (데이터 끝 s = 0에서 0·∞ 방지)
    return { f, g2: 2 * (sg * dsg - sg * sg * f), alpha: al, sigma: sg };
  }

  // 스케줄 바꾸기: 같은 짝이면 a x_0 + b x_T = (a + b) · x^lin_τ,  τ = b / (a + b).
  // 그래서 (a, b) 스케줄의 ODE 해는 λ(t) · [linear ODE 해](τ(t)),  λ = a + b.  λ(0) = λ(1) = 1 → 같은 도착점.
  function lambdaMap(sch, t) {
    const a = sch.a(t), b = sch.b(t);
    return { lambda: a + b, tau: b / (a + b) };
  }

  // ─────────────────────────────── 지표 ───────────────────────────────
  // 모드 밖 비율: 모든 모드에서 3σ 원 밖 (min_k ‖x − m_k‖² / σ_k² > 9). 데이터 자체는 e^(−4.5) ≈ 1.1%.
  function offModeFraction(g, pts) {
    const n = pts.length >> 1;
    let off = 0;
    for (let i = 0; i < n; i++) {
      let d = Infinity;
      for (let k = 0; k < g.K; k++) {
        const rx = pts[2 * i] - g.mx[k], ry = pts[2 * i + 1] - g.my[k];
        d = Math.min(d, (rx * rx + ry * ry) / g.s2[k]);
      }
      if (d > 9) off++;
    }
    return off / n;
  }

  // sliced Wasserstein-2: 등간격 nd개 방향(θ_j = jπ/nd)으로 사영해 정렬한 1D 분포끼리의 거리를 평균.
  // 기준 집합은 sliceSorted로 한 번만 사영·정렬해 두고 여러 번 재사용할 수 있다.
  function sliceSorted(B, nd) {
    nd = nd || 32;
    const n = B.length >> 1, data = new Float64Array(nd * n);
    for (let j = 0; j < nd; j++) {
      const c = Math.cos(j * Math.PI / nd), s = Math.sin(j * Math.PI / nd);
      for (let i = 0; i < n; i++) data[j * n + i] = c * B[2 * i] + s * B[2 * i + 1];
      data.subarray(j * n, (j + 1) * n).sort();
    }
    return { nd, n, data };
  }

  function slicedW2(A, B, nd) {
    const ref = B.data ? B : sliceSorted(B, nd);
    const n = A.length >> 1;
    if (n !== ref.n) throw new Error('slicedW2: sets must have the same size');
    const pa = new Float64Array(n);
    let acc = 0;
    for (let j = 0; j < ref.nd; j++) {
      const c = Math.cos(j * Math.PI / ref.nd), s = Math.sin(j * Math.PI / ref.nd);
      for (let i = 0; i < n; i++) pa[i] = c * A[2 * i] + s * A[2 * i + 1];
      pa.sort();
      for (let i = 0; i < n; i++) { const d = pa[i] - ref.data[j * n + i]; acc += d * d; }
    }
    return Math.sqrt(acc / (ref.nd * n));
  }

  // 수렴 차수: 스텝을 N → 2N으로 늘릴 때 샘플별 오차 비 log2(e_N / e_2N)의 중앙값.
  // (평균 오차로 재면 다른 모드로 떨어진 소수 샘플의 큰 오차가 지배해 차수가 흔들린다.)
  function convergenceOrder(g, sch, x0, method, N, ref) {
    const e1 = integrate(g, sch, x0, N, method), e2 = integrate(g, sch, x0, 2 * N, method);
    const n = x0.length >> 1, s = [];
    for (let i = 0; i < n; i++) {
      const a = Math.hypot(e1[2 * i] - ref[2 * i], e1[2 * i + 1] - ref[2 * i + 1]);
      const b = Math.hypot(e2[2 * i] - ref[2 * i], e2[2 * i + 1] - ref[2 * i + 1]);
      if (a > 0 && b > 0) s.push(Math.log2(a / b));
    }
    s.sort((p, q) => p - q);
    const m = s.length;
    return m % 2 ? s[(m - 1) >> 1] : 0.5 * (s[m / 2 - 1] + s[m / 2]);
  }

  // 짝지은 끝점 오차: 같은 출발점에서 나온 두 결과의 평균 거리
  function endpointError(A, B) {
    const n = A.length >> 1;
    let s = 0;
    for (let i = 0; i < n; i++) s += Math.hypot(A[2 * i] - B[2 * i], A[2 * i + 1] - B[2 * i + 1]);
    return s / n;
  }

  // 궤적 길이 ÷ 시작–끝 직선거리 (1이면 직선)의 중앙값. frames: (N+1) × 2n
  function lengthChord(frames, n, N) {
    const r = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      let L = 0;
      for (let i = 0; i < N; i++) {
        const p = i * 2 * n + 2 * j, q = p + 2 * n;
        L += Math.hypot(frames[q] - frames[p], frames[q + 1] - frames[p + 1]);
      }
      const e = N * 2 * n + 2 * j;
      r[j] = L / Math.hypot(frames[e] - frames[2 * j], frames[e + 1] - frames[2 * j + 1]);
    }
    r.sort();
    return n % 2 ? r[(n - 1) >> 1] : 0.5 * (r[n / 2 - 1] + r[n / 2]);
  }

  // 직진성 S (강의 Part V): S = ∫₀¹ E‖(x̃_1 − x̃_0) − v_t(x̃_t)‖² dt.  S = 0이면 1-step Euler가 정확하다.
  // 정확한 분해 (L = ∫|v| dt는 궤적 길이):
  //   S = E[L² − ‖x̃_1 − x̃_0‖²]  (모양: 직선보다 긴 만큼)  +  E ∫(|v_t| − L)² dt  (시간표: 속력이 고르지 않은 만큼)
  // RK4 steps로 궤적을 구하고 시간 적분은 사다리꼴로 한다.
  function straightness(g, sch, x0, steps) {
    const n = x0.length >> 1, N = steps;
    const { frames } = integrate(g, sch, x0, N, 'rk4', true);
    const sp = new Float64Array((N + 1) * n), vx = new Float64Array((N + 1) * n), vy = new Float64Array((N + 1) * n);
    const o = { vx: 0, vy: 0 };
    for (let i = 0; i <= N; i++) {
      const co = coeffs(g, sch, i / N);
      for (let j = 0; j < n; j++) {
        velocityAt(co, frames[i * 2 * n + 2 * j], frames[i * 2 * n + 2 * j + 1], o);
        vx[i * n + j] = o.vx; vy[i * n + j] = o.vy; sp[i * n + j] = Math.hypot(o.vx, o.vy);
      }
    }
    const h = 1 / N, wt = i => (i === 0 || i === N ? 0.5 * h : h);
    let S = 0, shape = 0, timetable = 0;
    for (let j = 0; j < n; j++) {
      const dx = frames[N * 2 * n + 2 * j] - frames[2 * j], dy = frames[N * 2 * n + 2 * j + 1] - frames[2 * j + 1];
      let s = 0, L = 0;
      for (let i = 0; i <= N; i++) {
        const ex = dx - vx[i * n + j], ey = dy - vy[i * n + j];
        s += wt(i) * (ex * ex + ey * ey);
        L += wt(i) * sp[i * n + j];
      }
      let tt = 0;
      for (let i = 0; i <= N; i++) { const e = sp[i * n + j] - L; tt += wt(i) * e * e; }
      S += s; shape += L * L - (dx * dx + dy * dy); timetable += tt;
    }
    return { S: S / n, shape: shape / n, timetable: timetable / n, frames };
  }

  Object.assign(FM, {
    rng, SCHED, gmm, dataMean, samplePrior, sampleData,
    coeffs, velocityAt, velocityBatch, components, density, logDensity, score, assignMode,
    integrate, NFE_PER_STEP,
    gmm1d, coeffs1d, velocity1d, density1d, integrate1d,
    gaussClosed, makeMcBuffer, mcVelocity, mcLoss,
    diffusion, lambdaMap,
    offModeFraction, sliceSorted, slicedW2, convergenceOrder, endpointError, lengthChord, straightness,
  });
  window.FM = FM;
})();
