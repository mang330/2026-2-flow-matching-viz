/* panel-b.js: 패널 B. 속도장, 탐침의 성분 속도와 사후확률, 몬테카를로(조건부 속도 부채꼴), Thm 5 손실 분해 */
(function () {
  'use strict';

  const App = window.App, LIN = FM.SCHED.linear;
  const P = { id: 'panel-b', deps: ['data', 'seed'] };
  const NP = 600, FRAMES = 50, MCN = 20000, GRID = 17, HEAT = 128, NFAN = 150;
  const opt = { t: 0.25, field: true, particles: true, density: true, mc: false };
  const probe = { x: 0.4, y: 1.4 };
  const cand = { dx: 0.9, dy: -0.7 }; // 후보 화살표 f = v̂ + cand (속도 단위)
  const cache = { frames: null, n: 0, dest: null, colors: [], mcSamples: null };
  const FIELD_K = 0.13, PROBE_K = 0.3; // 속도 1의 화살표 길이(세계 단위): 장 / 탐침
  let pl, heatCanvas, heatImg, mcBuf, playing = false, dragging = false, lastMc = null;

  // ───── 무거운 계산: 입자 궤적(정확한 ODE). 프레임 사이는 그릴 때 선형 보간 ─────
  function computeParticles(n, steps) {
    const g = App.gmm(), x0 = App.prior(n);
    const { frames } = FM.integrate(g, LIN, x0, steps, 'rk4', true);
    const dest = new Uint8Array(n), e = steps * 2 * n;
    for (let i = 0; i < n; i++) dest[i] = FM.assignMode(g, frames[e + 2 * i], frames[e + 2 * i + 1]);
    // 색은 계산 시점의 모드 목록으로 고정 (모드가 지워진 직후 다시 그려도 안전)
    Object.assign(cache, { frames, n, steps, dest, colors: App.state.modes.map(App.color) });
  }

  // ───── 그리기 ─────
  function drawDensity(co) {
    if (!heatCanvas) {
      heatCanvas = document.createElement('canvas');
      heatCanvas.width = heatCanvas.height = HEAT;
      heatImg = heatCanvas.getContext('2d').createImageData(HEAT, HEAT);
    }
    const vals = new Float64Array(HEAT * HEAT);
    let mx = 0;
    for (let r = 0; r < HEAT; r++) {
      for (let c = 0; c < HEAT; c++) {
        const v = FM.density(co, -5 + (c + 0.5) / HEAT * 10, 5 - (r + 0.5) / HEAT * 10);
        vals[r * HEAT + c] = v;
        if (v > mx) mx = v;
      }
    }
    const d = heatImg.data;
    for (let i = 0; i < HEAT * HEAT; i++) {
      d[4 * i] = 40; d[4 * i + 1] = 110; d[4 * i + 2] = 190;
      d[4 * i + 3] = Math.round(255 * 0.4 * Math.sqrt(vals[i] / mx));
    }
    heatCanvas.getContext('2d').putImageData(heatImg, 0, 0);
    const c = pl.ctx;
    c.imageSmoothingEnabled = true;
    c.drawImage(heatCanvas, 0, 0, pl.w, pl.h);
  }

  function drawField(co) {
    const o = { vx: 0, vy: 0 }, step = 9 / (GRID - 1);
    for (let i = 0; i < GRID; i++) {
      for (let j = 0; j < GRID; j++) {
        const x = -4.5 + i * step, y = -4.5 + j * step;
        FM.velocityAt(co, x, y, o);
        pl.arrow(x, y, o.vx, o.vy, { scale: FIELD_K, maxLen: 24, color: '#4a4a50', lw: 1.5, head: 5, alpha: 0.75 });
      }
    }
  }

  function drawParticles() {
    if (!cache.frames) return;
    const n = cache.n, N = cache.steps, u = opt.t * N, k = Math.min(N - 1, Math.floor(u)), f = u - k;
    const A = cache.frames, st = 2 * n, alpha = playing ? 0.75 : 0.3; // 멈춰 있을 때는 흐리게: 탐침 화살표가 묻히지 않도록
    for (let i = 0; i < n; i++) {
      const col = cache.colors[cache.dest[i]];
      if (!col) continue;
      const x = A[k * st + 2 * i] * (1 - f) + A[(k + 1) * st + 2 * i] * f;
      const y = A[k * st + 2 * i + 1] * (1 - f) + A[(k + 1) * st + 2 * i + 1] * f;
      pl.dot(x, y, 2.2, col, alpha);
    }
  }

  function drawProbe(co) {
    const comp = FM.components(co, probe.x, probe.y);
    const modes = App.state.modes;
    // 성분 속도 v_k (모드 색 화살표, 흰 테두리): 사후확률이 아주 작은 성분은 흐리게
    for (let k = 0; k < co.K; k++) {
      pl.arrow(probe.x, probe.y, comp.vkx[k], comp.vky[k], {
        scale: PROBE_K, maxLen: 150, color: App.color(modes[k]), lw: 2.4, head: 9, alpha: 0.3 + 0.7 * Math.sqrt(comp.w[k]), casing: true,
      });
    }
    lastMc = null;
    if (opt.mc) lastMc = drawMc(co);
    // 주변 속도 v_t (굵은 검정)
    pl.arrow(probe.x, probe.y, comp.vx, comp.vy, { scale: PROBE_K, maxLen: 160, color: '#111', lw: 3.4, head: 11, casing: true });
    // MC 평균은 맨 위에 주황 점선으로 (닫힌 형태와 거의 겹치므로 겹쳐도 보이게)
    if (lastMc && !lastMc.off) pl.arrow(probe.x, probe.y, lastMc.vx, lastMc.vy, { scale: PROBE_K, maxLen: 160, color: '#f59e0b', lw: 2.2, head: 8, dash: [5, 4] });
    const c = pl.ctx;
    c.lineWidth = 2.4; c.strokeStyle = '#111'; c.fillStyle = '#fff';
    c.beginPath(); c.arc(pl.sx(probe.x), pl.sy(probe.y), 7, 0, 2 * Math.PI); c.fill(); c.stroke();
    return comp;
  }

  // 몬테카를로(SNIS): 가중치가 큰 조건부 속도 u^(i)를 최대 150개, 투명도 = 가중치로. 평균은 점선.
  function drawMc(co) {
    if (opt.t >= 0.98 || !(co.a > 0)) return { off: true }; // t → 1이면 a_t → 0: 가중치가 한 점으로 무너진다
    if (!cache.mcSamples) cache.mcSamples = App.dataSamples(MCN);
    if (!mcBuf) mcBuf = FM.makeMcBuffer(MCN);
    const r = FM.mcVelocity(co, probe.x, probe.y, cache.mcSamples, mcBuf);
    if (!r) return { off: true };
    // 상위 150개 문턱값: 가중치 사본을 정렬해 150번째로 큰 값. 동률(t = 0 등)이면 150개에서 멈춘다.
    // (재생 중에는 부채꼴을 건너뛰어 프레임을 가볍게)
    if (!playing) {
      const sorted = Float64Array.from(mcBuf.w).sort(), thr = sorted[Math.max(0, MCN - NFAN)], wmax = sorted[MCN - 1];
      for (let i = 0, drawn = 0; i < MCN && drawn < NFAN; i++) {
        const w = mcBuf.w[i];
        if (w < thr || w <= 0) continue;
        drawn++;
        pl.arrow(probe.x, probe.y, mcBuf.ux[i], mcBuf.uy[i], { scale: PROBE_K, maxLen: 170, color: '#6b6b73', lw: 1, head: 5, alpha: 0.12 + 0.6 * w / wmax });
      }
    }
    // 후보 화살표 f
    const fx = r.vx + cand.dx, fy = r.vy + cand.dy;
    pl.arrow(probe.x, probe.y, fx, fy, { scale: PROBE_K, maxLen: 1e9, color: '#7b3fa0', lw: 2.6, head: 10, casing: true });
    const tip = candTip(fx, fy), c = pl.ctx;
    c.fillStyle = '#7b3fa0'; c.beginPath(); c.arc(tip[0], tip[1], 6, 0, 2 * Math.PI); c.fill();
    r.loss = FM.mcLoss(mcBuf, fx, fy);
    r.dist2 = cand.dx * cand.dx + cand.dy * cand.dy;
    return r;
  }
  const candTip = (fx, fy) => [pl.sx(probe.x + PROBE_K * fx), pl.sy(probe.y + PROBE_K * fy)];

  // 배경층(밀도·격자·prior·모드 원·화살표장)은 t와 데이터가 같으면 그대로이므로,
  // 한 번 그린 뒤 화면 밖 캔버스에 복사해 두고 탐침을 끌 때는 복사본만 붙인다.
  let layer = null, layerKey = '';
  function drawBackground(co) {
    const key = [opt.t, App.version.data, opt.density, opt.field, pl.canvas.width, pl.canvas.height].join('|');
    const c = pl.ctx;
    if (layer && key === layerKey) {
      c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.drawImage(layer, 0, 0); c.restore();
      return;
    }
    pl.clear('#fff');
    if (opt.density) drawDensity(co);
    pl.drawAxes();
    pl.drawPrior();
    App.drawModes(pl, { handles: false });
    if (opt.field) drawField(co);
    if (!layer) layer = document.createElement('canvas');
    layer.width = pl.canvas.width; layer.height = pl.canvas.height;
    layer.getContext('2d').drawImage(pl.canvas, 0, 0);
    layerKey = key;
  }

  function draw() {
    const co = FM.coeffs(App.gmm(), LIN, opt.t);
    drawBackground(co);
    if (opt.particles) drawParticles();
    App.drawModes(pl, { circles: false });
    const comp = drawProbe(co);
    pl.text('t = ' + opt.t.toFixed(2), 10, 16, { px: true, size: 14, weight: 'bold', color: '#333' });
    readouts(co, comp);
  }

  function readouts(co, comp) {
    const modes = App.state.modes, bars = App.$('#b-bars');
    let html = '';
    for (let k = 0; k < co.K; k++) {
      const col = App.color(modes[k]), pct = 100 * comp.w[k];
      html += '<div class="row"><span><i style="display:inline-block;width:10px;height:10px;border-radius:2px;background:' + col +
        '"></i></span><span class="track"><span class="fill" style="display:block;width:' + pct.toFixed(1) + '%;background:' + col +
        '"></span></span><span>' + pct.toFixed(1) + '%</span></div>';
    }
    bars.innerHTML = html;
    if (playing || dragging) return; // 재생·드래그 중에는 수식 읽기값을 건너뛴다(멈추거나 놓으면 다시 그림)
    App.$('#b-v').innerHTML = '탐침 $x=(' + App.fmt(probe.x) + ',\\ ' + App.fmt(probe.y) + ')$에서 주변 속도 $v_t(x)=(' +
      App.fmt(comp.vx) + ',\\ ' + App.fmt(comp.vy) + ')$';
    App.renderMath(App.$('#b-v'));
    const mcBox = App.$('#b-mc'), lossBox = App.$('#b-loss');
    if (!opt.mc) { mcBox.hidden = lossBox.hidden = true; return; }
    mcBox.hidden = false;
    const r = lastMc;
    if (!r || r.off) {
      mcBox.innerHTML = '<span class="warn">$t\\ge0.98$에서는 $a_t\\to0$이라 가중치가 한 점으로 무너져 MC를 계산하지 않습니다.</span>';
      lossBox.hidden = true;
      App.renderMath(mcBox);
      return;
    }
    const err = Math.hypot(r.vx - comp.vx, r.vy - comp.vy), ess = Math.round(r.ess), weak = ess < 100;
    mcBox.innerHTML = 'MC 평균(데이터 표본 ' + MCN.toLocaleString() + '개, 닫힌 형태를 쓰지 않음) $\\hat v=(' + App.fmt(r.vx) + ',\\ ' + App.fmt(r.vy) +
      ')$, $\\|\\hat v-v_t\\|=' + App.fmt(err, 3) + '$, ESS ' + ess.toLocaleString() +
      (weak ? ' <span class="warn">ESS가 작아 MC가 불안정한 구간입니다(닫힌 형태의 문제가 아님).</span>' : '');
    App.renderMath(mcBox);
    lossBox.hidden = false;
    lossBox.style.opacity = weak ? 0.45 : 1;
    const tot = r.loss, sp = r.spread, d2 = r.dist2, W = Math.max(tot, 1e-9);
    App.$('#b-loss-bar').innerHTML = '<span style="width:' + (100 * sp / W).toFixed(1) + '%;background:#9b9ba3"></span><span style="width:' +
      (100 * d2 / W).toFixed(1) + '%;background:#7b3fa0"></span>';
    App.$('#b-loss-text').innerHTML = '조건부 손실 ' + App.fmt(tot, 3) + ' = 줄일 수 없는 분산 ' + App.fmt(sp, 3) + ' + $\\|f-\\hat v\\|^2$ ' + App.fmt(d2, 3) +
      (weak ? ' (ESS가 작아 이 분해의 수치는 믿기 어렵습니다)' : '');
    App.renderMath(App.$('#b-loss-text'));
  }

  // ───── 재생: 화면 밖으로 나가거나 오류가 나면 멈춘다 ─────
  function setPlaying(on) {
    playing = on;
    App.$('#b-play').textContent = on ? '❚❚ 멈춤' : '▶ 재생';
  }
  function play() {
    if (playing) { setPlaying(false); App.requestDraw(P); return; }
    setPlaying(true);
    if (opt.t >= 0.999) opt.t = 0;
    let last = performance.now();
    const stepFn = now => {
      if (!playing) return;
      if (!P.visible) { setPlaying(false); return; }
      try {
        opt.t = Math.min(1, opt.t + (now - last) / 4000);
        last = now;
        App.$('#b-t').value = opt.t;
        App.$('#b-tv').textContent = opt.t.toFixed(2);
        draw();
      } catch (e) {
        setPlaying(false);
        App.panelError(P, e);
        return;
      }
      if (opt.t >= 1) { setPlaying(false); App.requestDraw(P); return; }
      requestAnimationFrame(stepFn);
    };
    requestAnimationFrame(stepFn);
  }

  // ───── 패널 인터페이스 ─────
  P.compute = async function () {
    computeParticles(NP, FRAMES);
    cache.mcSamples = null; // 데이터가 바뀌면 MC 표본도 새로
  };
  P.preview = function () {
    computeParticles(200, 25);
    cache.mcSamples = null;
    App.requestDraw(P);
  };
  P.draw = draw;

  P.init = function () {
    P.el = App.$('#panel-b');
    pl = new App.Plane(App.$('#b-canvas'), { xr: [-5, 5], yr: [-5, 5], aspect: 1, maxVh: 0.68 });
    pl.onResize = () => App.requestDraw(P);
    if (App.params.t != null) opt.t = App.params.t;
    App.$('#b-t').value = opt.t;
    App.$('#b-tv').textContent = opt.t.toFixed(2);
    App.attachModeEditing(pl);
    // 탐침 (우선순위 2)
    const startDrag = () => { dragging = true; };
    const endDrag = () => { dragging = false; App.requestDraw(P); };
    pl.drags.push({
      priority: 2,
      hit(px, py) { const d = Math.hypot(px - pl.sx(probe.x), py - pl.sy(probe.y)); return d < 13 ? { dist: d } : null; },
      start: startDrag,
      move(x, y) { probe.x = Math.max(-4.9, Math.min(4.9, x)); probe.y = Math.max(-4.9, Math.min(4.9, y)); App.requestDraw(P); },
      end: endDrag,
    });
    // 후보 화살표 끝 (우선순위 3, MC 보기일 때만). 탐침 중심 가까이를 누르면 탐침을 잡도록 양보한다.
    pl.drags.push({
      priority: 3,
      hit(px, py) {
        if (!opt.mc || !lastMc || lastMc.off) return null;
        if (Math.hypot(px - pl.sx(probe.x), py - pl.sy(probe.y)) < 8) return null;
        const [tx, ty] = candTip(lastMc.vx + cand.dx, lastMc.vy + cand.dy), d = Math.hypot(px - tx, py - ty);
        return d < 11 ? { dist: d } : null;
      },
      start: startDrag,
      end: endDrag,
      move(x, y) {
        if (!lastMc || lastMc.off) return;
        cand.dx = (x - probe.x) / PROBE_K - lastMc.vx;
        cand.dy = (y - probe.y) / PROBE_K - lastMc.vy;
        App.requestDraw(P);
      },
    });
    App.on(App.$('#b-t'), 'input', e => {
      opt.t = +e.target.value;
      App.$('#b-tv').textContent = opt.t.toFixed(2);
      App.requestDraw(P);
    });
    App.on(App.$('#b-play'), 'click', play);
    for (const [id, key] of [['b-field', 'field'], ['b-particles', 'particles'], ['b-density', 'density'], ['b-mcon', 'mc']]) {
      const el = App.$('#' + id);
      el.checked = opt[key];
      App.on(el, 'change', () => { opt[key] = el.checked; App.requestDraw(P); });
    }
  };

  // 테스트용: 탐침·후보 화살표 끝의 세계 좌표와 마지막 MC 결과
  P.debug = () => ({
    t: opt.t, playing, probe: [probe.x, probe.y],
    tip: lastMc && !lastMc.off ? [probe.x + PROBE_K * (lastMc.vx + cand.dx), probe.y + PROBE_K * (lastMc.vy + cand.dy)] : null,
    meanTip: lastMc && !lastMc.off ? [probe.x + PROBE_K * lastMc.vx, probe.y + PROBE_K * lastMc.vy] : null,
    mc: lastMc && !lastMc.off ? { ess: lastMc.ess, loss: lastMc.loss, spread: lastMc.spread } : null,
  });

  App.registerPanel(P);
  App.panelB = P;
})();
