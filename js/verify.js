/* verify.js: 검증 절. 현재 데이터로 브라우저에서 바로 실행하는 정확성 검사들 (화면에 보일 때만, 조각조각 계산) */
(function () {
  'use strict';

  const App = window.App, LIN = FM.SCHED.linear, TRIG = FM.SCHED.trig;
  const P = { id: 'verify', deps: ['data', 'seed'], lazy: true };
  const STALE = {}; // 데이터가 바뀌어 검사를 그만둘 때 던지는 표식
  let rows = [], meta = null;

  const sci = x => (x === 0 ? '0' : x.toExponential(1));

  // 각 검사: { name, what(설명, 수식 포함), crit, run(step) → { value, pass } }
  // step()은 화면을 그릴 틈을 주고, 새 변경이 왔으면 검사를 그만둔다.
  const CHECKS = [
    {
      name: '(i) 닫힌 해 재현',
      what: '고정 데이터 $\\mathcal N\\big((2,1),\\,0.6^2\\mathbf I\\big)$에서 RK4×200 궤적 전체 vs $\\tilde x_t=b_tm+s_t\\tilde x_0$ (두 스케줄)',
      crit: '< 1e-8',
      async run(step) {
        const mode = { x: 2, y: 1, s: 0.6 }, g = FM.gmm([mode]), x0 = App.prior(100);
        let e = 0;
        for (const sch of [LIN, TRIG]) {
          const { frames } = FM.integrate(g, sch, x0, 200, 'rk4', true);
          for (let i = 0; i <= 200; i += 20) {
            for (let j = 0; j < 100; j++) {
              const q = FM.gaussClosed(mode, sch, i / 200, x0[2 * j], x0[2 * j + 1]), k = i * 200 + 2 * j;
              e = Math.max(e, Math.abs(frames[k] - q[0]), Math.abs(frames[k + 1] - q[1]));
            }
          }
          await step();
        }
        return { value: '최대 오차 ' + sci(e), pass: e < 1e-8 };
      },
    },
    {
      name: '(ii) 몬테카를로 일치',
      what: '현재 데이터, $t\\in\\{0.3,0.6,0.85\\}$에서 $p_t$의 점 5개씩: 닫힌 형태 $v_t$ vs 조건부 속도의 SNIS 평균(데이터 표본 200,000개)',
      crit: 'z < 4.5, ESS ≥ 100',
      async run(step) {
        const g = App.gmm(), r = FM.rng(App.state.seed + 99), n = 200000;
        const xT = FM.sampleData(g, n, r), buf = FM.makeMcBuffer(n);
        let z = 0, ess = Infinity;
        for (const t of [0.3, 0.6, 0.85]) {
          await step();
          const co = FM.coeffs(g, LIN, t), q0 = FM.samplePrior(5, r), qT = FM.sampleData(g, 5, r);
          for (let i = 0; i < 5; i++) {
            const x = co.a * q0[2 * i] + co.b * qT[2 * i], y = co.a * q0[2 * i + 1] + co.b * qT[2 * i + 1];
            const m = FM.mcVelocity(co, x, y, xT, buf), o = FM.velocityAt(co, x, y, { vx: 0, vy: 0 });
            z = Math.max(z, Math.abs(m.vx - o.vx) / m.sex, Math.abs(m.vy - o.vy) / m.sey);
            ess = Math.min(ess, m.ess);
          }
        }
        return { value: '최대 z ' + z.toFixed(2) + ', 최소 ESS ' + Math.round(ess).toLocaleString(), pass: z < 4.5 && ess >= 100 };
      },
    },
    {
      name: '연속 방정식 (Prop. 4)',
      what: '$\\partial_t\\log p_t+\\nabla\\!\\cdot v_t+v_t\\cdot\\nabla\\log p_t=0$: $v_t$가 정말 $p_t$를 만드는가 (유한차분, 두 스케줄)',
      crit: '상대 잔차 < 1e-5',
      async run() {
        const g = App.gmm(), r = FM.rng(App.state.seed + 98), d = 1e-4, o = { vx: 0, vy: 0 };
        let worst = 0;
        for (const sch of [LIN, TRIG]) {
          for (const t of [0.1, 0.5, 0.9]) {
            const co = FM.coeffs(g, sch, t), cp = FM.coeffs(g, sch, t + d), cm = FM.coeffs(g, sch, t - d);
            const q0 = FM.samplePrior(6, r), qT = FM.sampleData(g, 6, r);
            for (let i = 0; i < 6; i++) {
              const x = co.a * q0[2 * i] + co.b * qT[2 * i], y = co.a * q0[2 * i + 1] + co.b * qT[2 * i + 1];
              const v = FM.velocityAt(co, x, y, { vx: 0, vy: 0 }), s = FM.score(co, x, y, {});
              const div = (FM.velocityAt(co, x + d, y, o).vx - FM.velocityAt(co, x - d, y, o).vx) / (2 * d) +
                (FM.velocityAt(co, x, y + d, o).vy - FM.velocityAt(co, x, y - d, o).vy) / (2 * d);
              const dt = (FM.logDensity(cp, x, y) - FM.logDensity(cm, x, y)) / (2 * d), adv = v.vx * s.sx + v.vy * s.sy;
              worst = Math.max(worst, Math.abs(dt + div + adv) / (Math.abs(dt) + Math.abs(div) + Math.abs(adv) + 1e-12));
            }
          }
        }
        return { value: '최대 상대 잔차 ' + sci(worst), pass: worst < 1e-5 };
      },
    },
    {
      name: 'FM = PF-ODE',
      what: '$v_t(x)=\\frac{\\dot b_t}{b_t}x+a_t^2\\big(\\frac{\\dot b_t}{b_t}-\\frac{\\dot a_t}{a_t}\\big)\\nabla\\log p_t(x)$ (강의 Part IV, 두 스케줄, $t\\in[0.05,0.95]$)',
      crit: '< 1e-10',
      async run() {
        const g = App.gmm(), r = FM.rng(App.state.seed + 97), o = { vx: 0, vy: 0 };
        let e = 0;
        for (const sch of [LIN, TRIG]) {
          for (const t of [0.05, 0.3, 0.7, 0.95]) {
            const co = FM.coeffs(g, sch, t), k = co.a * co.a * (co.db / co.b - co.da / co.a);
            for (let i = 0; i < 20; i++) {
              const x = (r.uniform() * 2 - 1) * 4.5, y = (r.uniform() * 2 - 1) * 4.5;
              FM.velocityAt(co, x, y, o);
              const s = FM.score(co, x, y, {});
              const ex = co.db / co.b * x + k * s.sx, ey = co.db / co.b * y + k * s.sy;
              e = Math.max(e, Math.abs(o.vx - ex) / Math.max(1, Math.abs(ex)), Math.abs(o.vy - ey) / Math.max(1, Math.abs(ey)));
            }
          }
        }
        return { value: '최대 차이 ' + sci(e), pass: e < 1e-10 };
      },
    },
    {
      name: '모드 평균화',
      what: 'linear 1스텝 Euler의 결과가 모든 표본에서 $\\E[x_T]$ 한 점',
      crit: '< 1e-12',
      async run() {
        const g = App.gmm(), [mx, my] = FM.dataMean(g), end = FM.integrate(g, LIN, App.prior(200), 1, 'euler');
        let e = 0;
        for (let i = 0; i < 200; i++) e = Math.max(e, Math.abs(end[2 * i] - mx), Math.abs(end[2 * i + 1] - my));
        return { value: '최대 편차 ' + sci(e), pass: e < 1e-12 };
      },
    },
    {
      name: '스케줄 불변성',
      what: 'linear와 cos/sin의 도착점(RK4×400), 그리고 경로 전체 $\\tilde x^{\\cos/\\sin}_t=\\lambda_t\\,\\tilde x^{\\mathrm{lin}}_{\\tau(t)}$',
      crit: '< 1e-6',
      async run(step) {
        const g = App.gmm(), x0 = App.prior(200);
        const a = FM.integrate(g, LIN, x0, 400, 'rk4');
        await step();
        const b = FM.integrate(g, TRIG, x0, 400, 'rk4');
        let e1 = 0, e2 = 0;
        for (let i = 0; i < a.length; i++) e1 = Math.max(e1, Math.abs(a[i] - b[i]));
        for (const t of [0.25, 0.5, 0.75]) {
          await step();
          const L = FM.lambdaMap(TRIG, t);
          const xt = FM.integrate(g, TRIG, x0, 300, 'rk4', false, t), xl = FM.integrate(g, LIN, x0, 300, 'rk4', false, L.tau);
          for (let i = 0; i < xt.length; i++) e2 = Math.max(e2, Math.abs(xt[i] - L.lambda * xl[i]));
        }
        return { value: '도착점 ' + sci(e1) + ', 경로 ' + sci(e2), pass: e1 < 1e-6 && e2 < 1e-6 };
      },
    },
    {
      name: '수렴 차수',
      what: '$N=20\\to40$일 때 샘플별 오차 비 $\\log_2(e_N/e_{2N})$의 중앙값 (linear, 기준 RK4×400). 이론값 Euler 1, Heun 2',
      crit: 'Euler 0.8–1.3, Heun 1.5–2.3',
      async run(step) {
        const g = App.gmm(), x0 = App.prior(200), ref = FM.integrate(g, LIN, x0, 400, 'rk4');
        await step();
        const pe = FM.convergenceOrder(g, LIN, x0, 'euler', 20, ref);
        await step();
        const ph = FM.convergenceOrder(g, LIN, x0, 'heun', 20, ref);
        return { value: 'Euler ' + pe.toFixed(2) + ', Heun ' + ph.toFixed(2), pass: pe > 0.8 && pe < 1.3 && ph > 1.5 && ph < 2.3 };
      },
    },
  ];

  P.compute = async function (kinds, stale) {
    const t0 = performance.now(), out = [];
    const step = async () => { await App.tick(); if (stale()) throw STALE; };
    for (const c of CHECKS) {
      let res;
      try {
        res = await c.run(step);
      } catch (e) {
        if (e === STALE) return;
        res = { value: '오류: ' + e.message, pass: false };
      }
      out.push(Object.assign({ name: c.name, what: c.what, crit: c.crit }, res));
      await App.tick();
      if (stale()) return;
    }
    rows = out;
    const preset = App.PRESETS[App.state.preset];
    meta = { data: preset ? preset.label : '사용자 정의', K: App.state.modes.length, ms: performance.now() - t0 };
  };

  P.draw = function () {
    if (!rows.length) return;
    const npass = rows.filter(r => r.pass).length;
    let html = '<table class="data"><thead><tr><th>검사</th><th>확인하는 것</th><th>값</th><th>기준</th><th>결과</th></tr></thead><tbody>';
    for (const r of rows) {
      html += '<tr><td><b>' + r.name + '</b></td><td>' + r.what + '</td><td>' + r.value + '</td><td>' + r.crit + '</td><td class="' +
        (r.pass ? 'pass">통과' : 'fail">실패') + '</td></tr>';
    }
    html += '</tbody></table>';
    App.$('#v-table').innerHTML = html;
    App.$('#v-meta').innerHTML = '<b>' + npass + ' / ' + rows.length + ' 통과</b> · 데이터: ' + meta.data + ' (모드 ' + meta.K + '개) · 실행 ' +
      (meta.ms / 1000).toFixed(2) + '초 · 데이터를 바꾸면 이 절이 화면에 보일 때 다시 실행됩니다.';
    App.renderMath(App.$('#v-table'));
  };

  P.init = function () {
    P.el = App.$('#verify');
    App.on(App.$('#v-run'), 'click', () => { P.dirty.add('data'); P.gen++; App.schedule(); });
  };

  P.debug = () => rows.map(r => ({ name: r.name, value: r.value, pass: r.pass }));
  App.registerPanel(P);
  App.verify = P;
})();
