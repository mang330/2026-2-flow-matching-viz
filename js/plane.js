/* plane.js: 세계 좌표를 캔버스 픽셀로 옮기는 그림판(App.Plane)과 모드 드래그 편집 */
(function () {
  'use strict';

  const App = window.App;

  class Plane {
    // opts: { xr: [x최소, x최대], yr: [y최소, y최대], aspect: 높이/폭, maxVh: 화면 높이 대비 최대 비율 }
    constructor(canvas, opts) {
      opts = opts || {};
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.xr = opts.xr || [-5, 5];
      this.yr = opts.yr || [-5, 5];
      this.aspect = opts.aspect || 1;
      this.maxVh = opts.maxVh || 0.6;
      // 끌 수 있는 것들: { priority, hit(px, py) → null 또는 { dist, ...정보 }, start(x, y, 정보), move(x, y, 정보), end(정보) }
      this.drags = [];
      this.onClick = null;
      this.onResize = null;
      this.active = null;
      this.w = 0; this.h = 0;
      this._bindPointer();
      if (window.ResizeObserver) new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
      window.addEventListener('resize', () => this.resize());
      this.resize();
    }

    resize() {
      const parent = this.canvas.parentElement;
      const avail = Math.max(200, parent.clientWidth);
      const maxH = Math.max(260, window.innerHeight * this.maxVh);
      const w = Math.floor(Math.min(avail, maxH / this.aspect));
      const h = Math.floor(w * this.aspect);
      if (w === this.w && h === this.h) return;
      const dpr = window.devicePixelRatio || 1;
      this.canvas.style.width = w + 'px';
      this.canvas.style.height = h + 'px';
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.w = w; this.h = h;
      if (this.onResize) this.onResize();
    }

    // 세계 → 화면(CSS px), 화면 → 세계. y는 위로 증가.
    sx(x) { return (x - this.xr[0]) / (this.xr[1] - this.xr[0]) * this.w; }
    sy(y) { return this.h - (y - this.yr[0]) / (this.yr[1] - this.yr[0]) * this.h; }
    ix(px) { return this.xr[0] + px / this.w * (this.xr[1] - this.xr[0]); }
    iy(py) { return this.yr[0] + (this.h - py) / this.h * (this.yr[1] - this.yr[0]); }
    scale() { return this.w / (this.xr[1] - this.xr[0]); } // 세계 1단위의 픽셀 길이

    clear(color) {
      const c = this.ctx;
      c.save();
      c.setTransform(1, 0, 0, 1, 0, 0);
      c.clearRect(0, 0, this.canvas.width, this.canvas.height);
      c.restore();
      if (color) { c.fillStyle = color; c.fillRect(0, 0, this.w, this.h); }
    }

    dot(x, y, r, fill, alpha) {
      const c = this.ctx;
      c.globalAlpha = alpha == null ? 1 : alpha;
      c.fillStyle = fill;
      c.beginPath();
      c.arc(this.sx(x), this.sy(y), r, 0, 2 * Math.PI);
      c.fill();
      c.globalAlpha = 1;
    }

    // 반지름이 세계 단위인 원
    ring(x, y, rw, stroke, lw, dash, fill, alpha) {
      const c = this.ctx;
      c.globalAlpha = alpha == null ? 1 : alpha;
      c.beginPath();
      c.arc(this.sx(x), this.sy(y), rw * this.scale(), 0, 2 * Math.PI);
      if (fill) { c.fillStyle = fill; c.fill(); }
      if (stroke) {
        c.setLineDash(dash || []);
        c.strokeStyle = stroke;
        c.lineWidth = (lw || 1.5) * App.LW;
        c.stroke();
        c.setLineDash([]);
      }
      c.globalAlpha = 1;
    }

    seg(x1, y1, x2, y2, stroke, lw, alpha, dash) {
      const c = this.ctx;
      c.globalAlpha = alpha == null ? 1 : alpha;
      c.strokeStyle = stroke;
      c.lineWidth = (lw || 1.5) * App.LW;
      c.setLineDash(dash || []);
      c.beginPath();
      c.moveTo(this.sx(x1), this.sy(y1));
      c.lineTo(this.sx(x2), this.sy(y2));
      c.stroke();
      c.setLineDash([]);
      c.globalAlpha = 1;
    }

    // 세계 벡터 (dx, dy)를 (x, y)에서 시작하는 화살표로.
    // opts: scale(속도 1의 세계 길이), maxLen(화면 길이 상한 px), color, lw, head, alpha, dash, casing(흰 테두리)
    arrow(x, y, dx, dy, opts) {
      opts = opts || {};
      const c = this.ctx, k = opts.scale == null ? 1 : opts.scale;
      let ex = dx * k * this.scale(), ey = -dy * k * this.scale();
      const L = Math.hypot(ex, ey);
      if (opts.maxLen && L > opts.maxLen) { ex *= opts.maxLen / L; ey *= opts.maxLen / L; }
      const L2 = Math.hypot(ex, ey);
      if (L2 < 0.5) return;
      const x0 = this.sx(x), y0 = this.sy(y), x1 = x0 + ex, y1 = y0 + ey;
      const lw = (opts.lw || 1.5) * App.LW, head = Math.min((opts.head || 7) * App.LW, L2 * 0.45), ang = Math.atan2(ey, ex);
      const path = () => {
        c.beginPath();
        c.moveTo(x0, y0);
        c.lineTo(x1 - Math.cos(ang) * head * 0.6, y1 - Math.sin(ang) * head * 0.6);
      };
      const tip = () => {
        c.beginPath();
        c.moveTo(x1, y1);
        c.lineTo(x1 - head * Math.cos(ang - 0.42), y1 - head * Math.sin(ang - 0.42));
        c.lineTo(x1 - head * Math.cos(ang + 0.42), y1 - head * Math.sin(ang + 0.42));
        c.closePath();
      };
      c.globalAlpha = opts.alpha == null ? 1 : opts.alpha;
      if (opts.casing) { // 같은 모양을 더 굵은 흰색으로 먼저 그려 배경과 분리
        c.strokeStyle = '#fff'; c.lineWidth = lw + 3; c.lineJoin = 'round';
        path(); c.stroke();
        tip(); c.lineWidth = 3; c.stroke();
      }
      c.strokeStyle = c.fillStyle = opts.color || '#222';
      c.lineWidth = lw;
      c.setLineDash(opts.dash || []);
      path(); c.stroke();
      c.setLineDash([]);
      tip(); c.fill();
      c.globalAlpha = 1;
    }

    text(str, x, y, opts) {
      opts = opts || {};
      const c = this.ctx;
      c.font = (opts.weight || '') + ' ' + (opts.size || 12) + 'px ' + getComputedStyle(document.body).fontFamily;
      c.fillStyle = opts.color || '#444';
      c.textAlign = opts.align || 'left';
      c.textBaseline = opts.baseline || 'middle';
      c.fillText(str, opts.px ? x : this.sx(x), opts.px ? y : this.sy(y));
    }

    // 원점의 prior N(0, I): 1σ, 2σ 점선 원
    drawPrior() {
      this.ring(0, 0, 1, '#9a9a9a', 1.2, [4, 4]);
      this.ring(0, 0, 2, '#b8b8b8', 1.2, [4, 4]);
      this.dot(0, 0, 2.5, '#8a8a8a');
    }

    drawAxes() {
      const c = this.ctx;
      c.strokeStyle = '#eeece7';
      c.lineWidth = 1;
      c.beginPath();
      for (let v = Math.ceil(this.xr[0]); v <= this.xr[1]; v++) { c.moveTo(this.sx(v), 0); c.lineTo(this.sx(v), this.h); }
      for (let v = Math.ceil(this.yr[0]); v <= this.yr[1]; v++) { c.moveTo(0, this.sy(v)); c.lineTo(this.w, this.sy(v)); }
      c.stroke();
    }

    // ───── 포인터: 맞은 손잡이 중 우선순위가 가장 높은 것, 같으면 가장 가까운 것 ─────
    _pos(e) {
      const r = this.canvas.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    }
    _pick(px, py) {
      let best = null;
      for (const d of this.drags) {
        const h = d.hit(px, py);
        if (!h) continue;
        const pr = d.priority || 0;
        if (!best || pr > best.pr || (pr === best.pr && h.dist < best.hit.dist)) best = { drag: d, hit: h, pr };
      }
      return best;
    }
    _bindPointer() {
      const cv = this.canvas;
      cv.addEventListener('pointerdown', e => {
        const [px, py] = this._pos(e);
        const b = this._pick(px, py);
        if (b) {
          this.active = b;
          try { cv.setPointerCapture(e.pointerId); } catch (_) { /* 합성 이벤트에서는 실패할 수 있음 */ }
          if (b.drag.start) b.drag.start(this.ix(px), this.iy(py), b.hit);
          e.preventDefault();
        } else if (this.onClick) {
          this.onClick(this.ix(px), this.iy(py));
        }
      });
      cv.addEventListener('pointermove', e => {
        const [px, py] = this._pos(e);
        if (this.active) {
          this.active.drag.move(this.ix(px), this.iy(py), this.active.hit);
        } else {
          cv.style.cursor = this._pick(px, py) ? 'grab' : (this.onClick ? 'crosshair' : 'default');
        }
      });
      const end = () => {
        if (!this.active) return;
        const b = this.active;
        this.active = null;
        if (b.drag.end) b.drag.end(b.hit);
      };
      cv.addEventListener('pointerup', end);
      cv.addEventListener('pointercancel', end);
      cv.addEventListener('lostpointercapture', end);
    }
  }
  App.Plane = Plane;

  // ───────────── 2D 데이터 모드 그리기와 드래그 편집 (모든 2D 그림이 공유) ─────────────
  // 반지름 손잡이는 2σ 원 위 대각선 방향(작으면 중심에서 16px). 캔버스 밖으로 나가면 다른 대각선으로 뒤집는다.
  function radiusHandle(plane, m) {
    const rpx = Math.max(16, 2 * m.s * plane.scale()), k = Math.SQRT1_2 * rpx;
    const cx = plane.sx(m.x), cy = plane.sy(m.y), pad = 6;
    for (const [dx, dy] of [[1, -1], [-1, -1], [1, 1], [-1, 1]]) {
      const hx = cx + dx * k, hy = cy + dy * k;
      if (hx > pad && hx < plane.w - pad && hy > pad && hy < plane.h - pad) return [hx, hy];
    }
    return [cx + k, cy - k];
  }

  // opts.circles=false면 손잡이만, opts.handles=false면 원만 그린다
  App.drawModes = function (plane, opts) {
    opts = opts || {};
    for (const m of App.state.modes) {
      const col = App.color(m);
      if (opts.circles !== false) {
        plane.ring(m.x, m.y, 2 * m.s, null, 0, null, col, 0.08);
        plane.ring(m.x, m.y, m.s, col, 1.6, null, null, opts.alpha == null ? 0.9 : opts.alpha);
        plane.ring(m.x, m.y, 2 * m.s, col, 1.2, [3, 3], null, opts.alpha == null ? 0.7 : opts.alpha);
      }
      if (opts.handles === false) continue;
      const c = plane.ctx, [hx, hy] = radiusHandle(plane, m);
      c.fillStyle = '#fff';
      c.strokeStyle = col;
      c.lineWidth = 2 * App.LW;
      c.beginPath(); c.arc(plane.sx(m.x), plane.sy(m.y), 5.5, 0, 2 * Math.PI); c.fill(); c.stroke();
      c.beginPath(); c.rect(hx - 4, hy - 4, 8, 8); c.fill(); c.stroke();
    }
  };

  // plane의 모드 중심·반지름 손잡이를 끌면 App.updateMode → 보이는 패널에 미리보기, 놓으면 확정 계산
  App.attachModeEditing = function (plane) {
    plane.drags.push({
      priority: 1,
      hit(px, py) {
        let best = null;
        for (const m of App.state.modes) {
          const [hx, hy] = radiusHandle(plane, m);
          const dh = Math.hypot(px - hx, py - hy), dc = Math.hypot(px - plane.sx(m.x), py - plane.sy(m.y));
          if (dh < 11 && (!best || dh < best.dist)) best = { dist: dh, id: m.id, kind: 'radius' };
          if (dc < 12 && (!best || dc < best.dist)) best = { dist: dc, id: m.id, kind: 'center' };
        }
        return best;
      },
      start(x, y, h) { h.moved = false; },
      move(x, y, h) {
        const m = App.state.modes.find(q => q.id === h.id);
        if (!m) return;
        h.moved = true;
        if (h.kind === 'center') App.updateMode(h.id, { x, y }, true);
        else App.updateMode(h.id, { s: Math.hypot(x - m.x, y - m.y) / 2 }, true);
      },
      end(h) { if (h.moved) App.updateMode(h.id, {}, false); },
    });
  };
})();
