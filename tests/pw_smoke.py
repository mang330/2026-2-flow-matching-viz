"""UI smoke test with Playwright (uses the installed Microsoft Edge; no browser download needed).

Loads index.html over a local http server (full error messages) and once over file:// (the offline path),
checks that every expected panel finishes rendering with no JavaScript or KaTeX errors, exercises a few
real pointer interactions, and saves screenshots.

Usage:
    set PW_PKGS=<folder containing the playwright package>   (only if playwright is not importable)
    python tests/pw_smoke.py --panels a,b --out <screenshot folder>
    python tests/pw_smoke.py --panels a,b,c,d,verify --url https://<id>.github.io/<repo>/   (deployed site)
"""
import argparse
import functools
import http.server
import os
import pathlib
import sys
import threading

sys.stdout.reconfigure(encoding="utf-8")
if os.environ.get("PW_PKGS"):
    sys.path.insert(0, os.environ["PW_PKGS"])
from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve():
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/index.html"


def open_page(ctx, url, panels, problems, label):
    page = ctx.new_page()
    page.on("pageerror", lambda e: problems.append(f"[{label}] pageerror: {e}"))
    page.on("console", lambda m: m.type == "error" and problems.append(f"[{label}] console: {m.text[:200]}"))
    page.goto(url)
    page.wait_for_function("document.body.dataset.ready === '1'", timeout=15000)
    for p in panels:
        sel = f"#panel-{p}" if len(p) == 1 else f"#{p}"
        page.locator(sel).scroll_into_view_if_needed()  # 지연 계산 패널(검증 절)은 보일 때 계산된다
        page.wait_for_selector(f"{sel}[data-rendered='1']", state="attached", timeout=30000)
    errs = page.evaluate("window.__errors")
    problems.extend(f"[{label}] __errors: {e}" for e in errs)
    return page


def drag(page, canvas_sel, wfrom, wto, world=(-5, 5, -5, 5)):
    # 고정 툴바에 가리지 않도록 캔버스를 화면 가운데로
    page.locator(canvas_sel).evaluate("el => el.scrollIntoView({block: 'center'})")
    page.wait_for_timeout(100)
    box = page.locator(canvas_sel).bounding_box()
    x0, x1, y0, y1 = world
    to_px = lambda p: (box["x"] + (p[0] - x0) / (x1 - x0) * box["width"], box["y"] + (y1 - p[1]) / (y1 - y0) * box["height"])
    a, b = to_px(wfrom), to_px(wto)
    page.mouse.move(*a)
    page.mouse.down()
    page.mouse.move(*b, steps=10)
    page.mouse.up()


def regressions(page, problems, notes):
    """Bugs found in the milestone-4 review: they must stay fixed."""
    before = len(page.evaluate("window.__errors"))
    # 1) 패널 B 재생 중에 모드 수가 줄어도 오류 없이 계속(또는 멈춤)
    page.select_option("#preset", "ring8")
    page.wait_for_function("!App.busy()", timeout=30000)
    page.locator("#b-canvas").evaluate("el => el.scrollIntoView({block: 'center'})")
    page.wait_for_timeout(150)
    page.locator("#b-t").fill("0")
    page.locator("#b-play").click()
    page.wait_for_timeout(300)
    page.select_option("#preset", "avoid2")
    page.wait_for_timeout(400)
    page.locator("#mode-del").click()
    page.wait_for_timeout(800)
    st = page.evaluate("App.panelB.debug()")
    notes.append(f"regression B play + fewer modes: t={st['t']:.2f}, playing={st['playing']}")
    page.locator("#b-play").click() if st["playing"] else None
    # 2) 패널 A: 분할을 끈 채 데이터를 바꾸고 다시 켜면 새 데이터의 분할이어야 한다
    page.locator("#a-2d").evaluate("el => el.scrollIntoView({block: 'center'})")
    page.locator("#a-basin").uncheck()
    page.select_option("#preset", "ring8")
    page.wait_for_function("!App.busy()", timeout=30000)
    page.locator("#a-basin").check()
    page.wait_for_function("!App.busy()", timeout=30000)
    page.wait_for_timeout(200)
    swatches = page.evaluate("document.querySelectorAll('#a-read2 i').length")
    notes.append(f"regression A basin toggle after preset change: {swatches} swatches for 8 modes")
    if swatches != 8:
        problems.append(f"[regression] panel A partition readout shows {swatches} modes after switching to ring8")
    # 3) 패널 C: 곡선 목록에 없는 N(=5)에서도 현재 설정 표식이 그려진다
    page.locator("#c-canvas").evaluate("el => el.scrollIntoView({block: 'center'})")
    page.wait_for_function("!App.busy()", timeout=30000)
    page.locator("#c-n").fill("5")
    page.wait_for_timeout(300)
    mk = page.evaluate("(() => { const d = document.querySelector('#c-plot').data; return d && d[4] ? [d[4].x[0], d[4].y[0]] : null })()")
    notes.append(f"regression C marker at N=5: {mk}")
    if not mk or mk[0] != 5:
        problems.append(f"[regression] panel C marker missing at N=5: {mk}")
    # 4) 오류 배너가 남아 있지 않다
    shown = page.evaluate("document.querySelectorAll('.panel-error.show').length")
    if shown:
        problems.append(f"[regression] {shown} error banner(s) still shown")
    after = page.evaluate("window.__errors")
    problems.extend(f"[regression] new error: {e}" for e in after[before:])
    page.select_option("#preset", "avoid2")
    page.wait_for_function("!App.busy()", timeout=30000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="a")
    ap.add_argument("--out", default=None, help="folder for screenshots (keep it outside the repository)")
    ap.add_argument("--url", default=None,
                    help="test a deployed site (e.g. the GitHub Pages URL ending in '/') instead of a local server; "
                         "skips the file:// pass")
    args = ap.parse_args()
    panels = [p for p in args.panels.split(",") if p]
    out = pathlib.Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    problems, notes = [], []
    httpd, url = (None, args.url) if args.url else serve()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge", headless=True)
            ctx = browser.new_context(viewport={"width": 1280, "height": 900}, device_scale_factor=1.25,
                                      reduced_motion="reduce")
            # 1) http, eager rendering + KaTeX strict collection
            page = open_page(ctx, url + "?eager=1&test=1&perf=1", panels, problems, "http")
            kerr = page.evaluate("window.__katexErrors || []")
            problems.extend(f"[http] katex: {e}" for e in kerr)
            notes.append("perf (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in page.evaluate("Array.from(window.__perf)")))
            if out:
                page.screenshot(path=str(out / "full.png"), full_page=True)
                for p in panels:
                    sel = f"#panel-{p}" if len(p) == 1 else f"#{p}"
                    page.locator(sel).screenshot(path=str(out / f"panel-{p}.png"))
            # 2) interactions on panel A
            if "a" in panels:
                m0 = page.evaluate("[App.state.modes[0].x, App.state.modes[0].y]")
                drag(page, "#a-2d", tuple(m0), (-1.0, 3.5))
                page.wait_for_timeout(800)
                m1 = page.evaluate("[App.state.modes[0].x, App.state.modes[0].y, App.state.preset]")
                moved = abs(m1[0] + 1.0) < 0.15 and abs(m1[1] - 3.5) < 0.15
                notes.append(f"panel A 2D drag: mode0 {m0} -> {m1[:2]} preset={m1[2]}")
                if not moved:
                    problems.append("[interact] 2D mode drag did not move the mode")
                read_before = page.inner_text("#a-read1")
                x1d = page.evaluate("App.state.modes1d[1].x")
                drag(page, "#a-1d", (1.045, x1d), (1.045, 0.6), world=(-0.03, 1.09, -4.5, 4.5))
                page.wait_for_timeout(300)
                x1d_after = page.evaluate("App.state.modes1d[1].x")
                notes.append(f"panel A 1D drag: mode1 {x1d} -> {x1d_after:.2f}; " + page.inner_text("#a-read1"))
                if abs(x1d_after - 0.6) > 0.15:
                    problems.append("[interact] 1D mode drag did not move the mode")
                if "ODE 궤적: 0 /" not in page.inner_text("#a-read1"):
                    problems.append("[interact] 1D ODE crossings not zero: " + page.inner_text("#a-read1") + " (was " + read_before + ")")
                page.locator("#a-col-time").click()
                page.locator("#a-n2").fill("200")
                page.wait_for_timeout(300)
                if out:
                    page.locator("#panel-a").screenshot(path=str(out / "panel-a-after.png"))
            if "b" in panels:
                page.locator("#b-t").fill("0.6")
                page.locator("#b-mcon").check()
                page.wait_for_timeout(200)
                st = page.evaluate("App.panelB.debug()")
                drag(page, "#b-canvas", tuple(st["probe"]), (1.2, 2.0))
                page.wait_for_timeout(200)
                st = page.evaluate("App.panelB.debug()")
                if abs(st["probe"][0] - 1.2) > 0.15 or abs(st["probe"][1] - 2.0) > 0.15:
                    problems.append(f"[interact] probe drag failed: {st['probe']}")
                if not st["tip"]:
                    problems.append("[interact] MC view produced no candidate arrow")
                else:
                    drag(page, "#b-canvas", tuple(st["tip"]), tuple(st["meanTip"]))
                    page.wait_for_timeout(200)
                    st2 = page.evaluate("App.panelB.debug()")
                    gap = st2["mc"]["loss"] - st2["mc"]["spread"]
                    notes.append(f"panel B: t={st2['t']}, ESS={st2['mc']['ess']:.0f}, loss-spread after dragging f onto mean = {gap:.4f}")
                    if gap > 0.05:
                        problems.append(f"[interact] candidate drag did not reach the mean (loss-spread={gap:.4f})")
                if out:
                    page.locator("#panel-b").screenshot(path=str(out / "panel-b-after.png"))
                problems.extend(f"[http/interact] __errors: {e}" for e in page.evaluate("window.__errors"))
            if "c" in panels:
                page.select_option("#preset", "avoid2")
                page.wait_for_timeout(50)
                page.wait_for_function("!App.busy()", timeout=20000)
                cv = page.evaluate("App.panelC.debug().curves")
                e2 = next(q for q in cv["euler"] if q["N"] == 2)["sw"]
                h1 = next(q for q in cv["heun"] if q["N"] == 1)["sw"]
                e25, e50 = (next(q for q in cv["euler"] if q["N"] == n)["err"] for n in (25, 50))
                h12, h25 = (next(q for q in cv["heun"] if q["N"] == n)["err"] for n in (12, 25))
                notes.append(f"panel C avoid2: SW2 Euler(N=2)={e2:.3f} vs Heun(N=1)={h1:.3f}; "
                             f"endpoint-error ratios Euler 25->50 {e25 / e50:.2f}, Heun 12->25 {h12 / h25:.2f}")
                if not e2 < h1:
                    problems.append("[panel C] expected Euler N=2 to beat Heun N=1 on avoid2 (multimodal)")
                page.locator("#c-n").fill("1")
                page.locator("#c-euler").click()
                page.wait_for_timeout(200)
                off = page.evaluate("App.panelC.debug().off")
                notes.append(f"panel C N=1 Euler off-mode {100 * off:.1f}%  | " + page.inner_text("#c-read"))
                if off < 0.99:
                    problems.append(f"[panel C] N=1 Euler on avoid2 should put every sample at the mean (off-mode {off})")
                page.locator("#c-n").fill("3")
                page.locator("#c-canvas").evaluate("el => el.scrollIntoView({block: 'center'})")
                box = page.locator("#c-canvas").bounding_box()
                page.mouse.click(box["x"] + box["width"] * 0.52, box["y"] + box["height"] * 0.47)
                page.wait_for_timeout(200)
                if not page.evaluate("App.panelC.debug().click"):
                    problems.append("[panel C] clicking the canvas did not place x0")
                if out:
                    page.locator("#panel-c").screenshot(path=str(out / "panel-c-after.png"))
                problems.extend(f"[c/interact] __errors: {e}" for e in page.evaluate("window.__errors"))
            if "d" in panels:
                page.wait_for_function("!App.busy()", timeout=30000)
                dd = page.evaluate("App.panelD.debug()")
                notes.append(f"panel D: S linear {dd['table']['linear']:.3f}, trig {dd['table']['trig']:.3f}, endpoint gap {dd['table']['gap']:.1e}")
                if dd["table"]["gap"] > 1e-5:
                    problems.append(f"[panel D] schedules' endpoints differ: {dd['table']['gap']}")
                if not dd["curves"] or "trig" not in dd["curves"]:
                    problems.append("[panel D] SW2 curves for both schedules missing")
                page.locator("#d-align").check()
                page.locator("#d-v-both").click()
                page.wait_for_timeout(200)
                if out:
                    page.locator("#panel-d").screenshot(path=str(out / "panel-d.png"))
            if "verify" in panels:
                page.wait_for_function("!App.busy()", timeout=30000)
                rows = page.evaluate("App.verify.debug()")
                for r in rows:
                    notes.append(f"verify: {'PASS' if r['pass'] else 'FAIL'} {r['name']}: {r['value']}")
                    if not r["pass"]:
                        problems.append(f"[verify] {r['name']} failed: {r['value']}")
                if out:
                    page.locator("#verify").screenshot(path=str(out / "verify.png"))
            problems.extend(f"[final] __errors: {e}" for e in page.evaluate("window.__errors"))
            if "b" in panels and "a" in panels and "c" in panels:
                regressions(page, problems, notes)
            # 동적으로 그린 읽기값까지 포함해, 화면에 렌더되지 않은 TeX(역슬래시·$)가 남았는지
            leftovers = page.evaluate("""() => {
                const out = [], w = document.createTreeWalker(document.querySelector('main'), NodeFilter.SHOW_TEXT);
                for (let n = w.nextNode(); n; n = w.nextNode()) {
                    const el = n.parentElement;
                    if (el.closest('.katex-mathml, annotation, script, style, code, pre, .js-plotly-plot')) continue;
                    if (/\\\\[A-Za-z]|\\$/.test(n.nodeValue)) out.push(n.nodeValue.trim().slice(0, 60));
                }
                return out.concat(Array.from(document.querySelectorAll('.katex-error')).map(e => 'katex-error: ' + e.textContent.slice(0, 60)));
            }""")
            problems.extend(f"[final] unrendered TeX: {s}" for s in leftovers)
            page.close()
            # 3) file:// (offline double-click path) — only when testing the local copy
            if not args.url:
                fpage = open_page(ctx, (ROOT / "index.html").as_uri(), panels, problems, "file")
                fpage.close()
            browser.close()
    finally:
        if httpd:
            httpd.shutdown()
    for n in notes:
        print("note:", n)
    for p in problems:
        print("PROBLEM:", p)
    print("SMOKE", "FAILED" if problems else "PASSED", f"({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
