"""Run tests/test.html in headless Microsoft Edge and report the result (exit code 1 on failure).

Usage:  python tests/run_tests.py
Set EDGE to the msedge.exe path if Edge is not in its default location.
"""
import html
import os
import pathlib
import re
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8")
EDGE = os.environ.get("EDGE", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
PAGE = (pathlib.Path(__file__).resolve().parent / "test.html").as_uri()


def main():
    with tempfile.TemporaryDirectory() as profile:
        cmd = [EDGE, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
               f"--user-data-dir={profile}", "--virtual-time-budget=30000", "--dump-dom", PAGE]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            out, _ = proc.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            print("FAIL: Edge did not finish within 180 s")
            return 1
    dom = out.decode("utf-8", "replace")
    if 'data-done="1"' not in dom:
        print("FAIL: test page never finished (no data-done marker)")
        print(dom[-2000:])
        return 1
    m = re.search(r'<pre id="out"[^>]*>(.*?)</pre>', dom, flags=re.S)
    print(html.unescape(m.group(1)) if m else "(no output block)")
    return 0 if 'data-fail="0"' in dom else 1


if __name__ == "__main__":
    sys.exit(main())
