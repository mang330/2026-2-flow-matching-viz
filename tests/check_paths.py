"""Check every local src/href in the HTML files against `git ls-files` (exact case) before deploying.

GitHub Pages is case-sensitive and serves the site under /<repo>/, so a path that differs only in case,
or that starts with '/', works locally on Windows but breaks on Pages.
Usage:  python tests/check_paths.py   (run inside the git repository, after `git add`)
"""
import pathlib
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    tracked = set(subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, check=True)
                  .stdout.decode("utf-8").splitlines())
    problems, checked = [], 0
    for html in ("index.html", "tests/test.html"):
        base = pathlib.PurePosixPath(html).parent
        text = (ROOT / html).read_text(encoding="utf-8")
        for ref in re.findall(r'(?:src|href)="([^"]+)"', text):
            if re.match(r"^(https?:|data:|mailto:|#)", ref):
                continue
            checked += 1
            if ref.startswith("/"):
                problems.append(f"{html}: absolute path breaks under /<repo>/: {ref}")
                continue
            path = str(pathlib.PurePosixPath(*(base / ref.split("?")[0].split("#")[0]).parts))
            parts = []
            for part in path.split("/"):  # '..' 정리
                if part == "..":
                    parts.pop()
                elif part not in ("", "."):
                    parts.append(part)
            norm = "/".join(parts)
            if norm not in tracked:
                hint = [t for t in tracked if t.lower() == norm.lower()]
                problems.append(f"{html}: not tracked by git: {ref}" + (f" (case differs: {hint[0]})" if hint else ""))
    for p in problems:
        print("PROBLEM:", p)
    print(f"checked {checked} local references:", "FAILED" if problems else "OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
