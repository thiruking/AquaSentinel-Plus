"""Static + optional headless-render checks for ``frontend/index.html``.

Static checks need only Python and Node. The render check (``--render``) also
needs a running API on :8000, a static server on :3000, and Edge/Chrome; it is
skipped with a clear message when any of those are missing.

Usage::

    python scripts/check_frontend.py             # static only
    python scripts/check_frontend.py --render    # static + headless DOM check
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = ROOT / "frontend" / "index.html"
SECTIONS = ["home", "guide", "ponds", "whatif", "assistant", "trends", "leaderboard", "alerts", "pipeline"]
PARAMETERS = ["ph", "do", "ammonia", "nitrate", "turbidity", "temperature", "salinity"]

BROWSER_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]


def static_checks() -> tuple[list[tuple[str, bool, str]], bool]:
    html = HTML_PATH.read_text(encoding="utf-8")
    blocks = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)
    source = "\n".join(blocks)

    syntax_ok = False
    if shutil.which("node"):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "inline.js"
            target.write_text(source, encoding="utf-8")
            result = subprocess.run(
                ["node", "--check", str(target)], capture_output=True, text=True
            )
            syntax_ok = result.returncode == 0
            if not syntax_ok:
                print(result.stderr.strip())

    checks = [
        ("one inline script block", len(blocks) == 1, str(len(blocks))),
        ("inline JS parses (node --check)", syntax_ok, "node not found" if not shutil.which("node") else ""),
        ("chart.js from cdnjs with SRI", 'integrity="sha384-' in html, ""),
        ("chart.js crossorigin set", 'crossorigin="anonymous"' in html, ""),
        ("api base can be overridden", "window.AQUASENTINEL_API_BASE" in html, ""),
        ("JWT kept in a JS variable", "let token = null;" in html, ""),
        ("no localStorage use", "localStorage" not in html, ""),
        ("all nine sections present", all(f'id="{name}"' in html for name in SECTIONS), ""),
        ("seven sliders", all(f'"{name}"' in source for name in PARAMETERS), ""),
        ("predict posts pond_id", "pond_id:" in source, ""),
        ("uses /api/model/metrics", "/api/model/metrics" in source, ""),
        ("uses /api/report/csv", "/api/report/csv/" in source, ""),
        ("never calls /api/simulate", "/api/simulate" not in source, ""),
        ("skip link present", 'class="skip"' in html, ""),
        ("login dialog present", 'id="loginDialog"' in html, ""),
        (
            "three demo scenarios present",
            all(f'data-scenario="{name}"' in html for name in ("healthy", "spike", "crash")),
            "",
        ),
        ("scenarios use the species ranges endpoint", "/api/species/" in source and "/ranges" in source, ""),
        ("assistant posts to /api/assistant/chat", "/api/assistant/chat" in source, ""),
        (
            "assistant log is a live region",
            'id="chatLog"' in html and 'aria-live="polite"' in html and 'role="log"' in html,
            "",
        ),
        (
            "assistant replies are rendered as text, not HTML",
            "bubble.textContent = text" in source and "innerHTML = body" not in source,
            "",
        ),
        (
            "server text is escaped before innerHTML",
            all(
                marker in source
                for marker in (
                    "function esc(value)",
                    "esc(body.explanation)",
                    "esc(item.message)",
                    "esc(alert.message)",
                    "esc(pond.name)",
                    "esc(data.best_model)",
                    "esc(error.message)",
                )
            ),
            "",
        ),
        (
            "signed-out chat explains and offers sign-in",
            "function showSignInPrompt()" in source and 'button.textContent = "Sign in"' in source,
            "",
        ),
        (
            "disabled fields look disabled",
            "input:disabled" in html and "select:disabled" in html,
            "",
        ),
        (
            "file:// opening is explained instead of failing silently",
            'location.protocol === "file:"' in source and 'id="serveBanner"' in html,
            "",
        ),
    ]
    return checks, syntax_ok


def render_checks(url: str) -> list[tuple[str, bool, str]] | None:
    browser = next((path for path in BROWSER_CANDIDATES if Path(path).is_file()), None)
    if browser is None:
        print("SKIP  headless render: no Edge/Chrome binary found")
        return None

    result = subprocess.run(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--virtual-time-budget=8000",
            "--dump-dom",
            url,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    dom = result.stdout
    if not dom.strip():
        print("SKIP  headless render: the browser returned no DOM (is the server running?)")
        return None

    health = re.search(r'<span class="health" id="health"[^>]*>(.*?)</span>', dom, re.S)
    health_text = health.group(1).strip() if health else ""
    slider_ids = set(re.findall(r'id="slider-([a-z]+)"', dom))

    return [
        ("page renders the hero headline", "one honest verdict" in dom, ""),
        ("seven sliders are built by JS", slider_ids == set(PARAMETERS), ",".join(sorted(slider_ids))),
        ("nine sections render", len(re.findall(r"<section", dom)) == 9, str(len(re.findall(r"<section", dom)))),
        (
            "assistant panel waits for sign-in",
            (lambda tag: tag is not None and "disabled" in tag.group(0))(
                re.search(r'<input[^>]*id="chatInput"[^>]*>', dom)
            ),
            "",
        ),
        (
            "signed-out chat offers a sign-in button",
            (lambda log: log is not None and "<button" in log.group(0))(
                re.search(r'id="chatLog".*?</div>', dom, re.S)
            ),
            "",
        ),
        (
            "API health badge resolved in the browser",
            bool(health_text) and "offline" not in health_text.lower() and "checking" not in health_text.lower(),
            health_text or "empty",
        ),
        ("pond grid awaits sign-in", "Sign in to load pond status" in dom, ""),
        ("pond picker explains sign-in", "Sign in to choose a pond" in dom, ""),
        (
            "model leaderboard renders before sign-in",
            (lambda table: table is not None and table.group(0).count("<tr") == 6)(
                re.search(r'<table id="modelTable".*?</table>', dom, re.S)
            ),
            "",
        ),
        (
            "trend chart shows the sign-in placeholder",
            "Sign in to see the Pollution Index history." in dom,
            "",
        ),
        (
            "demo scenarios render disabled before sign-in",
            len(re.findall(r'data-scenario="[a-z]+"', dom)) == 3
            and 'data-scenario="healthy" disabled' in dom,
            str(len(re.findall(r'data-scenario="[a-z]+"', dom))),
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="also run a headless browser DOM check")
    parser.add_argument("--url", default="http://127.0.0.1:3000/index.html")
    args = parser.parse_args()

    checks, _ = static_checks()
    if args.render:
        rendered = render_checks(args.url)
        if rendered:
            checks += rendered

    for name, ok, detail in checks:
        suffix = f"  [{detail}]" if detail and not ok else ""
        print(("PASS  " if ok else "FAIL  ") + name + suffix)

    failed = [name for name, ok, _ in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
