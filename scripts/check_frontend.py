import json
import re
import subprocess
import sys
from pathlib import Path

html = Path("frontend/index.html").read_text(encoding="utf-8")
blocks = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)
print(f"inline script blocks: {len(blocks)}")
source = "\n".join(blocks)
target = Path("frontend/.inline-check.js")
target.write_text(source, encoding="utf-8")
result = subprocess.run(["node", "--check", str(target)], capture_output=True, text=True)
print("node --check exit:", result.returncode)
if result.stdout.strip():
    print(result.stdout.strip())
if result.stderr.strip():
    print(result.stderr.strip())

checks = {
    "chart.js cdn with SRI": "integrity=\"sha384-" in html,
    "crossorigin set": 'crossorigin="anonymous"' in html,
    "api base override": "window.AQUASENTINEL_API_BASE" in html,
    "token kept in a JS variable": "let token = null;" in html,
    "no localStorage use": "localStorage" not in html,
    "all eight sections": all(f'id="{name}"' in html for name in
        ["home", "guide", "ponds", "whatif", "trends", "leaderboard", "alerts", "pipeline"]),
    "predict posts pond_id": "pond_id:" in source,
    "uses model/metrics": "/api/model/metrics" in source,
    "uses report csv": "/api/report/csv/" in source,
    "no simulate call": "/api/simulate" not in source,
    "skip link present": 'class="skip"' in html,
    "dialog login form": 'id="loginDialog"' in html,
}
for name, ok in checks.items():
    print(("PASS " if ok else "FAIL ") + name)
target.unlink()
sys.exit(0 if all(checks.values()) and result.returncode == 0 else 1)
