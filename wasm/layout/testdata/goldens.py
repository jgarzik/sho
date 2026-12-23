#!/usr/bin/env python3
"""Refresh layout goldens with local Chromium. Tests read only saved data.

Each `<name>.golden` holds, for every element under <body> in document order,
its bounding rectangle in 1/64 pixels and its CSSOM metrics, then the element
found at each point of a grid over the viewport.
"""
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DUMP = """
<script>
const all = [document.body, ...document.body.querySelectorAll('*:not(script)')];
const fixed = v => Math.round(v * 64);
const lines = all.map((e, i) => {
  const r = e.getBoundingClientRect();
  const p = all.indexOf(e.offsetParent);
  return [i, e.localName, fixed(r.x), fixed(r.y), fixed(r.width), fixed(r.height),
    p, e.offsetLeft, e.offsetTop, e.offsetWidth, e.offsetHeight,
    e.clientLeft, e.clientTop, e.clientWidth, e.clientHeight,
    e.scrollWidth, e.scrollHeight].map(v => v ?? 0).join(' ');
});
for (let y = 7; y < 600; y += 37)
  for (let x = 5; x < 800; x += 41)
    lines.push(`hit ${x} ${y} ${all.indexOf(document.elementFromPoint(x, y))}`);
parent.document.documentElement.innerHTML = '<pre>' + lines.join('\\n') + '</pre>';
</script>"""

names = sys.argv[1:] or sorted(p.stem for p in HERE.glob("*.html"))
# The Chromium snap can read only non-hidden paths under the home directory.
with tempfile.TemporaryDirectory(dir=Path.home()) as tmp:
    page = Path(tmp) / "page.html"
    for name in names:
        source = html.escape((HERE / f"{name}.html").read_text() + DUMP)
        # A frame has the exact viewport size; a headless window does not.
        page.write_text('<iframe width="800" height="600" style="border: 0" '
                        f'srcdoc="{source}"></iframe>')
        out = subprocess.run(
            ["chromium", "--headless", "--disable-gpu", "--hide-scrollbars",
             "--font-render-hinting=none", "--window-size=1000,900",
             f"--user-data-dir={tmp}/profile", "--dump-dom", page.as_uri()],
            text=True, timeout=60, check=True, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL).stdout
        values = html.unescape(re.search(r"<pre>(.*?)</pre>", out, re.S)[1])
        (HERE / f"{name}.golden").write_text(values + "\n")
        print(name, values.count("\n") + 1)
