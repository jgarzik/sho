"""Refresh computed-value fixtures with local Chromium. CI reads saved data."""
from pathlib import Path
import html
import re
import subprocess
import tempfile

here = Path(__file__).resolve().parent
fields = """width margin-top margin-bottom margin-left padding-right min-width
display grid-template-columns opacity height position background-color color
font-size""".split()
with tempfile.TemporaryDirectory(dir=Path.home()) as tmp:
    page = Path(tmp) / "page.html"
    page.write_text(
        (here / "style.html").read_text()
        + f"""
<script>
const style = document.querySelector('#probe').computedStyleMap();
document.body.innerHTML = '<pre>' + {fields!r}.map(
    key => key + '=' + style.get(key)).join('\\n') + '</pre>';
</script>"""
    )
    output = subprocess.check_output(
        [
            "chromium",
            "--headless",
            "--disable-gpu",
            "--window-size=1024,768",
            "--user-data-dir=" + tmp + "/profile",
            "--dump-dom",
            page.as_uri(),
        ],
        text=True,
        timeout=45,
    )
    values = html.unescape(re.search(r"<pre>(.*?)</pre>", output, re.S)[1])
    (here / "style.golden").write_text(values + "\n")
