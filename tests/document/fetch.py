"""Verify individual upstream fixtures, including cached files, with retry/backoff."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.error
import urllib.request

REPOS = {"wpt": "web-platform-tests/wpt", "h5": "html5lib/html5lib-tests"}
MAX_ATTEMPTS = 3


def download_with_retry(url: str, name: str) -> bytes:
    last_err: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=60) as source:
                return source.read()
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            last_err = err
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(2**attempt)
    sys.exit(f"failed to download {name} after {MAX_ATTEMPTS} attempts: {last_err}")


def main() -> None:
    prefix = sys.argv[1]
    root = Path(os.getenv("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "sho/document"
    for line in Path(__file__).with_name("manifest").read_text().splitlines():
        if not line.strip():
            continue
        digest, repo, rev, name = line.split()
        if not name.startswith(prefix):
            continue
        dest = root / digest
        if not dest.exists():
            if os.getenv("SHO_OFFLINE", "0") != "0":
                sys.exit(f"missing offline fixture {name}")
            url = f"https://raw.githubusercontent.com/{REPOS[repo]}/{rev}/{name}"
            data = download_with_retry(url, name)
            if hashlib.sha256(data).hexdigest() != digest:
                sys.exit(f"bad download {name}")
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                path = Path(tmp) / digest
                path.write_bytes(data)
                path.replace(dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            sys.exit(f"corrupt fixture {name}")
        print(name, dest)


if __name__ == "__main__":
    main()
