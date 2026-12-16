#!/usr/bin/env python3
"""Fetch and SHA-256-verify the pinned upstream tc39/test262 harness and curated
ECMAScript test subsets into $XDG_CACHE_HOME/sho/test262/<tree_sha256>
(default ~/.cache/sho/test262/<tree_sha256>).
"""

import fcntl
import hashlib
import os
import pathlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request


def load_manifest(path: pathlib.Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, val = line.partition("=")
        if not sep:
            raise ValueError(f"malformed manifest line: {raw!r}")
        values[key.strip()] = val.strip()
    return values


def cache_root() -> pathlib.Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = pathlib.Path(xdg) if xdg else pathlib.Path.home() / ".cache"
    return base / "sho" / "test262"


def canonical_tree_hash(root: pathlib.Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    files = sorted(root.rglob("*.js"), key=lambda p: p.relative_to(root).as_posix())
    for path in files:
        rel = path.relative_to(root).as_posix().encode("utf-8")
        data = path.read_bytes()
        digest.update(rel + b"\0" + str(len(data)).encode("ascii") + b"\0" + data)
        count += 1
    return count, digest.hexdigest()


def ensure_test262_suite(manifest_path: pathlib.Path) -> pathlib.Path:
    manifest = load_manifest(manifest_path)
    repo = manifest["repo"]
    commit = manifest["commit"]
    expected_hash = manifest["tree_sha256"]
    expected_count = int(manifest["file_count"])
    prefixes = [p.strip().rstrip("/") + "/" for p in manifest["prefixes"].split(",") if p.strip()]

    root = cache_root()
    root.mkdir(parents=True, exist_ok=True)
    dest = root / expected_hash
    marker = dest / ".verified"

    if marker.exists() and marker.read_text(encoding="utf-8").strip() == expected_hash:
        return dest

    if os.environ.get("SHO_OFFLINE", "").strip() not in ("", "0", "false", "False"):
        raise RuntimeError(
            f"Test262 cache missing at {dest} and SHO_OFFLINE is set. "
            f"Run `python3 {manifest_path.parent / 'fetch.py'}` with network access."
        )

    lock_path = root / f".{expected_hash}.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if marker.exists() and marker.read_text(encoding="utf-8").strip() == expected_hash:
            return dest

        url = f"https://github.com/{repo}/archive/{commit}.tar.gz"
        tmp_root = pathlib.Path(tempfile.mkdtemp(prefix=f".tmp-{expected_hash[:12]}-", dir=root))
        try:
            tar_path = tmp_root / "test262.tar.gz"
            extract_dir = tmp_root / "extract"
            extract_dir.mkdir()

            req = urllib.request.Request(url, headers={"User-Agent": "sho-test262-fetch"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tar_path, "wb") as out:
                shutil.copyfileobj(resp, out)

            repo_name = repo.split("/")[-1]
            archive_prefix = f"{repo_name}-{commit}/"
            with tarfile.open(tar_path, "r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile() or not member.name.startswith(archive_prefix):
                        continue
                    rel = member.name[len(archive_prefix):]
                    if not rel.endswith(".js"):
                        continue
                    if not any(rel.startswith(p) for p in prefixes):
                        continue
                    rel_path = pathlib.PurePosixPath(rel)
                    if rel_path.is_absolute() or ".." in rel_path.parts:
                        raise ValueError(f"unsafe archive member path: {member.name!r}")
                    out_path = extract_dir / rel
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)

            count, actual_hash = canonical_tree_hash(extract_dir)
            if count != expected_count or actual_hash != expected_hash:
                raise ValueError(
                    f"test262 tree hash mismatch: expected {expected_count} files / {expected_hash}, "
                    f"got {count} files / {actual_hash}"
                )

            (extract_dir / ".verified").write_text(f"{expected_hash}\n", encoding="utf-8")
            if dest.exists():
                shutil.rmtree(dest)
            extract_dir.rename(dest)
        finally:
            if tmp_root.exists():
                shutil.rmtree(tmp_root)

    return dest


def main() -> int:
    manifest_path = pathlib.Path(__file__).resolve().parent / "manifest.txt"
    dest = ensure_test262_suite(manifest_path)
    print(dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
