"""Run unmodified CLIs bundled with npm under Node and shojs."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


CASES = [
    ("semver", ["-r", "^1.2.0", "2.0.0", "1.9.0", "1.2.3", "0.1.0"], b""),
    ("semver", ["-i", "minor", "1.2.3"], b""),
    ("which", ["node"], b""),
    ("cssesc", ["--identifier", "a b"], b""),
    ("qrcode-terminal", [], b"sho\n"),
    ("nopt", ["--foo=bar", "--", "file"], b""),
    ("npm", ["--version"], b""),
]


def entry(root, name):
    folder = root if name == "npm" else root / "node_modules" / name
    pkg = json.loads((folder / "package.json").read_text())
    script = pkg["bin"]
    if isinstance(script, dict):
        script = script.get(name) or next(iter(script.values()))
    path = folder / script
    if not path.is_file():
        raise FileNotFoundError(path)
    return path, pkg["version"]


def run(binary, script, args, data):
    with tempfile.TemporaryDirectory() as cwd:
        env = dict(PATH=os.environ["PATH"], HOME=cwd, LANG="C.UTF-8",
                   NO_UPDATE_NOTIFIER="1", npm_config_offline="true")
        result = subprocess.run(
            [binary, script, *args], input=data, capture_output=True,
            cwd=cwd, env=env, timeout=30,
        )
        return result.returncode, result.stdout, result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npm-root", type=Path)
    parser.add_argument(
        "--shojs", type=Path, default=Path("target/release/shojs")
    )
    parser.add_argument("projects", nargs="*")
    args = parser.parse_args()
    root = args.npm_root
    if not root:
        npm = shutil.which("npm")
        if not npm:
            parser.error("install npm or specify --npm-root")
        root = Path(npm).resolve().parents[1]
    if not args.shojs.is_file() or not shutil.which("node"):
        parser.error("provide --shojs and ensure node is on PATH")
    if set(args.projects) - {name for name, _, _ in CASES}:
        parser.error("unknown project")
    print("Node", subprocess.check_output(["node", "-v"], text=True).strip())
    failures = 0
    for name, argv, data in CASES:
        if args.projects and name not in args.projects:
            continue
        try:
            script, version = entry(root.resolve(), name)
            expected = run("node", script, argv, data)
            if expected[0] or not expected[1]:
                raise ValueError(("invalid Node baseline", expected))
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as e:
            print("ERROR", name, e)
            failures += 1
            continue
        try:
            actual = run(args.shojs.resolve(), script, argv, data)
        except subprocess.TimeoutExpired:
            actual = ("timeout", b"", b"")
        ok = actual == expected
        print("PASS" if ok else "FAIL", name, version, *argv, flush=True)
        if not ok:
            failures += 1
            results = [("node", expected), ("shojs", actual)]
            for label, (code, out, err) in results:
                print(label, code, len(out), out[:160], err[:240])
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
