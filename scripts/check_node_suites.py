"""Compare upstream TAP and Mocha test files in trusted local checkouts."""

import argparse
import collections
import concurrent.futures
import os
import re
import subprocess
from pathlib import Path


PROJECTS = ("cssesc", "qrcode-terminal", "node-semver", "node-which",
            "nopt", "cli")


def discover(root, project):
    folder = root / project
    pattern = "tests/*.js" if project == "cssesc" else "test/*.js"
    files = subprocess.check_output(
        ["git", "ls-files", "-z", pattern], cwd=folder, text=True
    )
    tests = [folder / f for f in files.split("\0")
             if f and "fixtures" not in Path(f).parts]
    if not tests:
        raise ValueError(f"No tests found for {project}")
    return tests


def signature(output, mocha):
    if mocha:
        passed = re.findall(r"^\s*(\d+) passing\b", output, re.M)
        return passed if passed and int(passed[-1]) else None
    # Compare plans and assertion counts at each depth. Durations,
    # absolute paths and formatting can differ between runtimes.
    plans = re.findall(r"^([ ]*)1\.\.(\d+)\b", output, re.M)
    tests = re.findall(r"^([ ]*)ok \d+\b", output, re.M)
    failed = re.search(r"^ *(not ok|Bail out!)", output, re.M)
    if not plans or not tests or failed:
        return None
    top = [count for indent, count in plans if not indent]
    if top != [str(tests.count(""))]:
        return None
    return collections.Counter(plans), collections.Counter(tests)


def run(binary, root, project, test):
    folder = root / project
    bins = [folder / "node_modules/.bin", root / "node_modules/.bin"]
    env = dict(os.environ, LC_ALL="sk", TAP_COLORS="0", FORCE_COLOR="0")
    env["PATH"] = os.pathsep.join([*map(str, bins), env["PATH"]])
    mocha = project in ("cssesc", "qrcode-terminal")
    cmd = [binary]
    if mocha:
        cmd.append(root / "node_modules/mocha/bin/_mocha")
    cmd.append(test)
    try:
        result = subprocess.run(
            cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, errors="replace", timeout=120,
        )
    except subprocess.TimeoutExpired:
        return None, "timeout"
    counts = signature(result.stdout, mocha) if not result.returncode else None
    failure = re.search(r"^ *not ok .*", result.stdout, re.M)
    detail = failure[0].strip() if failure else (
        result.stderr or result.stdout
    )[-400:].strip()
    return counts, f"exit {result.returncode} {detail}"


def compare(root, shojs, project, test):
    name = test.relative_to(root)
    expected, note = run("node", root, project, test)
    if not expected:
        return False, f"BASELINE {name} {note}"
    actual, note = run(shojs, root, project, test)
    if actual != expected:
        reason = "different test counts" if actual else note
        return False, f"FAIL {name} {reason}"
    return True, f"PASS {name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("projects", nargs="*")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--shojs", type=Path, default=Path("target/release/shojs")
    )
    args = parser.parse_args()
    projects = args.projects or PROJECTS
    if set(projects) - set(PROJECTS) or len(set(projects)) != len(projects):
        parser.error("choose distinct projects from " + ", ".join(PROJECTS))
    root = args.root.resolve()
    binary = args.shojs.resolve(strict=True)
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for project in projects:
            tests = discover(root, project)
            jobs = [
                pool.submit(compare, root, binary, project, t) for t in tests
            ]
            passed = 0
            for job in jobs:
                ok, message = job.result()
                print(message, flush=True)
                passed += ok
            failed += len(tests) - passed
            print(f"{project} {passed}/{len(tests)}", flush=True)
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
