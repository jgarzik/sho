#!/usr/bin/env python3
"""Unified build, lint, guardrail, and test runner for sho.

Used by both local developers and GitHub Actions CI so checks never drift.

Common invocations:
  python3 tools/check.py --lint           # CI lint-and-wasm job (deps, fmt, guardrails, clippy, wasm tests + gc-stress)
  python3 tools/check.py --quick          # Fast local loop (fmt, guardrails, wasm unit tests + gc-stress, workspace clippy)
  python3 tools/check.py --test-release   # Workspace release tests (excluding sharded Test262)
  python3 tools/check.py --test-overflow  # Workspace overflow-checked tests (excluding sharded Test262)
  python3 tools/check.py --build-release  # Shipping release binaries
  python3 tools/check.py --fmt-fix        # Format workspace + all standalone wasm/* crates
  python3 tools/check.py                  # Full local verification (--lint + --test-release + --build-release)
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WASM_CRATES = ("gfx", "dom", "html", "css", "layout", "font", "image", "raster", "unicode", "regexp", "wasi")
STANDALONE_WASM_CRATES = ("image", "raster", "wasi")
CLIPPY_FLAGS = ("--", "-D", "warnings", "-D", "clippy::undocumented_unsafe_blocks")


def run(cmd: list[str], *, nice: bool = False, env: dict[str, str] | None = None) -> None:
    full_cmd = (["nice", *cmd] if nice else cmd)
    print(f"+ {' '.join(full_cmd)}", flush=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    subprocess.run(full_cmd, cwd=REPO_ROOT, env=merged_env, check=True)


def run_capture(cmd: list[str]) -> str:
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return proc.stdout


def check_pure_rust_and_deps() -> None:
    print("==> Checking pure-Rust sources and dependencies", flush=True)
    tracked = run_capture(["git", "ls-files"]).splitlines()
    bad_files = [
        f for f in tracked if re.search(r"\.(c|cc|cpp|cxx|h|hpp)$", f, re.IGNORECASE)
    ]
    if bad_files:
        raise SystemExit(f"Forbidden C/C++ source files tracked: {bad_files}")

    deps = run_capture(
        ["cargo", "tree", "--workspace", "--edges", "normal,build", "--locked", "--prefix", "none"]
    ).splitlines()
    forbidden = [
        line
        for line in deps
        if re.match(r"^(?:cc|cmake|bindgen|wasmtime|wasmer|wasmi)\s|^[a-zA-Z0-9_-]+-sys\s", line)
    ]
    if forbidden:
        raise SystemExit(f"Forbidden native/runtime dependency found:\n" + "\n".join(forbidden))

    shoken_deps = run_capture(
        [
            "cargo",
            "tree",
            "-p",
            "shoken",
            "--depth",
            "1",
            "--edges",
            "normal,build",
            "--locked",
            "--prefix",
            "none",
        ]
    ).splitlines()
    allowed_re = re.compile(r"^(?:shoken|sho-abi|libc|cranelift-codegen|cranelift-frontend)\s")
    extra_shoken = [line for line in shoken_deps if line.strip() and not allowed_re.match(line)]
    if extra_shoken:
        raise SystemExit(
            "Unexpected direct dependency in `shoken`:\n" + "\n".join(extra_shoken)
        )


def fmt_all(*, check: bool, nice: bool) -> None:
    flag = ["--check"] if check else []
    run(["cargo", "fmt", "--all", *flag], nice=nice)
    for m in STANDALONE_WASM_CRATES:
        run(["cargo", "fmt", "--manifest-path", f"wasm/{m}/Cargo.toml", *flag], nice=nice)


def guardrails_and_unicode() -> None:
    run([sys.executable, "-B", "tools/check_arch_guardrails.py"])
    run([sys.executable, "-B", "tools/gen_unicode_tables.py", "--check"])


def lint_and_wasm(*, nice: bool) -> None:
    check_pure_rust_and_deps()
    fmt_all(check=True, nice=nice)
    guardrails_and_unicode()

    run(["cargo", "test", "-p", "sho-abi", "-p", "sho-guest", "-p", "sho-http", "--locked"], nice=nice)
    run(
        [
            "cargo",
            "clippy",
            "-p",
            "sho-abi",
            "-p",
            "sho-guest",
            "-p",
            "sho-http",
            "--locked",
            "--target",
            "wasm32-unknown-unknown",
            "--release",
            *CLIPPY_FLAGS,
        ],
        nice=nice,
    )
    for m in WASM_CRATES:
        manifest = f"wasm/{m}/Cargo.toml"
        run(
            ["cargo", "clippy", "--manifest-path", manifest, "--locked", "--all-targets", *CLIPPY_FLAGS],
            nice=nice,
        )
        run(
            [
                "cargo",
                "clippy",
                "--manifest-path",
                manifest,
                "--locked",
                "--target",
                "wasm32-unknown-unknown",
                "--release",
                *CLIPPY_FLAGS,
            ],
            nice=nice,
        )
        run(["cargo", "test", "--manifest-path", manifest, "--locked"], nice=nice)

    # Run native sho-js browser-feature clippy + unit tests under GC stress mode.
    run(
        [
            "cargo",
            "clippy",
            "-p",
            "sho-js",
            "--locked",
            "--features",
            "browser",
            "--all-targets",
            *CLIPPY_FLAGS,
        ],
        nice=nice,
    )
    run(
        [
            "cargo",
            "test",
            "-p",
            "sho-js",
            "--locked",
            "--features",
            "browser,gc-stress",
            "--lib",
        ],
        nice=nice,
    )

    run(
        [
            "cargo",
            "clippy",
            "--workspace",
            "--release",
            "--locked",
            "--all-targets",
            *CLIPPY_FLAGS,
        ],
        nice=nice,
    )


def quick_check(*, nice: bool) -> None:
    fmt_all(check=True, nice=nice)
    guardrails_and_unicode()
    run(["cargo", "test", "-p", "sho-abi", "-p", "sho-guest", "-p", "sho-http", "--locked"], nice=nice)
    for m in WASM_CRATES:
        run(["cargo", "test", "--manifest-path", f"wasm/{m}/Cargo.toml", "--locked"], nice=nice)
    run(
        [
            "cargo",
            "test",
            "-p",
            "sho-js",
            "--locked",
            "--features",
            "gc-stress",
            "--lib",
        ],
        nice=nice,
    )
    run(
        ["cargo", "clippy", "--workspace", "--locked", "--all-targets", *CLIPPY_FLAGS],
        nice=nice,
    )


def test_release(*, nice: bool, include_test262: bool) -> None:
    cmd = ["cargo", "test", "--workspace", "--release", "--locked"]
    if not include_test262:
        cmd.extend(["--", "--skip", "test262_curated_ecmascript_compliance"])
    run(cmd, nice=nice)
    run(
        ["cargo", "test", "-p", "sho-js", "--release", "--locked", "--features", "browser", "--test", "browser"],
        nice=nice,
    )


def test_overflow(*, nice: bool, include_test262: bool) -> None:
    cmd = ["cargo", "test", "--workspace", "--locked"]
    if not include_test262:
        cmd.extend(["--", "--skip", "test262_curated_ecmascript_compliance"])
    overflow_env = {
        "CARGO_PROFILE_DEV_OPT_LEVEL": "2",
        "CARGO_PROFILE_DEV_DEBUG_ASSERTIONS": "true",
        "CARGO_PROFILE_DEV_OVERFLOW_CHECKS": "true",
        "CARGO_PROFILE_TEST_OPT_LEVEL": "2",
        "CARGO_PROFILE_TEST_DEBUG_ASSERTIONS": "true",
        "CARGO_PROFILE_TEST_OVERFLOW_CHECKS": "true",
    }
    run(cmd, nice=nice, env=overflow_env)
    run(
        ["cargo", "test", "-p", "sho-js", "--locked", "--features", "browser", "--test", "browser"],
        nice=nice,
        env=overflow_env,
    )


def build_release(*, nice: bool) -> None:
    run(["cargo", "build", "--workspace", "--release", "--locked"], nice=nice)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lint", action="store_true", help="Run CI lint, guardrails, clippy, and wasm/* tests")
    parser.add_argument("--quick", action="store_true", help="Fast local fmt, guardrails, wasm tests, and clippy")
    parser.add_argument("--fmt-fix", action="store_true", help="Format workspace and all wasm/* crates")
    parser.add_argument("--test-release", action="store_true", help="Run workspace release tests")
    parser.add_argument("--test-overflow", action="store_true", help="Run workspace overflow-checked tests")
    parser.add_argument("--build-release", action="store_true", help="Build release binaries")
    parser.add_argument("--with-test262", action="store_true", help="Include Test262 in workspace test runs")
    parser.add_argument("--nice", action="store_true", help="Prefix cargo commands with `nice`")
    args = parser.parse_args(argv)

    selected = any(
        (
            args.lint,
            args.quick,
            args.fmt_fix,
            args.test_release,
            args.test_overflow,
            args.build_release,
        )
    )
    if not selected:
        lint_and_wasm(nice=args.nice)
        test_release(nice=args.nice, include_test262=args.with_test262)
        build_release(nice=args.nice)
        return 0

    if args.fmt_fix:
        fmt_all(check=False, nice=args.nice)
    if args.quick:
        quick_check(nice=args.nice)
    if args.lint:
        lint_and_wasm(nice=args.nice)
    if args.test_release:
        test_release(nice=args.nice, include_test262=args.with_test262)
    if args.test_overflow:
        test_overflow(nice=args.nice, include_test262=args.with_test262)
    if args.build_release:
        build_release(nice=args.nice)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
