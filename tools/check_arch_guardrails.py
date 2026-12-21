#!/usr/bin/env python3
"""Repository architecture guardrails checked in CI.

Hard failures (exit non-zero):
1. Zero `use super::*;` in non-test source code across `src/`, `shojs/src/`,
   and `wasm/*/src/`.
2. Zero raw `.shadow.push(` calls outside `wasm/js/src/gc/` and
   `wasm/js/src/runtime/mod.rs` (in non-test code).
3. Zero raw `"js_rt_` import strings in `wasm/js/src/compiler/` (must use
   compile-time `crate::rt_abi::RtFn`).

Soft warnings (GitHub Actions `::warning::` annotations, exit 0):
- Non-generated, non-test `.rs` files exceeding 2,000 lines.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATED_FILES = {
    "wasm/unicode/src/tables.rs",
    "wasm/html/src/entities.rs",
}
SHADOW_PUSH_ALLOWED_PREFIXES = (
    "wasm/js/src/gc/",
    "wasm/js/src/runtime/mod.rs",
)
MAX_SOFT_LINES = 2000


def is_test_file(rel: str) -> bool:
    name = Path(rel).name
    return name == "tests.rs" or name.endswith("_tests.rs") or rel.startswith("tests/")


def iter_source_files() -> list[tuple[str, Path]]:
    roots = [REPO_ROOT / "src", REPO_ROOT / "shojs" / "src"]
    wasm_dir = REPO_ROOT / "wasm"
    if wasm_dir.is_dir():
        for child in sorted(wasm_dir.iterdir()):
            src = child / "src"
            if src.is_dir():
                roots.append(src)
    out: list[tuple[str, Path]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.rs")):
            rel = p.relative_to(REPO_ROOT).as_posix()
            out.append((rel, p))
    return out


def non_test_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Returns `(1-based lineno, line)` up to the first top-level `#[cfg(test)]`."""
    out: list[tuple[int, str]] = []
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("#[cfg(test)]") and not line.startswith("    "):
            break
        out.append((idx, line))
    return out


def main() -> int:
    errors: list[str] = []
    warnings: list[tuple[str, int]] = []

    for rel, path in iter_source_files():
        if rel in GENERATED_FILES or is_test_file(rel):
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        nt_lines = non_test_lines(lines)

        if len(nt_lines) > MAX_SOFT_LINES:
            warnings.append((rel, len(nt_lines)))

        for lineno, line in nt_lines:
            stripped = line.strip()
            if stripped.startswith("//"):
                continue

            if re.search(r"\buse\s+super::\*;", line):
                errors.append(
                    f"{rel}:{lineno}: forbidden non-test `use super::*;` (use explicit imports)"
                )

            if (
                rel.startswith("wasm/js/src/")
                and not rel.startswith(SHADOW_PUSH_ALLOWED_PREFIXES)
                and ".shadow.push(" in line
            ):
                errors.append(
                    f"{rel}:{lineno}: forbidden raw `.shadow.push(` outside `gc/` or `runtime/mod.rs` "
                    "(use `Runtime::root_push` / `ShadowScope`)"
                )

            if rel.startswith("wasm/js/src/compiler/") and '"js_rt_' in line:
                errors.append(
                    f"{rel}:{lineno}: forbidden raw `\"js_rt_...\"` string in compiler "
                    "(use `crate::rt_abi::RtFn`)"
                )

    for rel, count in sorted(warnings, key=lambda kv: -kv[1]):
        print(
            f"::warning file={rel}::{rel} has {count} non-test lines (soft budget: {MAX_SOFT_LINES})"
        )

    if errors:
        for err in errors:
            print(f"::error::{err}", file=sys.stderr)
        print(f"Architecture guardrails FAILED ({len(errors)} violation(s)).", file=sys.stderr)
        return 1

    print(
        f"Architecture guardrails OK (0 hard violations; {len(warnings)} file(s) above "
        f"{MAX_SOFT_LINES}-line soft budget)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
