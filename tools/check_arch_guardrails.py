#!/usr/bin/env python3
"""Repository architecture guardrails checked in CI.

Hard failures (exit non-zero):
1. Zero `use super::*;` in non-test source code across `src/`, `sho-js/src/`,
   `shojs/src/`, `websho/src/`, and `wasm/*/src/`.
2. Zero raw `.shadow.push(` calls outside `sho-js/src/gc/` and
   `sho-js/src/runtime/mod.rs` (in non-test code).
3. Zero raw `"js_rt_` import strings in `sho-js/src/compiler/` (must use
   compile-time `crate::rt_abi::RtFn`).
4. Zero duplicated wire-contract constants (`OP_*`, `RING_E*`,
   `MAX_HTTP_HEADER_BYTES`, `SHCP_*`, `BROKER_*`) defined outside `wasm/abi/`
   and `wasm/http/`.
5. File-size ratchet (`tools/file_size_ratchet.json`): no non-generated,
   non-test `.rs` file may newly exceed 2,000 lines, and no grandfathered
   oversized file may grow past its ratcheted ceiling.
6. Node JS bundle hygiene (`sho-js/src/node/js/*.js`): valid UTF-8,
   non-empty, no merge conflict markers or stray `debugger;` statements.

Use `--update-ratchet` to ratchet down (or initialize) `file_size_ratchet.json`
after shrinking oversized files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RATCHET_PATH = REPO_ROOT / "tools" / "file_size_ratchet.json"
GENERATED_FILES = {
    "wasm/unicode/src/tables.rs",
    "wasm/html/src/entities.rs",
}
SHADOW_PUSH_ALLOWED_PREFIXES = (
    "sho-js/src/gc/",
    "sho-js/src/runtime/mod.rs",
)
WIRE_CONTRACT_OWNERS = (
    "wasm/abi/",
    "wasm/http/",
)
MAX_SOFT_LINES = 2000

WIRE_CONST_RE = re.compile(
    r"\b(?:pub(?:\([^)]*\))?\s+)?const\s+"
    r"(?:OP_[A-Z0-9_]+|RING_E[A-Z0-9_]+|WASM_CTL_[A-Z0-9_]+|MAX_HTTP_HEADER_BYTES"
    r"|SHCP_[A-Z0-9_]+|BROKER_[A-Z0-9_]+|SVC_[A-Z0-9_]+|EVT_[A-Z0-9_]+"
    r"|REQ_[A-Z0-9_]+|REPLY_[A-Z0-9_]+|FS_OPEN_[A-Z0-9_]+"
    r"|NET_(?:AF|SOCK|SHUT|SEND|RECV|SOCKOPT)_[A-Z0-9_]+)\s*:"
)


def is_test_file(rel: str) -> bool:
    name = Path(rel).name
    return name == "tests.rs" or name.endswith("_tests.rs") or rel.startswith("tests/")


def iter_source_files() -> list[tuple[str, Path]]:
    roots = [
        REPO_ROOT / "src",
        REPO_ROOT / "sho-js" / "src",
        REPO_ROOT / "shojs" / "src",
        REPO_ROOT / "websho" / "src",
    ]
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


def _strip_comments_and_strings(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Removes line/block comments and string/char literals for brace counting."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if in_block_comment:
            end = line.find("*/", i)
            if end == -1:
                return "".join(out), True
            in_block_comment = False
            i = end + 2
            continue
        ch = line[i]
        nxt = line[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            break
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "r" and (nxt == '"' or nxt == "#"):
            hashes = 0
            j = i + 1
            while j < n and line[j] == "#":
                hashes += 1
                j += 1
            if j < n and line[j] == '"':
                close = '"' + ("#" * hashes)
                end = line.find(close, j + 1)
                if end == -1:
                    break
                i = end + len(close)
                continue
        if ch == '"':
            i += 1
            while i < n:
                if line[i] == "\\":
                    i += 2
                elif line[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "'":
            if i + 2 < n and line[i + 1] == "\\":
                end = line.find("'", i + 2)
                if end != -1:
                    i = end + 1
                    continue
            elif i + 2 < n and line[i + 2] == "'":
                i += 3
                continue
        out.append(ch)
        i += 1
    return "".join(out), in_block_comment


def non_test_lines(lines: list[str]) -> list[tuple[int, str]]:
    """Returns `(1-based lineno, line)` excluding items annotated with `#[cfg(test)]`.

    Skips only the balanced item following each `#[cfg(test)]` (whether a
    single-statement `use`/`mod foo;` ending in `;` or a `{ ... }` block such as
    `mod tests { ... }` or `fn helper() { ... }`), then resumes scanning the rest
    of the file so attributes early in a file never mask code below them.
    """
    out: list[tuple[int, str]] = []
    skipping_cfg_test = False
    awaiting_item = False
    brace_depth = 0
    in_block_comment = False

    for idx, line in enumerate(lines, 1):
        code, in_block_comment = _strip_comments_and_strings(line, in_block_comment)
        stripped = code.strip()

        if skipping_cfg_test:
            if awaiting_item:
                if not stripped or stripped.startswith("#["):
                    continue
                opens = code.count("{")
                closes = code.count("}")
                if opens > 0:
                    brace_depth = opens - closes
                    awaiting_item = False
                    if brace_depth <= 0:
                        skipping_cfg_test = False
                        brace_depth = 0
                elif ";" in code:
                    skipping_cfg_test = False
                    awaiting_item = False
            else:
                brace_depth += code.count("{") - code.count("}")
                if brace_depth <= 0:
                    skipping_cfg_test = False
                    brace_depth = 0
            continue

        if re.match(r"^\s*#\[cfg\(test\)\]\s*$", code):
            skipping_cfg_test = True
            awaiting_item = True
            brace_depth = 0
            continue

        out.append((idx, line))

    return out


def load_ratchet() -> dict[str, int]:
    if not RATCHET_PATH.is_file():
        return {}
    data = json.loads(RATCHET_PATH.read_text(encoding="utf-8"))
    return {str(k): int(v) for k, v in data.get("files", {}).items()}


def save_ratchet(oversized: dict[str, int]) -> None:
    payload = {
        "max_soft_lines": MAX_SOFT_LINES,
        "files": dict(sorted(oversized.items())),
    }
    RATCHET_PATH.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def check_js_bundles(errors: list[str]) -> int:
    js_dirs = [
        REPO_ROOT / "sho-js" / "src" / "node" / "js",
        REPO_ROOT / "sho-js" / "src" / "browser",
    ]
    count = 0
    for js_dir in js_dirs:
        if not js_dir.is_dir():
            continue
        for path in sorted(js_dir.rglob("*.js")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            count += 1
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                errors.append(f"{rel}: invalid UTF-8 in JS bundle ({exc})")
                continue
            if not text.strip():
                errors.append(f"{rel}: empty JS bundle file")
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if line.startswith(("<<<<<<<", "=======", ">>>>>>>")):
                    errors.append(f"{rel}:{lineno}: merge conflict marker in JS bundle")
                if re.match(r"^\s*debugger\s*;?\s*$", line):
                    errors.append(f"{rel}:{lineno}: stray `debugger;` statement in JS bundle")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-ratchet",
        action="store_true",
        help="Write current oversized file line counts to tools/file_size_ratchet.json",
    )
    args = parser.parse_args(argv)

    errors: list[str] = []
    oversized: dict[str, int] = {}

    for rel, path in iter_source_files():
        if rel in GENERATED_FILES or is_test_file(rel):
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        nt_lines = non_test_lines(lines)

        if len(nt_lines) > MAX_SOFT_LINES:
            oversized[rel] = len(nt_lines)

        for lineno, line in nt_lines:
            stripped = line.strip()
            if stripped.startswith("//"):
                continue

            if re.search(r"\buse\s+super::\*;", line):
                errors.append(
                    f"{rel}:{lineno}: forbidden non-test `use super::*;` (use explicit imports)"
                )

            if (
                rel.startswith("sho-js/src/")
                and not rel.startswith(SHADOW_PUSH_ALLOWED_PREFIXES)
                and ".shadow.push(" in line
            ):
                errors.append(
                    f"{rel}:{lineno}: forbidden raw `.shadow.push(` outside `gc/` or `runtime/mod.rs` "
                    "(use `Runtime::root_push` / `ShadowScope`)"
                )

            if rel.startswith("sho-js/src/compiler/") and '"js_rt_' in line:
                errors.append(
                    f"{rel}:{lineno}: forbidden raw `\"js_rt_...\"` string in compiler "
                    "(use `crate::rt_abi::RtFn`)"
                )

            if not rel.startswith(WIRE_CONTRACT_OWNERS) and WIRE_CONST_RE.search(line):
                errors.append(
                    f"{rel}:{lineno}: duplicated wire-contract constant outside `wasm/abi` or "
                    "`wasm/http` (import from `sho-abi` or `sho-http`)"
                )

    js_count = check_js_bundles(errors)

    if args.update_ratchet:
        save_ratchet(oversized)
        print(
            f"Updated {RATCHET_PATH.relative_to(REPO_ROOT)} with {len(oversized)} oversized file(s)."
        )
        return 0

    ratchet = load_ratchet()
    for rel, count in sorted(oversized.items(), key=lambda kv: -kv[1]):
        ceiling = ratchet.get(rel)
        if ceiling is None:
            errors.append(
                f"{rel}: {count} non-test lines exceeds {MAX_SOFT_LINES}-line budget "
                "(new oversized files are forbidden; split before committing)"
            )
        elif count > ceiling:
            errors.append(
                f"{rel}: grew from {ceiling} to {count} non-test lines "
                f"(ratchet ceiling is {ceiling}; split instead of growing oversized files)"
            )
        elif count < ceiling:
            print(
                f"::notice file={rel}::{rel} shrank from {ceiling} to {count} lines "
                "(run `python3 tools/check_arch_guardrails.py --update-ratchet` to lock in)"
            )
        else:
            print(
                f"::warning file={rel}::{rel} has {count} non-test lines "
                f"(ratcheted ceiling: {ceiling}, target: <={MAX_SOFT_LINES})"
            )

    for rel in sorted(set(ratchet) - set(oversized)):
        print(
            f"::notice file={rel}::{rel} is now within the {MAX_SOFT_LINES}-line budget "
            "(run `python3 tools/check_arch_guardrails.py --update-ratchet` to remove from ratchet)"
        )

    if errors:
        for err in errors:
            print(f"::error::{err}", file=sys.stderr)
        print(f"Architecture guardrails FAILED ({len(errors)} violation(s)).", file=sys.stderr)
        return 1

    print(
        f"Architecture guardrails OK (0 hard violations; {len(oversized)} ratcheted file(s) above "
        f"{MAX_SOFT_LINES} lines; {js_count} JS bundle(s) checked)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
