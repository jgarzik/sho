"""Regenerate the compile-time sorted HTML5 named character reference table."""

import html.entities
from pathlib import Path


def rust_escape(value: str) -> str:
    out = []
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif 0x20 <= code <= 0x7E:
            out.append(ch)
        else:
            out.append(f"\\u{{{code:x}}}")
    return "".join(out)


def main() -> None:
    target = Path(__file__).with_name("src").joinpath("entities.rs")
    target.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(html.entities.html5.items())
    lines = [
        "//! Compile-time sorted WHATWG HTML5 named character reference table.",
        "//!",
        "//! Regenerate with `python3 wasm/html/entities.py`.",
        "",
        "/// Sorted `(entity_key, replacement_utf8)` table derived from the WHATWG HTML5",
        "/// named character reference list (keys include trailing `;` when required).",
        "pub(crate) const ENTITIES: &[(&str, &str)] = &[",
    ]
    for key, value in items:
        lines.append(f'    ("{rust_escape(key)}", "{rust_escape(value)}"),')
    lines.extend(
        [
            "];",
            "",
            "/// Looks up a named character reference in O(log N) time with zero allocation.",
            "#[inline]",
            "pub(crate) fn lookup(name: &str) -> Option<&'static str> {",
            "    ENTITIES",
            "        .binary_search_by_key(&name, |&(k, _)| k)",
            "        .ok()",
            "        .map(|i| ENTITIES[i].1)",
            "}",
            "",
        ]
    )
    target.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
