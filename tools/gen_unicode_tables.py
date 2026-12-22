#!/usr/bin/env python3
"""Deterministic Unicode 17.0.0 UCD table generator and integrity verifier for
`wasm/unicode/src/tables.rs`.

Usage:
    # Offline integrity & structural verification (runs in CI, zero network):
    python3 tools/gen_unicode_tables.py --check

    # Verify generator reproduces committed `tables.rs` byte-for-byte from local UCD files:
    python3 tools/gen_unicode_tables.py --ucd-dir ~/.cache/sho/ucd-17.0.0 --verify-ucd

    # Download UCD 17.0.0 files (SHA-256 verified against ucd-manifest.json) and regenerate:
    python3 tools/gen_unicode_tables.py --fetch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "wasm" / "unicode" / "ucd-manifest.json"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "sho" / "ucd-17.0.0"

# ECMA-262 Table 66 Binary properties of code points (canonical names).
ECMA_BINARY_PROPS = [
    "ASCII",
    "ASCII_Hex_Digit",
    "Alphabetic",
    "Any",
    "Assigned",
    "Bidi_Control",
    "Bidi_Mirrored",
    "Case_Ignorable",
    "Cased",
    "Changes_When_Casefolded",
    "Changes_When_Casemapped",
    "Changes_When_Lowercased",
    "Changes_When_NFKC_Casefolded",
    "Changes_When_Titlecased",
    "Changes_When_Uppercased",
    "Dash",
    "Default_Ignorable_Code_Point",
    "Deprecated",
    "Diacritic",
    "Emoji",
    "Emoji_Component",
    "Emoji_Modifier",
    "Emoji_Modifier_Base",
    "Emoji_Presentation",
    "Extended_Pictographic",
    "Extender",
    "Grapheme_Base",
    "Grapheme_Extend",
    "Hex_Digit",
    "IDS_Binary_Operator",
    "IDS_Trinary_Operator",
    "ID_Continue",
    "ID_Start",
    "Ideographic",
    "Join_Control",
    "Logical_Order_Exception",
    "Lowercase",
    "Math",
    "Noncharacter_Code_Point",
    "Pattern_Syntax",
    "Pattern_White_Space",
    "Quotation_Mark",
    "Radical",
    "Regional_Indicator",
    "Sentence_Terminal",
    "Soft_Dotted",
    "Terminal_Punctuation",
    "Unified_Ideograph",
    "Uppercase",
    "Variation_Selector",
    "White_Space",
    "XID_Continue",
    "XID_Start",
]

# ECMA-262 Table 67 Binary properties of strings (v-flag).
ECMA_STRING_PROPS = [
    "Basic_Emoji",
    "Emoji_Keycap_Sequence",
    "RGI_Emoji_Modifier_Sequence",
    "RGI_Emoji_Flag_Sequence",
    "RGI_Emoji_Tag_Sequence",
    "RGI_Emoji_ZWJ_Sequence",
    "RGI_Emoji",
]


def load_manifest() -> dict:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def coalesce_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    sr = sorted(ranges)
    out = [sr[0]]
    for lo, hi in sr[1:]:
        plo, phi = out[-1]
        if lo <= phi + 1:
            out[-1] = (plo, max(phi, hi))
        else:
            out.append((lo, hi))
    return out


def invert_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    cur = 0
    for lo, hi in coalesce_ranges(ranges):
        if cur < lo:
            out.append((cur, lo - 1))
        cur = hi + 1
    if cur <= 0x10FFFF:
        out.append((cur, 0x10FFFF))
    return out


def parse_cp_range(field: str) -> tuple[int, int]:
    field = field.strip()
    if ".." in field:
        a, b = field.split("..", 1)
        return int(a, 16), int(b, 16)
    v = int(field, 16)
    return v, v


def parse_ucd_ranges(path: Path) -> dict[str, list[tuple[int, int]]]:
    props: dict[str, list[tuple[int, int]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(";")]
            if len(parts) < 2:
                continue
            lo, hi = parse_cp_range(parts[0])
            props.setdefault(parts[1], []).append((lo, hi))
    return props


def fetch_ucd(manifest: dict, ucd_dir: Path) -> None:
    base = manifest["base_url"]
    for rel, expected_sha in manifest["sources"].items():
        dst = ucd_dir / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = base + rel
            print(f"Fetching {url} -> {dst}", file=sys.stderr)
            urllib.request.urlretrieve(url, dst)
        actual_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise SystemExit(
                f"SHA-256 mismatch for UCD input {dst}:\n"
                f"  expected: {expected_sha}\n"
                f"  actual:   {actual_sha}"
            )


def verify_ucd_inputs(manifest: dict, ucd_dir: Path) -> None:
    for rel, expected_sha in manifest["sources"].items():
        dst = ucd_dir / rel
        if not dst.exists():
            raise SystemExit(f"Missing UCD source file {dst} (run with --fetch)")
        actual_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise SystemExit(
                f"SHA-256 mismatch for UCD input {dst}:\n"
                f"  expected: {expected_sha}\n"
                f"  actual:   {actual_sha}"
            )


def generate_tables(manifest: dict, ucd_dir: Path) -> str:
    """Builds the full Rust source of `wasm/unicode/src/tables.rs` from UCD files."""
    # Parse ECMA-262 property aliases (short + canonical long name only, per Table 66).
    bin_aliases: dict[str, list[str]] = {p: [p] for p in ECMA_BINARY_PROPS}
    with open(ucd_dir / "ucd/PropertyAliases.txt", "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(";")]
            if len(parts) >= 2 and parts[1] in bin_aliases:
                # ECMA-262 Table 66 specifies `space` (col 2) for White_Space, not `WSpace` (col 0).
                aliases = parts[1:] if parts[1] == "White_Space" else parts[:2]
                for alias in aliases:
                    if alias and alias not in bin_aliases[parts[1]]:
                        bin_aliases[parts[1]].append(alias)

    gc_aliases: dict[str, list[str]] = {}
    sc_aliases: dict[str, tuple[str, list[str]]] = {}
    with open(ucd_dir / "ucd/PropertyValueAliases.txt", "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(";")]
            if len(parts) < 3:
                continue
            prop, short_name, long_name = parts[0], parts[1], parts[2]
            if prop == "gc":
                aliases = list(dict.fromkeys(a for a in parts[1:] if a))
                gc_aliases[short_name] = aliases
            elif prop == "sc":
                aliases = list(dict.fromkeys(a for a in parts[1:] if a))
                sc_aliases[long_name] = (short_name, aliases)

    # Load code-point property ranges.
    dcp = parse_ucd_ranges(ucd_dir / "ucd/DerivedCoreProperties.txt")
    dnp = parse_ucd_ranges(ucd_dir / "ucd/DerivedNormalizationProps.txt")
    dbp = parse_ucd_ranges(ucd_dir / "ucd/extracted/DerivedBinaryProperties.txt")
    pl = parse_ucd_ranges(ucd_dir / "ucd/PropList.txt")
    ed = parse_ucd_ranges(ucd_dir / "ucd/emoji/emoji-data.txt")
    gc_raw = parse_ucd_ranges(ucd_dir / "ucd/extracted/DerivedGeneralCategory.txt")
    sc_raw = parse_ucd_ranges(ucd_dir / "ucd/Scripts.txt")

    # Derived General_Category unions (C, L, LC, M, N, P, S, Z).
    gc_unions = {
        "C": ["Cc", "Cf", "Cn", "Co", "Cs"],
        "L": ["Ll", "Lm", "Lo", "Lt", "Lu"],
        "LC": ["Ll", "Lt", "Lu"],
        "M": ["Mc", "Me", "Mn"],
        "N": ["Nd", "Nl", "No"],
        "P": ["Pc", "Pd", "Pe", "Pf", "Pi", "Po", "Ps"],
        "S": ["Sc", "Sk", "Sm", "So"],
        "Z": ["Zl", "Zp", "Zs"],
    }
    gc_map: dict[str, list[tuple[int, int]]] = {
        k: coalesce_ranges(v) for k, v in gc_raw.items()
    }
    assigned = coalesce_ranges([r for k, rs in gc_map.items() if k != "Cn" for r in rs])
    gc_map["Cn"] = invert_ranges(assigned)
    for group, members in gc_unions.items():
        gc_map[group] = coalesce_ranges([r for m in members for r in gc_map.get(m, [])])

    # Build binary property map.
    bin_map: dict[str, list[tuple[int, int]]] = {}
    for name in ECMA_BINARY_PROPS:
        if name == "ASCII":
            bin_map[name] = [(0x0, 0x7F)]
        elif name == "Any":
            bin_map[name] = [(0x0, 0x10FFFF)]
        elif name == "Assigned":
            bin_map[name] = assigned
        elif name in dcp:
            bin_map[name] = coalesce_ranges(dcp[name])
        elif name in dnp:
            bin_map[name] = coalesce_ranges(dnp[name])
        elif name in dbp:
            bin_map[name] = coalesce_ranges(dbp[name])
        elif name in pl:
            bin_map[name] = coalesce_ranges(pl[name])
        elif name in ed:
            bin_map[name] = coalesce_ranges(ed[name])
        else:
            raise RuntimeError(f"Missing UCD data for binary property {name}")

    # Script & UAX #24 Script_Extensions (explicit scx replaces Common/Inherited).
    sc_short_to_long = {short: long_name for long_name, (short, _) in sc_aliases.items()}
    sc_by_cp: dict[int, str] = {}
    for long_name, rs in sc_raw.items():
        for lo, hi in rs:
            for cp in range(lo, hi + 1):
                sc_by_cp[cp] = long_name

    scx_explicit: dict[int, list[str]] = {}
    with open(ucd_dir / "ucd/ScriptExtensions.txt", "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(";")]
            if len(parts) < 2:
                continue
            lo, hi = parse_cp_range(parts[0])
            longs = [sc_short_to_long[s] for s in parts[1].split()]
            for cp in range(lo, hi + 1):
                scx_explicit[cp] = longs

    sc_map: dict[str, list[tuple[int, int]]] = {
        k: coalesce_ranges(v) for k, v in sc_raw.items()
    }
    known_sc = coalesce_ranges([r for rs in sc_map.values() for r in rs])
    sc_map["Unknown"] = invert_ranges(known_sc)

    scx_raw: dict[str, list[tuple[int, int]]] = {k: [] for k in sc_aliases}
    for cp in range(0x110000):
        if cp in scx_explicit:
            for ln in scx_explicit[cp]:
                scx_raw[ln].append((cp, cp))
        else:
            scx_raw[sc_by_cp.get(cp, "Unknown")].append((cp, cp))
    scx_map = {k: coalesce_ranges(v) for k, v in scx_raw.items()}

    # Assemble RANGES + PROP_DESCS + lookup tables (deduping identical range slices).
    all_ranges: list[tuple[int, int]] = []
    prop_descs: list[tuple[int, int]] = []
    range_slice_cache: dict[tuple[tuple[int, int], ...], tuple[int, int]] = {}

    def add_prop(rs: list[tuple[int, int]], dedup: bool = False) -> int:
        pid = len(prop_descs)
        if dedup:
            key = tuple(rs)
            cached = range_slice_cache.get(key)
            if cached is not None:
                prop_descs.append(cached)
                return pid
            off = len(all_ranges)
            all_ranges.extend(rs)
            span = (off, len(rs))
            range_slice_cache[key] = span
            prop_descs.append(span)
            return pid
        off = len(all_ranges)
        all_ranges.extend(rs)
        prop_descs.append((off, len(rs)))
        return pid

    bin_entries: list[tuple[str, int]] = []
    for name in ECMA_BINARY_PROPS:
        pid = add_prop(bin_map[name])
        for alias in bin_aliases[name]:
            bin_entries.append((alias, pid))
    bin_entries.sort()

    gc_entries: list[tuple[str, int]] = []
    for short_name in sorted(gc_map):
        pid = add_prop(gc_map[short_name])
        for alias in gc_aliases.get(short_name, [short_name]):
            gc_entries.append((alias, pid))
    gc_entries.sort()

    # Order scripts by 4-letter ISO 15924 short code, sharing RANGES when scx == sc.
    sc_entries: list[tuple[str, int]] = []
    scx_entries: list[tuple[str, int]] = []
    for long_name in sorted(sc_map, key=lambda ln: sc_aliases[ln][0]):
        sc_rs = sc_map[long_name]
        scx_rs = scx_map.get(long_name, sc_rs)
        sc_pid = add_prop(sc_rs, dedup=True)
        scx_pid = add_prop(scx_rs, dedup=True)
        for alias in sc_aliases[long_name][1]:
            sc_entries.append((alias, sc_pid))
            scx_entries.append((alias, scx_pid))
    sc_entries.sort()
    scx_entries.sort()

    # String properties from emoji-sequences.txt + emoji-zwj-sequences.txt.
    str_cps: dict[str, list[tuple[int, int]]] = {p: [] for p in ECMA_STRING_PROPS}
    str_seqs: dict[str, list[list[int]]] = {p: [] for p in ECMA_STRING_PROPS}
    for fname in ("emoji/emoji-sequences.txt", "emoji/emoji-zwj-sequences.txt"):
        with open(ucd_dir / fname, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.split("#", 1)[0].strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(";")]
                if len(parts) < 2 or parts[1] not in str_cps:
                    continue
                prop = parts[1]
                fld = parts[0]
                if ".." in fld:
                    str_cps[prop].append(parse_cp_range(fld))
                else:
                    cps = [int(x, 16) for x in fld.split()]
                    if len(cps) == 1:
                        str_cps[prop].append((cps[0], cps[0]))
                    else:
                        str_seqs[prop].append(cps)
    for k in ECMA_STRING_PROPS:
        if k != "RGI_Emoji":
            str_cps["RGI_Emoji"].extend(str_cps[k])
            str_seqs["RGI_Emoji"].extend(str_seqs[k])

    str_prop_descs: list[tuple[str, int, int, int, int]] = []
    str_seq_descs: list[tuple[int, int]] = []
    str_cp_pool: list[int] = []
    for prop in ECMA_STRING_PROPS:
        cps = coalesce_ranges(str_cps[prop])
        key = tuple(cps)
        if key in range_slice_cache:
            ro, rl = range_slice_cache[key]
        else:
            ro = len(all_ranges)
            rl = len(cps)
            all_ranges.extend(cps)
            if rl > 0:
                range_slice_cache[key] = (ro, rl)
        so = len(str_seq_descs)
        seqs = sorted(set(tuple(s) for s in str_seqs[prop]))
        for seq in seqs:
            co = len(str_cp_pool)
            str_cp_pool.extend(seq)
            str_seq_descs.append((co, len(seq)))
        str_prop_descs.append((prop, ro, rl, so, len(seqs)))

    # Simple Case Folding (`C` + `S`).
    case_fold: list[tuple[int, int]] = []
    with open(ucd_dir / "ucd/CaseFolding.txt", "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(";")]
            if len(parts) >= 3 and parts[1] in ("C", "S"):
                case_fold.append((int(parts[0], 16), int(parts[2], 16)))
    case_fold.sort()

    # Format deterministic rustfmt-compatible Rust source.
    out: list[str] = [
        f"// Generated Unicode {manifest['unicode_version']} property & simple case-folding tables.",
        "// Pure static Rust arrays with zero external dependencies.",
        "",
        "pub const RANGES: &[(u32, u32)] = &[",
    ]
    for lo, hi in all_ranges:
        out.append(f"    (0x{lo:X}, 0x{hi:X}),")
    out.extend(["];", "", "pub const PROP_DESCS: &[(u32, u32)] = &["])
    for off, ln in prop_descs:
        out.append(f"    ({off}, {ln}),")
    for label, entries in [
        ("BIN_PROPS", bin_entries),
        ("GC_PROPS", gc_entries),
        ("SC_PROPS", sc_entries),
        ("SCX_PROPS", scx_entries),
    ]:
        out.extend(["];", "", f"pub const {label}: &[(&str, u16)] = &["])
        for k, v in entries:
            out.append(f'    ("{k}", {v}),')
    out.extend(["];", "", "pub const STR_PROP_DESCS: &[(&str, u32, u32, u32, u32)] = &["])
    for name, ro, rl, so, sl in str_prop_descs:
        out.append(f'    ("{name}", {ro}, {rl}, {so}, {sl}),')
    out.extend(["];", "", "pub const STR_SEQ_DESCS: &[(u32, u16)] = &["])
    for off, ln in str_seq_descs:
        out.append(f"    ({off}, {ln}),")
    out.extend(["];", "", "pub const STR_CP_POOL: &[u32] = &["])
    cur_line = "   "
    for cp in str_cp_pool:
        tok = f" 0x{cp:X},"
        if len(cur_line) + len(tok) >= 100:
            out.append(cur_line)
            cur_line = "   " + tok
        else:
            cur_line += tok
    if cur_line.strip():
        out.append(cur_line)
    out.extend(["];", "", "pub const SIMPLE_CASE_FOLD: &[(u32, u32)] = &["])
    for src, dst in case_fold:
        out.append(f"    (0x{src:X}, 0x{dst:X}),")
    out.append("];")
    out.append("")
    return "\n".join(out)


def check_tables(manifest: dict) -> None:
    out_path = REPO_ROOT / manifest["output"]
    raw = out_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    expected_sha = manifest["output_sha256"]
    if actual_sha != expected_sha:
        raise SystemExit(
            f"SHA-256 mismatch for {out_path}:\n"
            f"  expected: {expected_sha}\n"
            f"  actual:   {actual_sha}"
        )

    text = raw.decode("utf-8")

    def extract_body(name: str) -> str:
        m = re.search(rf"pub const {name}:.*?=\s*&\[(.*?)\];", text, re.S)
        if not m:
            raise SystemExit(f"missing table `{name}` in {out_path}")
        return m.group(1)

    ranges = [
        (int(a, 16), int(b, 16))
        for a, b in re.findall(r"\(0x([0-9A-Fa-f]+),\s*0x([0-9A-Fa-f]+)\)", extract_body("RANGES"))
    ]
    prop_descs = [
        (int(a), int(b))
        for a, b in re.findall(r"\((\d+),\s*(\d+)\)", extract_body("PROP_DESCS"))
    ]
    str_prop_descs = [
        (n, int(ro), int(rl), int(so), int(sl))
        for n, ro, rl, so, sl in re.findall(
            r'\("([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)',
            extract_body("STR_PROP_DESCS"),
        )
    ]
    str_seq_descs = [
        (int(a), int(b))
        for a, b in re.findall(r"\((\d+),\s*(\d+)\)", extract_body("STR_SEQ_DESCS"))
    ]
    str_cp_pool = [
        int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]+)", extract_body("STR_CP_POOL"))
    ]
    case_fold = [
        (int(a, 16), int(b, 16))
        for a, b in re.findall(
            r"\(0x([0-9A-Fa-f]+),\s*0x([0-9A-Fa-f]+)\)", extract_body("SIMPLE_CASE_FOLD")
        )
    ]

    named_tables: dict[str, list[tuple[str, int]]] = {}
    for tname in ("BIN_PROPS", "GC_PROPS", "SC_PROPS", "SCX_PROPS"):
        named_tables[tname] = [
            (k, int(v))
            for k, v in re.findall(r'\("([^"]+)",\s*(\d+)\)', extract_body(tname))
        ]

    actual_counts = {
        "RANGES": len(ranges),
        "PROP_DESCS": len(prop_descs),
        "BIN_PROPS": len(named_tables["BIN_PROPS"]),
        "GC_PROPS": len(named_tables["GC_PROPS"]),
        "SC_PROPS": len(named_tables["SC_PROPS"]),
        "SCX_PROPS": len(named_tables["SCX_PROPS"]),
        "STR_PROP_DESCS": len(str_prop_descs),
        "STR_SEQ_DESCS": len(str_seq_descs),
        "STR_CP_POOL": len(str_cp_pool),
        "SIMPLE_CASE_FOLD": len(case_fold),
    }
    if actual_counts != manifest["counts"]:
        raise SystemExit(
            f"Table count mismatch:\n  expected: {manifest['counts']}\n  actual:   {actual_counts}"
        )

    for lo, hi in ranges:
        if not (0 <= lo <= hi <= 0x10FFFF):
            raise SystemExit(f"Invalid range ({lo:#x}, {hi:#x})")

    for pid, (off, ln) in enumerate(prop_descs):
        if off + ln > len(ranges):
            raise SystemExit(f"PROP_DESCS[{pid}] out of bounds: {off}+{ln} > {len(ranges)}")
        sub = ranges[off : off + ln]
        for i in range(1, len(sub)):
            if sub[i - 1][1] >= sub[i][0]:
                raise SystemExit(
                    f"PROP_DESCS[{pid}] unsorted/overlapping at {i}: {sub[i-1]} vs {sub[i]}"
                )

    for tname, entries in named_tables.items():
        keys = [k for k, _ in entries]
        if keys != sorted(set(keys)):
            raise SystemExit(f"{tname} is not strictly sorted/unique for binary_search")
        for k, pid in entries:
            if not (0 <= pid < len(prop_descs)):
                raise SystemExit(f"{tname}[{k}] has invalid pid {pid}")

    for name, ro, rl, so, sl in str_prop_descs:
        if ro + rl > len(ranges):
            raise SystemExit(f"STR_PROP_DESCS[{name}] range slice out of bounds")
        if so + sl > len(str_seq_descs):
            raise SystemExit(f"STR_PROP_DESCS[{name}] seq slice out of bounds")
    for idx, (co, cl) in enumerate(str_seq_descs):
        if co + cl > len(str_cp_pool):
            raise SystemExit(f"STR_SEQ_DESCS[{idx}] cp pool slice out of bounds")

    for i in range(1, len(case_fold)):
        if case_fold[i - 1][0] >= case_fold[i][0]:
            raise SystemExit(f"SIMPLE_CASE_FOLD not strictly sorted at index {i}")

    print(
        f"OK: {manifest['output']} matches Unicode {manifest['unicode_version']} manifest "
        f"(sha256={actual_sha[:12]}..., {len(ranges)} ranges, {len(prop_descs)} props, "
        f"{len(case_fold)} case folds)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="Verify committed tables.rs against ucd-manifest.json and structural invariants",
    )
    ap.add_argument(
        "--verify-ucd",
        action="store_true",
        help="Regenerate from --ucd-dir in memory and assert byte-for-byte equality with committed tables.rs",
    )
    ap.add_argument(
        "--ucd-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory containing Unicode 17.0.0 UCD/emoji text files",
    )
    ap.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing UCD 17.0.0 files from unicode.org into --ucd-dir and verify SHA-256",
    )
    args = ap.parse_args()
    manifest = load_manifest()

    if args.check:
        check_tables(manifest)
        return

    if args.fetch:
        fetch_ucd(manifest, args.ucd_dir)
    else:
        verify_ucd_inputs(manifest, args.ucd_dir)

    src = generate_tables(manifest, args.ucd_dir)
    out_path = REPO_ROOT / manifest["output"]

    if args.verify_ucd:
        cur = out_path.read_text(encoding="utf-8")
        if src != cur:
            raise SystemExit(
                f"Generator output differs from committed {out_path} "
                f"(gen={len(src)} B, cur={len(cur)} B)"
            )
        check_tables(manifest)
        print(f"OK: generator reproduces {out_path} byte-for-byte from SHA-256-verified UCD {manifest['unicode_version']}.")
        return

    out_path.write_text(src, encoding="utf-8")
    new_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    print(f"Wrote {out_path} ({len(src.splitlines())} lines, sha256={new_sha})")


if __name__ == "__main__":
    main()
