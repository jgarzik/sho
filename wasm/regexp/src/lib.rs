//! `shomado-regexp`: standalone pure-Rust ES2024 RegExp bytecode engine compiled to
//! `shomado_regexp.wasm` and linked into `shomado_js.wasm` via `shoken`'s same-`Store`
//! library linking.
//!
//! All exported `rx_*` functions use Core 1.0 WebAssembly scalar (`i32`/`i64`)
//! signatures over isolated linear memory with zero ambient imports.

pub mod parser;
pub mod unicode;
pub mod unicode_bridge;
pub mod vm;

use std::cell::RefCell;

pub use parser::{Flags, parse_pattern};
pub use vm::{CompiledRegExp, MatchResult, compile_pattern};

/// Maximum UTF-16 staging buffer size accepted per call (16M code units = 32 MiB).
const MAX_STAGING_U16: usize = 16 * 1024 * 1024;

/// Compiles a UTF-16 pattern and UTF-16 flags string into bytecode.
pub fn compile_utf16(pattern: &[u16], flags_units: &[u16]) -> Result<CompiledRegExp, String> {
    let flags = Flags::parse(flags_units)?;
    let parsed = parse_pattern(pattern, flags)?;
    Ok(compile_pattern(&parsed))
}

/// Compiles a Rust `&str` pattern and flags into bytecode (convenience helper).
pub fn compile_str(pattern: &str, flags: &str) -> Result<CompiledRegExp, String> {
    let pat_u16: Vec<u16> = pattern.encode_utf16().collect();
    let flg_u16: Vec<u16> = flags.encode_utf16().collect();
    compile_utf16(&pat_u16, &flg_u16)
}

/// Stateful handle table and staging buffers backing the Core 1.0 WASM `rx_*` ABI.
pub struct RegExpStore {
    pat_buf: Vec<u16>,
    flags_buf: Vec<u16>,
    input_buf: Vec<u16>,
    slots: Vec<Option<CompiledRegExp>>,
    free_list: Vec<usize>,
    live_count: usize,
    last_match: Vec<(i32, i32)>,
    last_error: String,
}

impl Default for RegExpStore {
    fn default() -> Self {
        Self::new()
    }
}

impl RegExpStore {
    pub fn new() -> Self {
        Self {
            pat_buf: Vec::new(),
            flags_buf: Vec::new(),
            input_buf: Vec::new(),
            slots: Vec::new(),
            free_list: Vec::new(),
            live_count: 0,
            last_match: Vec::new(),
            last_error: String::new(),
        }
    }

    fn buf_mut(&mut self, which: i32) -> Option<&mut Vec<u16>> {
        match which {
            0 => Some(&mut self.pat_buf),
            1 => Some(&mut self.flags_buf),
            2 => Some(&mut self.input_buf),
            _ => None,
        }
    }

    pub fn buf_reset(&mut self, which: i32, cap_u16: i32) {
        if let Some(buf) = self.buf_mut(which) {
            buf.clear();
            let cap = (cap_u16.max(0) as usize).min(MAX_STAGING_U16);
            if buf.capacity() < cap {
                buf.reserve(cap - buf.len());
            }
        }
    }

    pub fn buf_write_u64(&mut self, which: i32, word: u64, count_u16: i32) {
        let count = count_u16.clamp(0, 4) as usize;
        if let Some(buf) = self.buf_mut(which) {
            if buf.len().saturating_add(count) > MAX_STAGING_U16 {
                return;
            }
            for i in 0..count {
                buf.push(((word >> (i * 16)) & 0xFFFF) as u16);
            }
        }
    }

    /// Compiles the currently staged pattern (`which=0`) and flags (`which=1`).
    /// Returns a 1-based handle on success or `-1` on error.
    pub fn compile_staged(&mut self) -> i32 {
        match compile_utf16(&self.pat_buf, &self.flags_buf) {
            Ok(compiled) => {
                self.last_error.clear();
                let idx = if let Some(slot_idx) = self.free_list.pop() {
                    self.slots[slot_idx] = Some(compiled);
                    slot_idx
                } else {
                    let slot_idx = self.slots.len();
                    self.slots.push(Some(compiled));
                    slot_idx
                };
                self.live_count += 1;
                (idx + 1) as i32
            }
            Err(err) => {
                self.last_error = err;
                -1
            }
        }
    }

    /// Frees a compiled handle (`1`-based). Safe to call with invalid/zero handles.
    pub fn free_handle(&mut self, handle: i32) {
        if handle <= 0 {
            return;
        }
        let idx = (handle - 1) as usize;
        if let Some(slot) = self.slots.get_mut(idx)
            && slot.take().is_some()
        {
            self.live_count -= 1;
            self.free_list.push(idx);
        }
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.live_count
    }

    fn get(&self, handle: i32) -> Option<&CompiledRegExp> {
        if handle <= 0 {
            return None;
        }
        self.slots.get((handle - 1) as usize)?.as_ref()
    }

    /// Executes `handle` against the staged input buffer (`which=2`) at UTF-16
    /// offset `start_pos`. Returns `1` on match, `0` on no match, `-1` on bad handle.
    pub fn exec_staged(&mut self, handle: i32, start_pos: i32, sticky_override: bool) -> i32 {
        self.last_match.clear();
        if start_pos < 0 {
            return 0;
        }
        let Some(re) = self.get(handle) else {
            return -1;
        };
        match re.exec(&self.input_buf, start_pos as usize, sticky_override) {
            Some(m) => {
                self.last_match = m.groups;
                1
            }
            None => 0,
        }
    }

    pub fn flags(&self, handle: i32) -> i32 {
        self.get(handle).map_or(-1, |re| i32::from(re.flags.0))
    }

    pub fn group_count(&self, handle: i32) -> i32 {
        self.get(handle)
            .map_or(-1, |re| i32::from(re.capture_count) + 1)
    }

    pub fn group_start(&self, group_idx: i32) -> i32 {
        if group_idx < 0 {
            return -1;
        }
        self.last_match
            .get(group_idx as usize)
            .map_or(-1, |&(s, _)| s)
    }

    pub fn group_end(&self, group_idx: i32) -> i32 {
        if group_idx < 0 {
            return -1;
        }
        self.last_match
            .get(group_idx as usize)
            .map_or(-1, |&(_, e)| e)
    }

    pub fn named_group_count(&self, handle: i32) -> i32 {
        self.get(handle)
            .map_or(-1, |re| re.named_groups.len() as i32)
    }

    pub fn named_group_index(&self, handle: i32, nth: i32) -> i32 {
        if nth < 0 {
            return -1;
        }
        self.get(handle)
            .and_then(|re| re.named_groups.get(nth as usize))
            .map_or(-1, |&(idx, _)| i32::from(idx))
    }

    pub fn named_group_name_len(&self, handle: i32, nth: i32) -> i32 {
        if nth < 0 {
            return -1;
        }
        self.get(handle)
            .and_then(|re| re.named_groups.get(nth as usize))
            .map_or(-1, |(_, name)| name.len() as i32)
    }

    pub fn named_group_name_u64(&self, handle: i32, nth: i32, byte_off: i32) -> u64 {
        if nth < 0 || byte_off < 0 {
            return 0;
        }
        let Some(name) = self
            .get(handle)
            .and_then(|re| re.named_groups.get(nth as usize))
            .map(|(_, n)| n.as_bytes())
        else {
            return 0;
        };
        read_bytes_u64(name, byte_off as usize)
    }

    pub fn error_len(&self) -> i32 {
        self.last_error.len() as i32
    }

    pub fn error_u64(&self, byte_off: i32) -> u64 {
        if byte_off < 0 {
            return 0;
        }
        read_bytes_u64(self.last_error.as_bytes(), byte_off as usize)
    }
}

#[inline]
fn read_bytes_u64(bytes: &[u8], off: usize) -> u64 {
    if off >= bytes.len() {
        return 0;
    }
    let slice = &bytes[off..];
    let n = slice.len().min(8);
    let mut word = 0u64;
    for (i, &b) in slice[..n].iter().enumerate() {
        word |= u64::from(b) << (i * 8);
    }
    word
}

thread_local! {
    static ENGINE: RefCell<RegExpStore> = RefCell::new(RegExpStore::new());
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_buf_reset(which: i32, cap_u16: i32) {
    ENGINE.with(|e| e.borrow_mut().buf_reset(which, cap_u16));
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_buf_write_u64(which: i32, word: i64, count_u16: i32) {
    ENGINE.with(|e| e.borrow_mut().buf_write_u64(which, word as u64, count_u16));
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_compile() -> i32 {
    ENGINE.with(|e| e.borrow_mut().compile_staged())
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_free(handle: i32) {
    ENGINE.with(|e| e.borrow_mut().free_handle(handle));
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_live_count() -> i32 {
    ENGINE.with(|e| e.borrow().live_count() as i32)
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_flags(handle: i32) -> i32 {
    ENGINE.with(|e| e.borrow().flags(handle))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_exec(handle: i32, start_pos: i32, sticky_override: i32) -> i32 {
    ENGINE.with(|e| {
        e.borrow_mut()
            .exec_staged(handle, start_pos, sticky_override != 0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_group_count(handle: i32) -> i32 {
    ENGINE.with(|e| e.borrow().group_count(handle))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_group_start(group_idx: i32) -> i32 {
    ENGINE.with(|e| e.borrow().group_start(group_idx))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_group_end(group_idx: i32) -> i32 {
    ENGINE.with(|e| e.borrow().group_end(group_idx))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_named_group_count(handle: i32) -> i32 {
    ENGINE.with(|e| e.borrow().named_group_count(handle))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_named_group_index(handle: i32, nth: i32) -> i32 {
    ENGINE.with(|e| e.borrow().named_group_index(handle, nth))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_named_group_name_len(handle: i32, nth: i32) -> i32 {
    ENGINE.with(|e| e.borrow().named_group_name_len(handle, nth))
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_named_group_name_u64(handle: i32, nth: i32, byte_off: i32) -> i64 {
    ENGINE.with(|e| e.borrow().named_group_name_u64(handle, nth, byte_off) as i64)
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_error_len() -> i32 {
    ENGINE.with(|e| e.borrow().error_len())
}

#[unsafe(no_mangle)]
pub extern "C" fn rx_error_u64(byte_off: i32) -> i64 {
    ENGINE.with(|e| e.borrow().error_u64(byte_off) as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exec_str(pat: &str, flags: &str, input: &str) -> Option<Vec<Option<String>>> {
        let re = compile_str(pat, flags).expect("compile");
        let u16s: Vec<u16> = input.encode_utf16().collect();
        let m = re.exec(&u16s, 0, false)?;
        Some(
            m.groups
                .into_iter()
                .map(|(s, e)| {
                    if s < 0 || e < 0 {
                        None
                    } else {
                        Some(String::from_utf16_lossy(&u16s[s as usize..e as usize]))
                    }
                })
                .collect(),
        )
    }

    #[test]
    fn basic_matching_quantifiers_and_backtracking() {
        assert_eq!(
            exec_str("(a+)(a+)", "", "aaaa"),
            Some(vec![
                Some("aaaa".into()),
                Some("aaa".into()),
                Some("a".into())
            ])
        );
        assert_eq!(
            exec_str("(a+?)(a+)", "", "aaaa"),
            Some(vec![
                Some("aaaa".into()),
                Some("a".into()),
                Some("aaa".into())
            ])
        );
        // Empty-match repeat and capture reset semantics (ECMA-262 22.2.2.5.1)
        assert_eq!(exec_str("(a*)?", "", ""), Some(vec![Some("".into()), None]));
        assert_eq!(
            exec_str("(a*)+", "", ""),
            Some(vec![Some("".into()), Some("".into())])
        );
        assert_eq!(
            exec_str("(a*){2,3}", "", "a"),
            Some(vec![Some("a".into()), Some("".into())])
        );
        assert_eq!(
            exec_str("((a)|(b))*", "", "ab"),
            Some(vec![
                Some("ab".into()),
                Some("b".into()),
                None,
                Some("b".into())
            ])
        );
        assert_eq!(
            exec_str("(a){0}", "", "a"),
            Some(vec![Some("".into()), None])
        );
    }

    #[test]
    fn lookahead_and_lookbehind_atomic_and_reverse() {
        assert_eq!(
            exec_str("(?=(a+))a+b", "", "aaab"),
            Some(vec![Some("aaab".into()), Some("aaa".into())])
        );
        // Positive lookahead is atomic: does not backtrack into lookahead on outer failure.
        assert_eq!(
            exec_str("(?=(a+))\\1b", "", "aaab"),
            Some(vec![Some("aaab".into()), Some("aaa".into())])
        );
        assert_eq!(
            exec_str("(?=(a+))\\1b", "", "aaaab"),
            Some(vec![Some("aaaab".into()), Some("aaaa".into())])
        );
        // Negative lookahead never leaks captures.
        assert_eq!(
            exec_str("(?!(a))b", "", "b"),
            Some(vec![Some("b".into()), None])
        );
        // Lookbehind evaluates right-to-left.
        assert_eq!(
            exec_str("(?<=(a|ab))c", "", "abc"),
            Some(vec![Some("c".into()), Some("ab".into())])
        );
        assert_eq!(
            exec_str("(?<=\\1(\\w+))", "", "abab"),
            Some(vec![Some("".into()), Some("ab".into())])
        );
        assert_eq!(
            exec_str("(?<!foo)bar", "", "bazbar"),
            Some(vec![Some("bar".into())])
        );
        assert_eq!(exec_str("(?<!foo)bar", "", "foobar"), None);
    }

    #[test]
    fn named_captures_and_backreferences() {
        let re = compile_str("(?<year>\\d{4})-(?<month>\\d{2})-\\k<month>", "").unwrap();
        assert_eq!(
            re.named_groups,
            vec![(1, "year".to_owned()), (2, "month".to_owned())]
        );
        let u16s: Vec<u16> = "2026-12-12".encode_utf16().collect();
        let m = re.exec(&u16s, 0, false).unwrap();
        assert_eq!(m.groups, vec![(0, 10), (0, 4), (5, 7)]);

        // Duplicate capture group name in the same alternative or nested is rejected.
        assert!(compile_str("(?<a>x)(?<a>y)", "").is_err());
        assert!(compile_str("(?<a>(?<a>x))", "").is_err());
        // ES2025: duplicate capture group names in separate alternatives are valid,
        // and `\k<name>` resolves to whichever alternative participated.
        assert_eq!(
            exec_str("(?:(?<a>x)|(?<a>y))\\k<a>", "", "xx"),
            Some(vec![Some("xx".into()), Some("x".into()), None])
        );
        assert_eq!(
            exec_str("(?:(?<a>x)|(?<a>y))\\k<a>", "", "yy"),
            Some(vec![Some("yy".into()), None, Some("y".into())])
        );
        assert_eq!(exec_str("(?:(?<a>x)|(?<a>y))\\k<a>", "", "xy"), None);
        // ES2025: inline modifiers `(?ims-ims:...)`.
        assert_eq!(
            exec_str("(?i:ab)c", "", "ABc"),
            Some(vec![Some("ABc".into())])
        );
        assert_eq!(exec_str("(?i:ab)c", "", "ABC"), None);
        assert_eq!(
            exec_str("(?-i:a)b", "i", "aB"),
            Some(vec![Some("aB".into())])
        );
        assert_eq!(exec_str("(?-i:a)b", "i", "Ab"), None);
        assert_eq!(
            exec_str("(?s:a.b).c", "", "a\nbXc"),
            Some(vec![Some("a\nbXc".into())])
        );
        assert_eq!(exec_str("(?s:a.b).c", "", "a\nb\nc"), None);
        assert_eq!(
            exec_str("(?m:^b$)", "", "a\nb\nc"),
            Some(vec![Some("b".into())])
        );
        // Invalid inline modifiers.
        assert!(compile_str("(?-:a)", "").is_err());
        assert!(compile_str("(?i-i:a)", "").is_err());
        assert!(compile_str("(?ii:a)", "").is_err());
        assert!(compile_str("(?g:a)", "").is_err());
        // Undefined named backref is rejected.
        assert!(compile_str("\\k<missing>", "u").is_err());
        // Non-u Annex B: `\k` is literal 'k' when no named groups exist.
        assert_eq!(exec_str("\\k", "", "k"), Some(vec![Some("k".into())]));
    }

    #[test]
    fn unicode_mode_surrogates_and_case_folding() {
        // Surrogate pair matched as a single code point in `u` mode.
        let emoji = "\u{1F600}";
        let u16s: Vec<u16> = emoji.encode_utf16().collect();
        let re_u = compile_str("^.$", "u").unwrap();
        assert_eq!(re_u.exec(&u16s, 0, false).unwrap().groups, vec![(0, 2)]);
        // In non-`u` mode, `.` matches only one UTF-16 code unit.
        let re_bmp = compile_str("^.$", "").unwrap();
        assert!(re_bmp.exec(&u16s, 0, false).is_none());

        // Mid-surrogate start_pos snaps back to lead surrogate in `u` mode.
        let re_dot = compile_str(".", "gu").unwrap();
        assert_eq!(re_dot.exec(&u16s, 1, false).unwrap().groups, vec![(0, 2)]);

        // Unicode Simple Case Folding (`iu` mode): Kelvin sign U+212A <-> 'k', Long S U+017F <-> 's'.
        assert!(exec_str("k", "iu", "\u{212A}").is_some());
        assert!(exec_str("k", "i", "\u{212A}").is_none());
        assert!(exec_str("\\w", "iu", "\u{212A}").is_some());
        assert!(exec_str("\\W", "iu", "\u{212A}").is_none());
        assert!(exec_str("[a-z]", "iu", "\u{017F}").is_some());
        assert!(exec_str("[^a-z]", "iu", "\u{017F}").is_none());
        assert!(exec_str("(s)\\1", "iu", "s\u{017F}").is_some());
        assert!(exec_str("(s)\\1", "i", "s\u{017F}").is_none());

        // Unicode property escapes (`\p{}` / `\P{}`) backed by `shomado_unicode`.
        assert!(exec_str("^\\p{Letter}+$", "u", "HelloΩé").is_some());
        assert!(exec_str("^\\p{Letter}+$", "u", "Hello5").is_none());
        assert!(exec_str("^\\p{sc=Greek}+$", "u", "αβγΩ").is_some());
        assert!(exec_str("^\\p{sc=Greek}+$", "u", "abc").is_none());
        assert!(exec_str("^\\p{scx=Hani}$", "u", "\u{3001}").is_some());
        assert!(exec_str("^\\P{ASCII}$", "u", "é").is_some());
        assert!(exec_str("^\\P{ASCII}$", "u", "a").is_none());
        assert!(exec_str("^[\\p{Lu}\\p{Nd}]+$", "u", "A7Z0").is_some());
        assert!(exec_str("^[\\p{Lu}\\p{Nd}]+$", "u", "a7").is_none());
        assert!(compile_str("\\p{NotAProperty}", "u").is_err());
        assert!(compile_str("\\p{Basic_Emoji}", "u").is_err());

        // Subtle `iu` vs `iv` complement semantics for `\P{Lowercase}`:
        assert!(exec_str("^\\P{Lowercase}$", "iu", "a").is_some());
        assert!(exec_str("^\\P{Lowercase}$", "iv", "a").is_none());
        assert!(exec_str("^[^\\p{Lowercase}]$", "iu", "A").is_none());
        assert!(exec_str("^[^\\p{Lowercase}]$", "iv", "A").is_none());
        assert!(exec_str("^[^a]$", "iv", "A").is_none());
        assert!(exec_str("^[^a]$", "iv", "b").is_some());

        // ES2024 `v` flag (`unicodeSets`): set subtraction, intersection, nested classes, `\q{}`, string props
        assert!(compile_str("a", "uv").is_err());
        assert!(exec_str("^[[a-z]--[aeiou]]$", "v", "b").is_some());
        assert!(exec_str("^[[a-z]--[aeiou]]$", "v", "e").is_none());
        assert!(exec_str("^[\\p{ASCII}&&\\p{Decimal_Number}]$", "v", "7").is_some());
        assert!(exec_str("^[\\p{ASCII}&&\\p{Decimal_Number}]$", "v", "a").is_none());
        assert_eq!(
            exec_str("[\\q{a|ab}]", "v", "ab"),
            Some(vec![Some("ab".into())])
        );
        assert!(exec_str("^\\p{RGI_Emoji_Flag_Sequence}$", "v", "\u{1F1FA}\u{1F1F8}").is_some());
        assert!(compile_str("[^\\q{ab}]", "v").is_err());
        assert!(compile_str("\\P{RGI_Emoji_Flag_Sequence}", "v").is_err());
        assert!(compile_str("[a-z--[aeiou]]", "v").is_err());
        assert!(compile_str("[&&]", "v").is_err());
        assert!(compile_str("[a(b]", "v").is_err());
    }

    #[test]
    fn flags_multiline_dotall_sticky_and_annex_b() {
        // DotAll (`s`)
        assert!(exec_str("a.b", "", "a\nb").is_none());
        assert!(exec_str("a.b", "s", "a\nb").is_some());
        // Multiline (`m`)
        assert!(exec_str("^bar$", "", "foo\nbar\nbaz").is_none());
        assert_eq!(
            exec_str("^bar$", "m", "foo\nbar\nbaz"),
            Some(vec![Some("bar".into())])
        );
        // Sticky (`y`)
        let re_y = compile_str("foo", "y").unwrap();
        let u16s: Vec<u16> = "afoo".encode_utf16().collect();
        assert!(re_y.exec(&u16s, 0, false).is_none());
        assert_eq!(re_y.exec(&u16s, 1, false).unwrap().groups, vec![(1, 4)]);
        // Annex B non-`u` syntax vs strict `u` mode
        assert!(compile_str("a}b]", "").is_ok());
        assert!(compile_str("a}b]", "u").is_err());
        assert!(compile_str("[\\d-a]", "").is_ok());
        assert!(compile_str("[\\d-a]", "u").is_err());
        assert!(compile_str("(?=a)+", "").is_ok());
        assert!(compile_str("(?=a)+", "u").is_err());
        assert!(compile_str("(?<=a)+", "").is_err());
        assert_eq!(exec_str("\\101", "", "A"), Some(vec![Some("A".into())]));
        assert!(compile_str("\\101", "u").is_err());
    }

    #[test]
    fn c_abi_staging_handles_and_reclamation() {
        fn stage_str(which: i32, s: &str) {
            let units: Vec<u16> = s.encode_utf16().collect();
            rx_buf_reset(which, units.len() as i32);
            for chunk in units.chunks(4) {
                let mut word = 0u64;
                for (i, &u) in chunk.iter().enumerate() {
                    word |= u64::from(u) << (i * 16);
                }
                rx_buf_write_u64(which, word as i64, chunk.len() as i32);
            }
        }

        let base_live = rx_live_count();
        stage_str(0, "(?<word>\\w+)-\\k<word>");
        stage_str(1, "di");
        let h = rx_compile();
        assert!(h >= 1);
        assert_eq!(rx_live_count(), base_live + 1);
        assert_eq!(rx_group_count(h), 2);
        assert_eq!(rx_named_group_count(h), 1);
        assert_eq!(rx_named_group_index(h, 0), 1);
        assert_eq!(rx_named_group_name_len(h, 0), 4);
        let name_word = rx_named_group_name_u64(h, 0, 0) as u64;
        assert_eq!(&name_word.to_le_bytes()[..4], b"word");

        stage_str(2, "xx Foo-foo yy");
        assert_eq!(rx_exec(h, 0, 0), 1);
        assert_eq!(rx_group_start(0), 3);
        assert_eq!(rx_group_end(0), 10);
        assert_eq!(rx_group_start(1), 3);
        assert_eq!(rx_group_end(1), 6);

        rx_free(h);
        assert_eq!(rx_live_count(), base_live);
        assert_eq!(rx_exec(h, 0, 0), -1);

        // Error reporting via staging buffer.
        stage_str(0, "(unclosed");
        stage_str(1, "");
        assert_eq!(rx_compile(), -1);
        assert!(rx_error_len() > 0);
    }
}
