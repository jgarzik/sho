//! `shomado-regexp`: standalone pure-Rust ES2024 RegExp bytecode engine compiled to
//! `shomado_regexp.wasm` and linked into `shomado_js.wasm` via `shoken`'s same-`Store`
//! library linking.
//!
//! Native `rlib` consumers use [`RegExpStore`] with explicitly owned state and
//! positive `i64` generational handles ([`RegExpHandle`]), with zero `thread_local!`
//! state or staging buffers. The Core 1.0 WebAssembly scalar ABI (`rx_*` exports)
//! is compiled exclusively under `#[cfg(target_arch = "wasm32")]`.

#[cfg(target_arch = "wasm32")]
mod abi;
pub mod arena;
pub mod parser;
pub mod unicode;
pub mod unicode_bridge;
pub mod vm;

#[cfg(target_arch = "wasm32")]
pub use abi::*;
pub use arena::{GenArena, MAX_GENERATION};
pub use parser::{Flags, parse_pattern};
pub use vm::{CompiledRegExp, ExecError, MAX_QUANTIFIERS, MatchResult, compile_pattern};

/// Default maximum live handles and backing slot capacity for [`RegExpStore`].
pub const MAX_HANDLES: usize = 4096;

/// ABI status code: handle is zero, negative, out-of-range, freed, or stale.
pub const ERR_INVALID_HANDLE: i32 = -1;
/// ABI status code: handle table, staging buffer, input size, or backtrack limit exceeded.
pub const ERR_LIMIT: i32 = -2;
/// ABI status code: invalid regular expression syntax, flags, or compile limit exceeded.
pub const ERR_SYNTAX: i32 = -3;
/// ABI status code: invalid non-handle argument (e.g., negative offset or buffer selector).
pub const ERR_INVALID_ARG: i32 = -4;

/// Positive `i64` generational handle (`(generation << 32) | slot_index`) into a
/// [`RegExpStore`]. `0` is reserved for [`RegExpHandle::NULL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegExpHandle(i64);

impl RegExpHandle {
    /// Sentinel null/absent handle (`0`).
    pub const NULL: Self = Self(0);

    /// Wraps a raw `i64` handle if strictly positive with a non-zero generation.
    #[inline]
    pub const fn from_raw(raw: i64) -> Option<Self> {
        if GenArena::<()>::unpack(raw).is_some() {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Returns the raw positive `i64` encoding (`(generation << 32) | slot_index`).
    #[inline]
    pub const fn raw(self) -> i64 {
        self.0
    }

    /// Returns the 32-bit generation component (`1..=MAX_GENERATION`).
    #[inline]
    pub const fn generation(self) -> u32 {
        ((self.0 as u64) >> 32) as u32
    }

    /// Returns the 32-bit dense slot index component.
    #[inline]
    pub const fn slot_index(self) -> u32 {
        (self.0 as u64 & 0xFFFF_FFFF) as u32
    }
}

/// Errors returned by [`RegExpStore`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegExpError {
    /// Handle was invalid, freed, or stale (generation mismatch).
    InvalidHandle,
    /// Resource cap exceeded (handle table, staging buffer, input size, or backtrack stack).
    LimitExceeded(&'static str),
    /// Invalid pattern syntax, flags, or compile-time structural limit.
    Syntax(String),
    /// Invalid argument passed to an operation.
    InvalidArgument(&'static str),
}

impl RegExpError {
    /// Negative ABI status code corresponding to this error.
    #[inline]
    pub const fn code(&self) -> i32 {
        match self {
            Self::InvalidHandle => ERR_INVALID_HANDLE,
            Self::LimitExceeded(_) => ERR_LIMIT,
            Self::Syntax(_) => ERR_SYNTAX,
            Self::InvalidArgument(_) => ERR_INVALID_ARG,
        }
    }

    /// Human-readable error message.
    #[inline]
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidHandle => "invalid or stale RegExp handle",
            Self::LimitExceeded(msg) => msg,
            Self::Syntax(msg) => msg.as_str(),
            Self::InvalidArgument(msg) => msg,
        }
    }
}

/// Compiles a UTF-16 pattern and UTF-16 flags string into bytecode.
pub fn compile_utf16(pattern: &[u16], flags_units: &[u16]) -> Result<CompiledRegExp, String> {
    let flags = Flags::parse(flags_units)?;
    let parsed = parse_pattern(pattern, flags)?;
    compile_pattern(&parsed)
}

/// Compiles a Rust `&str` pattern and flags into bytecode (convenience helper).
pub fn compile_str(pattern: &str, flags: &str) -> Result<CompiledRegExp, String> {
    let pat_u16: Vec<u16> = pattern.encode_utf16().collect();
    let flg_u16: Vec<u16> = flags.encode_utf16().collect();
    compile_utf16(&pat_u16, &flg_u16)
}

/// Explicitly owned handle store managing compiled regular expressions in a
/// bounded generational arena.
pub struct RegExpStore {
    arena: GenArena<CompiledRegExp>,
}

impl Default for RegExpStore {
    fn default() -> Self {
        Self::new()
    }
}

impl RegExpStore {
    /// Creates an empty store capped at [`MAX_HANDLES`] (`4096`) handles.
    pub fn new() -> Self {
        Self::with_max_handles(MAX_HANDLES)
    }

    /// Creates an empty store with a custom `max_handles` capacity bound.
    pub fn with_max_handles(max_handles: usize) -> Self {
        Self {
            arena: GenArena::new(max_handles),
        }
    }

    /// Compiles UTF-16 `pattern` + `flags` and inserts it into the generational arena.
    pub fn compile(&mut self, pattern: &[u16], flags: &[u16]) -> Result<RegExpHandle, RegExpError> {
        let compiled = compile_utf16(pattern, flags).map_err(RegExpError::Syntax)?;
        let raw = self
            .arena
            .insert(compiled)
            .ok_or(RegExpError::LimitExceeded("RegExp handle limit exceeded"))?;
        Ok(RegExpHandle(raw))
    }

    /// Compiles Rust `&str` `pattern` + `flags` and inserts it into the arena.
    pub fn compile_str(&mut self, pattern: &str, flags: &str) -> Result<RegExpHandle, RegExpError> {
        let pat_u16: Vec<u16> = pattern.encode_utf16().collect();
        let flg_u16: Vec<u16> = flags.encode_utf16().collect();
        self.compile(&pat_u16, &flg_u16)
    }

    /// Looks up a live compiled regular expression by generational handle.
    #[inline]
    pub fn get(&self, handle: RegExpHandle) -> Option<&CompiledRegExp> {
        self.arena.get(handle.raw())
    }

    /// Executes `handle` against UTF-16 `input` starting at code-unit offset `start_pos`.
    ///
    /// Distinguishes normal non-matches (`Ok(None)`) from invalid/stale handles
    /// (`Err(RegExpError::InvalidHandle)`) and execution limits (`Err(RegExpError::LimitExceeded)`).
    pub fn exec(
        &self,
        handle: RegExpHandle,
        input: &[u16],
        start_pos: usize,
        sticky_override: bool,
    ) -> Result<Option<MatchResult>, RegExpError> {
        let re = self.get(handle).ok_or(RegExpError::InvalidHandle)?;
        re.exec(input, start_pos, sticky_override)
            .map_err(|err| match err {
                ExecError::BacktrackLimit => {
                    RegExpError::LimitExceeded("RegExp backtrack limit exceeded")
                }
                ExecError::InputTooLarge => {
                    RegExpError::LimitExceeded("RegExp input length limit exceeded")
                }
            })
    }

    /// Frees `handle`, advancing its slot generation (or permanently retiring the
    /// slot at [`MAX_GENERATION`]). Returns `true` if freed, `false` if invalid or stale.
    pub fn free(&mut self, handle: RegExpHandle) -> bool {
        self.arena.remove(handle.raw()).is_some()
    }

    /// Number of currently live handles in this store.
    #[inline]
    pub fn live_count(&self) -> usize {
        self.arena.live_count()
    }

    /// Maximum live handles and backing slot count permitted by this store.
    #[inline]
    pub fn max_handles(&self) -> usize {
        self.arena.max_handles()
    }

    /// Number of permanently retired slots whose generation reached [`MAX_GENERATION`].
    #[inline]
    pub fn retired_count(&self) -> usize {
        self.arena.retired_count()
    }

    /// Total backing slots currently allocated (always `<= max_handles()`).
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.arena.slot_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exec_str(pat: &str, flags: &str, input: &str) -> Option<Vec<Option<String>>> {
        let re = compile_str(pat, flags).expect("compile");
        let u16s: Vec<u16> = input.encode_utf16().collect();
        let m = re.exec(&u16s, 0, false).expect("exec")?;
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
        let m = re.exec(&u16s, 0, false).unwrap().unwrap();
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
        assert_eq!(
            re_u.exec(&u16s, 0, false).unwrap().unwrap().groups,
            vec![(0, 2)]
        );
        // In non-`u` mode, `.` matches only one UTF-16 code unit.
        let re_bmp = compile_str("^.$", "").unwrap();
        assert!(re_bmp.exec(&u16s, 0, false).unwrap().is_none());

        // Mid-surrogate start_pos snaps back to lead surrogate in `u` mode.
        let re_dot = compile_str(".", "gu").unwrap();
        assert_eq!(
            re_dot.exec(&u16s, 1, false).unwrap().unwrap().groups,
            vec![(0, 2)]
        );

        // Unicode Simple Case Folding (`iu` mode): Kelvin sign U+212A <-> 'k', Long S U+017F <-> 's'.
        assert!(exec_str("k", "iu", "\u{212A}").is_some());
        assert!(exec_str("k", "i", "\u{212A}").is_none());
        assert!(exec_str("\\w", "iu", "\u{212A}").is_some());
        assert!(exec_str("\\W", "iu", "\u{212A}").is_none());
        assert!(exec_str("[a-z]", "iu", "\u{017F}").is_some());
        assert!(exec_str("[^a-z]", "iu", "\u{017F}").is_none());
        assert!(exec_str("(s)\\1", "iu", "s\u{017F}").is_some());
        assert!(exec_str("(s)\\1", "i", "s\u{017F}").is_none());

        // Unicode property escapes (`\p{}` / `\P{}`) backed directly by `shomado_unicode`.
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
        assert!(exec_str("^\\p{space}+$", "u", " \t\u{00A0}").is_some());
        assert!(exec_str("^\\p{space}+$", "u", "a").is_none());
        assert!(compile_str("\\p{WSpace}", "u").is_err());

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
        assert!(re_y.exec(&u16s, 0, false).unwrap().is_none());
        assert_eq!(
            re_y.exec(&u16s, 1, false).unwrap().unwrap().groups,
            vec![(1, 4)]
        );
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
    fn store_generational_handles_stale_double_free_and_reuse() {
        let mut store = RegExpStore::new();
        let h1 = store.compile_str("(?<word>\\w+)-\\k<word>", "di").unwrap();
        assert!(h1.raw() > 0);
        assert_eq!(h1.generation(), 1);
        assert_eq!(h1.slot_index(), 0);
        assert_eq!(store.live_count(), 1);

        let re = store.get(h1).expect("live handle");
        assert_eq!(re.capture_count, 1);
        assert_eq!(re.named_groups, vec![(1, "word".to_owned())]);

        let input: Vec<u16> = "xx Foo-foo yy".encode_utf16().collect();
        let m = store.exec(h1, &input, 0, false).unwrap().unwrap();
        assert_eq!(m.groups, vec![(3, 10), (3, 6)]);

        // Freeing once succeeds; double-free returns false and keeps live_count intact.
        assert!(store.free(h1));
        assert_eq!(store.live_count(), 0);
        assert!(!store.free(h1));
        assert_eq!(store.live_count(), 0);
        assert!(store.get(h1).is_none());
        assert_eq!(
            store.exec(h1, &input, 0, false),
            Err(RegExpError::InvalidHandle)
        );

        // Slot reuse allocates the same slot index with incremented generation.
        let h2 = store.compile_str("bar", "").unwrap();
        assert_eq!(h2.slot_index(), h1.slot_index());
        assert_eq!(h2.generation(), 2);
        assert_ne!(h2, h1);
        assert_eq!(store.live_count(), 1);

        // Stale free and stale exec on h1 MUST NOT affect replacement h2!
        assert!(!store.free(h1));
        assert_eq!(
            store.exec(h1, &input, 0, false),
            Err(RegExpError::InvalidHandle)
        );
        assert_eq!(store.live_count(), 1);
        let bar_u16: Vec<u16> = "bar".encode_utf16().collect();
        assert!(store.exec(h2, &bar_u16, 0, false).unwrap().is_some());

        // Null and negative raw handles are rejected cleanly.
        assert!(RegExpHandle::from_raw(0).is_none());
        assert!(RegExpHandle::from_raw(-1).is_none());
        assert!(RegExpHandle::from_raw(i64::MIN).is_none());
        assert!(RegExpHandle::from_raw(1).is_none()); // generation == 0
        assert!(!store.free(RegExpHandle::NULL));
    }

    #[test]
    fn store_generation_exhaustion_permanently_retires_slot() {
        let mut store = RegExpStore::with_max_handles(2);
        let h1 = store.compile_str("a", "").unwrap();
        assert_eq!(h1.slot_index(), 0);

        // Advance slot 0 to MAX_GENERATION and free it -> permanently retired, never wraps!
        let h1_max = RegExpHandle(
            store
                .arena
                .set_slot_generation_for_test(h1.raw(), MAX_GENERATION),
        );
        assert_eq!(h1_max.generation(), MAX_GENERATION);
        assert!(h1_max.raw() > 0);
        assert!(store.free(h1_max));
        assert_eq!(store.live_count(), 0);
        assert_eq!(store.retired_count(), 1);
        assert!(store.get(h1_max).is_none());
        assert!(!store.free(h1_max));

        // Next insert must allocate slot 1, NOT reuse retired slot 0.
        let h2 = store.compile_str("b", "").unwrap();
        assert_eq!(h2.slot_index(), 1);
        assert_eq!(h2.generation(), 1);
        assert_eq!(store.slot_count(), 2);

        // Arena capacity is bounded at 2 slots total (1 retired + 1 live), so a
        // third allocation fails with LimitExceeded rather than growing unboundedly.
        assert!(matches!(
            store.compile_str("c", ""),
            Err(RegExpError::LimitExceeded(_))
        ));
    }

    #[test]
    fn store_capacity_exhaustion_enforces_max_handles() {
        let mut store = RegExpStore::new();
        assert_eq!(store.max_handles(), MAX_HANDLES);
        let mut handles = Vec::with_capacity(MAX_HANDLES);
        for _ in 0..MAX_HANDLES {
            handles.push(store.compile_str("a", "").unwrap());
        }
        assert_eq!(store.live_count(), MAX_HANDLES);
        assert_eq!(store.slot_count(), MAX_HANDLES);

        // Exceeding MAX_HANDLES returns LimitExceeded (code ERR_LIMIT = -2).
        let err = store.compile_str("a", "").unwrap_err();
        assert_eq!(err.code(), ERR_LIMIT);
        assert!(matches!(err, RegExpError::LimitExceeded(_)));

        // Freeing one handle allows allocating another without growing backing slots.
        assert!(store.free(handles.pop().unwrap()));
        let reused = store.compile_str("b", "").unwrap();
        assert_eq!(store.live_count(), MAX_HANDLES);
        assert_eq!(store.slot_count(), MAX_HANDLES);
        assert_eq!(reused.generation(), 2);
    }

    #[test]
    fn store_native_instance_isolation() {
        let mut store_a = RegExpStore::with_max_handles(2);
        let mut store_b = RegExpStore::with_max_handles(2);

        let a1 = store_a.compile_str("alpha", "").unwrap();
        let a2 = store_a.compile_str("beta", "").unwrap();
        assert!(matches!(
            store_a.compile_str("gamma", ""),
            Err(RegExpError::LimitExceeded(_))
        ));
        assert_eq!(store_b.live_count(), 0);

        let b1 = store_b.compile_str("delta", "").unwrap();
        assert_eq!(store_b.live_count(), 1);
        assert!(store_a.free(a1));
        assert_eq!(store_a.live_count(), 1);
        assert_eq!(store_b.live_count(), 1);

        let delta: Vec<u16> = "delta".encode_utf16().collect();
        assert!(store_b.exec(b1, &delta, 0, false).unwrap().is_some());
        assert!(store_a.free(a2));
        assert_eq!(store_a.live_count(), 0);
        assert_eq!(store_b.live_count(), 1);
    }

    #[test]
    fn quantifier_u16_overflow_returns_compile_error() {
        // Each `a?` emits a non-fast-path Quant node allocating a counter + empty slot.
        // Exceeding u16::MAX must return a clean compile error instead of overflowing u16.
        let pattern = "a?".repeat(MAX_QUANTIFIERS + 1);
        let err = compile_str(&pattern, "").unwrap_err();
        assert!(
            err.contains("quantifier") || err.contains("bytecode"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn backtrack_limit_returns_error_distinct_from_non_match() {
        let mut store = RegExpStore::new();
        let h = store.compile_str("^(a+)+b$", "").unwrap();
        // Normal non-match on short input -> Ok(None).
        let short: Vec<u16> = "aaac".encode_utf16().collect();
        assert_eq!(store.exec(h, &short, 0, false), Ok(None));

        // Capturing `(a)+` pushes 1 backtrack entry per matched character, hitting
        // MAX_BACKTRACK_STACK in linear time without exponential backtracking.
        let h_bt = store.compile_str("^(a)+$", "").unwrap();
        let input = vec![b'a' as u16; 2_000_005];
        let err = store.exec(h_bt, &input, 0, false).unwrap_err();
        assert_eq!(err.code(), ERR_LIMIT);
        assert!(matches!(err, RegExpError::LimitExceeded(_)));
    }
}
