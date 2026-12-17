//! ECMAScript ES2024 RegExp bytecode compiler and explicit-stack backtracking VM.
//!
//! Operates directly over UTF-16 code units (`&[u16]`) with zero Rust recursion
//! during matching (bounded heap stacks, exact undo trail for captures and
//! quantifier state, atomic lookahead/lookbehind frames, and reverse-direction
//! lookbehind execution).

use crate::parser::{Flags, Node, ParsedPattern};
use crate::unicode::{
    CharSet, canonicalize, combine_surrogates, is_lead_surrogate, is_line_terminator,
    is_trail_surrogate, is_word_char,
};

/// Maximum backtrack stack entries before aborting (prevents OOM on pathological
/// backtracking patterns; normal execution is also bounded by `shoken`'s shared fuel).
const MAX_BACKTRACK_STACK: usize = 2_000_000;

/// Maximum non-fast-path quantifiers in a single compiled pattern (`u16::MAX`).
pub const MAX_QUANTIFIERS: usize = u16::MAX as usize;

/// Maximum bytecode instructions in a single compiled pattern.
const MAX_BYTECODE_INSTS: usize = 1_000_000;

/// Runtime resource-limit errors returned by [`CompiledRegExp::exec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecError {
    /// Backtrack stack exceeded [`MAX_BACKTRACK_STACK`].
    BacktrackLimit,
    /// Input length exceeded `i32::MAX` UTF-16 code units.
    InputTooLarge,
}

/// Pre-compiled character class referenced by `Inst::Class`.
#[derive(Clone, Debug)]
pub struct CompiledClass {
    pub set: CharSet,
    pub negated: bool,
    pub ignore_case: bool,
}

impl CompiledClass {
    #[inline]
    pub fn matches(&self, ch: u32, unicode: bool) -> bool {
        let probe = if self.ignore_case {
            canonicalize(ch, unicode)
        } else {
            ch
        };
        self.set.contains(probe) ^ self.negated
    }
}

/// Flat bytecode instruction for the RegExp backtracking VM.
#[derive(Clone, Copy, Debug)]
pub enum Inst {
    /// Accept the current match.
    Match,
    /// Immediately trigger backtracking.
    Fail,
    /// Unconditional jump to `pc`.
    Jump(u32),
    /// Push backtrack choice `second`, continue at `first`.
    Split { first: u32, second: u32 },
    /// Match exact code point (in `u` mode) or UTF-16 code unit (in non-`u` mode).
    Char { ch: u32, backward: bool },
    /// Match canonicalized code point / code unit (`i` flag).
    CharCI { canon: u32, backward: bool },
    /// Match `.` (any char except line terminators unless `s` flag).
    Any { dot_all: bool, backward: bool },
    /// Match `CompiledRegExp::classes[idx]`.
    Class { idx: u32, backward: bool },
    /// Greedy single-class repetition (`[...]+`, `\p{...}+`, `\d*`, etc.) using
    /// O(1) backtrack stack space regardless of input length.
    RepeatClass {
        idx: u32,
        min: u32,
        max: Option<u32>,
        backward: bool,
    },
    /// `^` assertion.
    AssertStart { multiline: bool },
    /// `$` assertion.
    AssertEnd { multiline: bool },
    /// `\b` / `\B` assertion.
    AssertWordBoundary { negated: bool, ignore_case: bool },
    /// Record start index of capture group `group` (`0..=capture_count`).
    SaveStart(u16),
    /// Record end index of capture group `group` (`0..=capture_count`).
    SaveEnd(u16),
    /// Reset capture groups `start..end` to unmatched (`-1`) on quantifier re-entry.
    ClearCaptures { start: u16, end: u16 },
    /// Match backreference to capture group `group` (1-based).
    BackRef {
        group: u16,
        ignore_case: bool,
        backward: bool,
    },
    /// Match named backreference resolving across duplicate capture groups in `backref_groups[list_idx]`.
    BackRefMulti {
        list_idx: u32,
        ignore_case: bool,
        backward: bool,
    },
    /// Initialize loop counter `slot` to 0 (saving previous value on undo trail).
    CounterInit(u16),
    /// Check loop counter `slot` against `min`/`max` and branch to `body_pc` or `after_pc`.
    CounterLoop {
        cslot: u16,
        min: u32,
        max: Option<u32>,
        greedy: bool,
        body_pc: u32,
        after_pc: u32,
    },
    /// Save current `pos` into `loop_pos[eslot]` for zero-width repeat check.
    EmptyBegin(u16),
    /// Finish one quantifier iteration: check empty-match guard if `old_count >= min`,
    /// increment counter `cslot`, and jump back to `loop_head`.
    CounterStep {
        cslot: u16,
        eslot: u16,
        min: u32,
        bounded: bool,
        loop_head: u32,
    },
    /// Enter atomic lookahead or lookbehind sub-matcher.
    LookaroundBegin { positive: bool, after_pc: u32 },
    /// Succeed out of the active lookaround frame.
    LookaroundEnd,
}

/// Compiled ES2022 regular expression bytecode program.
#[derive(Clone, Debug)]
pub struct CompiledRegExp {
    pub flags: Flags,
    /// Number of capturing groups (excluding group 0).
    pub capture_count: u16,
    /// Ordered `(group_index_1based, name)` list for named capture groups.
    pub named_groups: Vec<(u16, String)>,
    pub code: Vec<Inst>,
    pub classes: Vec<CompiledClass>,
    pub backref_groups: Vec<Vec<u16>>,
    pub num_counters: u16,
    pub num_empty_slots: u16,
}

/// Match result containing `(start, end)` UTF-16 code-unit offsets for group 0
/// through `capture_count`. Unmatched groups have `(-1, -1)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchResult {
    pub groups: Vec<(i32, i32)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dir {
    Forward,
    Backward,
}

struct Compiler {
    flags: Flags,
    code: Vec<Inst>,
    classes: Vec<CompiledClass>,
    backref_groups: Vec<Vec<u16>>,
    num_counters: u16,
    num_empty_slots: u16,
}

impl Compiler {
    fn new(flags: Flags) -> Self {
        Self {
            flags,
            code: Vec::new(),
            classes: Vec::new(),
            backref_groups: Vec::new(),
            num_counters: 0,
            num_empty_slots: 0,
        }
    }

    fn emit(&mut self, inst: Inst) -> Result<u32, String> {
        if self.code.len() >= MAX_BYTECODE_INSTS {
            return Err("Regular expression bytecode limit exceeded".to_owned());
        }
        let pc = u32::try_from(self.code.len())
            .map_err(|_| "Regular expression bytecode limit exceeded".to_owned())?;
        self.code.push(inst);
        Ok(pc)
    }

    fn here(&self) -> Result<u32, String> {
        u32::try_from(self.code.len())
            .map_err(|_| "Regular expression bytecode limit exceeded".to_owned())
    }

    fn push_class(&mut self, cls: CompiledClass) -> Result<u32, String> {
        let idx = u32::try_from(self.classes.len())
            .map_err(|_| "Too many character classes in regular expression".to_owned())?;
        self.classes.push(cls);
        Ok(idx)
    }

    fn alloc_quant_slots(&mut self) -> Result<(u16, u16), String> {
        let cslot = self.num_counters;
        let next_counters = cslot
            .checked_add(1)
            .ok_or_else(|| "Too many quantifiers in regular expression".to_owned())?;
        let eslot = self.num_empty_slots;
        let next_empty = eslot
            .checked_add(1)
            .ok_or_else(|| "Too many quantifiers in regular expression".to_owned())?;
        self.num_counters = next_counters;
        self.num_empty_slots = next_empty;
        Ok((cslot, eslot))
    }

    fn compile_node(&mut self, node: &Node, dir: Dir) -> Result<(), String> {
        let backward = dir == Dir::Backward;
        match node {
            Node::Empty => {}
            Node::Seq(items) => match dir {
                Dir::Forward => {
                    for item in items {
                        self.compile_node(item, Dir::Forward)?;
                    }
                }
                Dir::Backward => {
                    for item in items.iter().rev() {
                        self.compile_node(item, Dir::Backward)?;
                    }
                }
            },
            Node::Alt(alts) => {
                if alts.is_empty() {
                    return Ok(());
                }
                if alts.len() == 1 {
                    return self.compile_node(&alts[0], dir);
                }
                // Compile left-to-right ordered choice `a | b | c`.
                let mut jump_ends = Vec::with_capacity(alts.len() - 1);
                for (i, alt) in alts.iter().enumerate() {
                    if i + 1 < alts.len() {
                        let split_pc = self.emit(Inst::Split {
                            first: 0,
                            second: 0,
                        })?;
                        let first_pc = self.here()?;
                        self.compile_node(alt, dir)?;
                        let jmp_pc = self.emit(Inst::Jump(0))?;
                        jump_ends.push(jmp_pc);
                        let second_pc = self.here()?;
                        self.code[split_pc as usize] = Inst::Split {
                            first: first_pc,
                            second: second_pc,
                        };
                    } else {
                        self.compile_node(alt, dir)?;
                    }
                }
                let end_pc = self.here()?;
                for jmp_pc in jump_ends {
                    self.code[jmp_pc as usize] = Inst::Jump(end_pc);
                }
            }
            Node::Char(ch) => {
                if self.flags.ignore_case() {
                    let canon = canonicalize(*ch, self.flags.unicode_aware());
                    self.emit(Inst::CharCI { canon, backward })?;
                } else {
                    self.emit(Inst::Char { ch: *ch, backward })?;
                }
            }
            Node::Any => {
                self.emit(Inst::Any {
                    dot_all: self.flags.dot_all(),
                    backward,
                })?;
            }
            Node::Class { set, negated } => {
                let ignore_case = self.flags.ignore_case();
                let compiled_set = if ignore_case {
                    set.canonicalize_set(self.flags.unicode_aware())
                } else {
                    set.clone()
                };
                let idx = self.push_class(CompiledClass {
                    set: compiled_set,
                    negated: *negated,
                    ignore_case,
                })?;
                self.emit(Inst::Class { idx, backward })?;
            }
            Node::CanonicalClass(set) => {
                let idx = self.push_class(CompiledClass {
                    set: set.clone(),
                    negated: false,
                    ignore_case: true,
                })?;
                self.emit(Inst::Class { idx, backward })?;
            }
            Node::AssertStart => {
                self.emit(Inst::AssertStart {
                    multiline: self.flags.multiline(),
                })?;
            }
            Node::AssertEnd => {
                self.emit(Inst::AssertEnd {
                    multiline: self.flags.multiline(),
                })?;
            }
            Node::AssertWordBoundary { negated } => {
                self.emit(Inst::AssertWordBoundary {
                    negated: *negated,
                    ignore_case: self.flags.ignore_case(),
                })?;
            }
            Node::Capture { index, body } => match dir {
                Dir::Forward => {
                    self.emit(Inst::SaveStart(*index))?;
                    self.compile_node(body, Dir::Forward)?;
                    self.emit(Inst::SaveEnd(*index))?;
                }
                Dir::Backward => {
                    // Backward capture: we encounter the right edge first, then left edge,
                    // preserving `start <= end`!
                    self.emit(Inst::SaveEnd(*index))?;
                    self.compile_node(body, Dir::Backward)?;
                    self.emit(Inst::SaveStart(*index))?;
                }
            },
            Node::Lookaround {
                positive,
                behind,
                body,
                ..
            } => {
                let begin_pc = self.emit(Inst::LookaroundBegin {
                    positive: *positive,
                    after_pc: 0,
                })?;
                let sub_dir = if *behind { Dir::Backward } else { Dir::Forward };
                self.compile_node(body, sub_dir)?;
                self.emit(Inst::LookaroundEnd)?;
                let after_pc = self.here()?;
                self.code[begin_pc as usize] = Inst::LookaroundBegin {
                    positive: *positive,
                    after_pc,
                };
            }
            Node::BackRef(group) => {
                self.emit(Inst::BackRef {
                    group: *group,
                    ignore_case: self.flags.ignore_case(),
                    backward,
                })?;
            }
            Node::BackRefMulti(groups) => {
                let list_idx = u32::try_from(self.backref_groups.len())
                    .map_err(|_| "Too many backreference lists in regular expression".to_owned())?;
                self.backref_groups.push(groups.clone());
                self.emit(Inst::BackRefMulti {
                    list_idx,
                    ignore_case: self.flags.ignore_case(),
                    backward,
                })?;
            }
            Node::Modifiers { flags, body } => {
                let outer = self.flags;
                self.flags = *flags;
                let res = self.compile_node(body, dir);
                self.flags = outer;
                res?;
            }
            Node::NamedBackRef(_) => {
                // Resolved before compilation.
                self.emit(Inst::Fail)?;
            }
            Node::Quant {
                body,
                min,
                max,
                greedy,
                cap_start,
                cap_end,
            } => {
                if *max == Some(0) {
                    return Ok(());
                }
                // Fast O(1)-memory path for greedy single-class repetitions (`\p{...}+`, `[...]*`, etc.).
                if *greedy && *cap_start == *cap_end {
                    let class_idx = match body.as_ref() {
                        Node::Class { set, negated } => {
                            let ignore_case = self.flags.ignore_case();
                            let compiled_set = if ignore_case {
                                set.canonicalize_set(self.flags.unicode_aware())
                            } else {
                                set.clone()
                            };
                            Some(self.push_class(CompiledClass {
                                set: compiled_set,
                                negated: *negated,
                                ignore_case,
                            })?)
                        }
                        Node::CanonicalClass(set) => Some(self.push_class(CompiledClass {
                            set: set.clone(),
                            negated: false,
                            ignore_case: true,
                        })?),
                        _ => None,
                    };
                    if let Some(idx) = class_idx {
                        self.emit(Inst::RepeatClass {
                            idx,
                            min: *min,
                            max: *max,
                            backward,
                        })?;
                        return Ok(());
                    }
                }
                let (cslot, eslot) = self.alloc_quant_slots()?;

                self.emit(Inst::CounterInit(cslot))?;
                let loop_head = self.emit(Inst::CounterLoop {
                    cslot,
                    min: *min,
                    max: *max,
                    greedy: *greedy,
                    body_pc: 0,
                    after_pc: 0,
                })?;
                let body_pc = self.here()?;
                if *cap_start < *cap_end {
                    self.emit(Inst::ClearCaptures {
                        start: *cap_start,
                        end: *cap_end,
                    })?;
                }
                self.emit(Inst::EmptyBegin(eslot))?;
                self.compile_node(body, dir)?;
                self.emit(Inst::CounterStep {
                    cslot,
                    eslot,
                    min: *min,
                    bounded: max.is_some(),
                    loop_head,
                })?;
                let after_pc = self.here()?;
                self.code[loop_head as usize] = Inst::CounterLoop {
                    cslot,
                    min: *min,
                    max: *max,
                    greedy: *greedy,
                    body_pc,
                    after_pc,
                };
            }
        }
        Ok(())
    }
}

/// Compiles a parsed ES2024 RegExp AST into flat bytecode.
pub fn compile_pattern(parsed: &ParsedPattern) -> Result<CompiledRegExp, String> {
    let mut compiler = Compiler::new(parsed.flags);
    compiler.emit(Inst::SaveStart(0))?;
    compiler.compile_node(&parsed.root, Dir::Forward)?;
    compiler.emit(Inst::SaveEnd(0))?;
    compiler.emit(Inst::Match)?;
    Ok(CompiledRegExp {
        flags: parsed.flags,
        capture_count: parsed.capture_count,
        named_groups: parsed.named_groups.clone(),
        code: compiler.code,
        classes: compiler.classes,
        backref_groups: compiler.backref_groups,
        num_counters: compiler.num_counters,
        num_empty_slots: compiler.num_empty_slots,
    })
}

/// Undo trail entry for restoring mutated captures/counters/loop positions on backtrack.
#[derive(Clone, Copy)]
enum TrailEntry {
    CapStart(u16, i32),
    CapEnd(u16, i32),
    Counter(u16, u32),
    LoopPos(u16, usize),
}

/// Backtrack choice point on the explicit VM stack.
#[derive(Clone, Copy)]
enum BtEntry {
    Branch {
        pc: u32,
        pos: usize,
        trail_len: usize,
    },
    ClassStep {
        pc: u32,
        min_pos: usize,
        cur_pos: usize,
        backward: bool,
        trail_len: usize,
    },
}

/// Active atomic lookaround frame.
#[derive(Clone, Copy)]
struct LookFrame {
    saved_pos: usize,
    saved_bt_len: usize,
    saved_trail_len: usize,
    positive: bool,
    after_pc: u32,
}

impl CompiledRegExp {
    /// Executes this compiled pattern against UTF-16 `input` starting at UTF-16
    /// code-unit offset `start_pos`.
    ///
    /// If `sticky` (or `self.flags.sticky()`) is true, only attempts matching at
    /// `start_pos`; otherwise advances through `input` (respecting Unicode
    /// surrogate pairs when `self.flags.unicode()` is set).
    pub fn exec(
        &self,
        input: &[u16],
        start_pos: usize,
        sticky_override: bool,
    ) -> Result<Option<MatchResult>, ExecError> {
        if i32::try_from(input.len()).is_err() {
            return Err(ExecError::InputTooLarge);
        }
        if start_pos > input.len() {
            return Ok(None);
        }
        let sticky = sticky_override || self.flags.sticky();
        let unicode = self.flags.unicode_aware();
        let num_groups = usize::from(self.capture_count) + 1;

        let mut cap_start = vec![-1i32; num_groups];
        let mut cap_end = vec![-1i32; num_groups];
        let mut counters = vec![0u32; usize::from(self.num_counters)];
        let mut loop_pos = vec![0usize; usize::from(self.num_empty_slots)];
        let mut trail: Vec<TrailEntry> = Vec::with_capacity(64);
        let mut bt_stack: Vec<BtEntry> = Vec::with_capacity(64);
        let mut look_stack: Vec<LookFrame> = Vec::with_capacity(8);

        // ECMA-262 22.2.5.2.2 (RegExpBuiltinExec): in `u` mode, matching operates
        // over code points, so a `start_pos` pointing at the trail unit of a
        // valid surrogate pair snaps back to the lead unit.
        let mut attempt = if unicode
            && start_pos > 0
            && start_pos < input.len()
            && is_trail_surrogate(input[start_pos])
            && is_lead_surrogate(input[start_pos - 1])
        {
            start_pos - 1
        } else {
            start_pos
        };
        loop {
            if self.exec_at(
                input,
                attempt,
                &mut cap_start,
                &mut cap_end,
                &mut counters,
                &mut loop_pos,
                &mut trail,
                &mut bt_stack,
                &mut look_stack,
            )? {
                let groups = cap_start
                    .iter()
                    .zip(cap_end.iter())
                    .map(|(&s, &e)| (s, e))
                    .collect();
                return Ok(Some(MatchResult { groups }));
            }
            if sticky || attempt >= input.len() {
                return Ok(None);
            }
            attempt = advance_string_index(input, attempt, unicode);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_at(
        &self,
        input: &[u16],
        start_pos: usize,
        cap_start: &mut [i32],
        cap_end: &mut [i32],
        counters: &mut [u32],
        loop_pos: &mut [usize],
        trail: &mut Vec<TrailEntry>,
        bt_stack: &mut Vec<BtEntry>,
        look_stack: &mut Vec<LookFrame>,
    ) -> Result<bool, ExecError> {
        cap_start.fill(-1);
        cap_end.fill(-1);
        counters.fill(0);
        loop_pos.fill(0);
        trail.clear();
        bt_stack.clear();
        look_stack.clear();

        let unicode = self.flags.unicode_aware();
        let mut pc: u32 = 0;
        let mut pos: usize = start_pos;

        'main: loop {
            let inst = self.code[pc as usize];
            match inst {
                Inst::Match => return Ok(true),
                Inst::Fail => {}
                Inst::Jump(target) => {
                    pc = target;
                    continue;
                }
                Inst::Split { first, second } => {
                    if bt_stack.len() >= MAX_BACKTRACK_STACK {
                        return Err(ExecError::BacktrackLimit);
                    }
                    bt_stack.push(BtEntry::Branch {
                        pc: second,
                        pos,
                        trail_len: trail.len(),
                    });
                    pc = first;
                    continue;
                }
                Inst::Char { ch, backward } => {
                    if let Some((got, next_pos)) = read_step(input, pos, unicode, backward)
                        && got == ch
                    {
                        pos = next_pos;
                        pc += 1;
                        continue;
                    }
                }
                Inst::CharCI { canon, backward } => {
                    if let Some((got, next_pos)) = read_step(input, pos, unicode, backward)
                        && canonicalize(got, unicode) == canon
                    {
                        pos = next_pos;
                        pc += 1;
                        continue;
                    }
                }
                Inst::Any { dot_all, backward } => {
                    if let Some((got, next_pos)) = read_step(input, pos, unicode, backward)
                        && (dot_all || !is_line_terminator(got))
                    {
                        pos = next_pos;
                        pc += 1;
                        continue;
                    }
                }
                Inst::Class { idx, backward } => {
                    if let Some((got, next_pos)) = read_step(input, pos, unicode, backward)
                        && self.classes[idx as usize].matches(got, unicode)
                    {
                        pos = next_pos;
                        pc += 1;
                        continue;
                    }
                }
                Inst::RepeatClass {
                    idx,
                    min,
                    max,
                    backward,
                } => {
                    let cls = &self.classes[idx as usize];
                    let mut count = 0u32;
                    let mut ok = true;
                    while count < min {
                        if let Some((got, next_pos)) = read_step(input, pos, unicode, backward)
                            && cls.matches(got, unicode)
                        {
                            pos = next_pos;
                            count += 1;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let min_pos = pos;
                        while max.is_none_or(|m| count < m) {
                            if let Some((got, next_pos)) = read_step(input, pos, unicode, backward)
                                && cls.matches(got, unicode)
                            {
                                pos = next_pos;
                                count += 1;
                            } else {
                                break;
                            }
                        }
                        if pos != min_pos {
                            if bt_stack.len() >= MAX_BACKTRACK_STACK {
                                return Err(ExecError::BacktrackLimit);
                            }
                            bt_stack.push(BtEntry::ClassStep {
                                pc: pc + 1,
                                min_pos,
                                cur_pos: pos,
                                backward,
                                trail_len: trail.len(),
                            });
                        }
                        pc += 1;
                        continue;
                    }
                }
                Inst::AssertStart { multiline } => {
                    let ok =
                        pos == 0 || (multiline && is_line_terminator(u32::from(input[pos - 1])));
                    if ok {
                        pc += 1;
                        continue;
                    }
                }
                Inst::AssertEnd { multiline } => {
                    let ok = pos == input.len()
                        || (multiline && is_line_terminator(u32::from(input[pos])));
                    if ok {
                        pc += 1;
                        continue;
                    }
                }
                Inst::AssertWordBoundary {
                    negated,
                    ignore_case: wb_ic,
                } => {
                    let prev_w = pos > 0 && is_word_char(u32::from(input[pos - 1]), wb_ic, unicode);
                    let next_w =
                        pos < input.len() && is_word_char(u32::from(input[pos]), wb_ic, unicode);
                    let is_boundary = prev_w != next_w;
                    if is_boundary != negated {
                        pc += 1;
                        continue;
                    }
                }
                Inst::SaveStart(g) => {
                    let gi = usize::from(g);
                    let old = cap_start[gi];
                    let new = pos as i32;
                    if old != new {
                        trail.push(TrailEntry::CapStart(g, old));
                        cap_start[gi] = new;
                    }
                    pc += 1;
                    continue;
                }
                Inst::SaveEnd(g) => {
                    let gi = usize::from(g);
                    let old = cap_end[gi];
                    let new = pos as i32;
                    if old != new {
                        trail.push(TrailEntry::CapEnd(g, old));
                        cap_end[gi] = new;
                    }
                    pc += 1;
                    continue;
                }
                Inst::ClearCaptures { start, end } => {
                    for g in start..end {
                        let gi = usize::from(g);
                        if cap_start[gi] != -1 {
                            trail.push(TrailEntry::CapStart(g, cap_start[gi]));
                            cap_start[gi] = -1;
                        }
                        if cap_end[gi] != -1 {
                            trail.push(TrailEntry::CapEnd(g, cap_end[gi]));
                            cap_end[gi] = -1;
                        }
                    }
                    pc += 1;
                    continue;
                }
                Inst::BackRef {
                    group,
                    ignore_case: ci,
                    backward,
                } => {
                    let gi = usize::from(group);
                    let gs = cap_start[gi];
                    let ge = cap_end[gi];
                    if gs < 0 || ge < 0 {
                        // Unmatched capture group matches empty string in ECMA-262.
                        pc += 1;
                        continue;
                    }
                    let slice = &input[gs as usize..ge as usize];
                    if let Some(next_pos) = match_backref(input, pos, slice, unicode, ci, backward)
                    {
                        pos = next_pos;
                        pc += 1;
                        continue;
                    }
                }
                Inst::BackRefMulti {
                    list_idx,
                    ignore_case: ci,
                    backward,
                } => {
                    let found = self.backref_groups[list_idx as usize]
                        .iter()
                        .copied()
                        .find_map(|g| {
                            let gi = usize::from(g);
                            let gs = cap_start[gi];
                            let ge = cap_end[gi];
                            (gs >= 0 && ge >= 0).then_some((gs as usize, ge as usize))
                        });
                    let Some((gs, ge)) = found else {
                        pc += 1;
                        continue;
                    };
                    let slice = &input[gs..ge];
                    if let Some(next_pos) = match_backref(input, pos, slice, unicode, ci, backward)
                    {
                        pos = next_pos;
                        pc += 1;
                        continue;
                    }
                }
                Inst::CounterInit(cslot) => {
                    let ci = usize::from(cslot);
                    let old = counters[ci];
                    if old != 0 {
                        trail.push(TrailEntry::Counter(cslot, old));
                        counters[ci] = 0;
                    }
                    pc += 1;
                    continue;
                }
                Inst::CounterLoop {
                    cslot,
                    min,
                    max,
                    greedy,
                    body_pc,
                    after_pc,
                } => {
                    let c = counters[usize::from(cslot)];
                    if let Some(m) = max
                        && c >= m
                    {
                        pc = after_pc;
                        continue;
                    }
                    if c < min {
                        pc = body_pc;
                        continue;
                    }
                    if bt_stack.len() >= MAX_BACKTRACK_STACK {
                        return Err(ExecError::BacktrackLimit);
                    }
                    if greedy {
                        bt_stack.push(BtEntry::Branch {
                            pc: after_pc,
                            pos,
                            trail_len: trail.len(),
                        });
                        pc = body_pc;
                    } else {
                        bt_stack.push(BtEntry::Branch {
                            pc: body_pc,
                            pos,
                            trail_len: trail.len(),
                        });
                        pc = after_pc;
                    }
                    continue;
                }
                Inst::EmptyBegin(eslot) => {
                    let ei = usize::from(eslot);
                    let old = loop_pos[ei];
                    if old != pos {
                        trail.push(TrailEntry::LoopPos(eslot, old));
                        loop_pos[ei] = pos;
                    }
                    pc += 1;
                    continue;
                }
                Inst::CounterStep {
                    cslot,
                    eslot,
                    min,
                    bounded,
                    loop_head,
                } => {
                    let ci = usize::from(cslot);
                    let old_c = counters[ci];
                    if old_c >= min && pos == loop_pos[usize::from(eslot)] {
                        // ECMA-262 22.2.2.5.1 step 2.d: zero-width match after `min` fails.
                    } else {
                        if bounded || old_c < min {
                            let new_c = old_c.saturating_add(1);
                            if new_c != old_c {
                                trail.push(TrailEntry::Counter(cslot, old_c));
                                counters[ci] = new_c;
                            }
                        }
                        pc = loop_head;
                        continue;
                    }
                }
                Inst::LookaroundBegin { positive, after_pc } => {
                    look_stack.push(LookFrame {
                        saved_pos: pos,
                        saved_bt_len: bt_stack.len(),
                        saved_trail_len: trail.len(),
                        positive,
                        after_pc,
                    });
                    pc += 1;
                    continue;
                }
                Inst::LookaroundEnd => {
                    let Some(frame) = look_stack.pop() else {
                        return Ok(false);
                    };
                    bt_stack.truncate(frame.saved_bt_len);
                    pos = frame.saved_pos;
                    if frame.positive {
                        // Positive lookaround succeeded atomically: retain captures & trail.
                        pc = frame.after_pc;
                        continue;
                    } else {
                        // Negative lookaround matched -> assertion FAILS; undo its captures.
                        undo_trail(
                            trail,
                            frame.saved_trail_len,
                            cap_start,
                            cap_end,
                            counters,
                            loop_pos,
                        );
                    }
                }
            }

            // Backtrack loop: respect enclosing lookaround boundaries first.
            loop {
                if let Some(&frame) = look_stack.last()
                    && bt_stack.len() == frame.saved_bt_len
                {
                    look_stack.pop();
                    undo_trail(
                        trail,
                        frame.saved_trail_len,
                        cap_start,
                        cap_end,
                        counters,
                        loop_pos,
                    );
                    pos = frame.saved_pos;
                    if frame.positive {
                        // Positive lookaround failed -> continue backtracking in outer context.
                        continue;
                    } else {
                        // Negative lookaround failed -> assertion SUCCEEDS!
                        pc = frame.after_pc;
                        continue 'main;
                    }
                }

                let Some(entry) = bt_stack.pop() else {
                    return Ok(false);
                };
                match entry {
                    BtEntry::Branch {
                        pc: next_pc,
                        pos: next_pos,
                        trail_len,
                    } => {
                        undo_trail(trail, trail_len, cap_start, cap_end, counters, loop_pos);
                        pos = next_pos;
                        pc = next_pc;
                        continue 'main;
                    }
                    BtEntry::ClassStep {
                        pc: next_pc,
                        min_pos,
                        cur_pos,
                        backward,
                        trail_len,
                    } => {
                        undo_trail(trail, trail_len, cap_start, cap_end, counters, loop_pos);
                        // Step back 1 code point / code unit toward `min_pos`.
                        let Some((_, stepped)) = read_step(input, cur_pos, unicode, !backward)
                        else {
                            continue;
                        };
                        if stepped != min_pos {
                            bt_stack.push(BtEntry::ClassStep {
                                pc: next_pc,
                                min_pos,
                                cur_pos: stepped,
                                backward,
                                trail_len,
                            });
                        }
                        pos = stepped;
                        pc = next_pc;
                        continue 'main;
                    }
                }
            }
        }
    }
}

#[inline]
fn undo_trail(
    trail: &mut Vec<TrailEntry>,
    target_len: usize,
    cap_start: &mut [i32],
    cap_end: &mut [i32],
    counters: &mut [u32],
    loop_pos: &mut [usize],
) {
    while trail.len() > target_len
        && let Some(entry) = trail.pop()
    {
        match entry {
            TrailEntry::CapStart(g, old) => cap_start[usize::from(g)] = old,
            TrailEntry::CapEnd(g, old) => cap_end[usize::from(g)] = old,
            TrailEntry::Counter(c, old) => counters[usize::from(c)] = old,
            TrailEntry::LoopPos(e, old) => loop_pos[usize::from(e)] = old,
        }
    }
}

/// Advances a UTF-16 string index by one character (or surrogate pair in `u` mode).
#[inline]
pub fn advance_string_index(input: &[u16], pos: usize, unicode: bool) -> usize {
    if !unicode || pos + 1 >= input.len() {
        return pos + 1;
    }
    if is_lead_surrogate(input[pos]) && is_trail_surrogate(input[pos + 1]) {
        pos + 2
    } else {
        pos + 1
    }
}

/// Reads one character forward or backward at `pos` in UTF-16 `input`.
#[inline]
fn read_step(input: &[u16], pos: usize, unicode: bool, backward: bool) -> Option<(u32, usize)> {
    if !backward {
        if pos >= input.len() {
            return None;
        }
        let u = input[pos];
        if unicode && is_lead_surrogate(u) && pos + 1 < input.len() {
            let lo = input[pos + 1];
            if is_trail_surrogate(lo) {
                return Some((combine_surrogates(u, lo), pos + 2));
            }
        }
        Some((u32::from(u), pos + 1))
    } else {
        if pos == 0 {
            return None;
        }
        let u = input[pos - 1];
        if unicode && is_trail_surrogate(u) && pos >= 2 {
            let hi = input[pos - 2];
            if is_lead_surrogate(hi) {
                return Some((combine_surrogates(hi, u), pos - 2));
            }
        }
        Some((u32::from(u), pos - 1))
    }
}

/// Matches captured slice `cap` at `pos` in `input` (forward or backward),
/// respecting `unicode` code-point boundaries and `ignore_case` canonicalization.
fn match_backref(
    input: &[u16],
    pos: usize,
    cap: &[u16],
    unicode: bool,
    ignore_case: bool,
    backward: bool,
) -> Option<usize> {
    if !unicode {
        // Non-Unicode mode: compare exact UTF-16 code units.
        let len = cap.len();
        let (start, next_pos) = if backward {
            if pos < len {
                return None;
            }
            (pos - len, pos - len)
        } else {
            if pos + len > input.len() {
                return None;
            }
            (pos, pos + len)
        };
        if !ignore_case {
            if &input[start..start + len] == cap {
                return Some(next_pos);
            }
            return None;
        }
        for i in 0..len {
            if canonicalize(u32::from(input[start + i]), false)
                != canonicalize(u32::from(cap[i]), false)
            {
                return None;
            }
        }
        return Some(next_pos);
    }

    // Unicode mode: compare code point by code point (never splitting surrogate pairs).
    if !backward {
        let mut ci = 0usize;
        let mut pi = pos;
        while ci < cap.len() {
            let (cc, next_ci) = read_step(cap, ci, true, false)?;
            let (ic, next_pi) = read_step(input, pi, true, false)?;
            let eq = if ignore_case {
                canonicalize(cc, true) == canonicalize(ic, true)
            } else {
                cc == ic
            };
            if !eq {
                return None;
            }
            ci = next_ci;
            pi = next_pi;
        }
        Some(pi)
    } else {
        let mut ci = cap.len();
        let mut pi = pos;
        while ci > 0 {
            let (cc, next_ci) = read_step(cap, ci, true, true)?;
            let (ic, next_pi) = read_step(input, pi, true, true)?;
            let eq = if ignore_case {
                canonicalize(cc, true) == canonicalize(ic, true)
            } else {
                cc == ic
            };
            if !eq {
                return None;
            }
            ci = next_ci;
            pi = next_pi;
        }
        Some(pi)
    }
}
