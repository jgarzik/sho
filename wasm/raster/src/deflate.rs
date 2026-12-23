//! DEFLATE (RFC 1951) and zlib (RFC 1950) compression.
//!
//! Hash-chain LZ77 with one-step lazy matching; each block uses whichever of
//! stored, fixed, or dynamic Huffman coding is smallest.

use sho_gfx::inflate::adler32;
use sho_guest::dom_client::{DomError, PeerResult};

const WINDOW: usize = 32_768;
const MIN_MATCH: usize = 4;
const MAX_MATCH: usize = 258;
const HASH_BITS: u32 = 15;
/// Candidates examined per position.
const MAX_CHAIN: u32 = 48;
/// Match length that stops the search early.
const GOOD_MATCH: usize = 96;
const BLOCK_TOKENS: usize = 1 << 15;
const NONE: u32 = u32::MAX;
const END_OF_BLOCK: usize = 256;
const CODE_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Back-reference or literal.
#[derive(Clone, Copy)]
enum Token {
    Literal(u8),
    Match { len: u16, dist: u16 },
}

#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, bits: u32, n: u32) {
        self.buf |= u64::from(bits) << self.n;
        self.n += n;
        if self.n >= 32 {
            self.out.extend_from_slice(&(self.buf as u32).to_le_bytes());
            self.buf >>= 32;
            self.n -= 32;
        }
    }

    fn align(&mut self) {
        while self.n > 0 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.n = self.n.saturating_sub(8);
        }
        self.buf = 0;
    }
}

/// `(symbol, extra bits, extra value)` for a match length of 3 to 258.
fn length_code(len: u16) -> (usize, u32, u32) {
    let v = u32::from(len) - 3;
    if v < 8 {
        return (257 + v as usize, 0, 0);
    }
    if len == 258 {
        return (285, 0, 0);
    }
    let extra = v.ilog2() - 2;
    let sym = 257 + (extra as usize) * 4 + (v >> extra) as usize;
    (sym, extra, v & ((1 << extra) - 1))
}

/// `(symbol, extra bits, extra value)` for a distance of 1 to 32768.
fn dist_code(dist: u16) -> (usize, u32, u32) {
    let v = u32::from(dist) - 1;
    if v < 4 {
        return (v as usize, 0, 0);
    }
    let extra = v.ilog2() - 1;
    let sym = (extra as usize) * 2 + (v >> extra) as usize;
    (sym, extra, v & ((1 << extra) - 1))
}

/// Optimal prefix code lengths, limited to `max` bits.
fn code_lengths(freq: &[u32], max: usize) -> Vec<u8> {
    let mut lens = vec![0u8; freq.len()];
    let mut order: Vec<usize> = (0..freq.len()).filter(|i| freq[*i] != 0).collect();
    order.sort_by_key(|i| freq[*i]);
    let n = order.len();
    if n <= 2 {
        order.iter().for_each(|i| lens[*i] = 1);
        return lens;
    }
    // Two-queue Huffman construction over sorted leaves.
    let mut weight: Vec<u64> = order.iter().map(|i| u64::from(freq[*i])).collect();
    let mut parent = vec![0usize; 2 * n - 1];
    let (mut leaf, mut node) = (0, n);
    for next in n..2 * n - 1 {
        let mut pick = || {
            let use_leaf = leaf < n && (node >= next || weight[leaf] <= weight[node]);
            let slot = if use_leaf { &mut leaf } else { &mut node };
            *slot += 1;
            *slot - 1
        };
        let (a, b) = (pick(), pick());
        parent[a] = next;
        parent[b] = next;
        weight.push(weight[a] + weight[b]);
    }
    let mut depth = vec![0usize; 2 * n - 1];
    let mut count = vec![0u32; max + 1];
    for i in (0..2 * n - 2).rev() {
        depth[i] = depth[parent[i]] + 1;
        if i < n {
            count[depth[i].min(max)] += 1;
        }
    }
    // Clamping overlong codes oversubscribes the tree; lengthen shorter codes
    // until the Kraft sum fits again.
    let mut kraft: u64 = (1..=max).map(|l| u64::from(count[l]) << (max - l)).sum();
    while kraft > 1 << max {
        count[max] -= 1;
        if let Some(l) = (1..max).rev().find(|l| count[*l] != 0) {
            count[l] -= 1;
            count[l + 1] += 2;
        }
        kraft -= 1;
    }
    let mut it = order.iter();
    for l in (1..=max).rev() {
        for i in it.by_ref().take(count[l] as usize) {
            lens[*i] = l as u8;
        }
    }
    lens
}

/// Canonical codes, bit-reversed for LSB-first output.
fn codes(lens: &[u8]) -> Vec<(u32, u32)> {
    let mut count = [0u32; 16];
    for l in lens.iter().filter(|l| **l != 0) {
        count[*l as usize] += 1;
    }
    let mut code = 0;
    let mut first = count.map(|n| {
        let c = code;
        code = (code + n) << 1;
        c
    });
    lens.iter()
        .map(|&l| {
            if l == 0 {
                return (0, 0);
            }
            let c = first[l as usize];
            first[l as usize] += 1;
            (c.reverse_bits() >> (32 - u32::from(l)), u32::from(l))
        })
        .collect()
}

/// Run-length encodes code lengths as `(symbol, extra bits, extra value)`.
fn run_lengths(lens: &[u8]) -> Vec<(usize, u32, u32)> {
    let mut out = Vec::new();
    for run in lens.chunk_by(|a, b| a == b) {
        let (v, mut n) = (run[0] as usize, run.len() as u32);
        if v != 0 {
            out.push((v, 0, 0));
            n -= 1;
        }
        while n >= 3 {
            let (sym, bits, base, most) = match (v, n) {
                (0, 11..) => (18, 7, 11, 138),
                (0, _) => (17, 3, 3, 10),
                _ => (16, 2, 3, 6),
            };
            let take = n.min(most);
            out.push((sym, bits, take - base));
            n -= take;
        }
        out.extend((0..n).map(|_| (v, 0, 0)));
    }
    out
}

fn write_tokens(w: &mut BitWriter, tokens: &[Token], lit: &[(u32, u32)], dist: &[(u32, u32)]) {
    for t in tokens {
        match *t {
            Token::Literal(b) => w.put(lit[b as usize].0, lit[b as usize].1),
            Token::Match { len, dist: d } => {
                let (sym, extra, value) = length_code(len);
                w.put(lit[sym].0, lit[sym].1);
                w.put(value, extra);
                let (sym, extra, value) = dist_code(d);
                w.put(dist[sym].0, dist[sym].1);
                w.put(value, extra);
            }
        }
    }
    w.put(lit[END_OF_BLOCK].0, lit[END_OF_BLOCK].1);
}

fn fixed_lengths() -> [u8; 288] {
    let mut lens = [8; 288];
    lens[144..256].fill(9);
    lens[256..280].fill(7);
    lens
}

/// Emits `raw`, already tokenized as `tokens`, as one or more blocks.
fn write_block(w: &mut BitWriter, tokens: &[Token], raw: &[u8], last: bool) {
    let mut lit_freq = [0u32; 286];
    let mut dist_freq = [0u32; 30];
    let mut extra_bits = 0u64;
    lit_freq[END_OF_BLOCK] = 1;
    for t in tokens {
        match *t {
            Token::Literal(b) => lit_freq[b as usize] += 1,
            Token::Match { len, dist } => {
                let ((l, le, _), (d, de, _)) = (length_code(len), dist_code(dist));
                lit_freq[l] += 1;
                dist_freq[d] += 1;
                extra_bits += u64::from(le + de);
            }
        }
    }
    let (lit, dist) = (code_lengths(&lit_freq, 15), code_lengths(&dist_freq, 15));
    let used = |lens: &[u8], min: usize| {
        lens.iter()
            .rposition(|l| *l != 0)
            .map_or(min, |i| (i + 1).max(min))
    };
    let (hlit, hdist) = (used(&lit, 257), used(&dist, 1));
    let mut both = lit[..hlit].to_vec();
    both.extend_from_slice(&dist[..hdist]);
    let runs = run_lengths(&both);
    let mut code_freq = [0u32; 19];
    runs.iter().for_each(|r| code_freq[r.0] += 1);
    let code_lens = code_lengths(&code_freq, 7);
    let hclen = CODE_ORDER
        .iter()
        .rposition(|i| code_lens[*i] != 0)
        .map_or(4, |i| (i + 1).max(4));

    let size = |freq: &[u32], lens: &[u8]| -> u64 {
        freq.iter()
            .zip(lens)
            .map(|(f, l)| u64::from(*f) * u64::from(*l))
            .sum()
    };
    let header = 14
        + 3 * hclen as u64
        + size(&code_freq, &code_lens)
        + runs.iter().map(|r| u64::from(r.1)).sum::<u64>();
    let dynamic = header + size(&lit_freq, &lit) + size(&dist_freq, &dist);
    let fixed_lit = fixed_lengths();
    let fixed = size(&lit_freq, &fixed_lit) + size(&dist_freq, &[5; 30]);
    let stored = (raw.len() as u64 + 5 * (raw.len() as u64 / 65_535 + 1)) * 8;

    if stored <= dynamic.min(fixed) + extra_bits {
        let mut chunks = raw.chunks(65_535).peekable();
        while let Some(c) = chunks.next() {
            w.put(u32::from(last && chunks.peek().is_none()), 3);
            w.align();
            let len = c.len() as u16;
            w.out.extend_from_slice(&len.to_le_bytes());
            w.out.extend_from_slice(&(!len).to_le_bytes());
            w.out.extend_from_slice(c);
        }
    } else if fixed <= dynamic {
        w.put(u32::from(last) | 1 << 1, 3);
        write_tokens(w, tokens, &codes(&fixed_lit), &codes(&[5; 30]));
    } else {
        w.put(u32::from(last) | 2 << 1, 3);
        w.put(hlit as u32 - 257, 5);
        w.put(hdist as u32 - 1, 5);
        w.put(hclen as u32 - 4, 4);
        for i in &CODE_ORDER[..hclen] {
            w.put(u32::from(code_lens[*i]), 3);
        }
        let table = codes(&code_lens);
        for (sym, bits, value) in runs {
            w.put(table[sym].0, table[sym].1);
            w.put(value, bits);
        }
        write_tokens(w, tokens, &codes(&lit), &codes(&dist));
    }
}

/// Hash chains over the sliding window.
struct Matcher<'a> {
    src: &'a [u8],
    head: Vec<u32>,
    prev: Vec<u32>,
}

impl Matcher<'_> {
    fn hash(&self, i: usize) -> Option<usize> {
        let word = u32::from_le_bytes(*self.src.get(i..)?.first_chunk()?);
        Some((word.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize)
    }

    fn insert(&mut self, i: usize) {
        if let Some(h) = self.hash(i) {
            self.prev[i % WINDOW] = self.head[h];
            self.head[h] = i as u32;
        }
    }

    /// Longest match at `i` that is longer than `beat`.
    fn find(&self, i: usize, beat: usize) -> Option<(usize, usize)> {
        let here = &self.src[i..self.src.len().min(i + MAX_MATCH)];
        let mut best = (beat, 0);
        let mut at = self.head[self.hash(i)?];
        for _ in 0..MAX_CHAIN {
            if at == NONE || i - at as usize > WINDOW || best.0 >= here.len() {
                break;
            }
            let there = &self.src[at as usize..];
            if there[best.0] == here[best.0] {
                let len = common_prefix(here, there);
                if len > best.0 {
                    best = (len, i - at as usize);
                    if len >= GOOD_MATCH {
                        break;
                    }
                }
            }
            let next = self.prev[at as usize % WINDOW];
            // Overwritten slots point forward; the chain ends there.
            if next != NONE && next >= at {
                break;
            }
            at = next;
        }
        (best.1 != 0 && best.0 >= MIN_MATCH).then_some(best)
    }
}

/// Length of the common prefix; `b` is at least as long as `a`.
fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let (wa, wb) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
    for (i, (x, y)) in wa.iter().zip(wb).enumerate() {
        let diff = u64::from_le_bytes(*x) ^ u64::from_le_bytes(*y);
        if diff != 0 {
            return i * 8 + diff.trailing_zeros() as usize / 8;
        }
    }
    let base = wa.len() * 8;
    base + a[base..]
        .iter()
        .zip(&b[base..])
        .take_while(|(x, y)| x == y)
        .count()
}

/// Compresses `src` (less than 4 GiB) into a zlib stream. Fails with `Limit`
/// if the worst-case output cannot be allocated.
pub fn zlib(src: &[u8]) -> PeerResult<Vec<u8>> {
    let mut w = BitWriter::default();
    w.out
        .try_reserve_exact(src.len() + src.len() / 1024 + 1024)
        .map_err(|_| DomError::Limit)?;
    w.out.extend([0x78, 0x9C]);
    let mut m = Matcher {
        src,
        head: vec![NONE; 1 << HASH_BITS],
        prev: vec![NONE; WINDOW],
    };
    let mut tokens = Vec::with_capacity(BLOCK_TOKENS + 1);
    let (mut i, mut block) = (0, 0);
    let mut found = None;
    while i < src.len() {
        let cur = match found.take() {
            Some(f) => Some(f),
            None => m.find(i, MIN_MATCH - 1),
        };
        m.insert(i);
        match cur {
            None => {
                tokens.push(Token::Literal(src[i]));
                i += 1;
            }
            Some((len, dist)) => {
                // Defer when the next position matches longer.
                let later = if len < GOOD_MATCH {
                    m.find(i + 1, len)
                } else {
                    None
                };
                if later.is_some() {
                    tokens.push(Token::Literal(src[i]));
                    found = later;
                    i += 1;
                } else {
                    tokens.push(Token::Match {
                        len: len as u16,
                        dist: dist as u16,
                    });
                    (i + 1..i + len).for_each(|j| m.insert(j));
                    i += len;
                }
            }
        }
        if tokens.len() >= BLOCK_TOKENS && i < src.len() {
            write_block(&mut w, &tokens, &src[block..i], false);
            tokens.clear();
            block = i;
        }
    }
    write_block(&mut w, &tokens, &src[block..], true);
    w.align();
    w.out.extend_from_slice(&adler32(src).to_be_bytes());
    Ok(w.out)
}

#[cfg(test)]
mod tests {
    use super::{code_lengths, dist_code, length_code, zlib};
    use sho_gfx::inflate;

    fn roundtrip(src: &[u8]) -> usize {
        let packed = zlib(src).unwrap();
        let mut out = Vec::new();
        let used = inflate::zlib(&packed, src.len(), &mut out).unwrap();
        assert_eq!(used, packed.len() - 4);
        assert!(out == src, "roundtrip of {} bytes", src.len());
        packed.len()
    }

    #[test]
    fn length_and_distance_codes_follow_rfc1951() {
        assert_eq!(length_code(3), (257, 0, 0));
        assert_eq!(length_code(11), (265, 1, 0));
        assert_eq!(length_code(257), (284, 5, 30));
        assert_eq!(length_code(258), (285, 0, 0));
        assert_eq!(dist_code(1), (0, 0, 0));
        assert_eq!(dist_code(5), (4, 1, 0));
        assert_eq!(dist_code(32_768), (29, 13, 8191));
    }

    #[test]
    fn lengths_are_limited_and_complete() {
        // Fibonacci frequencies force maximally deep trees.
        let mut freq = vec![1u32, 1];
        while freq.len() < 40 {
            freq.push(freq[freq.len() - 1] + freq[freq.len() - 2]);
        }
        for max in [7, 15] {
            let lens = code_lengths(&freq, max);
            let kraft: f64 = lens.iter().map(|l| 0.5f64.powi(i32::from(*l))).sum();
            assert!(lens.iter().all(|l| (1..=max as u8).contains(l)));
            assert!((kraft - 1.0).abs() < 1e-9, "limit {max}: {kraft}");
        }
    }

    #[test]
    fn streams_roundtrip_across_block_types_and_sizes() {
        assert!(roundtrip(b"") <= 11);
        roundtrip(b"a");
        roundtrip(b"abcabcabcabcabc");
        assert!(roundtrip(&vec![7; 1_000_000]) < 2_000);
        let mut seed = 1u32;
        let noise: Vec<u8> = (0..200_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as u8
            })
            .collect();
        assert!(roundtrip(&noise) < noise.len() + 100, "stored fallback");
        let text: Vec<u8> = (0..60_000)
            .flat_map(|i| format!("{} ", i * 7).into_bytes())
            .collect();
        assert!(roundtrip(&text) < text.len() / 2);
        // Matches at the maximum distance.
        let mut far = noise[..32_768].to_vec();
        far.extend_from_slice(&noise[..32_768]);
        assert!(roundtrip(&far) < 33_500);
    }
}
