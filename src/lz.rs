//! Fast mode: LZ77 with Huffman-coded symbols, one independent stream per block.
//!
//! Matching tries the recent distances first, then a 5-byte and an 8-byte hash table, with
//! two steps of lazy matching and a window as large as the block. Literals go to their own
//! Huffman-coded streams; each match is a sequence (literal run, match length, distance)
//! coded as one token (run bucket, length bucket, repeat index or "new"), then the
//! buckets past 15, a new distance's log2 and the extra bits.
//!
//! Decoding is table driven and bounds-checked, so corrupt input can only produce an
//! error, never undefined behaviour.
//!
//! block: n_seq:varint n_lit:varint raw:u8 lit_bytes:varint x4
//!        tables (literal, token, run past 15, length past 15, new distance: code
//!        lengths, see `put_lengths`)
//!        literal bitstreams (4, or the raw literals), sequence bitstream
//! The literals left after the last sequence end the block.

use crate::container::{read_varint, write_varint};

const MIN_MATCH: usize = 4;
const HASH_BITS: u32 = 17;
/// Bits of the 8-byte (long match) hash table.
const LONG_BITS: u32 = 16;
/// Longest Huffman code (decode tables have 2^MAX_BITS entries).
const MAX_BITS: u32 = 13;
/// Alphabet of bytes.
const LIT_SYMS: usize = 256;
/// Recent distances a match can repeat for free.
const REPS: usize = 3;
/// Sequence token: run bucket (15 = 15 or more), length bucket (likewise) and distance
/// class (a repeat 0..REPS-1, or REPS = a new distance) in one symbol, so the coder sees
/// how they go together (short runs with repeats, ...).
const TOK_SYMS: usize = 16 * 16 * (REPS + 1);
/// Runs / lengths from 15 on, after a token that says 15 (see `ovf`).
const OVF_SYMS: usize = OVF_EXACT + 2 * (32 - OVF_TOP.trailing_zeros() as usize);
/// Runs / lengths 15..64 are coded exactly (struct and table copies have lengths that
/// repeat); longer ones by half octave plus extra bits.
const OVF_EXACT: usize = OVF_TOP - 15;
const OVF_TOP: usize = 128;
/// New distances: floor(log2(d)).
const NEW_SYMS: usize = 64;

#[inline(always)]
fn token(rb: usize, lb: usize, dc: usize) -> usize {
    (rb.min(15) * 16 + lb.min(15)) * (REPS + 1) + dc
}

// ---------------------------------------------------------------- buckets

/// Token tables: one per context = the previous sequence's match length class (under 8,
/// 16, 32, longer), whether its distance was new, and its literal run (0, 1, more).
const TOK_CTX: usize = 24;
/// Longest token code: short enough that all token decode tables stay in cache.
const TOK_BITS: u32 = 12;

#[inline(always)]
fn tok_ctx(len: usize, new: bool, run: usize) -> usize {
    // len: match length - MIN_MATCH
    (len >= 4) as usize + (len >= 12) as usize + (len >= 28) as usize + 4 * new as usize + 8 * run.min(2)
}

/// Literal tables: one per context = the top bits of the previous literal.
const LIT_SHIFT: u32 = 5;
const LIT_CTX: usize = 256 >> LIT_SHIFT;

#[inline(always)]
fn lit_ctx(prev: u8) -> usize {
    (prev >> LIT_SHIFT) as usize
}

/// Bounds of the four literal streams' quarters of `n` literals.
fn quarters(n: usize) -> [usize; 5] {
    [0, n / 4, n / 2, n * 3 / 4, n]
}

/// Overflow symbol of a run / length `v` >= 15: (symbol, extra bits, extra).
#[inline(always)]
fn ovf(v: usize) -> (usize, u32, u64) {
    if v < OVF_TOP {
        return (v - 15, 0, 0);
    }
    let b = usize::BITS - 1 - v.leading_zeros();
    let m = (v >> (b - 1)) & 1;
    (OVF_EXACT + 2 * (b - OVF_TOP.trailing_zeros()) as usize + m, b - 1, (v & ((1 << (b - 1)) - 1)) as u64)
}

/// Base value and extra-bit count of an overflow symbol.
#[inline(always)]
fn unovf(c: usize) -> (usize, u32) {
    if c < OVF_EXACT {
        return (c + 15, 0);
    }
    let b = (c - OVF_EXACT) / 2 + OVF_TOP.trailing_zeros() as usize;
    let m = (c - OVF_EXACT) & 1;
    ((2 | m) << (b - 1), b as u32 - 1)
}

/// Distance tables: one per match length class (under 8, 16, longer).
const DIST_CTX: usize = 3;

#[inline(always)]
fn dist_ctx(len: usize) -> usize {
    // len: match length - MIN_MATCH
    (len >= 4) as usize + (len >= 12) as usize
}

/// New distance (>= 1) slot: two per octave, picked by the bits below the top one:
/// (slot, extra bits, extra).
#[inline(always)]
fn dist_bucket(d: usize) -> (usize, u32, u64) {
    let b = usize::BITS - 1 - d.leading_zeros();
    if b == 0 {
        return (0, 0, 0);
    }
    let k = b - 1;
    ((2 * b - 1) as usize + ((d >> k) & 1), k, (d & ((1 << k) - 1)) as u64)
}

/// Inverse of `dist_bucket`: (base, extra bits) of a slot.
#[inline(always)]
fn dist_base(slot: usize) -> (usize, u32) {
    if slot == 0 {
        return (1, 0);
    }
    let b = (slot + 1) / 2;
    let k = (b - 1) as u32;
    ((2 | ((slot + 1) & 1)) << k, k)
}

/// Recent distances after a match at `d`: a repeat moves to the front, a new one pushes
/// the oldest out. Returns the distance's code (repeat index, or REPS for a new one).
#[inline(always)]
fn use_dist(reps: &mut [usize; REPS], d: usize) -> usize {
    match reps.iter().position(|&r| r == d) {
        Some(k) => {
            reps[..=k].rotate_right(1);
            k
        }
        None => {
            reps.rotate_right(1);
            reps[0] = d;
            REPS
        }
    }
}

// ---------------------------------------------------------------- bits

/// LSB-first bit writer; `max_bits` reserves the room up front. Every `put` stores the
/// whole 64-bit accumulator and moves on by the bytes it filled (no branch on when to
/// flush).
struct BitW {
    out: Vec<u8>,
    /// bytes done (the accumulator's bits go after them)
    pos: usize,
    acc: u64,
    n: u32,
}

impl BitW {
    fn new(max_bits: usize) -> BitW {
        BitW { out: Vec::with_capacity(max_bits / 8 + 16), pos: 0, acc: 0, n: 0 }
    }
    /// Appends the low `k` (<= 56) bits of `v` (no bits above them), LSB first.
    #[inline(always)]
    fn put(&mut self, v: u64, k: u32) {
        self.add(v, k);
        self.flush();
    }
    /// Appends bits without storing them: at most 56 bits may be added between flushes.
    #[inline(always)]
    fn add(&mut self, v: u64, k: u32) {
        debug_assert!(self.n + k <= 63 && (k == 0 && v == 0 || v >> k == 0));
        self.acc |= v << self.n;
        self.n += k;
    }
    #[inline(always)]
    fn flush(&mut self) {
        if self.pos + 8 > self.out.capacity() {
            self.grow();
        }
        // safety: pos + 8 <= capacity (checked above); bytes past `len` are only read
        // after `finish` has set the length over the bytes written
        unsafe { (self.out.as_mut_ptr().add(self.pos) as *mut u64).write_unaligned(self.acc.to_le()) };
        let b = self.n >> 3;
        self.pos += b as usize;
        self.acc >>= b * 8;
        self.n &= 7;
    }
    #[cold]
    fn grow(&mut self) {
        // safety: the first `pos` bytes are written
        unsafe { self.out.set_len(self.pos) };
        self.out.reserve(self.out.capacity() + 64);
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            // the accumulator's last bits (after `add`s without a flush)
            self.flush();
        }
        // safety: every byte below this was written
        unsafe { self.out.set_len(self.pos + self.n.div_ceil(8) as usize) };
        self.out
    }
}

struct BitR<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> BitR<'a> {
    /// At least 56 bits from `pos` on (zeros past the end).
    #[inline(always)]
    fn peek(&self) -> u64 {
        let i = self.pos >> 3;
        let w = match self.b.get(i..i + 8) {
            Some(s) => u64::from_le_bytes(s.try_into().unwrap()),
            None => {
                let mut t = [0u8; 8];
                if i < self.b.len() {
                    let r = &self.b[i..];
                    t[..r.len()].copy_from_slice(r);
                }
                u64::from_le_bytes(t)
            }
        };
        w >> (self.pos & 7)
    }
    #[inline(always)]
    fn bits(&mut self, k: u32) -> u64 {
        let v = self.peek() & ((1u64 << k) - 1);
        self.pos += k as usize;
        v
    }
    fn overrun(&self) -> bool {
        self.pos > self.b.len() * 8
    }
}

// ---------------------------------------------------------------- Huffman

/// Code lengths (<= MAX_BITS) for `freq`.
fn code_lengths(freq: &[u32]) -> Vec<u8> {
    code_lengths_max(freq, MAX_BITS)
}

/// Code lengths (<= `max`) for `freq`: Huffman's, then made to fit the limit by
/// lengthening the rarest short codes until the Kraft sum fits.
fn code_lengths_max(freq: &[u32], max: u32) -> Vec<u8> {
    let mut len = vec![0u8; freq.len()];
    let mut syms: Vec<usize> = (0..freq.len()).filter(|&s| freq[s] > 0).collect();
    match syms.len() {
        0 => return len,
        1 => {
            len[syms[0]] = 1;
            return len;
        }
        _ => {}
    }
    syms.sort_by_key(|&s| (freq[s], s));
    // two-queue Huffman: leaves (sorted) and internal nodes (made in order of weight)
    let m = syms.len();
    let mut w: Vec<u64> = syms.iter().map(|&s| freq[s] as u64).collect();
    let mut parent = vec![0usize; 2 * m - 1];
    w.resize(2 * m - 1, 0);
    let (mut li, mut ni) = (0usize, m);
    for k in m..2 * m - 1 {
        let mut take = || {
            if li < m && (ni >= k || w[li] <= w[ni]) {
                li += 1;
                li - 1
            } else {
                ni += 1;
                ni - 1
            }
        };
        let (a, b) = (take(), take());
        w[k] = w[a] + w[b];
        parent[a] = k;
        parent[b] = k;
    }
    let mut depth = vec![0u32; 2 * m - 1];
    for k in (0..2 * m - 2).rev() {
        depth[k] = depth[parent[k]] + 1;
    }
    if depth[..m].iter().all(|&d| d <= max) {
        for (i, &s) in syms.iter().enumerate() {
            len[s] = depth[i] as u8;
        }
        return len;
    }
    // over the limit: the best codes within it (package-merge on the sorted weights)
    for (l, &s) in limited_lengths(&w[..m], max).iter().zip(&syms) {
        len[s] = *l;
    }
    len
}

/// Optimal code lengths of at most `max` bits for weights sorted in ascending order
/// (2 <= n <= 2^max), by package-merge: each level pairs up the items of the level below
/// and merges the pairs with the leaves; a leaf's code length is the number of times it
/// is in the cheapest 2n - 2 items of the top level.
fn limited_lengths(w: &[u64], max: u32) -> Vec<u8> {
    let n = w.len();
    // item: (weight, >= 0: leaf, < 0: package of items 2k, 2k + 1 of the level below)
    let mut levels: Vec<Vec<(u64, i32)>> = vec![w.iter().enumerate().map(|(i, &x)| (x, i as i32)).collect()];
    for _ in 1..max {
        let prev = levels.last().unwrap();
        let mut next = Vec::with_capacity(n + prev.len() / 2);
        let (mut a, mut k) = (0usize, 0usize);
        while a < n || k < prev.len() / 2 {
            let pw = if k < prev.len() / 2 { prev[2 * k].0 + prev[2 * k + 1].0 } else { u64::MAX };
            if a < n && w[a] <= pw {
                next.push((w[a], a as i32));
                a += 1;
            } else {
                next.push((pw, -(k as i32) - 1));
                k += 1;
            }
        }
        levels.push(next);
    }
    // the items counted in a level are always a prefix of it (packages are made in order,
    // so the counted ones are the first p, which count the first 2p items below), and the
    // leaves in a prefix are the lightest c: a leaf's length is the number of levels whose
    // counted prefix holds it
    let mut cnt = vec![0u32; n + 1];
    let mut take = 2 * n - 2;
    for lv in levels.iter().rev() {
        let leaves = lv[..take].iter().filter(|it| it.1 >= 0).count();
        cnt[leaves] += 1;
        take = 2 * (take - leaves);
    }
    // len[i] = levels with more than i leaves counted
    let mut len = vec![0u8; n];
    let mut acc = 0u32;
    for i in (0..n).rev() {
        acc += cnt[i + 1];
        len[i] = acc as u8;
    }
    len
}

/// Canonical codes, bit-reversed for an LSB-first stream.
fn codes(len: &[u8]) -> Vec<u16> {
    let mut count = [0u16; MAX_BITS as usize + 1];
    for &l in len {
        count[l as usize] += 1;
    }
    count[0] = 0;
    let mut next = [0u16; MAX_BITS as usize + 2];
    let mut c = 0u16;
    for l in 1..=MAX_BITS as usize {
        c = (c + count[l - 1]) << 1;
        next[l] = c;
    }
    len.iter()
        .map(|&l| {
            if l == 0 {
                return 0;
            }
            let v = next[l as usize];
            next[l as usize] += 1;
            v.reverse_bits() >> (16 - l)
        })
        .collect()
}

/// Decode table: entry = symbol << 4 | length (length 0: no such code).
fn table(len: &[u8]) -> Result<Vec<u16>, String> {
    table_max(len, MAX_BITS)
}

/// `table` for codes of at most `max` bits (2^max entries).
fn table_max(len: &[u8], max: u32) -> Result<Vec<u16>, String> {
    let mut t = vec![0u16; 1 << max];
    let code = codes(len);
    let full = 1u64 << max;
    if len.iter().any(|&l| l as u32 > max) || len.iter().map(|&l| if l == 0 { 0 } else { full >> l }).sum::<u64>() > full {
        return Err("corrupt Huffman table".into());
    }
    for (s, (&l, &c)) in len.iter().zip(&code).enumerate() {
        if l == 0 {
            continue;
        }
        let e = ((s as u16) << 4) | l as u16;
        let mut k = c as usize;
        while k < t.len() {
            t[k] = e;
            k += 1 << l;
        }
    }
    Ok(t)
}

#[inline(always)]
fn sym(r: &mut BitR, t: &[u16]) -> Result<usize, ()> {
    // the table size gives the code length limit
    let e = t[(r.peek() & (t.len() as u64 - 1)) as usize];
    let l = (e & 15) as usize;
    if l == 0 {
        return Err(());
    }
    r.pos += l;
    Ok((e >> 4) as usize)
}

/// Code lengths as 4-bit codes, two per byte: 0..=13 a length; 14 z: z + 2 zeros
/// (z < 15), or 14 15 z1 z2: 17 + z1 + 16 z2 zeros; 15 r: the previous length r + 2
/// more times. (Most of the token symbols are unused in a block: their zeros cost little.)
fn put_lengths(out: &mut Vec<u8>, len: &[u8]) {
    const { assert!(MAX_BITS <= 13) };
    let mut nib: Vec<u8> = Vec::with_capacity(len.len());
    let mut i = 0;
    while i < len.len() {
        let l = len[i];
        let mut run = 1;
        while i + run < len.len() && len[i + run] == l {
            run += 1;
        }
        if l == 0 && run >= 17 {
            let k = run.min(17 + 255) - 17;
            nib.extend_from_slice(&[14, 15, (k & 15) as u8, (k >> 4) as u8]);
            i += k + 17;
        } else if l == 0 && run >= 2 {
            nib.extend_from_slice(&[14, (run - 2) as u8]);
            i += run;
        } else if l != 0 && run >= 3 && i > 0 && len[i - 1] == l {
            let k = run.min(17);
            nib.extend_from_slice(&[15, (k - 2) as u8]);
            i += k;
        } else {
            nib.push(l);
            i += 1;
        }
    }
    for p in nib.chunks(2) {
        out.push(p[0] | p.get(1).map_or(0, |&b| b << 4));
    }
}

fn get_lengths(src: &[u8], i: &mut usize, n: usize) -> Result<Vec<u8>, String> {
    let e = || "corrupt LZ block".to_string();
    let mut k = *i * 2; // nibble position
    let mut next = || -> Result<u8, String> {
        let b = *src.get(k / 2).ok_or_else(e)?;
        let v = if k & 1 == 0 { b & 15 } else { b >> 4 };
        k += 1;
        Ok(v)
    };
    let mut len: Vec<u8> = Vec::with_capacity(n);
    while len.len() < n {
        match next()? {
            l @ 0..=13 => len.push(l),
            14 => {
                let z = match next()? {
                    15 => 17 + next()? as usize + 16 * next()? as usize,
                    z => z as usize + 2,
                };
                len.resize(len.len() + z, 0);
            }
            _ => {
                let &l = len.last().ok_or_else(e)?;
                let r = next()? as usize + 2;
                len.resize(len.len() + r, l);
            }
        }
    }
    if len.len() != n || len.iter().any(|&l| l as u32 > MAX_BITS) {
        return Err(e());
    }
    *i = k.div_ceil(2);
    Ok(len)
}

// ---------------------------------------------------------------- encoder

struct Seq {
    lit: u32,
    len: u32,
    /// below REPS: repeat of a recent distance (0 = the last), else REPS + the distance
    dist: u32,
}

/// A parse as the coder wants it, built as the parser goes (one pass, while the bytes are
/// still in cache): the literals by class (see `DLIT`), the sequences, and every symbol
/// count the tables are made from.
struct Parsed {
    /// literals as they are, and their counts per context (the context runs on over the
    /// quarter bounds; `code` puts that right)
    raw: Vec<u8>,
    fl: Vec<u32>,
    lc: usize,
    /// first / next literals after a match, as differences, and their counts
    d0: Vec<u8>,
    f0: Vec<u32>,
    d1: Vec<u8>,
    f1: Vec<u32>,
    c1: usize,
    seqs: Vec<Seq>,
    /// token, run overflow, length overflow and new distance counts
    ft: Vec<u32>,
    fr: Vec<u32>,
    fm: Vec<u32>,
    fd: Vec<u32>,
    cx: usize,
    /// distance of the last match (0 = none yet)
    last: usize,
}

impl Parsed {
    fn new(n: usize) -> Parsed {
        Parsed {
            raw: Vec::new(),
            fl: vec![0; LIT_SYMS * LIT_CTX],
            lc: 0,
            d0: Vec::with_capacity(n / 32),
            f0: vec![0; LIT_SYMS],
            d1: Vec::with_capacity(n / 16),
            f1: vec![0; LIT_SYMS * D1_CTX],
            c1: 0,
            seqs: Vec::with_capacity(n / 16),
            ft: vec![0; TOK_SYMS * TOK_CTX],
            fr: vec![0; OVF_SYMS],
            fm: vec![0; OVF_SYMS],
            fd: vec![0; NEW_SYMS * DIST_CTX],
            cx: 0,
            last: 0,
        }
    }

    /// The literals s[p..e]: their first `DLIT` as differences when they follow a match,
    /// the rest as they are.
    #[inline(always)]
    fn lits(&mut self, s: &[u8], p: usize, e: usize) {
        let mut q = p;
        if self.last != 0 && p < e {
            let k = (e - p).min(DLIT);
            let src = p - self.last;
            let d = s[p].wrapping_sub(s[src]);
            self.d0.push(d);
            self.f0[d as usize] += 1;
            for j in 1..k {
                let d = s[p + j].wrapping_sub(s[src + j]);
                self.d1.push(d);
                self.f1[self.c1 * LIT_SYMS + d as usize] += 1;
                self.c1 = D1_CLASS[d as usize] as usize;
            }
            q = p + k;
        }
        if q < e {
            if self.raw.capacity() == 0 {
                self.raw.reserve(s.len());
            }
            let mut c = self.lc;
            for &b in &s[q..e] {
                self.fl[c * LIT_SYMS + b as usize] += 1;
                c = lit_ctx(b);
            }
            self.lc = c;
            self.raw.extend_from_slice(&s[q..e]);
        }
    }

    /// A sequence: `lit` literals (already given to `lits`), then a match of `len` bytes
    /// at distance `d`, coded as `dist` (see `Seq`).
    #[inline(always)]
    fn seq(&mut self, lit: usize, len: usize, d: usize, dist: u32) {
        let q = Seq { lit: lit as u32, len: (len - MIN_MATCH) as u32, dist };
        let (rb, lb, dc) = ((q.lit as usize).min(15), (q.len as usize).min(15), (q.dist as usize).min(REPS));
        self.ft[self.cx * TOK_SYMS + token(rb, lb, dc)] += 1;
        self.cx = tok_ctx(q.len as usize, dc == REPS, q.lit as usize);
        if rb == 15 {
            self.fr[ovf(q.lit as usize).0] += 1;
        }
        if lb == 15 {
            self.fm[ovf(q.len as usize).0] += 1;
        }
        if dc == REPS {
            self.fd[dist_ctx(q.len as usize) * NEW_SYMS + dist_bucket(q.dist as usize - REPS).0] += 1;
        }
        self.seqs.push(q);
        self.last = d;
    }
}

#[inline(always)]
fn read64(s: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(s[i..i + 8].try_into().unwrap())
}

/// `read32` / `read64` for the parser's hot loop, where the caller guarantees the bytes
/// are in `s` (positions below n - 8).
#[inline(always)]
fn rd32(s: &[u8], i: usize) -> u32 {
    debug_assert!(i + 4 <= s.len());
    // safety: the caller keeps i + 4 <= s.len()
    unsafe { (s.as_ptr().add(i) as *const u32).read_unaligned() }.to_le()
}

#[inline(always)]
fn rd64(s: &[u8], i: usize) -> u64 {
    debug_assert!(i + 8 <= s.len());
    // safety: the caller keeps i + 8 <= s.len()
    unsafe { (s.as_ptr().add(i) as *const u64).read_unaligned() }.to_le()
}

#[inline(always)]
fn extend(s: &[u8], a: usize, b: usize, from: usize) -> usize {
    let mut l = from;
    let n = s.len();
    // a < b: both reads lie below b + l + 8 <= n
    while b + l + 8 <= n {
        let x = rd64(s, a + l) ^ rd64(s, b + l);
        if x != 0 {
            return l + (x.trailing_zeros() / 8) as usize;
        }
        l += 8;
    }
    while b + l < n && s[a + l] == s[b + l] {
        l += 1;
    }
    l
}

/// Match finder knobs (dev overrides NZ_FHB, NZ_FWAYS, NZ_FLONG, NZ_FSKIP, NZ_FINS:
/// insert every k-th position inside matches, NZ_FLAZY=2 + NZ_FL2: a second lazy step
/// for matches shorter than that; ~1% smaller, ~3% slower, so off).
fn knob(name: &str, def: usize) -> usize {
    crate::sys::dev_var(name).and_then(|v| v.parse().ok()).unwrap_or(def)
}

/// Hash table of `ways` most recent positions per 5-byte hash. An entry holds the
/// position in its low `pbits` bits and, above them, check bits from the same hash: most
/// wrong candidates are rejected without loading their bytes (a cache miss in a big block).
struct Finder<const W: usize> {
    t: Vec<u32>,
    bits: u32,
    /// most recent position per 8-byte hash: finds long matches the 5-byte
    /// table has lost to newer positions
    tl: Vec<u32>,
    lbits: u32,
    pmask: u32,
}

impl<const W: usize> Finder<W> {
    /// (slot, check bits) of the 5-byte hash at `i`
    #[inline(always)]
    fn slot(&self, s: &[u8], i: usize) -> (usize, u32) {
        let h = (rd64(s, i) << 24).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> (64 - self.bits)) as usize * W, (h >> (32 - self.bits)) as u32 & !self.pmask)
    }
    #[inline(always)]
    fn lslot(&self, s: &[u8], i: usize) -> (usize, u32) {
        let h = rd64(s, i).wrapping_mul(0x9FB2_1C65_1E98_DF25);
        ((h >> (64 - self.lbits)) as usize, (h >> (32 - self.lbits)) as u32 & !self.pmask)
    }
    /// Starts loading the table slots of position `i`.
    #[inline(always)]
    fn prefetch(&self, s: &[u8], i: usize) {
        #[cfg(target_arch = "x86_64")]
        if i + 8 <= s.len() {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let (h, _) = self.slot(s, i);
            unsafe { _mm_prefetch(self.t.as_ptr().add(h) as *const i8, _MM_HINT_T0) };
            let (hl, _) = self.lslot(s, i);
            unsafe { _mm_prefetch(self.tl.as_ptr().add(hl) as *const i8, _MM_HINT_T0) };
        }
    }
    #[inline(always)]
    fn insert(&mut self, s: &[u8], i: usize) {
        let (hl, ltag) = self.lslot(s, i);
        // safety: lslot is below 2^lbits = tl.len()
        unsafe { *self.tl.get_unchecked_mut(hl) = i as u32 | ltag };
        let (h, tag) = self.slot(s, i);
        self.push(h, i as u32 | tag);
    }
    /// `e` becomes the bucket's newest entry, the oldest drops out.
    #[inline(always)]
    fn push(&mut self, h: usize, e: u32) {
        let b = &mut self.t[h..h + W];
        for w in (1..W).rev() {
            b[w] = b[w - 1];
        }
        b[0] = e;
    }
    /// Longest match for `i` among the bucket's positions (then `i` goes in): (pos, len).
    #[inline(always)]
    fn find(&mut self, s: &[u8], i: usize) -> Option<(usize, usize)> {
        let (h, tag) = self.slot(s, i);
        self.prefetch(s, i + 1);
        let v = rd32(s, i);
        let mut best: Option<(usize, usize)> = None;
        {
            let (hl, ltag) = self.lslot(s, i);
            // safety: lslot is below 2^lbits = tl.len()
            let slot = unsafe { self.tl.get_unchecked_mut(hl) };
            let e = *slot;
            *slot = i as u32 | ltag;
            let c = (e & self.pmask) as usize;
            if (e ^ ltag) & !self.pmask == 0 && c < i && rd64(s, c) == rd64(s, i) {
                best = Some((c, extend(s, c, i, 8)));
            }
        }
        for w in 0..W {
            // safety: slot h is below 2^bits * W = t.len() - W + 1
            let e = unsafe { *self.t.get_unchecked(h + w) };
            let c = (e & self.pmask) as usize;
            if (e ^ tag) & !self.pmask == 0 && c < i && rd32(s, c) == v {
                let l = extend(s, c, i, 4);
                // the longest, but a nearer one wins unless the far one pays for its
                // distance bits
                if best.is_none_or(|b| worth(l, i - c, false) > worth(b.1, i - b.0, false)) {
                    best = Some((c, l));
                }
            }
        }
        self.push(h, i as u32 | tag);
        best
    }
}

/// Rough worth of a match in quarter bytes: length, less its distance's extra bits (a
/// repeated distance costs nothing).
#[inline(always)]
fn worth(len: usize, d: usize, rep: bool) -> i64 {
    4 * len as i64 - if rep { 0 } else { (usize::BITS - d.leading_zeros()) as i64 }
}

/// Parse into literals and sequences: greedy, optionally one step lazy.
fn parse(s: &[u8]) -> Parsed {
    match knob("NZ_FWAYS", 1) {
        2 => parse_w::<2>(s),
        4 => parse_w::<4>(s),
        _ => parse_w::<1>(s),
    }
}

fn parse_w<const W: usize>(s: &[u8]) -> Parsed {
    let n = s.len();
    let mut out = Parsed::new(n);
    let lbits = knob("NZ_FLONG", LONG_BITS as usize) as u32;
    // the tables are reused by the thread's next block: fresh ones would be faulted in
    // page by page on every block
    let (mut t, mut tl) = TABLES.with(|x| std::mem::take(&mut *x.borrow_mut()));
    t.clear();
    t.resize((1 << knob("NZ_FHB", HASH_BITS as usize)) * W, 0);
    tl.clear();
    tl.resize(1 << lbits.max(1), 0);
    let mut f = Finder::<W> {
        t,
        bits: knob("NZ_FHB", HASH_BITS as usize) as u32,
        tl,
        lbits: lbits.max(1),
        // positions take the bits a block needs, check bits the rest
        pmask: match usize::BITS - (n.max(2) - 1).leading_zeros() {
            32.. => u32::MAX,
            b => (1u32 << b) - 1,
        },
    };
    let lazy = knob("NZ_FLAZY", 2) != 0;
    let skip = knob("NZ_FSKIP", 10) as u32;
    let ins = knob("NZ_FINS", 0);
    let lazy2 = knob("NZ_FLAZY", 2) >= 2;
    let l2max = knob("NZ_FL2", 16);
    let mut anchor = 0;
    let mut reps = [1usize; REPS];
    let mut i = 1;
    // a repeat of one of the last two distances first (cheap, and its distance costs
    // nothing), else the hash tables: (start, source, length, is a repeat)
    let probe = |f: &mut Finder<W>, i: usize, reps: [usize; REPS]| -> Option<(usize, usize, usize, bool)> {
        let v = rd32(s, i);
        for r in reps {
            if i >= r && v == rd32(s, i - r) {
                f.insert(s, i);
                return Some((i, i - r, extend(s, i - r, i, 4), true));
            }
        }
        f.find(s, i).map(|(c, l)| (i, c, l, false))
    };
    if n >= 16 {
        let limit = n - 8;
        while i < limit {
            let Some(mut m) = probe(&mut f, i, reps) else {
                // skip faster through data without matches (one more per 2^skip misses)
                i += 1 + ((i - anchor) >> skip);
                continue;
            };
            // one step lazy: a better match at the next position wins over this one
            while lazy && m.2 < 64 && m.0 + 1 < limit {
                match probe(&mut f, m.0 + 1, reps) {
                    Some(m2) if worth(m2.2, m2.0 - m2.1, m2.3) > worth(m.2, m.0 - m.1, m.3) + 4 => m = m2,
                    _ => {
                        if lazy2 && m.2 < l2max && m.0 + 2 < limit {
                            if let Some(m2) = probe(&mut f, m.0 + 2, reps) {
                                if worth(m2.2, m2.0 - m2.1, m2.3) > worth(m.2, m.0 - m.1, m.3) + 8 {
                                    m = m2;
                                    continue;
                                }
                            }
                        }
                        break;
                    }
                }
            }
            let (mut st, mut cs, mut len, _) = m;
            // extend backward into pending literals
            while st > anchor && cs > 0 && s[st - 1] == s[cs - 1] {
                st -= 1;
                cs -= 1;
                len += 1;
            }
            let d = st - cs;
            let code = use_dist(&mut reps, d);
            let dist = if code < REPS { code as u32 } else { (REPS + d) as u32 };
            out.lits(s, anchor, st);
            out.seq(st - anchor, len, d, dist);
            i = st + len;
            anchor = i;
            // positions inside the match: a couple into the table
            if i + 8 <= n {
                if ins > 0 {
                    let mut q = st + 1;
                    while q + 2 < i {
                        f.insert(s, q);
                        q += ins;
                    }
                    f.insert(s, i - 2);
                } else {
                    f.insert(s, i - 2);
                    if len > 8 {
                        f.insert(s, st + len / 2);
                    }
                }
            }
        }
    }
    out.lits(s, anchor, n);
    TABLES.with(|x| *x.borrow_mut() = (f.t, f.tl));
    out
}

thread_local!(static TABLES: std::cell::RefCell<(Vec<u32>, Vec<u32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) });

/// The first literals after a match are coded as their difference from the byte at the
/// match's distance (data that matched often differs in a counter or a field, and only
/// slightly): the first one (never 0) and the next DLIT - 1 each with a table of their own.
const DLIT: usize = 8;

/// Tables of the later delta literals (`d1`): picked by the class of the one before in
/// the stream (0, +-1, small, large), since equal stretches come in runs.
const D1_CTX: usize = 4;
const D1_CLASS: [u8; 256] = {
    let mut t = [3u8; 256];
    t[0] = 0;
    t[1] = 1;
    t[255] = 1;
    let mut i = 2;
    while i < 16 {
        t[i] = 2;
        t[256 - i] = 2;
        i += 1;
    }
    t
};

/// The later delta literals, Huffman-coded with a table per context (`D1_CTX`): (code
/// lengths of each table, bits).
fn huff_d1(v: &[u8], f: &[u32]) -> (Vec<Vec<u8>>, Vec<u8>) {
    let l: Vec<Vec<u8>> = f.chunks(LIT_SYMS).map(code_lengths).collect();
    let cc: Vec<u32> = l.iter().flat_map(|l| codes(l).into_iter().zip(l.iter()).map(|(c, &n)| c as u32 | (n as u32) << 16)).collect();
    let mut w = BitW::new(v.len() * MAX_BITS as usize + 64);
    let mut c = 0usize;
    for q in v.chunks(4) {
        for &b in q {
            let e = cc[c * LIT_SYMS + b as usize];
            w.add((e & 0xFFFF) as u64, e >> 16);
            c = D1_CLASS[b as usize] as usize;
        }
        w.flush();
    }
    (l, w.finish())
}

/// Decodes `huff_d1`'s stream of `n` symbols (`t`: the context tables one after another).
fn huff_decode_d1(mut br: BitR, t: &[u16], n: usize) -> Result<Vec<u8>, String> {
    let mut out = crate::pool::zeroed(n);
    let mask = (1u64 << MAX_BITS) - 1;
    let mut bad = false;
    let mut c = 0usize;
    let mut k = 0;
    const { assert!(4 * MAX_BITS <= 56) };
    while k + 4 <= n {
        let w = br.peek();
        let mut sh = 0u32;
        for q in 0..4 {
            let e = t[c << MAX_BITS | ((w >> sh) & mask) as usize];
            let l = (e & 15) as u32;
            bad |= l == 0;
            let b = (e >> 4) as u8;
            out[k + q] = b;
            c = D1_CLASS[b as usize] as usize;
            sh += l;
        }
        br.pos += sh as usize;
        k += 4;
    }
    while k < n {
        let b = sym(&mut br, &t[c << MAX_BITS..(c + 1) << MAX_BITS]).map_err(|_| "corrupt LZ block".to_string())? as u8;
        out[k] = b;
        c = D1_CLASS[b as usize] as usize;
        k += 1;
    }
    if bad || br.overrun() {
        return Err("corrupt LZ block".into());
    }
    Ok(out)
}

/// One Huffman-coded byte stream (with its code lengths).
fn huff_bytes(v: &[u8], f: &[u32]) -> (Vec<u8>, Vec<u8>) {
    let l = code_lengths(f);
    let c = codes(&l);
    let mut w = BitW::new(v.len() * MAX_BITS as usize + 64);
    for q in v.chunks(4) {
        for &b in q {
            w.add(c[b as usize] as u64, l[b as usize] as u32);
        }
        w.flush();
    }
    (l, w.finish())
}

/// Parse for data that looks random (packed, encrypted): only long repeats are worth
/// anything there, such as the same zip entry in two archives. Positions whose
/// byte is below 8 are anchors: content-defined, so both copies of a repeat pick the
/// same ones. Only anchors go into the table and are looked up.
fn parse_sparse(s: &[u8]) -> Parsed {
    const TBITS: u32 = 16;
    let n = s.len();
    let mut out = Parsed::new(0);
    let mut anchor = 0;
    if n >= 16 {
        // entry: position + 1 (0 = empty) in the low bits, check bits from the hash above
        // them: most wrong candidates are rejected without reading the block
        let pbits = usize::BITS - n.leading_zeros();
        let pmask = if pbits >= 32 { u32::MAX } else { (1u32 << pbits) - 1 };
        // reused by the thread's next block (a fresh one is faulted in page by page)
        let mut t = SPARSE.with(|x| std::mem::take(&mut *x.borrow_mut()));
        t.clear();
        t.resize(1 << TBITS, 0);
        let mut reps = [1usize; REPS];
        let limit = n - 8;
        // pass 1: the anchor positions = bytes below 8 (about 1 in 32 of random data),
        // 16 bytes per step
        let mut anchors: Vec<u32> = Vec::with_capacity((n >> 5) + (n >> 7));
        let hash = |i: usize| -> u64 { read64(s, i).wrapping_mul(0x9E37_79B9_7F4A_7C15) };
        let mut q = 0;
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            // safety: SSE2 is part of x86_64; each load reads q..q + 16 <= limit < n
            unsafe {
                let hi = _mm_set1_epi8(0xF8u8 as i8);
                let zero = _mm_setzero_si128();
                while q + 16 <= limit {
                    let v = _mm_loadu_si128(s.as_ptr().add(q) as *const __m128i);
                    let mut m = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(v, hi), zero)) as u32;
                    while m != 0 {
                        anchors.push((q + m.trailing_zeros() as usize) as u32);
                        m &= m - 1;
                    }
                    q += 16;
                }
            }
        }
        for i in q..limit {
            if s[i] < 8 {
                anchors.push(i as u32);
            }
        }
        // pass 2: look them up, the table slots of the anchors ahead prefetched
        const AHEAD: usize = 8;
        let mut i = 0;
        for k in 0..anchors.len() {
            #[cfg(target_arch = "x86_64")]
            if let Some(&a) = anchors.get(k + AHEAD) {
                let h = hash(a as usize);
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                unsafe { _mm_prefetch(t.as_ptr().add((h >> (64 - TBITS)) as usize) as *const i8, _MM_HINT_T0) };
            }
            let p = anchors[k] as usize;
            // anchors inside a match are skipped (as the one-pass scan did)
            if p < i {
                continue;
            }
            let h = hash(p);
            let slot = (h >> (64 - TBITS)) as usize;
            let tag = (h >> 24) as u32 & !pmask;
            let e = t[slot];
            t[slot] = (p + 1) as u32 | tag;
            let c = (e & pmask) as usize;
            if c == 0 || (e ^ tag) & !pmask != 0 || read64(s, c - 1) != read64(s, p) {
                continue;
            }
            let (mut st, mut cs) = (p, c - 1);
            let mut len = extend(s, cs, st, 8);
            while st > anchor && cs > 0 && s[st - 1] == s[cs - 1] {
                st -= 1;
                cs -= 1;
                len += 1;
            }
            let d = st - cs;
            let code = use_dist(&mut reps, d);
            let dist = if code < REPS { code as u32 } else { (REPS + d) as u32 };
            out.lits(s, anchor, st);
            out.seq(st - anchor, len, d, dist);
            i = st + len;
            anchor = i;
        }
        SPARSE.with(|x| *x.borrow_mut() = t);
    }
    out.lits(s, anchor, n);
    out
}

thread_local!(static SPARSE: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) });

/// For data that looks random: long repeats only (see `parse_sparse`), None if there
/// are none.
pub fn compress_sparse(s: &[u8]) -> Option<Vec<u8>> {
    let p = parse_sparse(s);
    if p.seqs.is_empty() {
        return None;
    }
    Some(code(p, true))
}

pub fn compress(s: &[u8]) -> Vec<u8> {
    code(parse(s), false)
}

/// Codes a parse; `packed`: the literals stay raw (known to be random).
fn code(p: Parsed, packed: bool) -> Vec<u8> {
    let Parsed { raw: mut lits, mut fl, d0, f0, d1, f1, seqs, ft, fr, fm, fd, .. } = p;
    let ((l0, b0), (l1, b1)) = (huff_bytes(&d0, &f0), huff_d1(&d1, &f1));
    // literal stream j codes the j-th quarter of the literals, each byte with the table
    // its previous literal picks (none at a quarter's start: the counts ran on over it)
    let qb = quarters(lits.len());
    for j in 1..4 {
        let q = qb[j];
        if q > 0 && q < lits.len() && q != qb[j - 1] {
            let b = lits[q] as usize;
            fl[lit_ctx(lits[q - 1]) * LIT_SYMS + b] -= 1;
            fl[b] += 1;
        }
    }
    let lt: Vec<Vec<u8>> = ft.chunks(TOK_SYMS).map(|f| code_lengths_max(f, TOK_BITS)).collect();
    let ct: Vec<Vec<u16>> = lt.iter().map(|l| codes(l)).collect();
    let (lr, lm) = (code_lengths(&fr), code_lengths(&fm));
    let (cr, cm) = (codes(&lr), codes(&lm));
    let ld: Vec<Vec<u8>> = fd.chunks(NEW_SYMS).map(code_lengths).collect();
    let cd: Vec<Vec<u16>> = ld.iter().map(|l| codes(l)).collect();
    let ll: Vec<Vec<u8>> = fl.chunks(LIT_SYMS).map(code_lengths).collect();
    // literals that Huffman would shrink by under 0.5% (packed data) stay raw: copying
    // them decodes much faster
    let huff_bits: u64 = fl.iter().zip(ll.iter().flatten()).map(|(&f, &l)| f as u64 * l as u64).sum();
    let raw = packed || huff_bits * 200 >= lits.len() as u64 * 8 * 199;
    let n_lits = lits.len();
    let lit_bits: Vec<Vec<u8>> = if raw {
        vec![std::mem::take(&mut lits), Vec::new(), Vec::new(), Vec::new()]
    } else {
        // one table entry per (context, byte): code | length << 16
        let cc: Vec<u32> = ll.iter().flat_map(|l| codes(l).into_iter().zip(l.iter()).map(|(c, &n)| c as u32 | (n as u32) << 16)).collect();
        let max = (lits.len() / 4 + 2) * MAX_BITS as usize;
        let mut w = [BitW::new(max), BitW::new(max), BitW::new(max), BitW::new(max)];
        let mut c = [0usize; 4];
        // the four streams side by side over the length they share, then the tails
        // (four codes of at most MAX_BITS go in per store)
        const { assert!(4 * MAX_BITS <= 56) };
        let m = (0..4).map(|j| qb[j + 1] - qb[j]).min().unwrap_or(0) / 4 * 4;
        for i in (0..m).step_by(4) {
            for j in 0..4 {
                for &b in &lits[qb[j] + i..qb[j] + i + 4] {
                    let e = cc[c[j] * LIT_SYMS + b as usize];
                    w[j].add((e & 0xFFFF) as u64, e >> 16);
                    c[j] = lit_ctx(b);
                }
                w[j].flush();
            }
        }
        for j in 0..4 {
            for &b in &lits[qb[j] + m..qb[j + 1]] {
                let e = cc[c[j] * LIT_SYMS + b as usize];
                w[j].put((e & 0xFFFF) as u64, e >> 16);
                c[j] = lit_ctx(b);
            }
        }
        w.into_iter().map(|w| w.finish()).collect()
    };
    let ll = if raw { vec![vec![0u8; LIT_SYMS]; LIT_CTX] } else { ll };
    // per sequence at most 4 codes and 31 + 31 + 23 extra bits
    let mut w = BitW::new(seqs.len() * (4 * MAX_BITS as usize + 85) + 64);
    // flat tables, one entry per symbol: code | length << 16
    let flat = |c: &[u16], l: &[u8]| -> Vec<u32> { c.iter().zip(l).map(|(&c, &l)| c as u32 | (l as u32) << 16).collect() };
    let tt: Vec<u32> = ct.iter().zip(&lt).flat_map(|(c, l)| flat(c, l)).collect();
    let (rt, mt) = (flat(&cr, &lr), flat(&cm, &lm));
    let dt: Vec<u32> = cd.iter().zip(&ld).flat_map(|(c, l)| flat(c, l)).collect();
    // a code and its extra bits in one put
    #[inline(always)]
    fn part(e: u32, k: u32, x: u64) -> (u64, u32) {
        let l = e >> 16;
        ((e & 0xFFFF) as u64 | x << l, l + k)
    }
    let mut cx = 0;
    for q in &seqs {
        let (lit, len) = (q.lit as usize, q.len as usize);
        let (rb, lb) = (lit.min(15), len.min(15));
        let dc = (q.dist as usize).min(REPS);
        let e = tt[cx * TOK_SYMS + token(rb, lb, dc)];
        cx = tok_ctx(len, dc == REPS, lit);
        if rb < 15 && lb < 15 {
            // the common case: the token and the distance in one store (unless a huge
            // block's distance needs more extra bits than fit)
            w.add((e & 0xFFFF) as u64, e >> 16);
            if dc == REPS {
                let (c, k, x) = dist_bucket(q.dist as usize - REPS);
                let (v, n) = part(dt[dist_ctx(len) * NEW_SYMS + c], k, x);
                if w.n + n > 63 {
                    w.flush();
                }
                w.add(v, n);
            }
            w.flush();
            continue;
        }
        w.put((e & 0xFFFF) as u64, e >> 16);
        if rb == 15 {
            let (c, k, x) = ovf(lit);
            let (v, n) = part(rt[c], k, x);
            w.put(v, n);
        }
        if lb == 15 {
            let (c, k, x) = ovf(len);
            let (v, n) = part(mt[c], k, x);
            w.put(v, n);
        }
        if dc == REPS {
            let (c, k, x) = dist_bucket(q.dist as usize - REPS);
            let (v, n) = part(dt[dist_ctx(len) * NEW_SYMS + c], k, x);
            w.put(v, n);
        }
    }
    let seq_bits = w.finish();
    let mut out = Vec::with_capacity(lit_bits.iter().map(|b| b.len()).sum::<usize>() + b0.len() + b1.len() + seq_bits.len() + 512);
    write_varint(&mut out, seqs.len() as u64);
    write_varint(&mut out, n_lits as u64);
    write_varint(&mut out, d0.len() as u64);
    write_varint(&mut out, d1.len() as u64);
    out.push(raw as u8);
    for b in lit_bits.iter().chain([&b0, &b1]) {
        write_varint(&mut out, b.len() as u64);
    }
    for l in ll.iter().chain([&l0]).chain(&l1).chain(&lt).chain([&lr, &lm]).chain(&ld) {
        put_lengths(&mut out, l);
    }
    for b in lit_bits.iter().chain([&b0, &b1]) {
        out.extend_from_slice(b);
    }
    out.extend_from_slice(&seq_bits);
    out
}

// ---------------------------------------------------------------- decoder

/// One Huffman-coded byte stream of `n` symbols.
fn huff_decode(mut br: BitR, t: &[u16], n: usize) -> Result<Vec<u8>, String> {
    let mut out = crate::pool::zeroed(n);
    let mask = (1u64 << MAX_BITS) - 1;
    let mut bad = false;
    let mut k = 0;
    // four codes per 56-bit read
    const { assert!(4 * MAX_BITS <= 56) };
    while k + 4 <= n {
        let w = br.peek();
        let mut sh = 0u32;
        for q in 0..4 {
            let e = t[((w >> sh) & mask) as usize];
            let l = (e & 15) as u32;
            bad |= l == 0;
            out[k + q] = (e >> 4) as u8;
            sh += l;
        }
        br.pos += sh as usize;
        k += 4;
    }
    while k < n {
        out[k] = sym(&mut br, t).map_err(|_| "corrupt LZ block".to_string())? as u8;
        k += 1;
    }
    if bad || br.overrun() {
        return Err("corrupt LZ block".into());
    }
    Ok(out)
}

pub fn decompress(src: &[u8], n: usize) -> Result<Vec<u8>, String> {
    let e = || "corrupt LZ block".to_string();
    let mut r = src;
    let n_seq = read_varint(&mut r).map_err(|_| e())? as usize;
    let n_lit = read_varint(&mut r).map_err(|_| e())? as usize;
    let n_d0 = read_varint(&mut r).map_err(|_| e())? as usize;
    let n_d1 = read_varint(&mut r).map_err(|_| e())? as usize;
    let raw = match r.first() {
        Some(&b) if b <= 1 => b == 1,
        _ => return Err(e()),
    };
    r = &r[1..];
    let mut lit_bytes = [0usize; 6];
    for b in lit_bytes.iter_mut() {
        *b = read_varint(&mut r).map_err(|_| e())? as usize;
    }
    if n_lit > n || n_d0 > n || n_d1 > n || n_lit + n_d0 + n_d1 > n || n_seq > n / MIN_MATCH + 1 {
        return Err(e());
    }
    let mut i = 0;
    // all literal tables in one: table c at c << MAX_BITS
    let mut tl = Vec::with_capacity(LIT_CTX << MAX_BITS);
    for _ in 0..LIT_CTX {
        tl.extend_from_slice(&table(&get_lengths(r, &mut i, LIT_SYMS)?)?);
    }
    let l0 = get_lengths(r, &mut i, LIT_SYMS)?;
    let mut t1 = Vec::with_capacity(D1_CTX << MAX_BITS);
    for _ in 0..D1_CTX {
        t1.extend_from_slice(&table(&get_lengths(r, &mut i, LIT_SYMS)?)?);
    }
    let mut tt = Vec::with_capacity(TOK_CTX);
    for _ in 0..TOK_CTX {
        tt.push(table_max(&get_lengths(r, &mut i, TOK_SYMS)?, TOK_BITS)?);
    }
    let lr = get_lengths(r, &mut i, OVF_SYMS)?;
    let lm = get_lengths(r, &mut i, OVF_SYMS)?;
    let mut td = Vec::with_capacity(DIST_CTX);
    for _ in 0..DIST_CTX {
        td.push(table(&get_lengths(r, &mut i, NEW_SYMS)?)?);
    }
    let (tr, tm) = (table(&lr)?, table(&lm)?);
    let mut brs: Vec<BitR> = Vec::with_capacity(6);
    for &b in &lit_bytes {
        brs.push(BitR { b: r.get(i..i.checked_add(b).ok_or_else(e)?).ok_or_else(e)?, pos: 0 });
        i += b;
    }
    let (b1, b0) = (brs.pop().unwrap(), brs.pop().unwrap());
    let d0 = huff_decode(b0, &table(&l0)?, n_d0)?;
    // 8 spare bytes: the decoder reads d1 eight bytes at a time
    let mut d1 = huff_decode_d1(b1, &t1, n_d1)?;
    d1.resize(n_d1 + 8, 0);
    let seq_src = &r[i..];
    // literals first, all at once: four independent streams side by side (stream j
    // holds the j-th quarter), two codes per 64-bit read, each code's table picked by
    // the literal before it
    // raw literals are copied straight from the input (no middle buffer: on incompressible
    // blocks that copy and its zero fill were most of the memory traffic)
    let mut lits = if raw { Vec::new() } else { crate::pool::zeroed(n_lit + 32) };
    let mask = (1u64 << MAX_BITS) - 1;
    let mut bad = false;
    let qb = quarters(n_lit);
    if raw {
        if brs[0].b.len() != n_lit || brs[1..].iter().any(|b| !b.b.is_empty()) {
            return Err(e());
        }
    } else {
        let m = (0..4).map(|j| qb[j + 1] - qb[j]).min().unwrap_or(0);
        let mut c = [0usize; 4];
        let mut i = 0;
        while i + 2 <= m {
            for j in 0..4 {
                let br = &mut brs[j];
                let w = br.peek();
                let e1 = tl[c[j] << MAX_BITS | (w & mask) as usize];
                let l1 = (e1 & 15) as u32;
                let e2 = tl[((e1 >> (4 + LIT_SHIFT)) as usize & (LIT_CTX - 1)) << MAX_BITS | ((w >> l1) & mask) as usize];
                let l2 = (e2 & 15) as u32;
                bad |= l1 == 0 || l2 == 0;
                lits[qb[j] + i] = (e1 >> 4) as u8;
                lits[qb[j] + i + 1] = (e2 >> 4) as u8;
                c[j] = (e2 >> (4 + LIT_SHIFT)) as usize & (LIT_CTX - 1);
                br.pos += (l1 + l2) as usize;
            }
            i += 2;
        }
        for j in 0..4 {
            for k in qb[j] + i..qb[j + 1] {
                let b = sym(&mut brs[j], &tl[c[j] << MAX_BITS..(c[j] + 1) << MAX_BITS]).map_err(|_| e())? as u8;
                lits[k] = b;
                c[j] = lit_ctx(b);
            }
        }
    }
    if bad || brs.iter().any(|b| b.overrun()) {
        return Err(e());
    }
    // sequences: copies run 16 bytes at a time into slack past the end (written over
    // later, never read before that)
    let cap = n + 32;
    let mut out: Vec<u8> = crate::pool::take(cap);
    let lsrc: &[u8] = if raw { brs[0].b } else { &lits };
    // literal runs ending at least 16 bytes before this are copied 16 bytes at a time
    let wild = lsrc.len().saturating_sub(16);
    let o = out.as_mut_ptr();
    let mut ol = 0usize;
    let mut br = BitR { b: seq_src, pos: 0 };
    let mut lp = 0usize;
    let (mut p0, mut p1) = (0usize, 0usize);
    // distance of the last match (0: none yet): the first literals after it are differences
    let mut last = 0usize;
    let mut reps = [1usize; REPS];
    let mut cx = 0;
    for _ in 0..n_seq {
        let t = sym(&mut br, &tt[cx]).map_err(|_| e())?;
        let (rt, lt, dc) = (t / (16 * (REPS + 1)), t / (REPS + 1) % 16, t % (REPS + 1));
        let lit = if rt < 15 {
            rt
        } else {
            let (base, k) = unovf(sym(&mut br, &tr).map_err(|_| e())?);
            base + br.bits(k) as usize
        };
        let len = MIN_MATCH
            + if lt < 15 {
                lt
            } else {
                let (base, k) = unovf(sym(&mut br, &tm).map_err(|_| e())?);
                base + br.bits(k) as usize
            };
        let d = if dc < REPS {
            reps[..=dc].rotate_right(1);
            reps[0]
        } else {
            let (base, k) = dist_base(sym(&mut br, &td[dist_ctx(len - MIN_MATCH)]).map_err(|_| e())?);
            let d = base | br.bits(k) as usize;
            reps.rotate_right(1);
            reps[0] = d;
            d
        };
        let k = if last == 0 { 0 } else { lit.min(DLIT) };
        if lit - k > n_lit - lp || lit + len > n - ol || d == 0 || d > ol + lit || (k > 0 && (p0 >= n_d0 || k - 1 > n_d1 - p1)) {
            return Err(e());
        }
        // safety: lp + lit - k <= n_lit (wild copies only end before lsrc.len()), ol + lit + len <= n (out
        // has 32 spare bytes), p0 < n_d0 and p1 + k - 1 <= n_d1 when k > 0 (d1 has 8 spare
        // bytes), last <= ol (a match ended at ol), and copies only read bytes already written
        unsafe {
            if k > 0 {
                let dst = o.add(ol);
                if last >= 8 {
                    // eight byte-wise sums at once (bytes past k are written over below)
                    let dv = *d0.get_unchecked(p0) as u64 | ((d1.as_ptr().add(p1) as *const u64).read_unaligned() << 8);
                    let pv = (dst.sub(last) as *const u64).read_unaligned();
                    const H: u64 = 0x8080_8080_8080_8080;
                    (dst as *mut u64).write_unaligned(((dv & !H) + (pv & !H)) ^ ((dv ^ pv) & H));
                } else {
                    *dst = (*d0.get_unchecked(p0)).wrapping_add(*dst.sub(last));
                    for j in 1..k {
                        *dst.add(j) = (*d1.get_unchecked(p1 + j - 1)).wrapping_add(*dst.add(j).sub(last));
                    }
                }
                p0 += 1;
                p1 += k - 1;
                ol += k;
            }
            let lit = lit - k;
            let src = lsrc.as_ptr().add(lp);
            let dst = o.add(ol);
            if lp + lit <= wild {
                let mut j = 0;
                while j < lit {
                    (dst.add(j) as *mut u128).write_unaligned((src.add(j) as *const u128).read_unaligned());
                    j += 16;
                }
            } else {
                std::ptr::copy_nonoverlapping(src, dst, lit);
            }
            ol += lit;
            lp += lit;
            let dst = o.add(ol);
            let from = dst.sub(d);
            if d >= 16 {
                let mut j = 0;
                while j < len {
                    (dst.add(j) as *mut u128).write_unaligned((from.add(j) as *const u128).read_unaligned());
                    j += 16;
                }
            } else if d == 1 {
                std::ptr::write_bytes(dst, *from, len);
            } else {
                for j in 0..len {
                    *dst.add(j) = *from.add(j);
                }
            }
            ol += len;
        }
        last = d;
        cx = tok_ctx(len - MIN_MATCH, dc == REPS, lit);
    }
    // the last literal run: its first ones are differences too when it follows a match
    let k = if last == 0 { 0 } else { (n - ol).min(DLIT) };
    let rest = n_lit - lp;
    if br.overrun() || ol + k + rest != n || p0 + (k > 0) as usize != n_d0 || p1 + k.saturating_sub(1) != n_d1 {
        return Err(e());
    }
    unsafe {
        // safety: checked above (p0 < n_d0 and p1 + k - 1 = n_d1 when k > 0, last <= ol)
        for j in 0..k {
            let v = if j == 0 { d0[p0] } else { d1[p1 + j - 1] };
            *o.add(ol) = v.wrapping_add(*o.add(ol - last));
            ol += 1;
        }
        std::ptr::copy_nonoverlapping(lsrc.as_ptr().add(lp), o.add(ol), rest);
        // every byte of 0..n was written above
        out.set_len(n);
    }
    let _ = cap;
    crate::pool::give(lits);
    crate::pool::give(d0);
    crate::pool::give(d1);
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn roundtrip() {
        let mut v: Vec<u8> = Vec::new();
        for i in 0..100_000u32 {
            v.extend_from_slice(format!("line {} of text {}\n", i % 977, i % 13).as_bytes());
        }
        let mut x = 1u64;
        let noise: Vec<u8> = (0..300_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        for d in [&v[..], b"", b"a", b"abcdabcdabcdabcdabcdabcd", &[0u8; 100_000][..], &noise[..]] {
            let c = super::compress(d);
            assert_eq!(super::decompress(&c, d.len()).unwrap(), d);
        }
        assert!(super::compress(&v).len() < v.len() / 4);
    }

    #[test]
    fn lengths_roundtrip() {
        let mut x = 7u64;
        for n in [1usize, 2, 17, 18, 19, 256, 1024, 5000] {
            for density in [0u64, 1, 3, 8] {
                let len: Vec<u8> = (0..n)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        if x % 8 < density { (x >> 8) as u8 % 14 } else { 0 }
                    })
                    .collect();
                let mut b = vec![0xAA];
                super::put_lengths(&mut b, &len);
                b.push(0x55);
                let mut i = 1;
                assert_eq!(super::get_lengths(&b, &mut i, n).unwrap(), len);
                assert_eq!(b[i], 0x55);
            }
        }
    }

    #[test]
    fn limited_lengths_fit() {
        let mut x = 7u64;
        for n in [2usize, 3, 17, 300, 1024] {
            let mut f: Vec<u32> = (0..n).map(|_| { x = x.wrapping_mul(6364136223846793005).wrapping_add(1); ((x >> 33) % 100_000) as u32 + 1 }).collect();
            f[0] = 1 << 30; // skewed: plain Huffman goes past the limit
            for max in [11u32, 12, 13] {
                let l = super::code_lengths_max(&f, max);
                let kraft: u64 = l.iter().map(|&b| (1u64 << max) >> b).sum();
                assert!(l.iter().all(|&b| b >= 1 && b as u32 <= max) && kraft <= 1u64 << max, "n {n} max {max}");
            }
        }
    }

    #[test]
    fn dist_slots_invert() {
        for d in (1..100_000).chain([1 << 22, (1 << 23) - 1, 1 << 30]) {
            let (c, k, x) = super::dist_bucket(d);
            assert!(c < super::NEW_SYMS);
            let (b, k2) = super::dist_base(c);
            assert_eq!((k, b | x as usize), (k2, d));
        }
    }

    #[test]
    fn ovf_invert() {
        for v in (15..100_000).chain([1 << 22, (1 << 23) - 1, 1 << 26, u32::MAX as usize]) {
            let (c, k, x) = super::ovf(v);
            assert!(c < super::OVF_SYMS);
            let (b, k2) = super::unovf(c);
            assert_eq!((k, b + x as usize), (k2, v));
        }
    }
}
