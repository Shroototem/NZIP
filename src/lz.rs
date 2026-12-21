//! LZ77 with inline 2-state rANS literals and adaptively coded sequences, one independent
//! stream per block.
//!
//! Matching tries the recent distances first, then a 5-byte and an 8-byte hash table, with
//! two steps of lazy matching and a window as large as the block. Literals are coded in
//! segments with automatic mode selection (raw, clustered Order-1, delta + clustered Order-1,
//! or pos4) via 2-state interleaved 11-bit rANS (`rans.rs`); each match is a sequence
//! (literal run, repeat index or new distance, match length) coded bit by bit with adaptive
//! probabilities (`seqc.rs`).
//!
//! Decoding is bounds-checked, so corrupt input can only produce an error, never UB.
//!
//! block: n_seq:varint filter:u8 lit_len:varint lit_stream[lit_len] seq_stream
//! The literals left after the last sequence end the block.

use crate::container::{read_varint, write_varint};
use crate::seqc::{MIN_MATCH, REPS, Seq};

const HASH_BITS: u32 = 17;
/// Bits of the 8-byte (long match) hash table.
const LONG_BITS: u32 = 17;

const _: () = assert!(REPS == 4);

/// Recent distances after a match at `d`: a repeat moves to the front, a new one pushes
/// the oldest out. Returns the distance's code (repeat index, or REPS for a new one).
#[inline(always)]
fn use_dist(reps: &mut [usize; REPS], d: usize) -> usize {
    if d == reps[0] {
        0
    } else if d == reps[1] {
        reps[1] = reps[0];
        reps[0] = d;
        1
    } else if d == reps[2] {
        reps[2] = reps[1];
        reps[1] = reps[0];
        reps[0] = d;
        2
    } else if d == reps[3] {
        reps[3] = reps[2];
        reps[2] = reps[1];
        reps[1] = reps[0];
        reps[0] = d;
        3
    } else {
        reps[3] = reps[2];
        reps[2] = reps[1];
        reps[1] = reps[0];
        reps[0] = d;
        REPS
    }
}

// ---------------------------------------------------------------- encoder

#[inline(always)]
fn read64(s: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(s[i..i + 8].try_into().unwrap())
}

use crate::codec::{rd32, rd64};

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
    crate::sys::dev_num(name, def)
}

/// Match score calibrated for Order-1 rANS literals (~5.5 bits/lit):
/// `6 * len - (7 if rep else 10 + log2(d))`.
/// Positive scores indicate profitable matches; non-positive scores (e.g. 4-byte match at
/// d >= 16 KB, 5-byte match at d >= 1 MB) are rejected so they neither expand output nor
/// pollute `reps`. Caller guarantees `d >= 1`.
#[inline(always)]
fn worth(len: usize, d: usize, rep: bool) -> i64 {
    let base = 6 * len as i64;
    if rep {
        base - 7
    } else {
        // safety: match distance `d` is always >= 1
        let nz = unsafe { std::num::NonZeroUsize::new_unchecked(d) };
        base - 10 - (usize::BITS - nz.leading_zeros()) as i64
    }
}

/// Content-defined 8-byte hash (XOR constant prevents zero runs from clumping at hash 0).
#[inline(always)]
fn h8(q: u64) -> u64 {
    (q ^ 0x517C_C1B7_2722_0A95).wrapping_mul(0x9FB2_1C65_1E98_DF25)
}

/// Compact 16-byte match result (`Option<Match>` also 16 bytes -> returns in 2 registers!).
#[derive(Clone, Copy)]
struct Match {
    st: u32,
    cs: u32,
    /// `(len << 1) | (rep as u32)` — always nonzero since `len >= MIN_MATCH`.
    len_rep: std::num::NonZeroU32,
    sc: i32,
}

impl Match {
    #[inline(always)]
    fn new(st: usize, cs: usize, len: usize, rep: bool, sc: i64) -> Match {
        // safety: every valid match has len >= MIN_MATCH >= 3, so (len << 1) != 0
        let len_rep = unsafe { std::num::NonZeroU32::new_unchecked(((len as u32) << 1) | (rep as u32)) };
        Match { st: st as u32, cs: cs as u32, len_rep, sc: sc as i32 }
    }
    #[inline(always)]
    fn len(self) -> usize {
        (self.len_rep.get() >> 1) as usize
    }
}

/// Hash table of the `W` most recent positions per 4-byte hash (check bits split between
/// that hash and the 5th byte, so far matches can ask for 5 equal bytes), plus a 1-way
/// 8-byte hash table (`tl`) for long matches and, with `HAS_HIST`, a read-only table of the
/// history (`th`).
///
/// `prefetch(s, i)` keeps the hashes it computed, for the `find(s, i)` that mostly follows.
struct Finder<const W: usize, const HAS_HIST: bool> {
    t: Vec<u32>,
    bits: u32,
    /// most recent position per 8-byte hash: finds long matches the short table lost
    tl: Vec<u32>,
    lbits: u32,
    pmask: u32,
    tag4_mask: u32,
    tag5_mask: u32,
    #[cfg(target_arch = "x86_64")]
    vmask4: std::arch::x86_64::__m128i,
    #[cfg(target_arch = "x86_64")]
    vmask5: std::arch::x86_64::__m128i,
    /// the history's positions by 8-byte hash, read only (only allocated when HAS_HIST)
    th: Vec<u32>,
    hbits: u32,
    /// cached hashes computed during `prefetch(s, pf_i)`
    pf_i: usize,
    pf_q: u64,
    pf_h: usize,
    pf_tag: u32,
    pf_lh: u64,
    pf_hl: usize,
    pf_ltag: u32,
    pf_hh: usize,
    pf_htag: u32,
}

impl<const W: usize, const HAS_HIST: bool> Finder<W, HAS_HIST> {
    /// (slot, check bits) of the 4-byte hash of `q = rd64(s, i)`, the 5th byte in the top ones
    #[inline(always)]
    fn slot_q(&self, q: u64) -> (usize, u32) {
        let h = (q << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let slot = (h >> (64 - self.bits)) as usize * W;
        let t4 = (h >> (32 - self.bits)) as u32 & self.tag4_mask;
        let b4 = ((q >> 32) & 0xFF) as u32;
        let t5 = b4.wrapping_mul(0x9E37_79B1) & (!self.pmask & 0xF800_0000);
        (slot, t4 | t5)
    }
    #[inline(always)]
    fn lslot_h(&self, lh: u64) -> (usize, u32) {
        ((lh >> (64 - self.lbits)) as usize, (lh >> (32 - self.lbits)) as u32 & self.tag5_mask)
    }
    #[inline(always)]
    fn hslot_cd(&self, lh: u64) -> (usize, u32) {
        let mix = lh ^ (lh >> 29);
        ((mix >> (64 - self.hbits)) as usize, (mix >> (32 - self.hbits)) as u32 & self.tag5_mask)
    }
    /// Starts loading the table slots of position `i` and caches its computed hashes.
    #[inline(always)]
    fn prefetch(&mut self, s: &[u8], i: usize) {
        if i + 8 <= s.len() {
            let q = rd64(s, i);
            let (h, tag) = self.slot_q(q);
            let lh = h8(q);
            let (hl, ltag) = self.lslot_h(lh);
            self.pf_i = i;
            self.pf_q = q;
            self.pf_h = h;
            self.pf_tag = tag;
            self.pf_lh = lh;
            self.pf_hl = hl;
            self.pf_ltag = ltag;
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                _mm_prefetch(self.t.as_ptr().add(h) as *const i8, _MM_HINT_T0);
                _mm_prefetch(self.tl.as_ptr().add(hl) as *const i8, _MM_HINT_T0);
            }
            if HAS_HIST && in_hist(lh) {
                let (hh, htag) = self.hslot_cd(lh);
                self.pf_hh = hh;
                self.pf_htag = htag;
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                    _mm_prefetch(self.th.as_ptr().add(hh) as *const i8, _MM_HINT_T0);
                }
            }
        }
    }
    #[inline(always)]
    fn insert(&mut self, s: &[u8], i: usize) {
        let q = rd64(s, i);
        let lh = h8(q);
        let (hl, ltag) = self.lslot_h(lh);
        // safety: hl < 2^lbits = tl.len()
        unsafe { *self.tl.get_unchecked_mut(hl) = i as u32 | ltag };
        let (h, tag) = self.slot_q(q);
        self.push(h, i as u32 | tag);
    }
    #[inline(always)]
    fn prefetch_insert(&self, s: &[u8], j: usize) {
        #[cfg(target_arch = "x86_64")]
        if j + 8 <= s.len() {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let q = rd64(s, j);
            let (h, _) = self.slot_q(q);
            let (hl, _) = self.lslot_h(h8(q));
            unsafe {
                _mm_prefetch(self.t.as_ptr().add(h) as *const i8, _MM_HINT_T0);
                _mm_prefetch(self.tl.as_ptr().add(hl) as *const i8, _MM_HINT_T0);
            }
        }
    }
    /// `e` becomes the bucket's newest entry, the oldest drops out.
    #[inline(always)]
    fn push(&mut self, h: usize, e: u32) {
        // safety: h + W <= t.len()
        unsafe {
            let p = self.t.as_mut_ptr().add(h);
            if W == 1 {
                *p = e;
            } else if W == 4 {
                #[cfg(target_arch = "x86_64")]
                {
                    use std::arch::x86_64::*;
                    let v = _mm_loadu_si128(p as *const __m128i);
                    let nv = _mm_or_si128(_mm_slli_si128(v, 4), _mm_cvtsi32_si128(e as i32));
                    _mm_storeu_si128(p as *mut __m128i, nv);
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    *p.add(3) = *p.add(2);
                    *p.add(2) = *p.add(1);
                    *p.add(1) = *p;
                    *p = e;
                }
            } else {
                for w in (1..W).rev() {
                    *p.add(w) = *p.add(w - 1);
                }
                *p = e;
            }
        }
    }
    /// Checks one hash-table candidate `e` against `i` with exact `best_sc` pruning:
    /// - rejects on tag BEFORE computing `c`/`d` or touching `s[c]`
    /// - when `best_sc >= 13`, demands `tag5_mask` + `min_l >= 5` bytes for ALL distances
    /// - extracts length `4..=7` directly from `rd64(s, c) ^ q` without calling `extend()`!
    #[inline(always)]
    fn check_cand(&self, s: &[u8], i: usize, q: u64, tag: u32, e: u32, best: &mut Option<(usize, usize)>, best_sc: &mut i64, check_tail: bool, force5: bool) {
        let sc_now = *best_sc;
        let need5 = force5 || sc_now >= 13;
        let fast_mask = if need5 { self.tag5_mask } else { self.tag4_mask };
        if (e ^ tag) & fast_mask != 0 {
            return;
        }
        let c = (e & self.pmask) as usize;
        if c >= i {
            return;
        }
        let d = i - c;
        if !need5 && d >= 16384 && (e ^ tag) & self.tag5_mask != 0 {
            return;
        }
        if check_tail {
            if let Some((bc, bl)) = *best {
                if c <= bc && i + bl < s.len() && unsafe { *s.get_unchecked(c + bl) != *s.get_unchecked(i + bl) } {
                    return;
                }
            }
        }
        let min_l = if sc_now >= 13 {
            ((sc_now + 17) / 6) as usize
        } else if force5 || d >= 16384 {
            5
        } else {
            4
        };
        if min_l > 8 {
            if i + min_l > s.len() || unsafe { *s.get_unchecked(c + min_l - 1) != *s.get_unchecked(i + min_l - 1) } {
                return;
            }
        }
        let x = rd64(s, c) ^ q;
        let l = if x != 0 {
            let l = (x.trailing_zeros() >> 3) as usize;
            if l < min_l {
                return;
            }
            l
        } else {
            extend(s, c, i, 8)
        };
        let sc = worth(l, d, false);
        if sc > sc_now {
            *best = Some((c, l));
            *best_sc = sc;
        }
    }
    /// Best match for `i` among the hash tables with score strictly `> init_sc` (then `i` goes in).
    #[inline(always)]
    fn find(&mut self, s: &[u8], i: usize, init_sc: i64) -> Option<(usize, usize, i64)> {
        let (q, h, tag, lh, hl, ltag, hh, htag) = if i == self.pf_i {
            (self.pf_q, self.pf_h, self.pf_tag, self.pf_lh, self.pf_hl, self.pf_ltag, self.pf_hh, self.pf_htag)
        } else {
            let q = rd64(s, i);
            let (h, tag) = self.slot_q(q);
            let lh = h8(q);
            let (hl, ltag) = self.lslot_h(lh);
            let (hh, htag) = if HAS_HIST && in_hist(lh) { self.hslot_cd(lh) } else { (0, 0) };
            (q, h, tag, lh, hl, ltag, hh, htag)
        };
        self.prefetch(s, i + 1);
        let new_e = i as u32 | tag;
        let mut best: Option<(usize, usize)> = None;
        let mut best_sc = init_sc;
        let mut tl_long = false;
        {
            // safety: hl < 2^lbits = tl.len()
            let slot = unsafe { self.tl.get_unchecked_mut(hl) };
            let e = *slot;
            *slot = i as u32 | ltag;
            if (e ^ ltag) & self.tag5_mask == 0 {
                let c = (e & self.pmask) as usize;
                if c < i && rd64(s, c) == q {
                    let l = extend(s, c, i, 8);
                    let sc = worth(l, i - c, false);
                    if sc > best_sc {
                        best = Some((c, l));
                        best_sc = sc;
                    }
                    if l >= 24 {
                        tl_long = true;
                    }
                }
            }
        }
        // Fast packed load+store + parallel SIMD tag filtering for 4-way buckets
        if W == 4 {
            // safety: h + 4 <= t.len()
            let p = unsafe { self.t.as_mut_ptr().add(h) };
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::*;
                let vec = _mm_loadu_si128(p as *const __m128i);
                let nv = _mm_or_si128(_mm_slli_si128(vec, 4), _mm_cvtsi32_si128(new_e as i32));
                _mm_storeu_si128(p as *mut __m128i, nv);
                if !tl_long {
                    let vtag = _mm_set1_epi32(tag as i32);
                    // Ways 0..1 allow 4-byte near hits (`vmask4`); ways 2..3 (older entries)
                    // demand 5-byte `tag5_mask`, cutting false-positive `s[c]` misses by ~95%!
                    let vmask = if best_sc >= 13 { self.vmask5 } else { self.vmask4 };
                    let eq = _mm_cmpeq_epi32(_mm_and_si128(_mm_xor_si128(vec, vtag), vmask), _mm_setzero_si128());
                    let mut hm = _mm_movemask_ps(_mm_castsi128_ps(eq)) as u32;
                    if hm != 0 {
                        let lanes: [u32; 4] = std::mem::transmute(vec);
                        let mut checked = false;
                        while hm != 0 {
                            let w = hm.trailing_zeros() as usize;
                            hm &= hm - 1;
                            self.check_cand(s, i, q, tag, *lanes.get_unchecked(w), &mut best, &mut best_sc, checked, w >= 2);
                            checked = true;
                            if best.is_some_and(|b| b.1 >= 24) {
                                break;
                            }
                        }
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                if !tl_long {
                    for w in 0..4 {
                        let e = unsafe { *p.add(w) };
                        self.check_cand(s, i, q, tag, e, &mut best, &mut best_sc, w > 0, w >= 2);
                        if best.is_some_and(|b| b.1 >= 24) {
                            break;
                        }
                    }
                }
                self.push(h, new_e);
            }
        } else {
            if !tl_long {
                for w in 0..W {
                    // safety: h + W <= t.len()
                    let e = unsafe { *self.t.get_unchecked(h + w) };
                    self.check_cand(s, i, q, tag, e, &mut best, &mut best_sc, w > 0, w >= 2);
                    if best.is_some_and(|b| b.1 >= 24) {
                        break;
                    }
                }
            }
            self.push(h, new_e);
        }
        // History table probe (only compiled when HAS_HIST is true, skipped if match >= 16 already found)
        if HAS_HIST && in_hist(lh) && !tl_long && best.is_none_or(|b| b.1 < 16) {
            // safety: hh < 2^hbits = th.len()
            let e = unsafe { *self.th.get_unchecked(hh) };
            if e != 0 && (e ^ htag) & self.tag5_mask == 0 {
                let c = (e & self.pmask) as usize;
                if rd64(s, c) == q {
                    let l = extend(s, c, i, 8);
                    let sc = worth(l, i - c, false);
                    if sc > best_sc {
                        best = Some((c, l));
                        best_sc = sc;
                    }
                }
            }
        }
        best.map(|(c, l)| (c, l, best_sc))
    }

    /// Probes recent distances, history-repeat `rr`, and hash tables for a match strictly
    /// beating `min_sc` (for lazy steps, `min_sc > 0` prunes hopeless candidates early).
    #[inline(always)]
    fn probe(&mut self, s: &[u8], i: usize, reps: &[usize; REPS], rr: usize, min_sc: i64) -> Option<Match> {
        let v = rd32(s, i);
        let mut best: Option<Match> = None;
        let mut best_sc = min_sc;
        let rep_mask = if min_sc >= 11 { 0xFFFF_FFFFu32 } else { 0x00FF_FFFFu32 };

        let r0 = reps[0];
        let r1 = reps[1];
        let r2 = reps[2];
        let r3 = reps[3];
        let x0 = v ^ rd32(s, i - r0);
        let x1 = v ^ rd32(s, i - r1);
        let x2 = v ^ rd32(s, i - r2);
        let x3 = v ^ rd32(s, i - r3);
        if ((x0 & rep_mask) == 0) | ((x1 & rep_mask) == 0) | ((x2 & rep_mask) == 0) | ((x3 & rep_mask) == 0) {
            if (x0 & rep_mask) == 0 {
                let l = if x0 == 0 { extend(s, i - r0, i, 4) } else { 3 };
                if l >= 16 {
                    self.insert(s, i);
                    let sc = worth(l, r0, true);
                    return if sc > min_sc { Some(Match::new(i, i - r0, l, true, sc)) } else { None };
                }
                let sc = worth(l, r0, true);
                if sc > best_sc {
                    best = Some(Match::new(i, i - r0, l, true, sc));
                    best_sc = sc;
                }
            }
            for (r, x) in [(r1, x1), (r2, x2), (r3, x3)] {
                if (x & rep_mask) == 0 {
                    let l = if x == 0 { extend(s, i - r, i, 4) } else { 3 };
                    let raw_sc = worth(l, r, true);
                    let cmp_sc = raw_sc - 1;
                    if cmp_sc > best_sc || (best.is_none() && raw_sc > min_sc) {
                        best = Some(Match::new(i, i - r, l, true, raw_sc));
                        best_sc = cmp_sc.max(min_sc);
                        if l >= 16 {
                            self.insert(s, i);
                            return best;
                        }
                    }
                }
            }
        }
        if HAS_HIST && rr != 0 && v == rd32(s, i - rr) {
            let l = extend(s, i - rr, i, 4);
            let sc = worth(l, rr, false);
            if sc > best_sc {
                best = Some(Match::new(i, i - rr, l, false, sc));
                best_sc = sc;
            }
            if l >= 32 {
                self.insert(s, i);
                return best;
            }
        }
        if let Some((c, l, sc)) = self.find(s, i, best_sc) {
            best = Some(Match::new(i, c, l, false, sc));
        }
        best
    }
}

/// Match finder settings: hash table bits, how short a match gets a second lazy look,
/// how fast misses skip ahead, and interior match insert stride/cap.
#[derive(Clone, Copy)]
struct Effort {
    hb: u32,
    l2: usize,
    skip: u32,
    ins: usize,
    ins_cap: usize,
}

/// Whether a position with 8-byte hash `lh` belongs in the history table: one in 8, picked
/// by its bytes, so the same bytes are picked in the history and in the block.
#[inline(always)]
fn in_hist(lh: u64) -> bool {
    (lh >> 32) & 7 == 0
}

const FAST: Effort = Effort { hb: HASH_BITS, l2: 10, skip: 10, ins: 2, ins_cap: 12 };
/// For cores that would idle otherwise (waiting on the disk): 4 candidates per hash, a
/// bigger table, a longer second lazy look, and bounded interior inserts.
const STRONG: Effort = Effort { hb: 17, l2: 64, skip: 14, ins: 2, ins_cap: 24 };

/// Parse into sequences: greedy, optionally two steps lazy.
fn parse(s: &[u8], strong: bool) -> Vec<Seq> {
    parse_from(s, 0, strong)
}

/// `parse` of s[start..]: the bytes before `start` are history its matches may copy from.
fn parse_from(s: &[u8], start: usize, strong: bool) -> Vec<Seq> {
    match (strong, start > 0) {
        (false, false) => parse_w::<1, false>(s, start, FAST),
        (false, true) => parse_w::<1, true>(s, start, FAST),
        (true, false) => parse_w::<4, false>(s, start, STRONG),
        (true, true) => parse_w::<4, true>(s, start, STRONG),
    }
}

fn parse_w<const W: usize, const HAS_HIST: bool>(s: &[u8], start: usize, e: Effort) -> Vec<Seq> {
    let n = s.len();
    let mut seqs: Vec<Seq> = Vec::with_capacity((n - start) / 16);
    let hb = knob("NZ_FHB", e.hb as usize) as u32;
    let lbits = knob("NZ_FLONG", LONG_BITS as usize) as u32;
    // the tables are reused by the thread's next block: fresh ones would be faulted in
    // page by page on every block
    let (mut t, mut tl, mut th) = TABLES.with(|x| std::mem::take(&mut *x.borrow_mut()));
    t.clear();
    t.resize((1 << hb) * W, 0);
    tl.clear();
    tl.resize(1 << lbits.max(1), 0);
    let hbits = knob("NZ_HTB", if start > (4 << 20) { 19 } else { 18 }) as u32;
    th.clear();
    if HAS_HIST {
        th.resize(1 << hbits, 0);
    }
    let pmask = match usize::BITS - (n.max(2) - 1).leading_zeros() {
        32.. => u32::MAX,
        b => (1u32 << b) - 1,
    };
    let tag5_mask = !pmask;
    let tag4_mask = tag5_mask & 0x07FF_FFFF;
    let mut f = Finder::<W, HAS_HIST> {
        t,
        bits: hb,
        tl,
        lbits: lbits.max(1),
        th,
        hbits,
        pmask,
        tag4_mask,
        tag5_mask,
        #[cfg(target_arch = "x86_64")]
        vmask4: unsafe { std::arch::x86_64::_mm_setr_epi32(tag4_mask as i32, tag4_mask as i32, tag5_mask as i32, tag5_mask as i32) },
        #[cfg(target_arch = "x86_64")]
        vmask5: unsafe { std::arch::x86_64::_mm_set1_epi32(tag5_mask as i32) },
        pf_i: usize::MAX,
        pf_q: 0,
        pf_h: 0,
        pf_tag: 0,
        pf_lh: 0,
        pf_hl: 0,
        pf_ltag: 0,
        pf_hh: 0,
        pf_htag: 0,
    };
    let skip = knob("NZ_FSKIP", e.skip as usize) as u32;
    let ins = knob("NZ_FINS", e.ins);
    let ins_cap = knob("NZ_FINSCAP", e.ins_cap);
    let l1max = knob("NZ_FL1", 64);
    let l2max = knob("NZ_FL2", e.l2);
    let mut anchor = start;
    let mut reps = [1usize; REPS];
    let mut i = start.max(1);
    // the history's positions go in by content (`in_hist`)
    if HAS_HIST {
        let hend = start.min(n);
        let hbits_l = f.hbits;
        let tag5_l = f.tag5_mask;
        let th = &mut f.th;
        let mut ring = [(usize::MAX, 0u32); 8];
        let mut rpos = 0usize;
        let mut push_th = |lh: u64, pos: usize| {
            let mix = lh ^ (lh >> 29);
            let hh = (mix >> (64 - hbits_l)) as usize;
            let htag = (mix >> (32 - hbits_l)) as u32 & tag5_l;
            let val = pos as u32 | htag;
            let (oh, ov) = ring[rpos];
            if oh != usize::MAX {
                // safety: oh < 2^hbits = th.len()
                unsafe { *th.get_unchecked_mut(oh) = ov };
            }
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                _mm_prefetch(th.as_ptr().add(hh) as *const i8, _MM_HINT_T0);
            }
            ring[rpos] = (hh, val);
            rpos = (rpos + 1) & 7;
        };
        let mut q = 1usize;
        while q + 12 <= hend {
            let lh0 = h8(rd64(s, q));
            let lh1 = h8(rd64(s, q + 1));
            let lh2 = h8(rd64(s, q + 2));
            let lh3 = h8(rd64(s, q + 3));
            if in_hist(lh0) {
                push_th(lh0, q);
            }
            if in_hist(lh1) {
                push_th(lh1, q + 1);
            }
            if in_hist(lh2) {
                push_th(lh2, q + 2);
            }
            if in_hist(lh3) {
                push_th(lh3, q + 3);
            }
            q += 4;
        }
        while q + 8 <= hend {
            let lh = h8(rd64(s, q));
            if in_hist(lh) {
                push_th(lh, q);
            }
            q += 1;
        }
        for k in 0..8 {
            let (oh, ov) = ring[(rpos + k) & 7];
            if oh != usize::MAX {
                // safety: oh < 2^hbits = th.len()
                unsafe { *th.get_unchecked_mut(oh) = ov };
            }
        }
    }
    // Last distance into the history: tried where references resume after a few bytes that differ
    let mut rr = 0usize;

    if n >= 16 {
        let limit = n - 8;
        while i < limit {
            let Some(mut m) = f.probe(s, i, &reps, rr, 0) else {
                // skip faster through data without matches (one more per 2^skip misses)
                i += 1 + ((i - anchor) >> skip);
                continue;
            };
            let mut last_ins = i;
            // one/two-step lazy matching: a better match at +1 (or +2) wins over this one
            while m.len() < l1max && (m.st as usize) + 1 < limit {
                let m_st = m.st as usize;
                let m_sc = m.sc as i64;
                last_ins = m_st + 1;
                if let Some(m2) = f.probe(s, m_st + 1, &reps, rr, m_sc + 5) {
                    m = m2;
                    continue;
                }
                if m.len() < l2max && m_st + 2 < limit {
                    last_ins = m_st + 2;
                    if let Some(m2) = f.probe(s, m_st + 2, &reps, rr, m_sc + 10) {
                        m = m2;
                        continue;
                    }
                }
                break;
            }
            let mut st = m.st as usize;
            let mut cs = m.cs as usize;
            let mut len = m.len();
            // extend backward into pending literals
            while st > anchor && cs > 0 && s[st - 1] == s[cs - 1] {
                st -= 1;
                cs -= 1;
                len += 1;
            }
            let d = st - cs;
            if HAS_HIST && cs < start {
                rr = d;
            }
            let code = use_dist(&mut reps, d);
            let dist = if code < REPS { code as u32 } else { (REPS + d) as u32 };
            seqs.push(Seq { lit: (st - anchor) as u32, len: len as u32, dist });
            i = st + len;
            anchor = i;
            // positions inside the match into the hash tables (skipping positions already inserted during lazy!)
            if i + 8 <= n {
                if ins > 0 {
                    let end_q = if ins_cap > 0 { (st + ins_cap).min(i - 2) } else { i - 2 };
                    let mut q = (last_ins + 1).max(st + 1);
                    while q < end_q {
                        if q + ins < end_q {
                            f.prefetch_insert(s, q + ins);
                        }
                        f.insert(s, q);
                        q += ins;
                    }
                    if i - 2 > last_ins {
                        f.insert(s, i - 2);
                    }
                } else {
                    if i - 2 > last_ins {
                        f.insert(s, i - 2);
                    }
                    let mid = st + len / 2;
                    if len > 8 && mid > last_ins && mid != i - 2 {
                        f.insert(s, mid);
                    }
                }
            }
        }
    }
    TABLES.with(|x| *x.borrow_mut() = (f.t, f.tl, f.th));
    seqs
}

thread_local!(static TABLES: std::cell::RefCell<(Vec<u32>, Vec<u32>, Vec<u32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) });

/// Parse for data that looks random (packed, encrypted): only long repeats are worth
/// anything there, such as the same zip entry in two archives. Positions whose
/// byte is below 8 are anchors: content-defined, so both copies of a repeat pick the
/// same ones. Only anchors go into the table and are looked up. The bytes before `start` are
/// history: found, not parsed.
fn parse_sparse(s: &[u8], start: usize) -> Vec<Seq> {
    let tbits = if start > 0 { 18 } else { 16u32 };
    let n = s.len();
    let mut seqs: Vec<Seq> = Vec::new();
    let mut anchor = start;
    if n >= 16 {
        // entry: position + 1 (0 = empty) in the low bits, check bits from the hash above
        // them: most wrong candidates are rejected without reading the block
        let pbits = usize::BITS - n.leading_zeros();
        let pmask = if pbits >= 32 { u32::MAX } else { (1u32 << pbits) - 1 };
        // reused by the thread's next block (a fresh one is faulted in page by page)
        let mut t = SPARSE.with(|x| std::mem::take(&mut *x.borrow_mut()));
        t.clear();
        t.resize(1 << tbits, 0);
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
        let mut i = start;
        for k in 0..anchors.len() {
            #[cfg(target_arch = "x86_64")]
            if let Some(&a) = anchors.get(k + AHEAD) {
                let h = hash(a as usize);
                use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                unsafe { _mm_prefetch(t.as_ptr().add((h >> (64 - tbits)) as usize) as *const i8, _MM_HINT_T0) };
            }
            let p = anchors[k] as usize;
            // anchors inside a match are skipped (as the one-pass scan did)
            if p < i && p >= start {
                continue;
            }
            let h = hash(p);
            let slot = (h >> (64 - tbits)) as usize;
            let tag = (h >> 24) as u32 & !pmask;
            if p < start {
                t[slot] = (p + 1) as u32 | tag;
                continue;
            }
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
            seqs.push(Seq { lit: (st - anchor) as u32, len: len as u32, dist });
            i = st + len;
            anchor = i;
        }
        SPARSE.with(|x| *x.borrow_mut() = t);
    }
    seqs
}

thread_local!(static SPARSE: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) });

/// For data that looks random: long repeats only (see `parse_sparse`), None if there
/// are none. `start`: as in `compress_from_filtered`.
pub fn compress_sparse(s: &[u8], start: usize) -> Option<Vec<u8>> {
    let seqs = parse_sparse(s, start);
    if seqs.is_empty() {
        return None;
    }
    Some(code(s, start, &seqs, true, crate::filter::FILTER_NONE))
}

thread_local!(static FILTER_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) });

fn compress_inner(s: &[u8], strong: bool) -> Vec<u8> {
    let flt = crate::filter::detect_filter(s);
    if flt != crate::filter::FILTER_NONE {
        return FILTER_BUF.with(|fb| {
            let mut buf = fb.borrow_mut();
            buf.clear();
            buf.extend_from_slice(s);
            crate::filter::encode(flt, &mut buf);
            let seqs = parse(&buf, strong);
            code(&buf, 0, &seqs, false, flt)
        });
    }
    let seqs = parse(s, strong);
    code(s, 0, &seqs, false, crate::filter::FILTER_NONE)
}

pub fn compress(s: &[u8]) -> Vec<u8> {
    compress_inner(s, false)
}

/// `compress` of s[start..], whose matches may also copy from the history s[..start]
/// (`decompress_with` takes the same history back).
#[cfg(test)]
pub fn compress_from(s: &[u8], start: usize, strong: bool) -> Vec<u8> {
    compress_from_filtered(s, start, strong, crate::filter::FILTER_NONE)
}

/// `compress_from` when `s[start..]` has already had filter `filter` applied in-place.
pub fn compress_from_filtered(s: &[u8], start: usize, strong: bool, filter: u8) -> Vec<u8> {
    let seqs = parse_from(s, start, strong);
    code(s, start, &seqs, false, filter)
}

/// `compress`, with the slower, stronger match finder.
pub fn compress_strong(s: &[u8]) -> Vec<u8> {
    compress_inner(s, true)
}

/// Codes a parse; `packed`: the literals stay raw (known to be random).
fn code(s: &[u8], start: usize, seqs: &[Seq], packed: bool, filter: u8) -> Vec<u8> {
    let lit_stream = crate::rans::encode_lits(s, start, seqs, packed);
    let seq_stream = crate::seqc::encode(seqs);
    let mut out = Vec::with_capacity(lit_stream.len() + seq_stream.len() + 32);
    write_varint(&mut out, seqs.len() as u64);
    out.push(filter);
    write_varint(&mut out, lit_stream.len() as u64);
    out.extend_from_slice(&lit_stream);
    out.extend_from_slice(&seq_stream);
    out
}

// ---------------------------------------------------------------- decoder

pub fn decompress(src: &[u8], n: usize) -> Result<Vec<u8>, String> {
    decompress_with(src, &[], n)
}

/// `decompress` of a block packed by `compress_from` with history `hist`.
pub fn decompress_with(src: &[u8], hist: &[u8], n: usize) -> Result<Vec<u8>, String> {
    let e = || "corrupt LZ block".to_string();
    let base = hist.len();
    let mut r = src;
    let n_seq = read_varint(&mut r).map_err(|_| e())? as usize;
    let (&filter, rest) = r.split_first().ok_or_else(e)?;
    r = rest;
    if filter > crate::filter::FILTER_ARM64 {
        return Err(e());
    }
    let lit_len = read_varint(&mut r).map_err(|_| e())? as usize;
    if n_seq > n / MIN_MATCH + 1 || lit_len > r.len() {
        return Err(e());
    }
    let (lit_src, seq_src) = r.split_at(lit_len);
    let mut lit_dec = crate::rans::LitDec::new(lit_src)?;
    let mut br = crate::seqc::Dec::new(seq_src, n_seq);

    let cap = n + 32;
    let mut out: Vec<u8> = crate::pool::take(cap);
    let o = out.as_mut_ptr();
    let mut ol = 0usize;
    let mut last = 0usize;
    let mut reps = [1usize; REPS];

    for _ in 0..n_seq {
        let sq = br.seq(ol).ok_or_else(e)?;
        let lit = sq.lit as usize;
        let len = sq.len as usize;
        let dc = sq.dist as usize;
        let d = if dc < REPS {
            if dc == 0 {
                reps[0]
            } else if dc == 1 {
                let v = reps[1];
                reps[1] = reps[0];
                reps[0] = v;
                v
            } else if dc == 2 {
                let v = reps[2];
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = v;
                v
            } else {
                let v = reps[3];
                reps[3] = reps[2];
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = v;
                v
            }
        } else {
            let nd = dc - REPS;
            reps[3] = reps[2];
            reps[2] = reps[1];
            reps[1] = reps[0];
            reps[0] = nd;
            nd
        };
        if lit > n - ol || len > n - ol - lit || d == 0 || d > base + ol + lit {
            return Err(e());
        }
        // safety: ol + lit + len <= n (out has 32 spare bytes), last <= base + ol,
        // d <= base + ol + lit, and copies only read bytes in hist or already written to out
        unsafe {
            if lit > 0 {
                lit_dec.decode_run(o, ol, lit, last, hist)?;
                ol += lit;
            }
            let dst = o.add(ol);
            if d <= ol {
                let from = dst.sub(d);
                if d >= 16 {
                    (dst as *mut u128).write_unaligned((from as *const u128).read_unaligned());
                    if len > 16 {
                        let mut j = 16;
                        while j < len {
                            (dst.add(j) as *mut u128).write_unaligned((from.add(j) as *const u128).read_unaligned());
                            j += 16;
                        }
                    }
                } else if d >= 8 {
                    let mut j = 0;
                    while j < len {
                        (dst.add(j) as *mut u64).write_unaligned((from.add(j) as *const u64).read_unaligned());
                        j += 8;
                    }
                } else if d == 1 {
                    std::ptr::write_bytes(dst, *from, len);
                } else {
                    for j in 0..len {
                        *dst.add(j) = *from.add(j);
                    }
                }
            } else {
                // match starts in `hist` at `base - (d - ol)`
                let in_hist = d - ol;
                let hpos = base - in_hist;
                let take_h = len.min(in_hist);
                std::ptr::copy_nonoverlapping(hist.as_ptr().add(hpos), dst, take_h);
                if len > take_h {
                    // crosses from the end of `hist` into the start of `out`
                    let rem = len - take_h;
                    let dst2 = dst.add(take_h);
                    for j in 0..rem {
                        *dst2.add(j) = *o.add(j);
                    }
                }
            }
            ol += len;
        }
        last = d;
    }
    if ol < n {
        // safety: ol < n, out has 32 spare bytes, last <= base + ol
        unsafe { lit_dec.decode_run(o, ol, n - ol, last, hist)? };
    }
    if br.overrun() {
        return Err(e());
    }
    lit_dec.finish()?;
    // safety: every byte of 0..n was written above
    unsafe { out.set_len(n) };
    if filter != crate::filter::FILTER_NONE {
        crate::filter::decode(filter, &mut out);
    }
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
        // Structured 4-byte records (triggers POS4 / DELTA modes)
        let mut rec4: Vec<u8> = Vec::with_capacity(400_000);
        for i in 0..100_000u32 {
            rec4.extend_from_slice(&(i.wrapping_mul(3) ^ (i >> 7)).to_le_bytes());
        }
        // Multi-segment mixed block (> 512 KB literals to exercise segment boundaries)
        let mut multi: Vec<u8> = Vec::with_capacity(900_000);
        multi.extend_from_slice(&noise[..300_000]);
        multi.extend_from_slice(&rec4[..300_000]);
        multi.extend_from_slice(&v[..300_000]);

        for d in [&v[..], b"", b"a", b"abcdabcdabcdabcdabcdabcd", &[0u8; 100_000][..], &noise[..], &rec4[..], &multi[..]] {
            let c = super::compress(d);
            assert_eq!(super::decompress(&c, d.len()).unwrap(), d);
        }
        assert!(super::compress(&v).len() < v.len() / 4);
    }

    #[test]
    fn roundtrip_with_history() {
        // Test ref-block compression/decompression where matches AND deltas cross history boundary
        let mut hist = Vec::with_capacity(64_000);
        for i in 0..4000u32 {
            hist.extend_from_slice(format!("record-{:04}: alpha beta gamma\n", i % 500).as_bytes());
        }
        let mut body = hist.clone();
        // Mutate every 17th byte to force short literal runs with delta literals reading `hist`
        for k in (0..body.len()).step_by(17) {
            body[k] = body[k].wrapping_add(1);
        }
        let mut full = Vec::with_capacity(hist.len() + body.len());
        full.extend_from_slice(&hist);
        full.extend_from_slice(&body);
        let strong = super::compress_from(&full, hist.len(), true);
        assert_eq!(super::decompress_with(&strong, &hist, body.len()).unwrap(), body);
        let c = super::compress_from(&full, hist.len(), false);
        let back = super::decompress_with(&c, &hist, body.len()).unwrap();
        assert_eq!(back, body);
        assert!(c.len() < body.len() / 3);
    }

    /// Random data that repeats parts of its history: only the parts it repeats cost nothing.
    #[test]
    fn sparse_with_history() {
        let mut x = 88172645463325252u64;
        let mut rnd = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                })
                .collect()
        };
        let hist = rnd(300_000);
        let mut body = rnd(5_000);
        body.extend_from_slice(&hist[100_000..180_000]);
        body.extend(rnd(3_000));
        body.extend_from_slice(&hist[20_000..60_000]);
        let mut full = hist.clone();
        full.extend_from_slice(&body);
        let c = super::compress_sparse(&full, hist.len()).unwrap();
        assert!(c.len() < 12_000, "{}", c.len());
        assert_eq!(super::decompress_with(&c, &hist, body.len()).unwrap(), body);
    }

    #[test]
    fn corrupt_inputs_rejected() {
        let mut v: Vec<u8> = Vec::new();
        for i in 0..5000u32 {
            v.extend_from_slice(format!("entry {} payload\n", i).as_bytes());
        }
        let c = super::compress(&v);
        // Truncated streams must error cleanly without panic
        for cut in [0, 1, 2, 5, c.len() / 2, c.len() - 1] {
            assert!(super::decompress(&c[..cut], v.len()).is_err());
        }
        // Corrupted payload must fail cleanly
        let mut bad = c.clone();
        bad[c.len() / 2] ^= 0xFF;
        let _ = super::decompress(&bad, v.len()); // may error or produce wrong bytes (CRC catches that in container)
    }
}
