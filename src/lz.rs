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
            return l + (x.trailing_zeros() >> 3) as usize;
        }
        l += 8;
    }
    while b + l < n && s[a + l] == s[b + l] {
        l += 1;
    }
    l
}

/// 32-byte AVX2 match extender (checks 8 bytes first for short matches, then 32 bytes/iter).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1")]
#[inline]
unsafe fn extend_avx2(s: &[u8], a: usize, b: usize, from: usize) -> usize {
    use std::arch::x86_64::*;
    let mut l = from;
    let n = s.len();
    if b + l + 8 <= n {
        let x = rd64(s, a + l) ^ rd64(s, b + l);
        if x != 0 {
            return l + (x.trailing_zeros() >> 3) as usize;
        }
        l += 8;
    }
    let ptr = s.as_ptr();
    unsafe {
        while b + l + 32 <= n {
            let va = _mm256_loadu_si256(ptr.add(a + l) as *const __m256i);
            let vb = _mm256_loadu_si256(ptr.add(b + l) as *const __m256i);
            let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) as u32;
            if m != u32::MAX {
                return l + (!m).trailing_zeros() as usize;
            }
            l += 32;
        }
    }
    while b + l + 8 <= n {
        let x = rd64(s, a + l) ^ rd64(s, b + l);
        if x != 0 {
            return l + (x.trailing_zeros() >> 3) as usize;
        }
        l += 8;
    }
    while b + l < n && unsafe { *ptr.add(a + l) == *ptr.add(b + l) } {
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
struct Finder<const W: usize, const HAS_HIST: bool, const AVX2: bool> {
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

impl<const W: usize, const HAS_HIST: bool, const AVX2: bool> Finder<W, HAS_HIST, AVX2> {
    #[inline(always)]
    fn ext(s: &[u8], a: usize, b: usize, from: usize) -> usize {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            // safety: AVX2=true is only instantiated inside `parse_w_avx2` (`avx2,bmi1,bmi2`)
            return unsafe { extend_avx2(s, a, b, from) };
        }
        extend(s, a, b, from)
    }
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
            Self::ext(s, c, i, 8)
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
                    let l = Self::ext(s, c, i, 8);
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
        } else if W == 1 {
            // safety: h < t.len()
            let slot = unsafe { self.t.get_unchecked_mut(h) };
            let e = *slot;
            *slot = new_e;
            if !tl_long {
                self.check_cand(s, i, q, tag, e, &mut best, &mut best_sc, false, false);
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
                    let l = Self::ext(s, c, i, 8);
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
                let l = if x0 == 0 { Self::ext(s, i - r0, i, 4) } else { 3 };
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
                    let l = if x == 0 { Self::ext(s, i - r, i, 4) } else { 3 };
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
            let l = Self::ext(s, i - rr, i, 4);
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
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("bmi2")
    {
        return unsafe { parse_w_avx2::<W, HAS_HIST>(s, start, e) };
    }
    parse_w_body::<W, HAS_HIST, false>(s, start, e)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn parse_w_avx2<const W: usize, const HAS_HIST: bool>(s: &[u8], start: usize, e: Effort) -> Vec<Seq> {
    parse_w_body::<W, HAS_HIST, true>(s, start, e)
}

#[inline(always)]
fn parse_w_body<const W: usize, const HAS_HIST: bool, const AVX2: bool>(s: &[u8], start: usize, e: Effort) -> Vec<Seq> {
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
    let mut f = Finder::<W, HAS_HIST, AVX2> {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_sparse_anchors_avx2(s: &[u8], limit: usize, anchors: &mut Vec<u32>) -> usize {
    use std::arch::x86_64::*;
    let mut q = 0usize;
    unsafe {
        let hi = _mm256_set1_epi8(0xF8u8 as i8);
        let zero = _mm256_setzero_si256();
        let ptr = s.as_ptr();
        while q + 32 <= limit {
            let v = _mm256_loadu_si256(ptr.add(q) as *const __m256i);
            let mut m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(v, hi), zero)) as u32;
            while m != 0 {
                anchors.push((q + m.trailing_zeros() as usize) as u32);
                m &= m - 1;
            }
            q += 32;
        }
    }
    q
}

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
        let (mut t, mut anchors) = SPARSE.with(|x| std::mem::take(&mut *x.borrow_mut()));
        t.clear();
        t.resize(1 << tbits, 0);
        anchors.clear();
        let need_an = (n >> 5) + (n >> 7);
        if anchors.capacity() < need_an {
            anchors.reserve(need_an - anchors.capacity());
        }
        let mut reps = [1usize; REPS];
        let limit = n - 8;
        // pass 1: the anchor positions = bytes below 8 (about 1 in 32 of random data),
        // 32 bytes per step with AVX2 (16 bytes with SSE2 fallback)
        let hash = |i: usize| -> u64 { read64(s, i).wrapping_mul(0x9E37_79B9_7F4A_7C15) };
        let mut q = 0usize;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                q = unsafe { scan_sparse_anchors_avx2(s, limit, &mut anchors) };
            }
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
        SPARSE.with(|x| *x.borrow_mut() = (t, anchors));
    }
    seqs
}

thread_local!(static SPARSE: std::cell::RefCell<(Vec<u32>, Vec<u32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) });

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

thread_local! {
    static CODE_SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<u8>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Codes a parse; `packed`: the literals stay raw (known to be random).
fn code(s: &[u8], start: usize, seqs: &[Seq], packed: bool, filter: u8) -> Vec<u8> {
    CODE_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (lit_stream, seq_stream) = &mut *guard;
        crate::rans::encode_lits_into(s, start, seqs, packed, lit_stream);
        crate::seqc::encode_into(seqs, seq_stream);
        let mut out = crate::pool::take(lit_stream.len() + seq_stream.len() + 32);
        write_varint(&mut out, seqs.len() as u64);
        out.push(filter);
        write_varint(&mut out, lit_stream.len() as u64);
        out.extend_from_slice(lit_stream);
        out.extend_from_slice(seq_stream);
        out
    })
}

// ---------------------------------------------------------------- decoder

/// Fast match copy inside `out` with >= 64 spare tail bytes:
/// - `d >= 32` (AVX2): 32-byte wild-copy
/// - `d in 16..32`: 16-byte `u128` wild-copy
/// - `d in 8..16`: 8-byte `u64` wild-copy
/// - `d == 1`: 32B broadcast for short runs, ERMS `write_bytes` for long runs
/// - `d in {2, 4}`: 32B pattern broadcast wild-copy
/// - `d in {3, 5, 6, 7}`: O(1) doubling to period >= 16, then 16B `u128` wild-copy!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_match_avx2(dst: *mut u8, from: *const u8, d: usize, len: usize) {
    use std::arch::x86_64::*;
    unsafe {
        if d >= 32 {
            let v = _mm256_loadu_si256(from as *const __m256i);
            _mm256_storeu_si256(dst as *mut __m256i, v);
            if len > 32 {
                let mut j = 32;
                while j < len {
                    let v = _mm256_loadu_si256(from.add(j) as *const __m256i);
                    _mm256_storeu_si256(dst.add(j) as *mut __m256i, v);
                    j += 32;
                }
            }
        } else if d >= 16 {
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
            if len <= 64 {
                let v = _mm256_set1_epi8(*from as i8);
                _mm256_storeu_si256(dst as *mut __m256i, v);
                if len > 32 {
                    _mm256_storeu_si256(dst.add(32) as *mut __m256i, v);
                }
            } else {
                std::ptr::write_bytes(dst, *from, len);
            }
        } else if d == 2 {
            let pat = ((from as *const u16).read_unaligned().to_le() as u64).wrapping_mul(0x0001_0001_0001_0001);
            let v = _mm256_set1_epi64x(pat as i64);
            let mut j = 0;
            while j < len {
                _mm256_storeu_si256(dst.add(j) as *mut __m256i, v);
                j += 32;
            }
        } else if d == 4 {
            let pat = (from as *const u32).read_unaligned();
            let v = _mm256_set1_epi32(pat as i32);
            let mut j = 0;
            while j < len {
                _mm256_storeu_si256(dst.add(j) as *mut __m256i, v);
                j += 32;
            }
        } else {
            // d in {3, 5, 6, 7}: double pattern to period >= 16, then 16B wild-copy!
            for j in 0..d {
                *dst.add(j) = *from.add(j);
            }
            let mut k = d;
            while k < 16 && k < len {
                std::ptr::copy_nonoverlapping(dst, dst.add(k), k);
                k <<= 1;
            }
            let mut j = k;
            while j < len {
                (dst.add(j) as *mut u128).write_unaligned((dst.add(j - k) as *const u128).read_unaligned());
                j += 16;
            }
        }
    }
}

#[inline(always)]
unsafe fn copy_match_scalar(dst: *mut u8, from: *const u8, d: usize, len: usize) {
    unsafe {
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
        } else if d == 2 {
            let pat = ((from as *const u16).read_unaligned().to_le() as u64).wrapping_mul(0x0001_0001_0001_0001);
            let pat16 = (pat as u128) | ((pat as u128) << 64);
            let mut j = 0;
            while j < len {
                (dst.add(j) as *mut u128).write_unaligned(pat16.to_le());
                j += 16;
            }
        } else if d == 4 {
            let w = (from as *const u32).read_unaligned().to_le() as u64;
            let pat = w | (w << 32);
            let pat16 = (pat as u128) | ((pat as u128) << 64);
            let mut j = 0;
            while j < len {
                (dst.add(j) as *mut u128).write_unaligned(pat16.to_le());
                j += 16;
            }
        } else {
            for j in 0..d {
                *dst.add(j) = *from.add(j);
            }
            let mut k = d;
            while k < 16 && k < len {
                std::ptr::copy_nonoverlapping(dst, dst.add(k), k);
                k <<= 1;
            }
            let mut j = k;
            while j < len {
                (dst.add(j) as *mut u128).write_unaligned((dst.add(j - k) as *const u128).read_unaligned());
                j += 16;
            }
        }
    }
}

#[inline(always)]
fn decompress_loop_body<const AVX2: bool>(
    n_seq: usize,
    n: usize,
    hist: &[u8],
    lit_dec: &mut crate::rans::LitDec<'_>,
    br: &mut crate::seqc::Dec<'_>,
    o: *mut u8,
) -> Result<(usize, usize), String> {
    let e = || "corrupt LZ block".to_string();
    let base = hist.len();
    let mut ol = 0usize;
    let mut last = 0usize;
    let mut reps = [1usize; REPS];

    for _ in 0..n_seq {
        let sq = br.seq(ol).ok_or_else(e)?;
        let lit = sq.lit as usize;
        let len = sq.len as usize;
        let dc = sq.dist as usize;
        let d = if dc >= REPS {
            let nd = dc - REPS;
            reps[3] = reps[2];
            reps[2] = reps[1];
            reps[1] = reps[0];
            reps[0] = nd;
            nd
        } else if dc == 0 {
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
        };
        if lit > n - ol || len > n - ol - lit || d == 0 || d > base + ol + lit {
            return Err(e());
        }
        // safety: ol + lit + len <= n (out has 64 spare bytes), last <= base + ol,
        // d <= base + ol + lit, and copies only read bytes in hist or already written to out
        unsafe {
            if lit > 0 {
                lit_dec.decode_run(o, ol, lit, last, hist)?;
                ol += lit;
            }
            let dst = o.add(ol);
            if d <= ol {
                let from = dst.sub(d);
                #[cfg(target_arch = "x86_64")]
                if AVX2 {
                    copy_match_avx2(dst, from, d, len);
                } else {
                    copy_match_scalar(dst, from, d, len);
                }
                #[cfg(not(target_arch = "x86_64"))]
                copy_match_scalar(dst, from, d, len);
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
    Ok((ol, last))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn decompress_loop_avx2(
    n_seq: usize,
    n: usize,
    hist: &[u8],
    lit_dec: &mut crate::rans::LitDec<'_>,
    br: &mut crate::seqc::Dec<'_>,
    o: *mut u8,
) -> Result<(usize, usize), String> {
    decompress_loop_body::<true>(n_seq, n, hist, lit_dec, br, o)
}

pub fn decompress(src: &[u8], n: usize) -> Result<Vec<u8>, String> {
    decompress_with(src, &[], n)
}

/// `decompress` of a block packed by `compress_from` with history `hist`.
pub fn decompress_with(src: &[u8], hist: &[u8], n: usize) -> Result<Vec<u8>, String> {
    let e = || "corrupt LZ block".to_string();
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

    let cap = n + 64;
    let mut out: Vec<u8> = crate::pool::take(cap);
    let o = out.as_mut_ptr();
    let (ol, last) = {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
        {
            unsafe { decompress_loop_avx2(n_seq, n, hist, &mut lit_dec, &mut br, o)? }
        } else {
            decompress_loop_body::<false>(n_seq, n, hist, &mut lit_dec, &mut br, o)?
        }
        #[cfg(not(target_arch = "x86_64"))]
        decompress_loop_body::<false>(n_seq, n, hist, &mut lit_dec, &mut br, o)?
    };
    if ol < n {
        // safety: ol < n, out has 64 spare bytes, last <= base + ol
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn parse_and_copy_match_avx2_match_scalar() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2"))
        {
            return;
        }
        let mut v = Vec::with_capacity(120_000);
        for i in 0..8000u32 {
            v.extend_from_slice(format!("block-{:04}: alpha beta gamma delta {}\n", i % 137, i % 19).as_bytes());
        }
        assert_eq!(
            unsafe { super::parse_w_avx2::<1, false>(&v, 0, super::FAST) },
            super::parse_w_body::<1, false, false>(&v, 0, super::FAST),
        );
        assert_eq!(
            unsafe { super::parse_w_avx2::<4, false>(&v, 0, super::STRONG) },
            super::parse_w_body::<4, false, false>(&v, 0, super::STRONG),
        );
        assert_eq!(
            unsafe { super::parse_w_avx2::<1, true>(&v, 32_768, super::FAST) },
            super::parse_w_body::<1, true, false>(&v, 32_768, super::FAST),
        );
        // Test every match distance d in 1..=64 and lengths 3..=200 (with guard bytes)
        for d in 1..=64usize {
            for len in [3usize, 4, 5, 7, 8, 12, 15, 16, 17, 31, 32, 33, 63, 64, 65, 199] {
                let mut ref_b = vec![0u8; d + len + 64];
                for j in 0..d {
                    ref_b[j] = ((j * 37 + 11) & 255) as u8;
                }
                let mut avx_b = ref_b.clone();
                let mut sca_b = ref_b.clone();
                for j in 0..len {
                    ref_b[d + j] = ref_b[j];
                }
                unsafe {
                    super::copy_match_avx2(avx_b.as_mut_ptr().add(d), avx_b.as_ptr(), d, len);
                    super::copy_match_scalar(sca_b.as_mut_ptr().add(d), sca_b.as_ptr(), d, len);
                }
                assert_eq!(&avx_b[..d + len], &ref_b[..d + len], "avx2 d={d} len={len}");
                assert_eq!(&sca_b[..d + len], &ref_b[..d + len], "scalar d={d} len={len}");
            }
        }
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

pub(crate) mod filter {
    //! Fast, deterministic, bijective per-block data filters applied before LZ parsing and
    //! reversed in-place after LZ decompression.
    //!
    //! Currently implemented:
    //! - `FILTER_NONE` (0): identity.
    //! - `FILTER_E8` (1): wide-range unconditional x86/x86-64 `CALL rel32` (opcode `0xE8`)
    //!   displacement-to-absolute transform (`rel32 -> rel32 + pos + 5`, stepping `pos += 5`).
    //! - `FILTER_E8E9` (2): unconditional x86/x86-64 `CALL rel32` (`0xE8`) + `JMP rel32`
    //!   (`0xE9`) displacement-to-absolute transform (`(b & 0xFE) == 0xE8`, stepping `pos += 5`).
    //! - `FILTER_X86_JCC` (3): `E8` + `E9` + `0x0F 0x80..=0x8F` conditional `Jcc rel32`
    //!   (stepping `pos += 6` on 2-byte `0x0F 0x8x` opcodes).
    //! - `FILTER_ARM64` (4): 4-byte aligned ARM64 `B`/`BL` 26-bit instruction-offset transform
    //!   (`(w & 0x7C00_0000) == 0x1400_0000`, `imm26 +/- (pos >> 2)` mod `2^26`).
    //!
    //! Because every matching opcode is transformed unconditionally mod `2^32` / `2^26`,
    //! all transforms are 100% bijective on arbitrary binary streams with zero escape overhead.

    pub const FILTER_NONE: u8 = 0;
    pub const FILTER_E8: u8 = 1;
    pub const FILTER_E8E9: u8 = 2;
    pub const FILTER_X86_JCC: u8 = 3;
    pub const FILTER_ARM64: u8 = 4;

    /// Auto-detects whether `data` contains linked x86/x86-64 `CALL rel32` (`0xE8`) and
    /// optionally `JMP rel32` (`0xE9`) instructions that compress better after converting to
    /// absolute targets.
    ///
    /// Samples up to 4 windows of 64 KB spread across the block (at most 256 KB total) using
    /// SSE2 byte scanning (~18 us per 4 MB block). Excludes unlinked relocation placeholders
    /// (`|rel32| < 16`, e.g. `0` / `-4` in `.o` files) and requires that transformed absolute
    /// targets repeat significantly more often than raw displacements (`abs_hits > raw_hits * 2`
    /// and `abs_hits >= good / 4`), which automatically rejects `.o` object files and blocks
    /// containing duplicate copies of the same executable at different offsets.
    pub fn detect_filter(data: &[u8]) -> u8 {
        let n = data.len();
        if n < 8192 {
            return FILTER_NONE;
        }
        const WIN: usize = 64 << 10;
        let mut st = DetectStats::default();
        let mut raw_tab = [0u32; 1024];
        let mut abs_tab = [0u32; 1024];
        if n <= WIN * 4 {
            scan_x86_window(data, 0, &mut st, &mut raw_tab, &mut abs_tab);
        } else {
            // 4 evenly spread 64 KB windows so `.text` anywhere in a 4 MB block is detected
            let stride = (n - WIN) / 3;
            for w in 0..4 {
                let off = w * stride;
                scan_x86_window(&data[off..off + WIN], off, &mut st, &mut raw_tab, &mut abs_tab);
            }
        }
        let e8_ok = st.e8_good >= 200
            && st.e8_good * 2 >= st.e8
            && st.e8_abs_hits >= st.e8_good / 4
            && st.e8_abs_hits > st.e8_raw_hits * 2;
        if !e8_ok {
            // Fallback probe for linked ARM64 code (4-byte aligned B/BL); skip plain ASCII text.
            let sample = &data[..n.min(1024)];
            if sample.iter().filter(|&&b| b >= 0x80).count() >= 48 {
                let mut arm_raw = [0u32; 256];
                let mut arm_abs = [0u32; 256];
                if n <= WIN * 4 {
                    scan_arm64_window(data, 0, &mut st, &mut arm_raw, &mut arm_abs);
                } else {
                    let stride = (n - WIN) / 3;
                    for w in 0..4 {
                        let off = w * stride;
                        scan_arm64_window(&data[off..off + WIN], off, &mut st, &mut arm_raw, &mut arm_abs);
                    }
                }
                if st.arm64_good >= 128
                    && st.arm64_good * 2 >= st.arm64
                    && st.arm64_abs_hits >= st.arm64_good / 4
                    && st.arm64_abs_hits > st.arm64_raw_hits * 2
                {
                    return FILTER_ARM64;
                }
            }
            return FILTER_NONE;
        }
        // Upgrade to E8E9 / X86_JCC only when JMP/Jcc rel32 targets ALSO repeat significantly more
        // as absolute addresses (sharing `abs_tab` with E8 so tail calls and shared blocks light up).
        let e9_ok = st.e9_good >= 32
            && st.e9_good * 2 >= st.e9
            && st.e9_abs_hits >= st.e9_good / 5
            && st.e9_abs_hits > st.e9_raw_hits * 2;
        if !e9_ok {
            return FILTER_E8;
        }
        let jcc_ok = st.jcc_good >= 64
            && st.jcc_good * 2 >= st.jcc
            && st.jcc_abs_hits >= st.jcc_good / 5
            && st.jcc_abs_hits > st.jcc_raw_hits * 2;
        if jcc_ok { FILTER_X86_JCC } else { FILTER_E8E9 }
    }

    #[derive(Default)]
    struct DetectStats {
        e8: usize,
        e8_good: usize,
        e8_raw_hits: usize,
        e8_abs_hits: usize,
        e9: usize,
        e9_good: usize,
        e9_raw_hits: usize,
        e9_abs_hits: usize,
        jcc: usize,
        jcc_good: usize,
        jcc_raw_hits: usize,
        jcc_abs_hits: usize,
        arm64: usize,
        arm64_good: usize,
        arm64_raw_hits: usize,
        arm64_abs_hits: usize,
    }

    #[inline(always)]
    fn record_arm64(
        w: u32,
        abs_pos: usize,
        st: &mut DetectStats,
        arm_raw: &mut [u32; 256],
        arm_abs: &mut [u32; 256],
    ) {
        st.arm64 += 1;
        let imm = w & 0x03FF_FFFF;
        let simm = ((imm as i32) << 6) >> 6;
        if simm != 0 && (-4_194_304..=4_194_303).contains(&simm) {
            st.arm64_good += 1;
            let hr = (imm.wrapping_mul(0x9E37_79B1) >> 24) as usize;
            if arm_raw[hr] == imm {
                st.arm64_raw_hits += 1;
            } else {
                arm_raw[hr] = imm;
            }
            let abs = imm.wrapping_add((abs_pos >> 2) as u32) & 0x03FF_FFFF;
            let ha = (abs.wrapping_mul(0x9E37_79B1) >> 24) as usize;
            if abs != 0 && arm_abs[ha] == abs {
                st.arm64_abs_hits += 1;
            } else {
                arm_abs[ha] = abs;
            }
        }
    }

    #[inline]
    fn scan_arm64_window(
        s: &[u8],
        base_off: usize,
        st: &mut DetectStats,
        arm_raw: &mut [u32; 256],
        arm_abs: &mut [u32; 256],
    ) {
        let mut k = 0usize;
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            unsafe {
                let mask_7c = _mm_set1_epi32(0x7C00_0000u32 as i32);
                let pat_14 = _mm_set1_epi32(0x1400_0000u32 as i32);
                while k + 16 <= s.len() {
                    let v = _mm_loadu_si128(s.as_ptr().add(k) as *const __m128i);
                    let cmp = _mm_cmpeq_epi32(_mm_and_si128(v, mask_7c), pat_14);
                    let mut m = _mm_movemask_ps(_mm_castsi128_ps(cmp)) as u32;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let off = k + lane * 4;
                        let w = u32::from_le((s.as_ptr().add(off) as *const u32).read_unaligned());
                        record_arm64(w, base_off + off, st, arm_raw, arm_abs);
                    }
                    k += 16;
                }
            }
        }
        while k + 4 <= s.len() {
            let w = u32::from_le_bytes(s[k..k + 4].try_into().unwrap());
            if (w & 0x7C00_0000) == 0x1400_0000 {
                record_arm64(w, base_off + k, st, arm_raw, arm_abs);
            }
            k += 4;
        }
    }

    #[inline]
    fn scan_x86_window(
        s: &[u8],
        base_off: usize,
        st: &mut DetectStats,
        raw_tab: &mut [u32; 1024],
        abs_tab: &mut [u32; 1024],
    ) {
        if s.len() < 5 {
            return;
        }
        let limit = s.len() - 4;
        let mut i = 0usize;

        let mut record = |pos: usize, kind: u8, v: u32, insn_len: usize| {
            match kind {
                0 => st.e8 += 1,
                1 => st.e9 += 1,
                _ => st.jcc += 1,
            }
            let vi = v as i32;
            let b4 = (v >> 24) as u8 as i8;
            if vi.wrapping_add(16) as u32 >= 32 && (-16..=15).contains(&b4) {
                match kind {
                    0 => st.e8_good += 1,
                    1 => st.e9_good += 1,
                    _ => st.jcc_good += 1,
                }
                let hr = (v.wrapping_mul(0x9E37_79B1) >> 22) as usize;
                if raw_tab[hr] == v {
                    match kind {
                        0 => st.e8_raw_hits += 1,
                        1 => st.e9_raw_hits += 1,
                        _ => st.jcc_raw_hits += 1,
                    }
                } else {
                    raw_tab[hr] = v;
                }
                let a = v.wrapping_add((base_off + pos + insn_len) as u32);
                let ha = (a.wrapping_mul(0x9E37_79B1) >> 22) as usize;
                if a != 0 && abs_tab[ha] == a {
                    match kind {
                        0 => st.e8_abs_hits += 1,
                        1 => st.e9_abs_hits += 1,
                        _ => st.jcc_abs_hits += 1,
                    }
                } else {
                    abs_tab[ha] = a;
                }
            }
        };

        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            unsafe {
                let mask_fe = _mm_set1_epi8(0xFEu8 as i8);
                let pat = _mm_set1_epi8(0xE8u8 as i8);
                let pat_0f = _mm_set1_epi8(0x0F);
                while i + 16 <= limit {
                    let v = _mm_loadu_si128(s.as_ptr().add(i) as *const __m128i);
                    let hit = _mm_or_si128(
                        _mm_cmpeq_epi8(_mm_and_si128(v, mask_fe), pat),
                        _mm_cmpeq_epi8(v, pat_0f),
                    );
                    let m = _mm_movemask_epi8(hit) as u32;
                    if m == 0 {
                        i += 16;
                        continue;
                    }
                    i += m.trailing_zeros() as usize;
                    let op = *s.as_ptr().add(i);
                    if op == 0x0F {
                        if i + 6 <= s.len() && (*s.as_ptr().add(i + 1) & 0xF0) == 0x80 {
                            let rel = u32::from_le((s.as_ptr().add(i + 2) as *const u32).read_unaligned());
                            record(i, 2, rel, 6);
                            i += 6;
                        } else {
                            i += 1;
                        }
                    } else {
                        let rel = u32::from_le((s.as_ptr().add(i + 1) as *const u32).read_unaligned());
                        record(i, op & 1, rel, 5);
                        i += 5;
                    }
                }
            }
        }

        while i < limit {
            let op = s[i];
            if (op & 0xFE) == 0xE8 {
                let rel = u32::from_le_bytes(s[i + 1..i + 5].try_into().unwrap());
                record(i, op & 1, rel, 5);
                i += 5;
            } else if op == 0x0F && i + 6 <= s.len() && (s[i + 1] & 0xF0) == 0x80 {
                let rel = u32::from_le_bytes(s[i + 2..i + 6].try_into().unwrap());
                record(i, 2, rel, 6);
                i += 6;
            } else {
                i += 1;
            }
        }
    }

    /// Applies forward filter `id` in-place to `buf`.
    pub fn encode(id: u8, buf: &mut [u8]) {
        match id {
            FILTER_E8 => x86_apply::<true, false, false>(buf),
            FILTER_E8E9 => x86_apply::<true, true, false>(buf),
            FILTER_X86_JCC => x86_apply::<true, true, true>(buf),
            FILTER_ARM64 => arm64_apply::<true>(buf),
            _ => {}
        }
    }

    /// Applies inverse filter `id` in-place to `buf`.
    pub fn decode(id: u8, buf: &mut [u8]) {
        match id {
            FILTER_E8 => x86_apply::<false, false, false>(buf),
            FILTER_E8E9 => x86_apply::<false, true, false>(buf),
            FILTER_X86_JCC => x86_apply::<false, true, true>(buf),
            FILTER_ARM64 => arm64_apply::<false>(buf),
            _ => {}
        }
    }

    #[inline(always)]
    fn arm64_apply<const ENCODE: bool>(buf: &mut [u8]) {
        let mut i = 0usize;
        let ptr = buf.as_mut_ptr();
        while i + 4 <= buf.len() {
            unsafe {
                let p = ptr.add(i) as *mut u32;
                let w = u32::from_le(p.read_unaligned());
                if (w & 0x7C00_0000) == 0x1400_0000 {
                    let imm = w & 0x03FF_FFFF;
                    let off = (i >> 2) as u32;
                    let nimm = if ENCODE { imm.wrapping_add(off) } else { imm.wrapping_sub(off) } & 0x03FF_FFFF;
                    p.write_unaligned(((w & 0xFC00_0000) | nimm).to_le());
                }
            }
            i += 4;
        }
    }

    #[inline(always)]
    fn x86_apply<const ENCODE: bool, const WITH_E9: bool, const WITH_JCC: bool>(buf: &mut [u8]) {
        if buf.len() < 5 {
            return;
        }
        let limit = buf.len() - 4;
        let ptr = buf.as_mut_ptr();
        let mut i = 0usize;

        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            unsafe {
                let mask_fe = _mm_set1_epi8(0xFEu8 as i8);
                let pat = _mm_set1_epi8(0xE8u8 as i8);
                let pat_0f = _mm_set1_epi8(0x0F);
                while i + 16 <= limit {
                    let v = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let cmp = if WITH_JCC {
                        _mm_or_si128(
                            _mm_cmpeq_epi8(_mm_and_si128(v, mask_fe), pat),
                            _mm_cmpeq_epi8(v, pat_0f),
                        )
                    } else if WITH_E9 {
                        _mm_cmpeq_epi8(_mm_and_si128(v, mask_fe), pat)
                    } else {
                        _mm_cmpeq_epi8(v, pat)
                    };
                    let m = _mm_movemask_epi8(cmp) as u32;
                    if m == 0 {
                        i += 16;
                        continue;
                    }
                    i += m.trailing_zeros() as usize;
                    if WITH_JCC && *ptr.add(i) == 0x0F {
                        if i + 6 <= buf.len() && (*ptr.add(i + 1) & 0xF0) == 0x80 {
                            let p = ptr.add(i + 2) as *mut u32;
                            let val = u32::from_le(p.read_unaligned());
                            let ip = (i + 6) as u32;
                            let nv = if ENCODE { val.wrapping_add(ip) } else { val.wrapping_sub(ip) };
                            p.write_unaligned(nv.to_le());
                            i += 6;
                        } else {
                            i += 1;
                        }
                    } else {
                        let p = ptr.add(i + 1) as *mut u32;
                        let val = u32::from_le(p.read_unaligned());
                        let ip = (i + 5) as u32;
                        let nv = if ENCODE { val.wrapping_add(ip) } else { val.wrapping_sub(ip) };
                        p.write_unaligned(nv.to_le());
                        i += 5;
                    }
                }
            }
        }

        while i < limit {
            unsafe {
                let op = *ptr.add(i);
                let hit = if WITH_E9 { (op & 0xFE) == 0xE8 } else { op == 0xE8 };
                if hit {
                    let p = ptr.add(i + 1) as *mut u32;
                    let val = u32::from_le(p.read_unaligned());
                    let ip = (i + 5) as u32;
                    let nv = if ENCODE { val.wrapping_add(ip) } else { val.wrapping_sub(ip) };
                    p.write_unaligned(nv.to_le());
                    i += 5;
                } else if WITH_JCC && op == 0x0F && i + 6 <= buf.len() && (*ptr.add(i + 1) & 0xF0) == 0x80 {
                    let p = ptr.add(i + 2) as *mut u32;
                    let val = u32::from_le(p.read_unaligned());
                    let ip = (i + 6) as u32;
                    let nv = if ENCODE { val.wrapping_add(ip) } else { val.wrapping_sub(ip) };
                    p.write_unaligned(nv.to_le());
                    i += 6;
                } else {
                    i += 1;
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn scalar_x86_encode(buf: &mut [u8], with_e9: bool, with_jcc: bool) {
            let mut i = 0;
            while i + 5 <= buf.len() {
                let hit = if with_e9 { (buf[i] & 0xFE) == 0xE8 } else { buf[i] == 0xE8 };
                if hit {
                    let v = u32::from_le_bytes(buf[i + 1..i + 5].try_into().unwrap());
                    let nv = v.wrapping_add((i + 5) as u32);
                    buf[i + 1..i + 5].copy_from_slice(&nv.to_le_bytes());
                    i += 5;
                } else if with_jcc && buf[i] == 0x0F && i + 6 <= buf.len() && (buf[i + 1] & 0xF0) == 0x80 {
                    let v = u32::from_le_bytes(buf[i + 2..i + 6].try_into().unwrap());
                    let nv = v.wrapping_add((i + 6) as u32);
                    buf[i + 2..i + 6].copy_from_slice(&nv.to_le_bytes());
                    i += 6;
                } else {
                    i += 1;
                }
            }
        }

        #[test]
        fn all_filters_bijective_and_match_scalar() {
            let mut x = 0x1234_5678_9ABC_DEF1u64;
            for (id, with_e9, with_jcc) in [
                (FILTER_E8, false, false),
                (FILTER_E8E9, true, false),
                (FILTER_X86_JCC, true, true),
            ] {
                for len in [0usize, 1, 4, 5, 6, 15, 16, 17, 19, 20, 21, 100, 4096, 65537] {
                    let mut orig = vec![0u8; len];
                    for b in &mut orig {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                        *b = match x >> 60 {
                            0 => 0xE8,
                            1 => 0xE9,
                            2 => 0x0F,
                            3 => 0x84,
                            _ => (x >> 32) as u8,
                        };
                    }
                    let mut a = orig.clone();
                    let mut b = orig.clone();
                    encode(id, &mut a);
                    scalar_x86_encode(&mut b, with_e9, with_jcc);
                    assert_eq!(a, b, "SIMD encode mismatch at id={id} len={len}");
                    decode(id, &mut a);
                    assert_eq!(a, orig, "roundtrip mismatch at id={id} len={len}");
                }
            }
            // ARM64 B/BL bijectivity
            for len in [0usize, 3, 4, 7, 16, 1024, 65536] {
                let mut orig = vec![0u8; len];
                for chunk in orig.chunks_exact_mut(4) {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let op = if (x >> 62) == 0 { 0x9400_0000u32 } else if (x >> 62) == 1 { 0x1400_0000u32 } else { 0xD503_201Fu32 };
                    let w = op | ((x >> 32) as u32 & 0x03FF_FFFF);
                    chunk.copy_from_slice(&w.to_le_bytes());
                }
                let mut a = orig.clone();
                encode(FILTER_ARM64, &mut a);
                decode(FILTER_ARM64, &mut a);
                assert_eq!(a, orig, "ARM64 roundtrip mismatch len={len}");
            }
        }

        #[test]
        fn detect_filter_distinguishes_code_from_noise_and_obj() {
            // Synthetic linked x86-64 code with CALL + JMP + Jcc to nearby functions
            let mut code = vec![0x90u8; 65536];
            for (idx, k) in (0..60000).step_by(32).enumerate() {
                let target = 0x1000i32 + (idx % 8) as i32 * 0x40;
                if idx % 5 == 0 {
                    code[k] = 0x0F;
                    code[k + 1] = 0x84;
                    let rel = (target - (k as i32 + 6)) as u32;
                    code[k + 2..k + 6].copy_from_slice(&rel.to_le_bytes());
                } else {
                    code[k] = if idx % 4 == 0 { 0xE9 } else { 0xE8 };
                    let rel = (target - (k as i32 + 5)) as u32;
                    code[k + 1..k + 5].copy_from_slice(&rel.to_le_bytes());
                }
            }
            assert_eq!(detect_filter(&code), FILTER_X86_JCC);

            // Synthetic linked ARM64 code with BL/B to nearby functions
            let mut arm = vec![0u8; 65536];
            for (idx, k) in (0..60000).step_by(16).enumerate() {
                let target = 0x400i32 + (idx % 8) as i32 * 0x10;
                let imm = (target - (k as i32 >> 2)) as u32 & 0x03FF_FFFF;
                let op = if idx % 3 == 0 { 0x1400_0000u32 } else { 0x9400_0000u32 };
                arm[k..k + 4].copy_from_slice(&(op | imm).to_le_bytes());
            }
            assert_eq!(detect_filter(&arm), FILTER_ARM64);

            // Synthetic unlinked `.o` object file (all calls have rel32 = -4 placeholder)
            let mut obj = vec![0x90u8; 65536];
            for k in (0..60000).step_by(32) {
                obj[k] = 0xE8;
                obj[k + 1..k + 5].copy_from_slice(&(-4i32 as u32).to_le_bytes());
            }
            assert_eq!(detect_filter(&obj), FILTER_NONE);

            // Uniform random noise must NOT trigger any filter
            let mut x = 42u64;
            let noise: Vec<u8> = (0..131072)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                })
                .collect();
            assert_eq!(detect_filter(&noise), FILTER_NONE);
        }
    }
}

pub(crate) mod seqc {
    //! Dual-stream SIMD multi-symbol adaptive 15-bit range coder for LZ sequences.
    //!
    //! Two alternating 15-bit range coders (`a` and `b`) share one compact L1d-resident model
    //! (~5 KB) of 14-bit adaptive CDFs (`Cdf8` for 2/4/8-symbol alphabets, `Cdf16` for 16-symbol
    //! alphabets) and binary probabilities. SSE2 decodes and updates every CDF lane in parallel
    //! with 100% bit-exact parity against the portable scalar path.
    //!
    //! Plain bits (high distance bits, long length escapes) go to a direct LSB-first stream.

    /// Recent distances a match can repeat (kinds 0..REPS-1; REPS = a new distance).
    pub const REPS: usize = 4;
    /// Shortest match length supported by the sequence coder.
    pub const MIN_MATCH: usize = 3;

    const PROB_BITS: u32 = 14;
    const SCALE: u32 = 1 << PROB_BITS; // 16384
    const RNG_MAX: u32 = (1 << 15) - 1; // 32767

    /// Maps `(len - MIN_MATCH).min(15)` to 6 distance-slot length buckets (`3..=4, 5, 6, 7..=8, 9..=15, 16+`).
    const SLOT_CTX: [u8; 16] = [0, 0, 1, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5];

    /// One LZ sequence: `lit` literals, then a match of `len` bytes (`>= MIN_MATCH`).
    /// `dist < REPS`: repeat index (0 = most recent); `dist >= REPS`: new distance = `dist - REPS`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Seq {
        pub lit: u32,
        pub len: u32,
        pub dist: u32,
    }

    #[inline(always)]
    fn slot_of(d: u32) -> u32 {
        if d < 4 {
            d
        } else {
            let n = 31 - d.leading_zeros();
            2 * n + ((d >> (n - 1)) & 1)
        }
    }

    // ---------------------------------------------------------------- adaptive 14-bit CDFs

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Cdf8([u16; 8]);

    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    struct Cdf16([u16; 16]);

    #[cfg(target_arch = "x86_64")]
    #[repr(C, align(16))]
    struct Align16<T>(T);

    #[cfg(target_arch = "x86_64")]
    #[repr(C, align(32))]
    struct Align32<T>(T);

    /// SSSE3 `pshufb` masks extracting `(lo, hi)` into bytes `0..4` from `v_bnd = [b0..b7]`:
    /// `sym == 0` -> `[0, b0]`; `sym == k` -> `[b[k-1], b[k]]` (zero branches, zero scalar `imul`!).
    #[cfg(target_arch = "x86_64")]
    const LO_HI_SHUF: Align16<[[u8; 16]; 8]> = Align16([
        [0x80, 0x80, 0, 1, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [0, 1, 2, 3, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [2, 3, 4, 5, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [4, 5, 6, 7, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [6, 7, 8, 9, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [8, 9, 10, 11, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [10, 11, 12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [12, 13, 14, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
    ]);

    /// SSSE3 `pshufb` masks extracting lane `k` (`0..8`) into bytes `0..2`.
    #[cfg(target_arch = "x86_64")]
    const U16_LANE_SHUF: Align16<[[u8; 16]; 8]> = Align16([
        [0, 1, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [2, 3, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [4, 5, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [6, 7, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [8, 9, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [10, 11, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [12, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        [14, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
    ]);

    const fn init_cdf8<const M: usize>() -> Cdf8 {
        let mut a = [SCALE as u16; 8];
        let mut k = 0;
        while k < M {
            a[k] = ((k + 1) * SCALE as usize / M) as u16;
            k += 1;
        }
        Cdf8(a)
    }

    const fn init_cdf16() -> Cdf16 {
        let mut a = [SCALE as u16; 16];
        let mut k = 0;
        while k < 16 {
            a[k] = ((k + 1) * SCALE as usize / 16) as u16;
            k += 1;
        }
        Cdf16(a)
    }

    const fn make_target8<const M: usize, const RATE: i32>() -> [[i16; 8]; 8] {
        let bias = (1i32 << RATE) - 1;
        let mut t = [[SCALE as i16; 8]; 8];
        let mut s = 0;
        while s < M {
            let mut k = 0;
            while k < 8 {
                t[s][k] = if k >= M - 1 {
                    SCALE as i16
                } else if k < s {
                    (k as i32 + 1 + bias) as i16
                } else {
                    (SCALE as i32 - (M - 1 - k) as i32) as i16
                };
                k += 1;
            }
            s += 1;
        }
        t
    }

    const fn make_target16<const RATE: i32>() -> [[i16; 16]; 16] {
        let bias = (1i32 << RATE) - 1;
        let mut t = [[SCALE as i16; 16]; 16];
        let mut s = 0;
        while s < 16 {
            let mut k = 0;
            while k < 16 {
                t[s][k] = if k >= 15 {
                    SCALE as i16
                } else if k < s {
                    (k as i32 + 1 + bias) as i16
                } else {
                    (SCALE as i32 - (15 - k) as i32) as i16
                };
                k += 1;
            }
            s += 1;
        }
        t
    }

    struct Target8<const M: usize, const RATE: i32>;
    impl<const M: usize, const RATE: i32> Target8<M, RATE> {
        const TABLE: [[i16; 8]; 8] = make_target8::<M, RATE>();
    }

    struct Target16<const RATE: i32>;
    impl<const RATE: i32> Target16<RATE> {
        #[cfg(target_arch = "x86_64")]
        const TABLE: Align32<[[i16; 16]; 16]> = Align32(make_target16::<RATE>());
        #[cfg(not(target_arch = "x86_64"))]
        const TABLE: [[i16; 16]; 16] = make_target16::<RATE>();
    }

    #[inline(always)]
    fn target16_row<const RATE: i32>(sym: usize) -> &'static [i16; 16] {
        #[cfg(target_arch = "x86_64")]
        unsafe { Target16::<RATE>::TABLE.0.get_unchecked(sym) }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe { Target16::<RATE>::TABLE.get_unchecked(sym) }
    }

    #[cfg(any(test, not(target_arch = "x86_64")))]
    #[inline(always)]
    fn update_cdf8_scalar<const M: usize, const RATE: i32>(cdf: &mut Cdf8, sym: usize) {
        let tgt = &Target8::<M, RATE>::TABLE[sym];
        for k in 0..8 {
            let c = cdf.0[k] as i16;
            cdf.0[k] = (c + ((tgt[k] - c) >> RATE)) as u16;
        }
    }

    #[cfg(any(test, not(target_arch = "x86_64")))]
    #[inline(always)]
    fn update_cdf16_scalar<const RATE: i32>(cdf: &mut Cdf16, sym: usize) {
        let tgt = target16_row::<RATE>(sym);
        for k in 0..16 {
            let c = cdf.0[k] as i16;
            cdf.0[k] = (c + ((tgt[k] - c) >> RATE)) as u16;
        }
    }

    #[inline(always)]
    fn update_cdf8<const M: usize, const RATE: i32>(cdf: &mut Cdf8, sym: usize) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            let p = cdf.0.as_mut_ptr() as *mut __m128i;
            let v = _mm_load_si128(p);
            let t = _mm_loadu_si128(Target8::<M, RATE>::TABLE.get_unchecked(sym).as_ptr() as *const __m128i);
            let nv = _mm_add_epi16(v, _mm_srai_epi16::<RATE>(_mm_sub_epi16(t, v)));
            _mm_store_si128(p, nv);
        }
        #[cfg(not(target_arch = "x86_64"))]
        update_cdf8_scalar::<M, RATE>(cdf, sym);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn update_cdf16_avx2<const RATE: i32>(cdf: &mut Cdf16, sym: usize) {
        use std::arch::x86_64::*;
        unsafe {
            let p = cdf.0.as_mut_ptr() as *mut __m256i;
            let v = _mm256_load_si256(p);
            let t = _mm256_load_si256(target16_row::<RATE>(sym).as_ptr() as *const __m256i);
            _mm256_store_si256(p, _mm256_add_epi16(v, _mm256_srai_epi16::<RATE>(_mm256_sub_epi16(t, v))));
        }
    }

    #[inline(always)]
    fn update_cdf16<const RATE: i32, const AVX2: bool>(cdf: &mut Cdf16, sym: usize) {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            unsafe { update_cdf16_avx2::<RATE>(cdf, sym) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            let p = cdf.0.as_mut_ptr() as *mut __m128i;
            let tp = target16_row::<RATE>(sym).as_ptr() as *const __m128i;
            let v0 = _mm_load_si128(p);
            let v1 = _mm_load_si128(p.add(1));
            let t0 = _mm_loadu_si128(tp);
            let t1 = _mm_loadu_si128(tp.add(1));
            let nv0 = _mm_add_epi16(v0, _mm_srai_epi16::<RATE>(_mm_sub_epi16(t0, v0)));
            let nv1 = _mm_add_epi16(v1, _mm_srai_epi16::<RATE>(_mm_sub_epi16(t1, v1)));
            _mm_store_si128(p, nv0);
            _mm_store_si128(p.add(1), nv1);
        }
        #[cfg(not(target_arch = "x86_64"))]
        update_cdf16_scalar::<RATE>(cdf, sym);
    }

    // ---------------------------------------------------------------- model (~5 KB, L1d-resident)

    const HALF: u16 = (SCALE / 2) as u16;

    struct Model {
        /// Binary `run > 0`, indexed by `(prev * 4 + prun) * 4 + (pos & 3)`
        run0: [u16; (REPS + 1) * 16],
        /// `run - 1` (`0..=6` exact, `7` = mid/high)
        run_lo: [Cdf8; (REPS + 1) * 4],
        /// `run - 1 - 7` (`0..=6` exact, `7` = high)
        run_mid: [Cdf8; (REPS + 1) * 4],
        run_h1: [Cdf16; REPS + 1],
        run_h2: [Cdf16; 16],
        /// Binary `kind < REPS`, indexed by `(prev * 4 + is_r0 + 2 * prev0) * 4 + (p_after & 3)`
        is_rep: [u16; (REPS + 1) * 16],
        /// Repeat index `0..4`, indexed by `prev * 2 + is_r0`
        rep_k: [Cdf8; (REPS + 1) * 2],
        /// `len - MIN_MATCH` (`0..=6` exact, `7` = mid/high), indexed by `kind * 8 + (p_after & 7)`
        mlen_lo: [Cdf8; (REPS + 1) * 8],
        mlen_mid: [Cdf8; (REPS + 1) * 8],
        mlen_h1: [Cdf16; REPS + 1],
        mlen_h2: [Cdf16; 16],
        /// Distance slot high 3 bits (`slot >> 3`), indexed by `SLOT_CTX`
        slot_hi: [Cdf8; 6],
        /// Distance slot low 3 bits (`slot & 7`), indexed by `SLOT_CTX` and `slot_hi`
        slot_lo: [[Cdf8; 8]; 6],
        /// Extra bits for slots `4..=9` (`M = 2, 4, 8`)
        spec_lo: [Cdf8; 6],
        /// Bottom 4 bits for slots `10..=13`
        spec_hi: [Cdf16; 4],
        /// Bottom 4 bits for slots `14+`, indexed by `p_after & 3`
        align: [Cdf16; 4],
    }

    impl Model {
        fn new_boxed() -> Box<Model> {
            let mut m = Box::new(Model {
                run0: [HALF; (REPS + 1) * 16],
                run_lo: [const { init_cdf8::<8>() }; (REPS + 1) * 4],
                run_mid: [const { init_cdf8::<8>() }; (REPS + 1) * 4],
                run_h1: [const { init_cdf16() }; REPS + 1],
                run_h2: [const { init_cdf16() }; 16],
                is_rep: [HALF; (REPS + 1) * 16],
                rep_k: [const { init_cdf8::<4>() }; (REPS + 1) * 2],
                mlen_lo: [const { init_cdf8::<8>() }; (REPS + 1) * 8],
                mlen_mid: [const { init_cdf8::<8>() }; (REPS + 1) * 8],
                mlen_h1: [const { init_cdf16() }; REPS + 1],
                mlen_h2: [const { init_cdf16() }; 16],
                slot_hi: [const { init_cdf8::<8>() }; 6],
                slot_lo: [[const { init_cdf8::<8>() }; 8]; 6],
                spec_lo: [const { init_cdf8::<2>() }; 6],
                spec_hi: [const { init_cdf16() }; 4],
                align: [const { init_cdf16() }; 4],
            });
            m.reset();
            m
        }

        fn reset(&mut self) {
            self.run0.fill(HALF);
            self.run_lo.fill(init_cdf8::<8>());
            self.run_mid.fill(init_cdf8::<8>());
            self.run_h1.fill(init_cdf16());
            self.run_h2.fill(init_cdf16());
            self.is_rep.fill(HALF);
            self.rep_k.fill(init_cdf8::<4>());
            self.mlen_lo.fill(init_cdf8::<8>());
            self.mlen_mid.fill(init_cdf8::<8>());
            self.mlen_h1.fill(init_cdf16());
            self.mlen_h2.fill(init_cdf16());
            self.slot_hi.fill(init_cdf8::<8>());
            for row in &mut self.slot_lo {
                row.fill(init_cdf8::<8>());
            }
            self.spec_lo[0] = init_cdf8::<2>();
            self.spec_lo[1] = init_cdf8::<2>();
            self.spec_lo[2] = init_cdf8::<4>();
            self.spec_lo[3] = init_cdf8::<4>();
            self.spec_lo[4] = init_cdf8::<8>();
            self.spec_lo[5] = init_cdf8::<8>();
            self.spec_hi.fill(init_cdf16());
            self.align.fill(init_cdf16());
        }
    }

    thread_local! {
        static MODEL: std::cell::RefCell<Option<Box<Model>>> = const { std::cell::RefCell::new(None) };
        static ENC_BUFS: std::cell::RefCell<(Vec<u8>, Vec<u8>, Vec<u8>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }

    fn take_model() -> Box<Model> {
        let mut m = MODEL.with(|x| x.borrow_mut().take()).unwrap_or_else(Model::new_boxed);
        m.reset();
        m
    }

    fn give_model(m: Box<Model>) {
        MODEL.with(|x| *x.borrow_mut() = Some(m));
    }

    // ---------------------------------------------------------------- encoder (15-bit EC)

    struct EcEnc {
        low: u64,
        rng: u32,
        cnt: u32,
        cache: u32,
        csize: u64,
        out: Vec<u8>,
    }

    impl EcEnc {
        fn with_buf(mut out: Vec<u8>, cap: usize) -> EcEnc {
            out.clear();
            if out.capacity() < cap {
                out.reserve(cap - out.capacity());
            }
            EcEnc { low: 0, rng: RNG_MAX, cnt: 0, cache: 0, csize: 1, out }
        }

        #[cold]
        #[inline(never)]
        fn emit_word(&mut self, w: u32, carry: u32) {
            if w < 0xFFFF_FFFF || carry != 0 {
                let mut t = self.cache;
                loop {
                    let len = self.out.len();
                    if len + 4 > self.out.capacity() {
                        self.out.reserve(len.max(4096));
                    }
                    // safety: capacity >= len + 4
                    unsafe {
                        (self.out.as_mut_ptr().add(len) as *mut u32).write_unaligned(t.wrapping_add(carry).to_be());
                        self.out.set_len(len + 4);
                    }
                    t = 0xFFFF_FFFF;
                    self.csize -= 1;
                    if self.csize == 0 {
                        break;
                    }
                }
                self.cache = w;
            }
            self.csize += 1;
        }

        #[inline(always)]
        fn put(&mut self, lo: u32, hi: u32) {
            self.low += lo as u64;
            self.rng = hi - lo;
            // safety: rng = hi - lo >= 1 is guaranteed by strictly monotonic CDFs and rng >= 16384
            let sh = unsafe { std::num::NonZeroU32::new_unchecked(self.rng) }.leading_zeros() - 17;
            self.rng <<= sh;
            self.low <<= sh;
            self.cnt += sh;
            if self.cnt >= 32 {
                let extra = self.cnt - 32;
                let shift = 15 + extra;
                let w = (self.low >> shift) as u32;
                let carry = (self.low >> (shift + 32)) as u32;
                self.low &= (1u64 << shift) - 1;
                self.cnt = extra;
                self.emit_word(w, carry);
            }
        }

        #[inline(always)]
        fn bit<const RATE: i32>(&mut self, p0: &mut u16, b: u32) {
            let p = *p0 as u32;
            let bnd = (self.rng * p) >> PROB_BITS;
            let (lo, hi) = if b == 0 { (0, bnd) } else { (bnd, self.rng) };
            let t = if b == 0 { SCALE - 1 } else { 1u32 << RATE };
            *p0 = (p as i32 + ((t as i32 - p as i32) >> RATE)) as u16;
            self.put(lo, hi);
        }

        #[inline(always)]
        fn cdf8<const M: usize, const RATE: i32>(&mut self, cdf: &mut Cdf8, sym: usize) {
            let lo = if sym == 0 { 0 } else { (self.rng * cdf.0[sym - 1] as u32) >> PROB_BITS };
            let hi = (self.rng * cdf.0[sym] as u32) >> PROB_BITS;
            update_cdf8::<M, RATE>(cdf, sym);
            self.put(lo, hi);
        }

        #[inline(always)]
        fn cdf16<const RATE: i32, const AVX2: bool>(&mut self, cdf: &mut Cdf16, sym: usize) {
            let lo = if sym == 0 { 0 } else { (self.rng * cdf.0[sym - 1] as u32) >> PROB_BITS };
            let hi = (self.rng * cdf.0[sym] as u32) >> PROB_BITS;
            update_cdf16::<RATE, AVX2>(cdf, sym);
            self.put(lo, hi);
        }

        fn finish(mut self) -> Vec<u8> {
            self.low <<= 32 - self.cnt;
            let w1 = (self.low >> 15) as u32;
            let c1 = (self.low >> 47) as u32;
            self.low &= (1u64 << 15) - 1;
            self.emit_word(w1, c1);
            self.emit_word((self.low << 17) as u32, 0);
            self.emit_word(0, 0);
            self.out.extend_from_slice(&self.cache.to_be_bytes());
            self.out
        }
    }

    struct RawW {
        out: Vec<u8>,
        acc: u64,
        nacc: u32,
    }

    impl RawW {
        fn with_buf(mut out: Vec<u8>, cap: usize) -> RawW {
            out.clear();
            if out.capacity() < cap {
                out.reserve(cap - out.capacity());
            }
            RawW { out, acc: 0, nacc: 0 }
        }

        #[inline(always)]
        fn direct(&mut self, v: u32, n: u32) {
            let v = v as u64 & ((1u64 << n) - 1);
            self.acc |= v << self.nacc;
            self.nacc += n;
            if self.nacc >= 32 {
                let len = self.out.len();
                if len + 4 > self.out.capacity() {
                    self.out.reserve(len.max(4096));
                }
                // safety: capacity >= len + 4
                unsafe {
                    (self.out.as_mut_ptr().add(len) as *mut u32).write_unaligned((self.acc as u32).to_le());
                    self.out.set_len(len + 4);
                }
                self.acc >>= 32;
                self.nacc -= 32;
            }
        }

        fn finish(mut self) -> Vec<u8> {
            let tail = self.nacc.div_ceil(8) as usize;
            self.out.extend_from_slice(&self.acc.to_le_bytes()[..tail]);
            self.out
        }
    }

    /// Samples 4 evenly spaced windows (up to 8192 seqs each) and returns normalized L1 drift (0..20000).
    fn seq_drift_10k(seqs: &[Seq]) -> i32 {
        let n = seqs.len();
        if n < 32_768 {
            return 10_000;
        }
        let win = (n / 4).min(8192);
        let stride = (n - win) / 3;
        let mut h = [[0i32; 10]; 4];
        for w in 0..4 {
            let off = w * stride;
            for sq in &seqs[off..off + win] {
                if sq.lit == 0 {
                    h[w][0] += 1;
                }
                if (sq.dist as usize) < REPS {
                    h[w][1] += 1;
                } else {
                    let d = sq.dist - REPS as u32 - 1;
                    let sl = slot_of(d);
                    h[w][2 + (sl >> 3) as usize] += 1;
                }
            }
        }
        let mut l1 = 0i32;
        for w in 0..3 {
            for b in 0..10 {
                l1 += (h[w + 1][b] - h[w][b]).abs();
            }
        }
        (l1 as i64 * 10_000 / (3 * win as i64)) as i32
    }

    fn choose_mode(seqs: &[Seq]) -> u8 {
        if seqs.len() >= 150_000 && seq_drift_10k(seqs) < 3100 { 1 } else { 0 }
    }

    #[inline(always)]
    fn enc_val<const R_LO: i32, const R_MID: i32, const R_AL: i32, const AVX2: bool>(
        e0: &mut EcEnc,
        e1: &mut EcEnc,
        raw: &mut RawW,
        lo: &mut Cdf8,
        mid: &mut Cdf8,
        h1: &mut Cdf16,
        h2: &mut Cdf16,
        v: u32,
    ) {
        if v < 7 {
            e0.cdf8::<8, R_LO>(lo, v as usize);
        } else {
            e0.cdf8::<8, R_LO>(lo, 7);
            let x = v - 7;
            if x < 7 {
                e1.cdf8::<8, R_MID>(mid, x as usize);
            } else {
                e1.cdf8::<8, R_MID>(mid, 7);
                let x2 = x - 7;
                if x2 < 255 {
                    let hi = (x2 >> 4) as usize;
                    let lw = (x2 & 15) as usize;
                    e0.cdf16::<R_AL, AVX2>(h1, hi);
                    e1.cdf16::<R_AL, AVX2>(h2, lw);
                } else {
                    e0.cdf16::<R_AL, AVX2>(h1, 15);
                    e1.cdf16::<R_AL, AVX2>(h2, 15);
                    let y = x2 - 255 + 1;
                    let n = 32 - y.leading_zeros();
                    raw.direct(n, 5);
                    raw.direct(y, n - 1);
                }
            }
        }
    }

    #[inline(always)]
    fn encode_with_rates_body<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32, const AVX2: bool>(
        seqs: &[Seq],
        mode: u8,
        out: &mut Vec<u8>,
    ) {
        let mut m = take_model();
        let (ba, bb, br) = ENC_BUFS.with(|x| std::mem::take(&mut *x.borrow_mut()));
        let cap = seqs.len() * 2 + 64;
        let mut ea = EcEnc::with_buf(ba, cap);
        let mut eb = EcEnc::with_buf(bb, cap);
        let mut raw = RawW::with_buf(br, seqs.len() + 64);

        let mut pos = 0usize;
        let mut prev = REPS;
        let mut prev0 = false;
        let mut prun = 0usize;

        for sq in seqs {
            let run = sq.lit as usize;
            let len = sq.len as usize;
            let kind = (sq.dist as usize).min(REPS);
            let is_r0 = run == 0;
            let r0c = (prev * 4 + prun) * 4 + (pos & 3);
            if is_r0 {
                ea.bit::<R2>(&mut m.run0[r0c], 0);
            } else {
                ea.bit::<R2>(&mut m.run0[r0c], 1);
                let rc = prev * 4 + prun;
                enc_val::<R_LO, R_MID, R_AL, AVX2>(
                    &mut eb,
                    &mut ea,
                    &mut raw,
                    &mut m.run_lo[rc],
                    &mut m.run_mid[rc],
                    &mut m.run_h1[prev],
                    &mut m.run_h2[(run - 1).saturating_sub(14).min(255) >> 4],
                    (run - 1) as u32,
                );
            }
            let p_after = pos + run;
            let rep_ctx = (prev * 4 + is_r0 as usize + 2 * prev0 as usize) * 4 + (p_after & 3);
            let v = (len - MIN_MATCH) as u32;
            if kind < REPS {
                eb.bit::<R2>(&mut m.is_rep[rep_ctx], 1);
                ea.cdf8::<4, R2>(&mut m.rep_k[prev * 2 + is_r0 as usize], kind);
                let mc = kind * 8 + (p_after & 7);
                enc_val::<R_LO, R_MID, R_AL, AVX2>(
                    &mut eb,
                    &mut ea,
                    &mut raw,
                    &mut m.mlen_lo[mc],
                    &mut m.mlen_mid[mc],
                    &mut m.mlen_h1[kind],
                    &mut m.mlen_h2[(v.saturating_sub(14).min(255) >> 4) as usize],
                    v,
                );
            } else {
                eb.bit::<R2>(&mut m.is_rep[rep_ctx], 0);
                let mc = REPS * 8 + (p_after & 7);
                enc_val::<R_LO, R_MID, R_AL, AVX2>(
                    &mut ea,
                    &mut eb,
                    &mut raw,
                    &mut m.mlen_lo[mc],
                    &mut m.mlen_mid[mc],
                    &mut m.mlen_h1[REPS],
                    &mut m.mlen_h2[(v.saturating_sub(14).min(255) >> 4) as usize],
                    v,
                );
                let d = (sq.dist as usize - REPS - 1) as u32;
                let ls = SLOT_CTX[(v as usize).min(15)] as usize;
                let slot = slot_of(d);
                let shi = (slot >> 3) as usize;
                let slo = (slot & 7) as usize;
                eb.cdf8::<8, R_SL>(&mut m.slot_hi[ls], shi);
                ea.cdf8::<8, R_SL>(&mut m.slot_lo[ls][shi], slo);
                if slot >= 4 {
                    let fb = (slot >> 1) - 1;
                    let base = (2 | (slot & 1)) << fb;
                    let r = d - base;
                    if slot >= 14 {
                        raw.direct(r >> 4, fb - 4);
                        eb.cdf16::<R_AL, AVX2>(&mut m.align[p_after & 3], (r & 15) as usize);
                    } else if slot >= 12 {
                        raw.direct(r >> 4, 1);
                        eb.cdf16::<R_AL, AVX2>(&mut m.spec_hi[(slot - 10) as usize], (r & 15) as usize);
                    } else if slot >= 10 {
                        eb.cdf16::<R_AL, AVX2>(&mut m.spec_hi[(slot - 10) as usize], r as usize);
                    } else if slot >= 8 {
                        eb.cdf8::<8, R_SL>(&mut m.spec_lo[(slot - 4) as usize], r as usize);
                    } else if slot >= 6 {
                        eb.cdf8::<4, R_SL>(&mut m.spec_lo[(slot - 4) as usize], r as usize);
                    } else {
                        eb.cdf8::<2, R_SL>(&mut m.spec_lo[(slot - 4) as usize], r as usize);
                    }
                }
            }
            pos += run + len;
            prev = kind;
            prev0 = is_r0;
            prun = run.min(3);
        }

        let (oa, ob, rw) = (ea.finish(), eb.finish(), raw.finish());
        out.clear();
        out.reserve(1 + oa.len() + ob.len() + rw.len() + 24);
        out.push(mode);
        crate::container::write_varint(out, oa.len() as u64);
        crate::container::write_varint(out, ob.len() as u64);
        out.extend_from_slice(&oa);
        out.extend_from_slice(&ob);
        out.extend_from_slice(&rw);

        give_model(m);
        ENC_BUFS.with(|x| *x.borrow_mut() = (oa, ob, rw));
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn encode_with_rates_avx2<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32>(
        seqs: &[Seq],
        mode: u8,
        out: &mut Vec<u8>,
    ) {
        encode_with_rates_body::<R2, R_LO, R_MID, R_SL, R_AL, true>(seqs, mode, out);
    }

    fn encode_with_rates_into<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32>(
        seqs: &[Seq],
        mode: u8,
        out: &mut Vec<u8>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
        {
            unsafe { encode_with_rates_avx2::<R2, R_LO, R_MID, R_SL, R_AL>(seqs, mode, out) };
            return;
        }
        encode_with_rates_body::<R2, R_LO, R_MID, R_SL, R_AL, false>(seqs, mode, out);
    }

    #[cfg(test)]
    fn encode_with_rates<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32>(
        seqs: &[Seq],
        mode: u8,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        encode_with_rates_into::<R2, R_LO, R_MID, R_SL, R_AL>(seqs, mode, &mut out);
        out
    }

    pub fn encode_into(seqs: &[Seq], out: &mut Vec<u8>) {
        if choose_mode(seqs) == 0 {
            encode_with_rates_into::<5, 6, 6, 6, 7>(seqs, 0, out);
        } else {
            encode_with_rates_into::<6, 7, 7, 7, 8>(seqs, 1, out);
        }
    }

    #[cfg(test)]
    pub fn encode(seqs: &[Seq]) -> Vec<u8> {
        let mut out = Vec::new();
        encode_into(seqs, &mut out);
        out
    }

    // ---------------------------------------------------------------- decoder (15-bit EC)

    #[derive(Clone, Copy)]
    struct EcDec<'a> {
        ptr: *const u8,
        end: *const u8,
        over: usize,
        rng: u32,
        dif: u64,
        cnt: i32,
        _mark: std::marker::PhantomData<&'a [u8]>,
    }

    impl<'a> EcDec<'a> {
        fn new(s: &'a [u8]) -> EcDec<'a> {
            let skip = s.len().min(4);
            let mut d = EcDec {
                ptr: unsafe { s.as_ptr().add(skip) },
                end: unsafe { s.as_ptr().add(s.len()) },
                over: 4 - skip,
                rng: RNG_MAX,
                dif: 0,
                cnt: 32,
                _mark: std::marker::PhantomData,
            };
            let w0 = d.word_safe() as u64;
            let w1 = d.word_safe() as u64;
            d.dif = (w0 << 32) | w1;
            // the symbol decoders rely on dif < rng << 49, which every step keeps; only a
            // damaged stream starts out past it: it reads as zeros and counts as overrun
            if d.dif >> 49 >= RNG_MAX as u64 {
                d.dif = 0;
                d.over = 13;
            }
            d
        }

        #[inline(always)]
        fn rem(&self) -> usize {
            unsafe { self.end.offset_from(self.ptr) as usize }
        }

        #[inline(always)]
        fn overrun(&self) -> bool {
            self.over > 12
        }

        #[cold]
        #[inline(never)]
        fn word_safe(&mut self) -> u32 {
            let mut b = [0u8; 4];
            for x in &mut b {
                if self.ptr < self.end {
                    *x = unsafe { *self.ptr };
                    self.ptr = unsafe { self.ptr.add(1) };
                } else {
                    self.over += 1;
                }
            }
            u32::from_be_bytes(b)
        }

        #[inline(always)]
        fn renorm<const FAST: bool>(&mut self, lo: u32, hi: u32) {
            self.dif -= (lo as u64) << 49;
            self.rng = hi - lo;
            // safety: rng = hi - lo >= 1 is guaranteed by strictly monotonic CDFs and rng >= 16384
            let sh = unsafe { std::num::NonZeroU32::new_unchecked(self.rng) }.leading_zeros() - 17;
            self.rng <<= sh;
            self.dif <<= sh;
            self.cnt -= sh as i32;
            if self.cnt < 0 {
                let w = if FAST {
                    let v = unsafe { (self.ptr as *const u32).read_unaligned() }.to_be();
                    self.ptr = unsafe { self.ptr.add(4) };
                    v
                } else {
                    self.word_safe()
                };
                self.dif |= (w as u64) << ((-self.cnt) as u32);
                self.cnt += 32;
            }
        }

        #[inline(always)]
        fn bit<const FAST: bool, const RATE: i32>(&mut self, p0: &mut u16) -> u32 {
            let p = *p0 as u32;
            let bnd = (self.rng * p) >> PROB_BITS;
            let val = (self.dif >> 49) as u32;
            let b = (val >= bnd) as u32;
            let (lo, hi) = if b == 0 { (0, bnd) } else { (bnd, self.rng) };
            let t = if b == 0 { SCALE - 1 } else { 1u32 << RATE };
            *p0 = (p as i32 + ((t as i32 - p as i32) >> RATE)) as u16;
            self.renorm::<FAST>(lo, hi);
            b
        }

        #[cfg(test)]
        fn cdf8_scalar<const FAST: bool, const M: usize, const RATE: i32>(&mut self, cdf: &mut Cdf8) -> usize {
            let val = (self.dif >> 49) as u16;
            let mut b = [0u16; 8];
            for k in 0..8 {
                b[k] = ((self.rng * cdf.0[k] as u32) >> PROB_BITS) as u16;
            }
            let mut sym = M - 1;
            for k in 0..M {
                if b[k] > val {
                    sym = k;
                    break;
                }
            }
            let lo = if sym == 0 { 0 } else { b[sym - 1] as u32 };
            let hi = b[sym] as u32;
            update_cdf8_scalar::<M, RATE>(cdf, sym);
            self.renorm::<FAST>(lo, hi);
            sym
        }

        #[cfg(test)]
        fn cdf16_scalar<const FAST: bool, const RATE: i32>(&mut self, cdf: &mut Cdf16) -> usize {
            let val = (self.dif >> 49) as u16;
            let mut b = [0u16; 16];
            for k in 0..16 {
                b[k] = ((self.rng * cdf.0[k] as u32) >> PROB_BITS) as u16;
            }
            let mut sym = 15usize;
            for k in 0..16 {
                if b[k] > val {
                    sym = k;
                    break;
                }
            }
            let lo = if sym == 0 { 0 } else { b[sym - 1] as u32 };
            let hi = b[sym] as u32;
            update_cdf16_scalar::<RATE>(cdf, sym);
            self.renorm::<FAST>(lo, hi);
            sym
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,bmi1,bmi2")]
        #[inline]
        unsafe fn cdf8_avx2<const FAST: bool, const M: usize, const RATE: i32>(&mut self, cdf: &mut Cdf8) -> usize {
            use std::arch::x86_64::*;
            let val = (self.dif >> 49) as u16;
            let (sym, lo, hi) = unsafe {
                let p = cdf.0.as_mut_ptr() as *mut __m128i;
                let v_cdf = _mm_load_si128(p);
                let v_rng2 = _mm_set1_epi16((self.rng << 1) as i16);
                let v_bnd = _mm_mulhi_epu16(v_rng2, _mm_slli_epi16(v_cdf, 1));
                let cmp = _mm_cmpgt_epi16(v_bnd, _mm_set1_epi16(val as i16));
                let sym = (_mm_movemask_epi8(cmp) as u32).trailing_zeros() as usize >> 1;
                // Extract (lo, hi) straight from `v_bnd` via 1-cycle `pshufb` (no branch, no scalar `imul`!)
                let shuf = _mm_load_si128(LO_HI_SHUF.0.get_unchecked(sym).as_ptr() as *const __m128i);
                let lh = _mm_cvtsi128_si32(_mm_shuffle_epi8(v_bnd, shuf)) as u32;
                let lo = lh & 0xFFFF;
                let hi = lh >> 16;
                let t = _mm_loadu_si128(Target8::<M, RATE>::TABLE.get_unchecked(sym).as_ptr() as *const __m128i);
                let nv = _mm_add_epi16(v_cdf, _mm_srai_epi16::<RATE>(_mm_sub_epi16(t, v_cdf)));
                _mm_store_si128(p, nv);
                (sym, lo, hi)
            };
            self.renorm::<FAST>(lo, hi);
            sym
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,bmi1,bmi2")]
        #[inline]
        unsafe fn cdf16_avx2<const FAST: bool, const RATE: i32>(&mut self, cdf: &mut Cdf16) -> usize {
            use std::arch::x86_64::*;
            let val = (self.dif >> 49) as u16;
            let (sym, lo, hi) = unsafe {
                let p = cdf.0.as_mut_ptr() as *mut __m256i;
                let v_cdf = _mm256_load_si256(p);
                let v_rng2 = _mm256_set1_epi16((self.rng << 1) as i16);
                let v_bnd = _mm256_mulhi_epu16(v_rng2, _mm256_slli_epi16(v_cdf, 1));
                let cmp = _mm256_cmpgt_epi16(v_bnd, _mm256_set1_epi16(val as i16));
                let sym = (_mm256_movemask_epi8(cmp) as u32).trailing_zeros() as usize >> 1;
                let lo128 = _mm256_castsi256_si128(v_bnd);
                let hi128 = _mm256_extracti128_si256::<1>(v_bnd);
                let (lo, hi) = if sym < 8 {
                    let shuf = _mm_load_si128(LO_HI_SHUF.0.get_unchecked(sym).as_ptr() as *const __m128i);
                    let lh = _mm_cvtsi128_si32(_mm_shuffle_epi8(lo128, shuf)) as u32;
                    (lh & 0xFFFF, lh >> 16)
                } else {
                    let prev_hi = _mm_alignr_epi8::<14>(hi128, lo128);
                    let sh = _mm_load_si128(U16_LANE_SHUF.0.get_unchecked(sym - 8).as_ptr() as *const __m128i);
                    let lo = _mm_cvtsi128_si32(_mm_shuffle_epi8(prev_hi, sh)) as u32 & 0xFFFF;
                    let hi = _mm_cvtsi128_si32(_mm_shuffle_epi8(hi128, sh)) as u32 & 0xFFFF;
                    (lo, hi)
                };
                let t = _mm256_load_si256(target16_row::<RATE>(sym).as_ptr() as *const __m256i);
                _mm256_store_si256(p, _mm256_add_epi16(v_cdf, _mm256_srai_epi16::<RATE>(_mm256_sub_epi16(t, v_cdf))));
                (sym, lo, hi)
            };
            self.renorm::<FAST>(lo, hi);
            sym
        }

        #[inline(always)]
        fn cdf8<const FAST: bool, const M: usize, const RATE: i32, const AVX2: bool>(&mut self, cdf: &mut Cdf8) -> usize {
            #[cfg(target_arch = "x86_64")]
            if AVX2 {
                return unsafe { self.cdf8_avx2::<FAST, M, RATE>(cdf) };
            }
            let val = (self.dif >> 49) as u16;
            #[cfg(target_arch = "x86_64")]
            let (sym, lo, hi) = unsafe {
                use std::arch::x86_64::*;
                let p = cdf.0.as_mut_ptr() as *mut __m128i;
                let v_cdf = _mm_load_si128(p);
                let v_rng2 = _mm_set1_epi16((self.rng << 1) as i16);
                let v_bnd = _mm_mulhi_epu16(v_rng2, _mm_slli_epi16(v_cdf, 1));
                let cmp = _mm_cmpgt_epi16(v_bnd, _mm_set1_epi16(val as i16));
                // cdf[M - 1] == 16384 => b[M - 1] == rng > val, so tzcnt >> 1 is strictly < M.
                let sym = (_mm_movemask_epi8(cmp) as u32).trailing_zeros() as usize >> 1;
                let lo = if sym == 0 {
                    0
                } else {
                    (self.rng * *cdf.0.get_unchecked(sym - 1) as u32) >> PROB_BITS
                };
                let hi = (self.rng * *cdf.0.get_unchecked(sym) as u32) >> PROB_BITS;
                let t = _mm_loadu_si128(Target8::<M, RATE>::TABLE.get_unchecked(sym).as_ptr() as *const __m128i);
                let nv = _mm_add_epi16(v_cdf, _mm_srai_epi16::<RATE>(_mm_sub_epi16(t, v_cdf)));
                _mm_store_si128(p, nv);
                (sym, lo, hi)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let (sym, lo, hi) = {
                let mut b = [0u16; 8];
                for k in 0..8 {
                    b[k] = ((self.rng * cdf.0[k] as u32) >> PROB_BITS) as u16;
                }
                let mut sym = M - 1;
                for k in 0..M {
                    if b[k] > val {
                        sym = k;
                        break;
                    }
                }
                let lo = if sym == 0 { 0 } else { b[sym - 1] as u32 };
                let hi = b[sym] as u32;
                update_cdf8_scalar::<M, RATE>(cdf, sym);
                (sym, lo, hi)
            };
            self.renorm::<FAST>(lo, hi);
            sym
        }

        #[inline(always)]
        fn cdf16<const FAST: bool, const RATE: i32, const AVX2: bool>(&mut self, cdf: &mut Cdf16) -> usize {
            #[cfg(target_arch = "x86_64")]
            if AVX2 {
                return unsafe { self.cdf16_avx2::<FAST, RATE>(cdf) };
            }
            let val = (self.dif >> 49) as u16;
            #[cfg(target_arch = "x86_64")]
            let (sym, lo, hi) = unsafe {
                use std::arch::x86_64::*;
                let p = cdf.0.as_mut_ptr() as *mut __m128i;
                let v_cdf0 = _mm_load_si128(p);
                let v_cdf1 = _mm_load_si128(p.add(1));
                let v_rng2 = _mm_set1_epi16((self.rng << 1) as i16);
                let v_val = _mm_set1_epi16(val as i16);
                let v_bnd0 = _mm_mulhi_epu16(v_rng2, _mm_slli_epi16(v_cdf0, 1));
                let v_bnd1 = _mm_mulhi_epu16(v_rng2, _mm_slli_epi16(v_cdf1, 1));
                let m0 = _mm_movemask_epi8(_mm_cmpgt_epi16(v_bnd0, v_val)) as u32;
                let m1 = _mm_movemask_epi8(_mm_cmpgt_epi16(v_bnd1, v_val)) as u32;
                let mask = m0 | (m1 << 16);
                // cdf[15] == 16384 => b[15] == rng > val, so tzcnt >> 1 is strictly < 16.
                let sym = mask.trailing_zeros() as usize >> 1;
                let lo = if sym == 0 {
                    0
                } else {
                    (self.rng * *cdf.0.get_unchecked(sym - 1) as u32) >> PROB_BITS
                };
                let hi = (self.rng * *cdf.0.get_unchecked(sym) as u32) >> PROB_BITS;
                let tp = target16_row::<RATE>(sym).as_ptr() as *const __m128i;
                let t0 = _mm_loadu_si128(tp);
                let t1 = _mm_loadu_si128(tp.add(1));
                _mm_store_si128(p, _mm_add_epi16(v_cdf0, _mm_srai_epi16::<RATE>(_mm_sub_epi16(t0, v_cdf0))));
                _mm_store_si128(p.add(1), _mm_add_epi16(v_cdf1, _mm_srai_epi16::<RATE>(_mm_sub_epi16(t1, v_cdf1))));
                (sym, lo, hi)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let (sym, lo, hi) = {
                let mut b = [0u16; 16];
                for k in 0..16 {
                    b[k] = ((self.rng * cdf.0[k] as u32) >> PROB_BITS) as u16;
                }
                let mut sym = 15usize;
                for k in 0..16 {
                    if b[k] > val {
                        sym = k;
                        break;
                    }
                }
                let lo = if sym == 0 { 0 } else { b[sym - 1] as u32 };
                let hi = b[sym] as u32;
                update_cdf16_scalar::<RATE>(cdf, sym);
                (sym, lo, hi)
            };
            self.renorm::<FAST>(lo, hi);
            sym
        }
    }

    const BATCH_SEQS: usize = 128;

    #[inline(always)]
    fn direct_bits(raw: &[u8], rpos: &mut usize, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let k = *rpos >> 3;
        let w = if k + 8 <= raw.len() {
            // safety: k + 8 <= raw.len()
            unsafe { (raw.as_ptr().add(k) as *const u64).read_unaligned() }.to_le()
        } else {
            let mut t = [0u8; 8];
            if k < raw.len() {
                let r = &raw[k..];
                t[..r.len()].copy_from_slice(r);
            }
            u64::from_le_bytes(t)
        };
        let sh = *rpos & 7;
        *rpos += n as usize;
        ((w >> sh) & ((1u64 << n) - 1)) as u32
    }

    #[cold]
    #[inline(never)]
    fn dec_val_high<const FAST: bool, const R_AL: i32, const A_FIRST: bool, const AVX2: bool>(
        a: &mut EcDec<'_>,
        b: &mut EcDec<'_>,
        raw: &[u8],
        rpos: &mut usize,
        h1: &mut Cdf16,
        h2_arr: &mut [Cdf16; 16],
        bad: &mut bool,
    ) -> Option<u32> {
        let hi = if A_FIRST { a.cdf16::<FAST, R_AL, AVX2>(h1) } else { b.cdf16::<FAST, R_AL, AVX2>(h1) };
        let lw = if A_FIRST {
            b.cdf16::<FAST, R_AL, AVX2>(&mut h2_arr[hi])
        } else {
            a.cdf16::<FAST, R_AL, AVX2>(&mut h2_arr[hi])
        };
        let x2 = ((hi << 4) | lw) as u32;
        if x2 < 255 {
            Some(14 + x2)
        } else {
            let n = direct_bits(raw, rpos, 5);
            if n == 0 || n > 30 {
                *bad = true;
                return None;
            }
            let y = (1u32 << (n - 1)) | direct_bits(raw, rpos, n - 1);
            Some(14 + 255 + y - 1)
        }
    }

    #[inline(always)]
    fn dec_val<const FAST: bool, const R_LO: i32, const R_MID: i32, const R_AL: i32, const A_FIRST: bool, const AVX2: bool>(
        a: &mut EcDec<'_>,
        b: &mut EcDec<'_>,
        raw: &[u8],
        rpos: &mut usize,
        lo: &mut Cdf8,
        mid: &mut Cdf8,
        h1: &mut Cdf16,
        h2_arr: &mut [Cdf16; 16],
        bad: &mut bool,
    ) -> Option<u32> {
        let s0 = if A_FIRST { a.cdf8::<FAST, 8, R_LO, AVX2>(lo) } else { b.cdf8::<FAST, 8, R_LO, AVX2>(lo) };
        if s0 < 7 {
            return Some(s0 as u32);
        }
        let s1 = if A_FIRST { b.cdf8::<FAST, 8, R_MID, AVX2>(mid) } else { a.cdf8::<FAST, 8, R_MID, AVX2>(mid) };
        if s1 < 7 {
            return Some(7 + s1 as u32);
        }
        dec_val_high::<FAST, R_AL, A_FIRST, AVX2>(a, b, raw, rpos, h1, h2_arr, bad)
    }

    #[inline(always)]
    fn step_seq<const FAST: bool, const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32, const AVX2: bool>(
        a: &mut EcDec<'_>,
        b: &mut EcDec<'_>,
        raw: &[u8],
        rpos: &mut usize,
        m: &mut Model,
        pos: &mut usize,
        prev: &mut usize,
        prev0: &mut bool,
        prun: &mut usize,
        bad: &mut bool,
    ) -> Option<Seq> {
        let r0c = (*prev * 4 + *prun) * 4 + (*pos & 3);
        let run = if a.bit::<FAST, R2>(&mut m.run0[r0c]) == 0 {
            0u32
        } else {
            let rc = *prev * 4 + *prun;
            let x = dec_val::<FAST, R_LO, R_MID, R_AL, false, AVX2>(
                a,
                b,
                raw,
                rpos,
                &mut m.run_lo[rc],
                &mut m.run_mid[rc],
                &mut m.run_h1[*prev],
                &mut m.run_h2,
                bad,
            )?;
            1 + x
        };
        let p_after = pos.wrapping_add(run as usize);
        let is_r0 = run == 0;
        let rep_ctx = (*prev * 4 + is_r0 as usize + 2 * *prev0 as usize) * 4 + (p_after & 3);
        let (v, kind, dist) = if b.bit::<FAST, R2>(&mut m.is_rep[rep_ctx]) != 0 {
            let k = a.cdf8::<FAST, 4, R2, AVX2>(&mut m.rep_k[*prev * 2 + is_r0 as usize]);
            let mc = k * 8 + (p_after & 7);
            let v = dec_val::<FAST, R_LO, R_MID, R_AL, false, AVX2>(
                a,
                b,
                raw,
                rpos,
                &mut m.mlen_lo[mc],
                &mut m.mlen_mid[mc],
                &mut m.mlen_h1[k],
                &mut m.mlen_h2,
                bad,
            )?;
            (v, k, k as u32)
        } else {
            let mc = REPS * 8 + (p_after & 7);
            let v = dec_val::<FAST, R_LO, R_MID, R_AL, true, AVX2>(
                a,
                b,
                raw,
                rpos,
                &mut m.mlen_lo[mc],
                &mut m.mlen_mid[mc],
                &mut m.mlen_h1[REPS],
                &mut m.mlen_h2,
                bad,
            )?;
            let ls = SLOT_CTX[(v as usize).min(15)] as usize;
            let shi = b.cdf8::<FAST, 8, R_SL, AVX2>(&mut m.slot_hi[ls]);
            let slo = a.cdf8::<FAST, 8, R_SL, AVX2>(&mut m.slot_lo[ls][shi]);
            let slot = ((shi << 3) | slo) as u32;
            let d = if slot < 4 {
                slot
            } else {
                let fb = (slot >> 1) - 1;
                let base = (2 | (slot & 1)) << fb;
                let r = if slot >= 14 {
                    (direct_bits(raw, rpos, fb - 4) << 4) | b.cdf16::<FAST, R_AL, AVX2>(&mut m.align[p_after & 3]) as u32
                } else if slot >= 12 {
                    (direct_bits(raw, rpos, 1) << 4) | b.cdf16::<FAST, R_AL, AVX2>(&mut m.spec_hi[(slot - 10) as usize]) as u32
                } else if slot >= 10 {
                    b.cdf16::<FAST, R_AL, AVX2>(&mut m.spec_hi[(slot - 10) as usize]) as u32
                } else if slot >= 8 {
                    b.cdf8::<FAST, 8, R_SL, AVX2>(&mut m.spec_lo[(slot - 4) as usize]) as u32
                } else if slot >= 6 {
                    b.cdf8::<FAST, 4, R_SL, AVX2>(&mut m.spec_lo[(slot - 4) as usize]) as u32
                } else {
                    b.cdf8::<FAST, 2, R_SL, AVX2>(&mut m.spec_lo[(slot - 4) as usize]) as u32
                };
                base + r
            };
            (v, REPS, (REPS as u32) + d + 1)
        };
        *pos = p_after.wrapping_add((v + MIN_MATCH as u32) as usize);
        *prev = kind;
        *prev0 = is_r0;
        *prun = (run as usize).min(3);
        Some(Seq { lit: run, len: v + MIN_MATCH as u32, dist })
    }

    #[cold]
    #[inline(never)]
    fn step_seq_slow<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32, const AVX2: bool>(
        a: &mut EcDec<'_>,
        b: &mut EcDec<'_>,
        raw: &[u8],
        rpos: &mut usize,
        m: &mut Model,
        pos: &mut usize,
        prev: &mut usize,
        prev0: &mut bool,
        prun: &mut usize,
        bad: &mut bool,
    ) -> Option<Seq> {
        step_seq::<false, R2, R_LO, R_MID, R_SL, R_AL, AVX2>(a, b, raw, rpos, m, pos, prev, prev0, prun, bad)
    }

    /// Register-resident batch sequence decoder using two alternating 15-bit range decoders.
    pub struct Dec<'a> {
        a: EcDec<'a>,
        b: EcDec<'a>,
        raw: &'a [u8],
        rpos: usize,
        m: Option<Box<Model>>,
        mode: u8,
        bad: bool,
        prev: usize,
        prev0: bool,
        prun: usize,
        pos: usize,
        rem_seqs: usize,
        buf: [Seq; BATCH_SEQS],
        bi: usize,
        bn: usize,
    }

    impl Drop for Dec<'_> {
        fn drop(&mut self) {
            if let Some(m) = self.m.take() {
                give_model(m);
            }
        }
    }

    impl<'a> Dec<'a> {
        pub fn new(s: &'a [u8], n_seq: usize) -> Dec<'a> {
            let Some((&mode, mut r)) = s.split_first() else {
                return Dec {
                    a: EcDec::new(&[]),
                    b: EcDec::new(&[]),
                    raw: &[],
                    rpos: 0,
                    m: Some(take_model()),
                    mode: 0,
                    bad: n_seq > 0,
                    prev: REPS,
                    prev0: false,
                    prun: 0,
                    pos: 0,
                    rem_seqs: 0,
                    buf: [Seq { lit: 0, len: 0, dist: 0 }; BATCH_SEQS],
                    bi: 0,
                    bn: 0,
                };
            };
            let bad = mode > 1;
            let na = crate::container::read_varint(&mut r).unwrap_or(0) as usize;
            let nb = crate::container::read_varint(&mut r).unwrap_or(0) as usize;
            let na = na.min(r.len());
            let (sa, r) = r.split_at(na);
            let (sb, raw) = r.split_at(nb.min(r.len()));
            Dec {
                a: EcDec::new(sa),
                b: EcDec::new(sb),
                raw,
                rpos: 0,
                m: Some(take_model()),
                mode,
                bad,
                prev: REPS,
                prev0: false,
                prun: 0,
                pos: 0,
                rem_seqs: n_seq,
                buf: [Seq { lit: 0, len: 0, dist: 0 }; BATCH_SEQS],
                bi: 0,
                bn: 0,
            }
        }

        pub fn overrun(&self) -> bool {
            self.bad || self.a.overrun() || self.b.overrun() || self.rpos > self.raw.len() * 8
        }

        #[inline(always)]
        fn fill_batch_body<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32, const AVX2: bool>(
            &mut self,
            want: usize,
        ) -> Option<Seq> {
            let mut a = self.a;
            let mut b = self.b;
            let raw = self.raw;
            let mut rpos = self.rpos;
            let mut pos = self.pos;
            let mut prev = self.prev;
            let mut prev0 = self.prev0;
            let mut prun = self.prun;
            let mut bad = false;
            let m_ptr: *mut Model = &mut **self.m.as_mut().unwrap();
            let m = unsafe { &mut *m_ptr };
            for k in 0..want {
                let sq = if a.rem() >= 20 && b.rem() >= 20 {
                    step_seq::<true, R2, R_LO, R_MID, R_SL, R_AL, AVX2>(
                        &mut a, &mut b, raw, &mut rpos, m, &mut pos, &mut prev, &mut prev0, &mut prun, &mut bad,
                    )
                } else {
                    step_seq_slow::<R2, R_LO, R_MID, R_SL, R_AL, AVX2>(
                        &mut a, &mut b, raw, &mut rpos, m, &mut pos, &mut prev, &mut prev0, &mut prun, &mut bad,
                    )
                };
                let Some(q) = sq else {
                    self.bad = true;
                    self.a = a;
                    self.b = b;
                    self.rpos = rpos;
                    self.pos = pos;
                    self.prev = prev;
                    self.prev0 = prev0;
                    self.prun = prun;
                    self.bi = 0;
                    self.bn = 0;
                    self.rem_seqs = 0;
                    return None;
                };
                unsafe { *self.buf.get_unchecked_mut(k) = q };
            }
            self.a = a;
            self.b = b;
            self.rpos = rpos;
            self.pos = pos;
            self.prev = prev;
            self.prev0 = prev0;
            self.prun = prun;
            self.rem_seqs -= want;
            self.bn = want;
            self.bi = 1;
            Some(unsafe { *self.buf.get_unchecked(0) })
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,bmi1,bmi2")]
        #[inline(never)]
        unsafe fn fill_batch_avx2<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32>(
            &mut self,
            want: usize,
        ) -> Option<Seq> {
            self.fill_batch_body::<R2, R_LO, R_MID, R_SL, R_AL, true>(want)
        }

        #[inline(never)]
        fn fill_batch<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32>(
            &mut self,
            want: usize,
        ) -> Option<Seq> {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("bmi1")
                && std::arch::is_x86_feature_detected!("bmi2")
            {
                return unsafe { self.fill_batch_avx2::<R2, R_LO, R_MID, R_SL, R_AL>(want) };
            }
            self.fill_batch_body::<R2, R_LO, R_MID, R_SL, R_AL, false>(want)
        }

        #[cold]
        #[inline(never)]
        fn refill(&mut self) -> Option<Seq> {
            if self.bad || self.rem_seqs == 0 {
                return None;
            }
            let want = self.rem_seqs.min(BATCH_SEQS);
            if self.mode == 0 {
                self.fill_batch::<5, 6, 6, 6, 7>(want)
            } else {
                self.fill_batch::<6, 7, 7, 7, 8>(want)
            }
        }

        /// Decodes the next sequence at stream position `_pos`.
        #[inline(always)]
        pub fn seq(&mut self, _pos: usize) -> Option<Seq> {
            if self.bi < self.bn {
                let q = unsafe { *self.buf.get_unchecked(self.bi) };
                self.bi += 1;
                return Some(q);
            }
            self.refill()
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn cdf_simd_matches_scalar() {
            fn check8<const M: usize, const RATE: i32>() {
                let mut x = 0x9E37_79B9_7F4A_7C15u64;
                let mut cs = init_cdf8::<M>();
                let mut cv = init_cdf8::<M>();
                let mut raw = [0u8; 4096];
                for b in &mut raw {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *b = (x >> 56) as u8;
                }
                let mut ds = EcDec::new(&raw);
                let mut dv = EcDec::new(&raw);
                #[cfg(target_arch = "x86_64")]
                let mut da = EcDec::new(&raw);
                #[cfg(target_arch = "x86_64")]
                let mut ca = init_cdf8::<M>();
                #[cfg(target_arch = "x86_64")]
                let has_avx2 = std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("bmi1")
                    && std::arch::is_x86_feature_detected!("bmi2");
                for step in 0..2000 {
                    let a = ds.cdf8_scalar::<false, M, RATE>(&mut cs);
                    let b = dv.cdf8::<false, M, RATE, false>(&mut cv);
                    assert_eq!(a, b, "Cdf8 sym mismatch M={M} RATE={RATE} step={step}");
                    assert_eq!(cs.0, cv.0, "Cdf8 state mismatch M={M} RATE={RATE} step={step}");
                    assert_eq!(ds.rng, dv.rng);
                    assert_eq!(ds.dif, dv.dif);
                    assert_eq!(ds.cnt, dv.cnt);
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 {
                        let c = unsafe { da.cdf8_avx2::<false, M, RATE>(&mut ca) };
                        assert_eq!(a, c, "Cdf8 AVX2 sym mismatch M={M} RATE={RATE} step={step}");
                        assert_eq!(cs.0, ca.0, "Cdf8 AVX2 state mismatch M={M} RATE={RATE} step={step}");
                        assert_eq!((ds.rng, ds.dif, ds.cnt), (da.rng, da.dif, da.cnt));
                    }
                    assert_eq!(cv.0[M - 1], SCALE as u16);
                    for k in 0..M {
                        let prev = if k == 0 { 0 } else { cv.0[k - 1] };
                        assert!(cv.0[k] > prev, "Cdf8 non-monotonic M={M} RATE={RATE} step={step} k={k}: {:?}", cv.0);
                    }
                }
            }
            fn check16<const RATE: i32>() {
                let mut x = 0xA076_1D64_78BD_642Fu64;
                let mut cs = init_cdf16();
                let mut cv = init_cdf16();
                let mut raw = [0u8; 4096];
                for b in &mut raw {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *b = (x >> 56) as u8;
                }
                let mut ds = EcDec::new(&raw);
                let mut dv = EcDec::new(&raw);
                #[cfg(target_arch = "x86_64")]
                let mut da = EcDec::new(&raw);
                #[cfg(target_arch = "x86_64")]
                let mut ca = init_cdf16();
                #[cfg(target_arch = "x86_64")]
                let has_avx2 = std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("bmi1")
                    && std::arch::is_x86_feature_detected!("bmi2");
                for step in 0..2000 {
                    let a = ds.cdf16_scalar::<false, RATE>(&mut cs);
                    let b = dv.cdf16::<false, RATE, false>(&mut cv);
                    assert_eq!(a, b, "Cdf16 sym mismatch RATE={RATE} step={step}");
                    assert_eq!(cs.0, cv.0, "Cdf16 state mismatch RATE={RATE} step={step}");
                    assert_eq!(ds.rng, dv.rng);
                    assert_eq!(ds.dif, dv.dif);
                    assert_eq!(ds.cnt, dv.cnt);
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 {
                        let c = unsafe { da.cdf16_avx2::<false, RATE>(&mut ca) };
                        assert_eq!(a, c, "Cdf16 AVX2 sym mismatch RATE={RATE} step={step}");
                        assert_eq!(cs.0, ca.0, "Cdf16 AVX2 state mismatch RATE={RATE} step={step}");
                        assert_eq!((ds.rng, ds.dif, ds.cnt), (da.rng, da.dif, da.cnt));
                    }
                    assert_eq!(cv.0[15], SCALE as u16);
                    for k in 0..16 {
                        let prev = if k == 0 { 0 } else { cv.0[k - 1] };
                        assert!(cv.0[k] > prev, "Cdf16 non-monotonic RATE={RATE} step={step} k={k}: {:?}", cv.0);
                    }
                }
            }
            check8::<2, 5>();
            check8::<2, 6>();
            check8::<2, 7>();
            check8::<2, 8>();
            check8::<4, 5>();
            check8::<4, 6>();
            check8::<4, 7>();
            check8::<4, 8>();
            check8::<8, 5>();
            check8::<8, 6>();
            check8::<8, 7>();
            check8::<8, 8>();
            check16::<5>();
            check16::<6>();
            check16::<7>();
            check16::<8>();
        }

        #[test]
        fn round_trip() {
            let mut x = 7u64;
            for &count in &[0usize, 1, 17, 500, 10_000, 100_000, 150_000] {
                let mut seqs = Vec::with_capacity(count);
                for i in 0..count {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let run = if i % 7 == 0 {
                        (x >> 20) as usize % 5000
                    } else if i % 2 == 0 {
                        0
                    } else {
                        (x >> 40) as usize % 6
                    };
                    let len = MIN_MATCH
                        + if i % 11 == 0 {
                            (x >> 8) as usize % 100_000
                        } else {
                            (x >> 50) as usize % 20
                        };
                    let kind = (x >> 30) as usize % (REPS + 1);
                    let dist = if kind == REPS {
                        REPS + 1 + (x >> 33) as usize % (1 << 24)
                    } else {
                        kind
                    };
                    seqs.push(Seq { lit: run as u32, len: len as u32, dist: dist as u32 });
                }
                if count >= 500 {
                    seqs[0] = Seq { lit: 4_194_303, len: 3, dist: REPS as u32 + 1 };
                    seqs[1] = Seq { lit: 0, len: 4_194_303, dist: REPS as u32 + (1 << 28) };
                    seqs[2] = Seq { lit: 1, len: 4, dist: REPS as u32 + 16 };
                    seqs[3] = Seq { lit: 16, len: 20, dist: REPS as u32 + 255 };
                    seqs[4] = Seq { lit: 0, len: 100, dist: 0 };
                }
                // Test both rate modes explicitly on every size
                for c in [
                    encode_with_rates::<5, 6, 6, 6, 7>(&seqs, 0),
                    encode_with_rates::<6, 7, 7, 7, 8>(&seqs, 1),
                    encode(&seqs),
                ] {
                    let mut d = Dec::new(&c, seqs.len());
                    let mut pos = 0;
                    for &q in &seqs {
                        assert_eq!(d.seq(pos), Some(q), "count={count} pos={pos}");
                        pos += (q.lit + q.len) as usize;
                    }
                    assert!(!d.overrun(), "count={count}");
                }
            }
        }

        #[test]
        fn corrupt_inputs_rejected() {
            let mut x = 19u64;
            let seqs: Vec<Seq> = (0..3000)
                .map(|i| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let kind = (x >> 32) as usize % (REPS + 1);
                    let dist = if kind == REPS { REPS + 1 + (x as usize % 50_000) } else { kind };
                    Seq { lit: (i % 7) as u32, len: MIN_MATCH as u32 + (i % 13) as u32, dist: dist as u32 }
                })
                .collect();
            let c = encode(&seqs);
            for cut in [0, 1, 2, 5, c.len() / 2, c.len() - 1] {
                let mut d = Dec::new(&c[..cut], seqs.len());
                let mut ok = true;
                let mut pos = 0;
                for _ in 0..seqs.len() {
                    match d.seq(pos) {
                        Some(q) => pos += (q.lit + q.len) as usize,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                assert!(!ok || d.overrun(), "cut={cut} should have failed");
            }
            for idx in (0..c.len()).step_by((c.len() / 32).max(1)) {
                let mut bad = c.clone();
                bad[idx] ^= 0xFF;
                let mut d = Dec::new(&bad, seqs.len());
                let mut pos = 0;
                for _ in 0..seqs.len() {
                    match d.seq(pos) {
                        Some(q) => pos = pos.wrapping_add((q.lit + q.len) as usize),
                        None => break,
                    }
                }
            }
            // a coder that starts out of range (its first word all ones) must not be decoded
            for at in 0..c.len() - 4 {
                let mut bad = c.clone();
                bad[at..at + 4].fill(0xFF);
                let mut d = Dec::new(&bad, seqs.len());
                for _ in 0..seqs.len() {
                    if d.seq(0).is_none() {
                        break;
                    }
                }
            }
            assert!(EcDec::new(&[0xFF; 32]).overrun());
        }
    }
}
