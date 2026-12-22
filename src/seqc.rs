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

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Cdf16([u16; 16]);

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
    const TABLE: [[i16; 16]; 16] = make_target16::<RATE>();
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
    let tgt = &Target16::<RATE>::TABLE[sym];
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

#[inline(always)]
fn update_cdf16<const RATE: i32>(cdf: &mut Cdf16, sym: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let p = cdf.0.as_mut_ptr() as *mut __m128i;
        let tp = Target16::<RATE>::TABLE.get_unchecked(sym).as_ptr() as *const __m128i;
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
    fn cdf16<const RATE: i32>(&mut self, cdf: &mut Cdf16, sym: usize) {
        let lo = if sym == 0 { 0 } else { (self.rng * cdf.0[sym - 1] as u32) >> PROB_BITS };
        let hi = (self.rng * cdf.0[sym] as u32) >> PROB_BITS;
        update_cdf16::<RATE>(cdf, sym);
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
fn enc_val<const R_LO: i32, const R_MID: i32, const R_AL: i32>(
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
                e0.cdf16::<R_AL>(h1, hi);
                e1.cdf16::<R_AL>(h2, lw);
            } else {
                e0.cdf16::<R_AL>(h1, 15);
                e1.cdf16::<R_AL>(h2, 15);
                let y = x2 - 255 + 1;
                let n = 32 - y.leading_zeros();
                raw.direct(n, 5);
                raw.direct(y, n - 1);
            }
        }
    }
}

fn encode_with_rates<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32>(
    seqs: &[Seq],
    mode: u8,
) -> Vec<u8> {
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
            enc_val::<R_LO, R_MID, R_AL>(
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
            enc_val::<R_LO, R_MID, R_AL>(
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
            enc_val::<R_LO, R_MID, R_AL>(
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
                    eb.cdf16::<R_AL>(&mut m.align[p_after & 3], (r & 15) as usize);
                } else if slot >= 12 {
                    raw.direct(r >> 4, 1);
                    eb.cdf16::<R_AL>(&mut m.spec_hi[(slot - 10) as usize], (r & 15) as usize);
                } else if slot >= 10 {
                    eb.cdf16::<R_AL>(&mut m.spec_hi[(slot - 10) as usize], r as usize);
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
    let mut out = Vec::with_capacity(1 + oa.len() + ob.len() + rw.len() + 24);
    out.push(mode);
    crate::container::write_varint(&mut out, oa.len() as u64);
    crate::container::write_varint(&mut out, ob.len() as u64);
    out.extend_from_slice(&oa);
    out.extend_from_slice(&ob);
    out.extend_from_slice(&rw);

    give_model(m);
    ENC_BUFS.with(|x| *x.borrow_mut() = (oa, ob, rw));
    out
}

pub fn encode(seqs: &[Seq]) -> Vec<u8> {
    if choose_mode(seqs) == 0 {
        encode_with_rates::<5, 6, 6, 6, 7>(seqs, 0)
    } else {
        encode_with_rates::<6, 7, 7, 7, 8>(seqs, 1)
    }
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

    #[inline(always)]
    fn cdf8<const FAST: bool, const M: usize, const RATE: i32>(&mut self, cdf: &mut Cdf8) -> usize {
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
    fn cdf16<const FAST: bool, const RATE: i32>(&mut self, cdf: &mut Cdf16) -> usize {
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
            let tp = Target16::<RATE>::TABLE.get_unchecked(sym).as_ptr() as *const __m128i;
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
    let w = match raw.get(k..k + 8) {
        Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
        None => {
            let mut t = [0u8; 8];
            if k < raw.len() {
                let r = &raw[k..];
                t[..r.len()].copy_from_slice(r);
            }
            u64::from_le_bytes(t)
        }
    };
    let sh = *rpos & 7;
    *rpos += n as usize;
    ((w >> sh) & ((1u64 << n) - 1)) as u32
}

#[cold]
#[inline(never)]
fn dec_val_high<const FAST: bool, const R_AL: i32, const A_FIRST: bool>(
    a: &mut EcDec<'_>,
    b: &mut EcDec<'_>,
    raw: &[u8],
    rpos: &mut usize,
    h1: &mut Cdf16,
    h2_arr: &mut [Cdf16; 16],
    bad: &mut bool,
) -> Option<u32> {
    let hi = if A_FIRST { a.cdf16::<FAST, R_AL>(h1) } else { b.cdf16::<FAST, R_AL>(h1) };
    let lw = if A_FIRST {
        b.cdf16::<FAST, R_AL>(&mut h2_arr[hi])
    } else {
        a.cdf16::<FAST, R_AL>(&mut h2_arr[hi])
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
fn dec_val<const FAST: bool, const R_LO: i32, const R_MID: i32, const R_AL: i32, const A_FIRST: bool>(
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
    let s0 = if A_FIRST { a.cdf8::<FAST, 8, R_LO>(lo) } else { b.cdf8::<FAST, 8, R_LO>(lo) };
    if s0 < 7 {
        return Some(s0 as u32);
    }
    let s1 = if A_FIRST { b.cdf8::<FAST, 8, R_MID>(mid) } else { a.cdf8::<FAST, 8, R_MID>(mid) };
    if s1 < 7 {
        return Some(7 + s1 as u32);
    }
    dec_val_high::<FAST, R_AL, A_FIRST>(a, b, raw, rpos, h1, h2_arr, bad)
}

#[inline(always)]
fn step_seq<const FAST: bool, const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32>(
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
        let x = dec_val::<FAST, R_LO, R_MID, R_AL, false>(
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
        let k = a.cdf8::<FAST, 4, R2>(&mut m.rep_k[*prev * 2 + is_r0 as usize]);
        let mc = k * 8 + (p_after & 7);
        let v = dec_val::<FAST, R_LO, R_MID, R_AL, false>(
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
        let v = dec_val::<FAST, R_LO, R_MID, R_AL, true>(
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
        let shi = b.cdf8::<FAST, 8, R_SL>(&mut m.slot_hi[ls]);
        let slo = a.cdf8::<FAST, 8, R_SL>(&mut m.slot_lo[ls][shi]);
        let slot = ((shi << 3) | slo) as u32;
        let d = if slot < 4 {
            slot
        } else {
            let fb = (slot >> 1) - 1;
            let base = (2 | (slot & 1)) << fb;
            let r = if slot >= 14 {
                (direct_bits(raw, rpos, fb - 4) << 4) | b.cdf16::<FAST, R_AL>(&mut m.align[p_after & 3]) as u32
            } else if slot >= 12 {
                (direct_bits(raw, rpos, 1) << 4) | b.cdf16::<FAST, R_AL>(&mut m.spec_hi[(slot - 10) as usize]) as u32
            } else if slot >= 10 {
                b.cdf16::<FAST, R_AL>(&mut m.spec_hi[(slot - 10) as usize]) as u32
            } else if slot >= 8 {
                b.cdf8::<FAST, 8, R_SL>(&mut m.spec_lo[(slot - 4) as usize]) as u32
            } else if slot >= 6 {
                b.cdf8::<FAST, 4, R_SL>(&mut m.spec_lo[(slot - 4) as usize]) as u32
            } else {
                b.cdf8::<FAST, 2, R_SL>(&mut m.spec_lo[(slot - 4) as usize]) as u32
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
fn step_seq_slow<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32>(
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
    step_seq::<false, R2, R_LO, R_MID, R_SL, R_AL>(a, b, raw, rpos, m, pos, prev, prev0, prun, bad)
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

    #[inline(never)]
    fn fill_batch<const R2: i32, const R_LO: i32, const R_MID: i32, const R_SL: i32, const R_AL: i32>(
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
                step_seq::<true, R2, R_LO, R_MID, R_SL, R_AL>(
                    &mut a, &mut b, raw, &mut rpos, m, &mut pos, &mut prev, &mut prev0, &mut prun, &mut bad,
                )
            } else {
                step_seq_slow::<R2, R_LO, R_MID, R_SL, R_AL>(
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
            for step in 0..2000 {
                let a = ds.cdf8_scalar::<false, M, RATE>(&mut cs);
                let b = dv.cdf8::<false, M, RATE>(&mut cv);
                assert_eq!(a, b, "Cdf8 sym mismatch M={M} RATE={RATE} step={step}");
                assert_eq!(cs.0, cv.0, "Cdf8 state mismatch M={M} RATE={RATE} step={step}");
                assert_eq!(ds.rng, dv.rng);
                assert_eq!(ds.dif, dv.dif);
                assert_eq!(ds.cnt, dv.cnt);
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
            for step in 0..2000 {
                let a = ds.cdf16_scalar::<false, RATE>(&mut cs);
                let b = dv.cdf16::<false, RATE>(&mut cv);
                assert_eq!(a, b, "Cdf16 sym mismatch RATE={RATE} step={step}");
                assert_eq!(cs.0, cv.0, "Cdf16 state mismatch RATE={RATE} step={step}");
                assert_eq!(ds.rng, dv.rng);
                assert_eq!(ds.dif, dv.dif);
                assert_eq!(ds.cnt, dv.cnt);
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
