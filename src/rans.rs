//! Literal coding using 2-state interleaved 11-bit rANS with automatic per-segment
//! context-mode selection and deterministic integer KL context clustering.
//!
//! Supported segment modes (each segment picks whichever is strictly smallest including
//! its table header):
//! - Mode 0 (`RAW`): raw uncompressed literal bytes (for packed/random data, memcpy speed)
//! - Mode 1 (`ORDER1`): clustered Order-1 on actual previous output byte `out[ol - 1]`
//! - Mode 2 (`DELTA`): delta after match (`d0` by `pos & 3`, `d1` by previous delta class)
//!   + clustered Order-1 on `out[ol - 1]` for later literals
//! - Mode 3 (`POS4_RAW`): 16 contexts `((pos & 3) << 2) | (prev >> 6)`
//! - Mode 4 (`POS4_DELTA`): delta `d0` by `pos & 3` (4 ctx) + `POS4_RAW` (16 ctx)
//!
//! Literals are decoded inline inside the LZ match loop directly into the output buffer,
//! with two interleaved rANS states (`s0`, `s1`) overlapping multiply+renorm of one state
//! with the table lookup of the next.

use crate::container::{read_varint, write_varint};
use crate::seqc::{REPS, Seq};

pub const PROB_BITS: u32 = 11;
pub const SCALE: u32 = 1 << PROB_BITS; // 2048
pub(crate) const MASK: u32 = SCALE - 1;
pub(crate) const RANS_L: u32 = 1 << 16;

/// First literals after a match coded as deltas in `MODE_DELTA`.
pub const DLIT: usize = 8;

const MODE_RAW: u8 = 0;
const MODE_ORDER1: u8 = 1;
const MODE_DELTA: u8 = 2;
const MODE_POS4_RAW: u8 = 3;
const MODE_POS4_DELTA: u8 = 4;
const MODE_ORDER2: u8 = 5;
const MODE_STRIDE2: u8 = 6;
const MODE_STRIDE4: u8 = 7;

/// Target literals per segment when splitting large heterogeneous blocks.
const SEG_TARGET: usize = 256 << 10;
const MAX_SEGS: usize = 8;

/// Miller-Madow finite-sample entropy bias per degree of freedom: 4096 / (2 * ln(2)) ≈ 2955.
pub(crate) const MM_Q12: u64 = 2955;

/// Delta class of the previous `d1` difference (0, ±1, small, large).
pub const D1_CLASS: [u8; 256] = {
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

// ---------------------------------------------------------------- fixed-point log2 (deterministic)

/// Deterministic log2(x) * 4096 for x >= 1 (12 fractional bits, accurate to ~0.002 bits).
/// Used only for mode selection and clustering so output is identical on every CPU.
#[inline(always)]
pub(crate) fn log2_q12(x: u64) -> u64 {
    debug_assert!(x > 0);
    let e = 63 - x.leading_zeros() as u64;
    // Top 8 fractional bits -> 256-entry exact table
    let frac = if e >= 8 { (x >> (e - 8)) & 255 } else { (x << (8 - e)) & 255 };
    (e << 12) + LOG2_FRAC[frac as usize] as u64
}

/// round(log2(1 + i/256) * 4096) for i in 0..256, computed at compile time via rational log.
const LOG2_FRAC: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut i = 1usize;
    while i < 256 {
        // Compute log2(1 + i/256) in fixed point using atanh series:
        // ln((1+z)/(1-z)) = 2 * (z + z^3/3 + z^5/5 + z^7/7) where z = i / (512 + i)
        // Scale by 2^30 for precision.
        let num = (i as u128) << 30;
        let den = (512 + i) as u128;
        let z = num / den; // z * 2^30 (< 2^29 / 3)
        let z2 = (z * z) >> 30;
        let z3 = (z * z2) >> 30;
        let z5 = (z3 * z2) >> 30;
        let z7 = (z5 * z2) >> 30;
        let ln_scaled = 2 * (z + z3 / 3 + z5 / 5 + z7 / 7); // ln(1+i/256) * 2^30
        // 1 / ln(2) * 2^30 = 1549082005
        let log2_q12 = ((ln_scaled * 1_549_082_005u128) >> 48) as u64;
        t[i] = log2_q12 as u16;
        i += 1;
    }
    t
};

/// Single-pass AVX2 Shannon entropy of histogram `f` in Q12 bits:
/// `sum_{c>0} c*(lt - log2(c)) == tot*lt - sum_{c>0} c*log2(c)` (exact integer identity!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1")]
unsafe fn entropy_q12_avx2(f: &[u32; 256]) -> (u64, usize) {
    use std::arch::x86_64::*;
    let ptr = f.as_ptr();
    let zero = _mm256_setzero_si256();
    let mut tot = 0u64;
    let mut nz = 0usize;
    let mut sum_cl = 0u64;
    let mut i = 0usize;
    unsafe {
        while i < 256 {
            let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let z = _mm256_cmpeq_epi32(v, zero);
            let mut m = (!_mm256_movemask_ps(_mm256_castsi256_ps(z))) & 0xFF;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                let c = *ptr.add(i + k) as u64;
                tot += c;
                nz += 1;
                sum_cl += c * log2_q12(c);
            }
            i += 8;
        }
    }
    if tot == 0 || nz <= 1 {
        return (0, nz);
    }
    (tot * log2_q12(tot) - sum_cl, nz)
}

#[cfg(any(test, not(target_arch = "x86_64")))]
fn entropy_q12_scalar(f: &[u32; 256]) -> (u64, usize) {
    let mut tot = 0u64;
    let mut nz = 0usize;
    let mut sum_cl = 0u64;
    for &c in f {
        if c > 0 {
            let c64 = c as u64;
            tot += c64;
            nz += 1;
            sum_cl += c64 * log2_q12(c64);
        }
    }
    if tot == 0 || nz <= 1 {
        return (0, nz);
    }
    (tot * log2_q12(tot) - sum_cl, nz)
}

/// Shannon entropy of histogram `f` in Q12 bits (bits * 4096).
#[inline(never)]
pub(crate) fn entropy_q12(f: &[u32; 256]) -> (u64, usize) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi1") {
        return unsafe { entropy_q12_avx2(f) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    return entropy_q12_scalar(f);
    #[cfg(target_arch = "x86_64")]
    {
        let mut tot = 0u64;
        let mut nz = 0usize;
        let mut sum_cl = 0u64;
        for &c in f {
            if c > 0 {
                let c64 = c as u64;
                tot += c64;
                nz += 1;
                sum_cl += c64 * log2_q12(c64);
            }
        }
        if tot == 0 || nz <= 1 {
            return (0, nz);
        }
        (tot * log2_q12(tot) - sum_cl, nz)
    }
}

// ---------------------------------------------------------------- frequency normalization & tables

/// Precomputed `ceil(2^63 / freq)` for `freq in 1..=2048` (zero 128-bit divisions at runtime!).
const RCP_2048: [u64; 2049] = {
    let mut t = [0u64; 2049];
    let mut f = 1usize;
    while f <= 2048 {
        t[f] = (((1u128 << 63) + f as u128 - 1) / f as u128) as u64;
        f += 1;
    }
    t
};

/// Normalizes symbol counts to sum to `1 << PB` (`PB` in `{10, 11}`), keeping >= 1 for every nonzero symbol.
/// Returns all zeros if `counts` is all zeros.
#[inline(never)]
pub(crate) fn normalize_pb<const PB: u32>(counts: &[u32; 256]) -> [u16; 256] {
    let scale = 1u32 << PB;
    let mut norm = [0u16; 256];
    let mut tot = 0u64;
    let mut nz = 0usize;
    let mut last_s = 0usize;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            tot += c as u64;
            nz += 1;
            last_s = s;
        }
    }
    if tot == 0 {
        return norm;
    }
    if nz == 1 {
        norm[last_s] = scale as u16;
        return norm;
    }
    let mut sum = 0i32;
    let mut active = [0u8; 256];
    let mut na = 0usize;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            let v = ((c as u64 * scale as u64 + tot / 2) / tot).max(1) as u16;
            norm[s] = v;
            sum += v as i32;
            active[na] = s as u8;
            na += 1;
        }
    }
    // Adjust sum to exactly `scale` minimizing KL error (exact integer math; counts < 2^26, norm <= 2048 -> fits u64!)
    while sum < scale as i32 {
        let mut best_s = active[0] as usize;
        let mut best_num = 0u64;
        let mut best_den = 1u64;
        for &sa in &active[..na] {
            let s = sa as usize;
            let num = counts[s] as u64;
            let den = norm[s] as u64;
            if num * best_den > best_num * den {
                best_num = num;
                best_den = den;
                best_s = s;
            }
        }
        norm[best_s] += 1;
        sum += 1;
    }
    while sum > scale as i32 {
        let mut best_s = usize::MAX;
        let mut best_num = u64::MAX;
        let mut best_den = 1u64;
        for &sa in &active[..na] {
            let s = sa as usize;
            if norm[s] <= 1 {
                continue;
            }
            let num = counts[s] as u64;
            let den = (norm[s] - 1) as u64;
            if best_s == usize::MAX || num * best_den < best_num * den {
                best_num = num;
                best_den = den;
                best_s = s;
            }
        }
        norm[best_s] -= 1;
        sum -= 1;
    }
    norm
}

#[inline(always)]
pub(crate) fn normalize_11(counts: &[u32; 256]) -> [u16; 256] {
    normalize_pb::<11>(counts)
}

/// Serializes one normalized `PB`-bit table (`PB in {10, 11}`) compactly (byte-aligned).
/// Format:
/// - `0x00`: empty (unused context, all zeros)
/// - `0x01, sym`: single symbol with freq `1 << PB`
/// - `0x02, ...`: stream stopping as soon as cumulative sum reaches `1 << PB`:
///   - `0..=63`: `b + 1` consecutive zeros
///   - `64..=71`: 2-byte freq `((b - 64) << 8) | next_byte`
///   - `72..=127`: `b - 70` consecutive ones (`2..=57` symbols with freq 1)
///   - `128..=255`: single freq `b - 127` (`1..=128`)
#[inline(never)]
pub(crate) fn write_table_pb<const PB: u32>(out: &mut Vec<u8>, norm: &[u16; 256]) {
    let scale = 1u32 << PB;
    let mut sum = 0u32;
    let mut nz = 0usize;
    let mut last_s = 0usize;
    for (s, &f) in norm.iter().enumerate() {
        if f > 0 {
            sum += f as u32;
            nz += 1;
            last_s = s;
        }
    }
    if sum == 0 {
        out.push(0);
        return;
    }
    if nz == 1 {
        out.push(1);
        out.push(last_s as u8);
        return;
    }
    out.push(2);
    let mut acc = 0u32;
    let mut i = 0usize;
    while i < 256 && acc < scale {
        let f = norm[i];
        if f == 0 {
            let mut run = 1usize;
            while i + run < 256 && norm[i + run] == 0 && run < 64 {
                run += 1;
            }
            out.push((run - 1) as u8);
            i += run;
        } else if f == 1 {
            let mut run = 1usize;
            while i + run < 256 && norm[i + run] == 1 && run < 57 {
                run += 1;
            }
            if run >= 2 {
                out.push((70 + run) as u8);
                acc += run as u32;
                i += run;
            } else {
                out.push(128);
                acc += 1;
                i += 1;
            }
        } else if f <= 128 {
            out.push((127 + f) as u8);
            acc += f as u32;
            i += 1;
        } else {
            out.push((64 + (f >> 8)) as u8);
            out.push((f & 0xFF) as u8);
            acc += f as u32;
            i += 1;
        }
    }
    debug_assert_eq!(acc, scale);
}

#[inline(always)]
pub(crate) fn write_table(out: &mut Vec<u8>, norm: &[u16; 256]) {
    write_table_pb::<11>(out, norm);
}

/// Reads one normalized `PB`-bit table written by `write_table_pb::<PB>`.
pub(crate) fn read_table_pb<const PB: u32>(r: &mut &[u8], norm: &mut [u16; 256]) -> Result<(), String> {
    let scale = 1u32 << PB;
    let e = || "corrupt literal table".to_string();
    norm.fill(0);
    let (&tag, rest) = r.split_first().ok_or_else(e)?;
    *r = rest;
    match tag {
        0 => Ok(()),
        1 => {
            let (&s, rest) = r.split_first().ok_or_else(e)?;
            *r = rest;
            norm[s as usize] = scale as u16;
            Ok(())
        }
        2 => {
            let mut acc = 0u32;
            let mut i = 0usize;
            while acc < scale {
                if i >= 256 {
                    return Err(e());
                }
                let (&b, rest) = r.split_first().ok_or_else(e)?;
                *r = rest;
                if b < 64 {
                    i += b as usize + 1;
                } else if b < 72 {
                    let (&lo, rest) = r.split_first().ok_or_else(e)?;
                    *r = rest;
                    let f = (((b - 64) as u16) << 8) | lo as u16;
                    if f == 0 || acc + f as u32 > scale {
                        return Err(e());
                    }
                    norm[i] = f;
                    acc += f as u32;
                    i += 1;
                } else if b < 128 {
                    let run = (b - 70) as usize;
                    if i + run > 256 || acc + run as u32 > scale {
                        return Err(e());
                    }
                    for k in 0..run {
                        norm[i + k] = 1;
                    }
                    acc += run as u32;
                    i += run;
                } else {
                    let f = (b - 127) as u16;
                    if acc + f as u32 > scale {
                        return Err(e());
                    }
                    norm[i] = f;
                    acc += f as u32;
                    i += 1;
                }
            }
            if i > 256 || acc != scale {
                return Err(e());
            }
            Ok(())
        }
        _ => Err(e()),
    }
}

#[inline(always)]
pub(crate) fn read_table(r: &mut &[u8], norm: &mut [u16; 256]) -> Result<(), String> {
    read_table_pb::<11>(r, norm)
}

/// Encoder per-symbol entry for branchless division-free 10/11-bit rANS (16 bytes).
#[derive(Clone, Copy, Default)]
pub(crate) struct EncSym {
    /// Reciprocal `ceil(2^63 / freq)`; with `x < 2^32`, `(((x as u64) << 1) as u128 * rcp as u128) >> 64 == x / freq`.
    pub(crate) rcp: u64,
    /// `(((RANS_L >> PB) << 16) * freq) - 1`, or `u32::MAX` when `freq == (1 << PB)`.
    pub(crate) max_x: u32,
    /// `scale - freq` (so `(q << PB) + cum + (x - q * freq) == x + cum + q * neg_freq`, saving 2 ops!)
    pub(crate) neg_freq: u16,
    pub(crate) cum: u16,
}

impl EncSym {
    #[inline(always)]
    fn from_freq_pb<const PB: u32>(freq: u16, cum: u16) -> EncSym {
        let scale = 1u32 << PB;
        if freq == 0 {
            return EncSym::default();
        }
        if freq as u32 == scale {
            return EncSym { rcp: RCP_2048[freq as usize], max_x: u32::MAX, neg_freq: 0, cum: 0 };
        }
        let max_x = (((RANS_L as u64 >> PB) << 16) * (freq as u64) - 1) as u32;
        EncSym { rcp: RCP_2048[freq as usize], max_x, neg_freq: scale as u16 - freq, cum }
    }
}

#[inline(never)]
pub(crate) fn build_enc_table_pb<const PB: u32>(norm: &[u16; 256], out: &mut [EncSym; 256]) {
    let mut cum = 0u16;
    for s in 0..256 {
        let f = norm[s];
        out[s] = EncSym::from_freq_pb::<PB>(f, cum);
        cum += f;
    }
}

#[inline(always)]
pub(crate) fn build_enc_table(norm: &[u16; 256], out: &mut [EncSym; 256]) {
    build_enc_table_pb::<11>(norm, out);
}

/// 32-bit Granlund-Montgomery unsigned reciprocal `(m_lo, shr1, shr2)` for exact `x / d`
/// over all `x: u32` and `d in 1..=2048`:
/// `t = ((x as u64 * m_lo as u64) >> 32) as u32; q = (t + ((x - t) >> shr1)) >> shr2`.
#[derive(Clone, Copy)]
struct Rcp32 {
    m_lo: u32,
    shr1: u16,
    shr2: u16,
}

const RCP32_2048: [Rcp32; 2049] = {
    let mut t = [Rcp32 { m_lo: 0, shr1: 0, shr2: 0 }; 2049];
    let mut d = 1usize;
    while d <= 2048 {
        if d == 1 {
            t[d] = Rcp32 { m_lo: 0, shr1: 0, shr2: 0 };
        } else if (d & (d - 1)) == 0 {
            let k = d.trailing_zeros() as u16;
            t[d] = Rcp32 { m_lo: 0, shr1: 1, shr2: k - 1 };
        } else {
            let l = (usize::BITS - d.leading_zeros()) as u32;
            let m_full = ((1u128 << (32 + l)) + d as u128 - 1) / d as u128;
            t[d] = Rcp32 { m_lo: (m_full - (1u128 << 32)) as u32, shr1: 1, shr2: (l - 1) as u16 };
        }
        d += 1;
    }
    t
};

/// 16-byte AVX2-transposable per-symbol entry for 8-way parallel `rans16_encode_o0`.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Enc16Avx {
    max_x_bias: u32,
    m_lo: u32,
    shr_pack: u32, // shr1 | (shr2 << 16)
    cn_pack: u32,  // cum  | (neg_freq << 16)
}

#[cfg(target_arch = "x86_64")]
fn build_enc16_avx<const PB: u32>(norm: &[u16; 256], out: &mut [Enc16Avx; 256]) {
    let scale = 1u32 << PB;
    let mut cum = 0u32;
    for s in 0..256 {
        let f = norm[s] as u32;
        if f == 0 {
            out[s] = Enc16Avx::default();
        } else if f == scale {
            out[s] = Enc16Avx {
                max_x_bias: u32::MAX ^ 0x8000_0000,
                m_lo: 0,
                shr_pack: 0,
                cn_pack: 0,
            };
        } else {
            let max_x = (((RANS_L as u64 >> PB) << 16) * (f as u64) - 1) as u32;
            let r = RCP32_2048[f as usize];
            out[s] = Enc16Avx {
                max_x_bias: max_x ^ 0x8000_0000,
                m_lo: r.m_lo,
                shr_pack: (r.shr1 as u32) | ((r.shr2 as u32) << 16),
                cn_pack: cum | ((scale - f) << 16),
            };
        }
        cum += f;
    }
}

/// Fills one context's `(1 << PB)`-entry decode table: `(sym << 24) | (bias << 12) | freq`.
/// Unused contexts (sum == 0) fill with `0` (detected as corrupt if ever queried).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn build_dec_table_avx2(norm: &[u16; 256], out: &mut [u32]) {
    use std::arch::x86_64::*;
    let ptr = out.as_mut_ptr();
    let v_step = _mm256_setr_epi32(0, 1 << 12, 2 << 12, 3 << 12, 4 << 12, 5 << 12, 6 << 12, 7 << 12);
    let v_inc = _mm256_set1_epi32(8 << 12);
    let mut pos = 0usize;
    for (s, &f) in norm.iter().enumerate() {
        if f == 0 {
            continue;
        }
        let f = f as usize;
        let base = ((s as u32) << 24) | (f as u32);
        let mut bias = 0usize;
        if f >= 8 {
            let mut v = _mm256_add_epi32(_mm256_set1_epi32(base as i32), v_step);
            unsafe {
                while bias + 8 <= f {
                    _mm256_storeu_si256(ptr.add(pos + bias) as *mut __m256i, v);
                    v = _mm256_add_epi32(v, v_inc);
                    bias += 8;
                }
            }
        }
        while bias < f {
            unsafe { *ptr.add(pos + bias) = base | ((bias as u32) << 12) };
            bias += 1;
        }
        pos += f;
    }
    if pos == 0 {
        out.fill(0);
    }
}

pub(crate) fn build_dec_table_pb<const PB: u32>(norm: &[u16; 256], out: &mut [u32]) {
    debug_assert_eq!(out.len(), 1usize << PB);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { build_dec_table_avx2(norm, out) };
        return;
    }
    build_dec_table_scalar(norm, out);
}

fn build_dec_table_scalar(norm: &[u16; 256], out: &mut [u32]) {
    let mut pos = 0usize;
    for (s, &f) in norm.iter().enumerate() {
        if f == 0 {
            continue;
        }
        let f = f as usize;
        let base = ((s as u32) << 24) | (f as u32);
        for bias in 0..f {
            // safety: sum of norm == out.len()
            unsafe { *out.get_unchecked_mut(pos + bias) = base | ((bias as u32) << 12) };
        }
        pos += f;
    }
    if pos == 0 {
        out.fill(0);
    }
}

#[inline(always)]
pub(crate) fn build_dec_table(norm: &[u16; 256], out: &mut [u32]) {
    build_dec_table_pb::<11>(norm, out);
}

// ---------------------------------------------------------------- 16-state AVX2/scalar Order-0 rANS

fn append_words_rev(words: &[u16], out: &mut Vec<u8>) {
    let nw = words.len();
    let base = out.len();
    out.reserve(nw * 2);
    unsafe {
        let mut dst = out.as_mut_ptr().add(base);
        let mut src = words.as_ptr().add(nw);
        let mut rem = nw;
        #[cfg(target_endian = "little")]
        while rem >= 4 {
            src = src.sub(4);
            let w = (src as *const u64).read_unaligned();
            let r = w.rotate_left(32);
            let rev = ((r & 0x0000_FFFF_0000_FFFF) << 16) | ((r >> 16) & 0x0000_FFFF_0000_FFFF);
            (dst as *mut u64).write_unaligned(rev);
            dst = dst.add(8);
            rem -= 4;
        }
        while rem > 0 {
            src = src.sub(1);
            (dst as *mut u16).write_unaligned((*src).to_le());
            dst = dst.add(2);
            rem -= 1;
        }
        out.set_len(base + nw * 2);
    }
}

#[cfg(target_arch = "x86_64")]
const PACK4_SHUF: [[u8; 16]; 16] = {
    let mut t = [[0x80u8; 16]; 16];
    let mut mask = 0usize;
    while mask < 16 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if (mask & (1 << lane)) != 0 {
                t[mask][dst] = (lane * 4) as u8;
                t[mask][dst + 1] = (lane * 4 + 1) as u8;
                dst += 2;
            }
            lane += 1;
        }
        mask += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const POPCNT4: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_rans16_avx2_body(
    syms: &[u8],
    enc16: &[Enc16Avx; 256],
    states: &mut [u32; 16],
    wp: &mut *mut u16,
    mut i: usize,
) {
    use std::arch::x86_64::*;
    let sp = syms.as_ptr();
    let ep = enc16.as_ptr();
    let shuf_ptr = PACK4_SHUF.as_ptr();
    let pop_ptr = POPCNT4.as_ptr();
    let v_sign = _mm256_set1_epi32(i32::MIN);
    let v_lo16 = _mm256_set1_epi32(0xFFFF);
    let mut p = *wp;

    // Store vectors in stream-emit order: sa = [s15..s8], sb = [s7..s0]
    let mut sa = _mm256_setr_epi32(
        states[15] as i32, states[14] as i32, states[13] as i32, states[12] as i32,
        states[11] as i32, states[10] as i32, states[9] as i32, states[8] as i32,
    );
    let mut sb = _mm256_setr_epi32(
        states[7] as i32, states[6] as i32, states[5] as i32, states[4] as i32,
        states[3] as i32, states[2] as i32, states[1] as i32, states[0] as i32,
    );

    macro_rules! step8 {
        ($s:expr, $base:expr) => {{
            // Load 8 Enc16 entries in emit order: lanes 0..7 = syms[base+7 .. base+0]
            let r0 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_load_si128(ep.add(*sp.add($base + 7) as usize) as *const __m128i)),
                _mm_load_si128(ep.add(*sp.add($base + 3) as usize) as *const __m128i),
            );
            let r1 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_load_si128(ep.add(*sp.add($base + 6) as usize) as *const __m128i)),
                _mm_load_si128(ep.add(*sp.add($base + 2) as usize) as *const __m128i),
            );
            let r2 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_load_si128(ep.add(*sp.add($base + 5) as usize) as *const __m128i)),
                _mm_load_si128(ep.add(*sp.add($base + 1) as usize) as *const __m128i),
            );
            let r3 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_load_si128(ep.add(*sp.add($base + 4) as usize) as *const __m128i)),
                _mm_load_si128(ep.add(*sp.add($base) as usize) as *const __m128i),
            );
            // 4x4 in-lane 32-bit transpose: 8 single-cycle instructions, zero gathers!
            let t0 = _mm256_unpacklo_epi32(r0, r1);
            let t1 = _mm256_unpackhi_epi32(r0, r1);
            let t2 = _mm256_unpacklo_epi32(r2, r3);
            let t3 = _mm256_unpackhi_epi32(r2, r3);
            let v_max_b = _mm256_unpacklo_epi64(t0, t2);
            let v_mlo = _mm256_unpackhi_epi64(t0, t2);
            let v_sh = _mm256_unpacklo_epi64(t1, t3);
            let v_cn = _mm256_unpackhi_epi64(t1, t3);

            let need = _mm256_cmpgt_epi32(_mm256_xor_si256($s, v_sign), v_max_b);
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(need)) as usize;
            let m_lo = mask & 15;
            let m_hi = mask >> 4;
            let lo128 = _mm256_castsi256_si128($s);
            let hi128 = _mm256_extracti128_si256::<1>($s);
            let pk0 = _mm_shuffle_epi8(lo128, _mm_loadu_si128(shuf_ptr.add(m_lo) as *const __m128i));
            _mm_storel_epi64(p as *mut __m128i, pk0);
            p = p.add(*pop_ptr.add(m_lo) as usize);
            let pk1 = _mm_shuffle_epi8(hi128, _mm_loadu_si128(shuf_ptr.add(m_hi) as *const __m128i));
            _mm_storel_epi64(p as *mut __m128i, pk1);
            p = p.add(*pop_ptr.add(m_hi) as usize);

            let x = _mm256_blendv_epi8($s, _mm256_srli_epi32::<16>($s), need);
            // 8-wide exact mulhi_u32(x, m_lo) using vpmuludq
            let pe = _mm256_mul_epu32(x, v_mlo);
            let po = _mm256_mul_epu32(_mm256_srli_epi64::<32>(x), _mm256_srli_epi64::<32>(v_mlo));
            let t = _mm256_blend_epi32::<0xAA>(_mm256_srli_epi64::<32>(pe), po);
            let shr1 = _mm256_and_si256(v_sh, v_lo16);
            let shr2 = _mm256_srli_epi32::<16>(v_sh);
            let q = _mm256_srlv_epi32(_mm256_add_epi32(t, _mm256_srlv_epi32(_mm256_sub_epi32(x, t), shr1)), shr2);
            let cum = _mm256_and_si256(v_cn, v_lo16);
            let neg = _mm256_srli_epi32::<16>(v_cn);
            $s = _mm256_add_epi32(_mm256_add_epi32(x, cum), _mm256_mullo_epi32(q, neg));
        }};
    }

    unsafe {
        while i >= 16 {
            i -= 16;
            step8!(sa, i + 8);
            step8!(sb, i);
        }
        let mut ta = [0u32; 8];
        let mut tb = [0u32; 8];
        _mm256_storeu_si256(ta.as_mut_ptr() as *mut __m256i, sa);
        _mm256_storeu_si256(tb.as_mut_ptr() as *mut __m256i, sb);
        for k in 0..8 {
            states[15 - k] = ta[k];
            states[7 - k] = tb[k];
        }
    }
    *wp = p;
}

/// Order-0 branchless 16-state rANS encoder matching the dual-vector AVX2 16-state decoder.
pub(crate) fn rans16_encode_o0_pb<const PB: u32>(
    syms: &[u8],
    norm: &[u16; 256],
    words: &mut Vec<u16>,
    out: &mut Vec<u8>,
) {
    let n = syms.len();
    words.clear();
    words.reserve(n + 24);
    let w_start = words.as_mut_ptr();
    let mut wp = w_start;
    let mut states = [RANS_L; 16];
    let mut i = n;
    let mut enc_tbl = [EncSym::default(); 256];
    build_enc_table_pb::<PB>(norm, &mut enc_tbl);
    unsafe {
        let sp = syms.as_ptr();
        while (i & 15) != 0 {
            i -= 1;
            let st = i & 15;
            states[st] = rans_put_raw(states[st], enc_tbl.get_unchecked(*sp.add(i) as usize), &mut wp);
        }
        #[cfg(target_arch = "x86_64")]
        if i >= 64 && std::arch::is_x86_feature_detected!("avx2") {
            let mut enc16 = [Enc16Avx::default(); 256];
            build_enc16_avx::<PB>(norm, &mut enc16);
            encode_rans16_avx2_body(syms, &enc16, &mut states, &mut wp, i);
            i = 0;
        }
        while i >= 16 {
            i -= 16;
            for pair in (0..8usize).rev() {
                let hi = pair * 2 + 1;
                let lo = pair * 2;
                let e_hi = enc_tbl.get_unchecked(*sp.add(i + hi) as usize);
                let e_lo = enc_tbl.get_unchecked(*sp.add(i + lo) as usize);
                let (ns_hi, ns_lo) = rans_put_pair(states[hi], e_hi, states[lo], e_lo, &mut wp);
                states[hi] = ns_hi;
                states[lo] = ns_lo;
            }
        }
        let nw = wp.offset_from(w_start) as usize;
        words.set_len(nw);
    }
    out.reserve(64 + 5 + words.len() * 2);
    for s in states {
        out.extend_from_slice(&s.to_le_bytes());
    }
    write_varint(out, words.len() as u64);
    append_words_rev(words, out);
}

#[cfg(test)]
pub(crate) fn rans16_encode_o0_scalar<const PB: u32>(
    syms: &[u8],
    norm: &[u16; 256],
    words: &mut Vec<u16>,
    out: &mut Vec<u8>,
) {
    let n = syms.len();
    words.clear();
    words.reserve(n + 16);
    let w_start = words.as_mut_ptr();
    let mut wp = w_start;
    let mut states = [RANS_L; 16];
    let mut i = n;
    let mut enc_tbl = [EncSym::default(); 256];
    build_enc_table_pb::<PB>(norm, &mut enc_tbl);
    unsafe {
        let sp = syms.as_ptr();
        while (i & 15) != 0 {
            i -= 1;
            let st = i & 15;
            states[st] = rans_put_raw(states[st], enc_tbl.get_unchecked(*sp.add(i) as usize), &mut wp);
        }
        while i >= 16 {
            i -= 16;
            for pair in (0..8usize).rev() {
                let hi = pair * 2 + 1;
                let lo = pair * 2;
                let e_hi = enc_tbl.get_unchecked(*sp.add(i + hi) as usize);
                let e_lo = enc_tbl.get_unchecked(*sp.add(i + lo) as usize);
                let (ns_hi, ns_lo) = rans_put_pair(states[hi], e_hi, states[lo], e_lo, &mut wp);
                states[hi] = ns_hi;
                states[lo] = ns_lo;
            }
        }
        let nw = wp.offset_from(w_start) as usize;
        words.set_len(nw);
    }
    out.reserve(64 + 5 + words.len() * 2);
    for s in states {
        out.extend_from_slice(&s.to_le_bytes());
    }
    write_varint(out, words.len() as u64);
    append_words_rev(words, out);
}

#[cfg(target_arch = "x86_64")]
const AVX2_SHUF_256: [[u8; 32]; 256] = {
    let mut t = [[0x80u8; 32]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut src = 0u8;
        let mut lane = 0usize;
        while lane < 8 {
            if (mask & (1 << lane)) != 0 {
                t[mask][lane * 4] = src;
                t[mask][lane * 4 + 1] = src + 1;
                src += 2;
            }
            lane += 1;
        }
        mask += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const AVX2_ADVANCE: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut m = 0usize;
    while m < 256 {
        t[m] = (m.count_ones() * 2) as u8;
        m += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_rans16_avx2_loop<const PB: i32>(
    states: &mut [u32; 16],
    ptr: &mut *const u8,
    end: *const u8,
    tbl: *const u32,
    out_ptr: *mut u8,
    out_len: usize,
) -> usize {
    use std::arch::x86_64::*;
    let v_mask = _mm256_set1_epi32((1i32 << PB) - 1);
    let v_mask12 = _mm256_set1_epi32(0xFFF);
    let v_zero = _mm256_setzero_si256();
    let v_sym_shuf = _mm256_setr_epi8(
        3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        3, 7, 11, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let mut sa = unsafe { _mm256_loadu_si256(states.as_ptr() as *const __m256i) };
    let mut sb = unsafe { _mm256_loadu_si256(states.as_ptr().add(8) as *const __m256i) };
    let mut p = *ptr;
    let mut o = out_ptr;
    let o_end16 = unsafe { out_ptr.add(out_len & !15) };
    let shuf_base = AVX2_SHUF_256.as_ptr();
    let adv_base = AVX2_ADVANCE.as_ptr();

    macro_rules! load_e8 {
        ($s:expr) => {{
            let idx = _mm256_and_si256($s, v_mask);
            let lo128 = _mm256_castsi256_si128(idx);
            let hi128 = _mm256_extracti128_si256::<1>(idx);
            let q0 = _mm_cvtsi128_si64(lo128) as u64;
            let q1 = _mm_extract_epi64::<1>(lo128) as u64;
            let q2 = _mm_cvtsi128_si64(hi128) as u64;
            let q3 = _mm_extract_epi64::<1>(hi128) as u64;
            let e0 = *tbl.add((q0 & 0xFFFF_FFFF) as usize);
            let e1 = *tbl.add((q0 >> 32) as usize);
            let e2 = *tbl.add((q1 & 0xFFFF_FFFF) as usize);
            let e3 = *tbl.add((q1 >> 32) as usize);
            let e4 = *tbl.add((q2 & 0xFFFF_FFFF) as usize);
            let e5 = *tbl.add((q2 >> 32) as usize);
            let e6 = *tbl.add((q3 & 0xFFFF_FFFF) as usize);
            let e7 = *tbl.add((q3 >> 32) as usize);
            _mm256_set_epi64x(
                ((e6 as u64) | ((e7 as u64) << 32)) as i64,
                ((e4 as u64) | ((e5 as u64) << 32)) as i64,
                ((e2 as u64) | ((e3 as u64) << 32)) as i64,
                ((e0 as u64) | ((e1 as u64) << 32)) as i64,
            )
        }};
    }

    while o < o_end16 && (end as usize) - (p as usize) >= 32 {
        unsafe {
            let ea = load_e8!(sa);
            let eb = load_e8!(sb);

            let pa = _mm256_shuffle_epi8(ea, v_sym_shuf);
            let b8a = _mm_unpacklo_epi32(_mm256_castsi256_si128(pa), _mm256_extracti128_si256::<1>(pa));
            let pb = _mm256_shuffle_epi8(eb, v_sym_shuf);
            let b8b = _mm_unpacklo_epi32(_mm256_castsi256_si128(pb), _mm256_extracti128_si256::<1>(pb));
            _mm_storeu_si128(o as *mut __m128i, _mm_unpacklo_epi64(b8a, b8b));
            o = o.add(16);

            let fa = _mm256_and_si256(ea, v_mask12);
            let ba = _mm256_and_si256(_mm256_srli_epi32::<12>(ea), v_mask12);
            let nsa = _mm256_add_epi32(_mm256_mullo_epi32(fa, _mm256_srli_epi32::<PB>(sa)), ba);

            let fb = _mm256_and_si256(eb, v_mask12);
            let bb = _mm256_and_si256(_mm256_srli_epi32::<12>(eb), v_mask12);
            let nsb = _mm256_add_epi32(_mm256_mullo_epi32(fb, _mm256_srli_epi32::<PB>(sb)), bb);

            let need_a = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(nsa), v_zero);
            let need_b = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(nsb), v_zero);
            let mask_a = _mm256_movemask_ps(_mm256_castsi256_ps(need_a)) as usize;
            let mask_b = _mm256_movemask_ps(_mm256_castsi256_ps(need_b)) as usize;

            let w256_a = _mm256_broadcastsi128_si256(_mm_loadu_si128(p as *const __m128i));
            p = p.add(*adv_base.add(mask_a) as usize);
            let w256_b = _mm256_broadcastsi128_si256(_mm_loadu_si128(p as *const __m128i));
            p = p.add(*adv_base.add(mask_b) as usize);

            let shuf_a = _mm256_loadu_si256(shuf_base.add(mask_a) as *const __m256i);
            let shuf_b = _mm256_loadu_si256(shuf_base.add(mask_b) as *const __m256i);
            let ra = _mm256_or_si256(_mm256_slli_epi32::<16>(nsa), _mm256_shuffle_epi8(w256_a, shuf_a));
            let rb = _mm256_or_si256(_mm256_slli_epi32::<16>(nsb), _mm256_shuffle_epi8(w256_b, shuf_b));
            sa = _mm256_blendv_epi8(nsa, ra, need_a);
            sb = _mm256_blendv_epi8(nsb, rb, need_b);
        }
    }
    unsafe {
        _mm256_storeu_si256(states.as_mut_ptr() as *mut __m256i, sa);
        _mm256_storeu_si256(states.as_mut_ptr().add(8) as *mut __m256i, sb);
    }
    *ptr = p;
    unsafe { o.offset_from(out_ptr) as usize }
}

unsafe fn decode_rans16_scalar_loop<const PB: u32>(
    states: &mut [u32; 16],
    ptr: &mut *const u8,
    end: *const u8,
    tbl: *const u32,
    out_ptr: *mut u8,
    out_len: usize,
) -> usize {
    let mask = (1u32 << PB) - 1;
    let mut p = *ptr;
    let mut i = 0usize;
    while i + 16 <= out_len && (end as usize) - (p as usize) >= 32 {
        unsafe {
            for q in 0..4usize {
                let base = q * 4;
                let (mut s0, mut s1, mut s2, mut s3) =
                    (states[base], states[base + 1], states[base + 2], states[base + 3]);
                let e0 = *tbl.add((s0 & mask) as usize);
                let e1 = *tbl.add((s1 & mask) as usize);
                let e2 = *tbl.add((s2 & mask) as usize);
                let e3 = *tbl.add((s3 & mask) as usize);
                let b4 = ((e0 >> 24) & 0xFF)
                    | (((e1 >> 24) & 0xFF) << 8)
                    | (((e2 >> 24) & 0xFF) << 16)
                    | (e3 & 0xFF00_0000);
                (out_ptr.add(i + base) as *mut u32).write_unaligned(b4.to_le());

                let w64 = (p as *const u64).read_unaligned().to_le();
                let mut sh = 0u32;
                for (s, e) in [(&mut s0, e0), (&mut s1, e1), (&mut s2, e2), (&mut s3, e3)] {
                    let ns = (e & 0xFFF).wrapping_mul(*s >> PB).wrapping_add((e >> 12) & 0xFFF);
                    let r = (ns < RANS_L) as u32;
                    let m = 0u32.wrapping_sub(r);
                    *s = (ns & !m) | (((ns << 16) | ((w64 >> sh) as u32 & 0xFFFF)) & m);
                    sh += r << 4;
                }
                p = p.add(((sh >> 4) as usize) << 1);
                states[base] = s0;
                states[base + 1] = s1;
                states[base + 2] = s2;
                states[base + 3] = s3;
            }
        }
        i += 16;
    }
    *ptr = p;
    i
}

/// Shared 16-state rANS decoder (`PB = 10` or `PB = 11`) writing into `dst`.
#[inline(always)]
pub(crate) fn rans16_decode_into<const PB: i32>(
    r: &mut &[u8],
    tbl: &[u32],
    dst: &mut [u8],
) -> Result<(), String> {
    let e = || "corrupt rans16 stream".to_string();
    let out_len = dst.len();
    if r.len() < 64 {
        return Err(e());
    }
    let mut states = [0u32; 16];
    for j in 0..16 {
        let o = j * 4;
        states[j] = u32::from_le_bytes([r[o], r[o + 1], r[o + 2], r[o + 3]]);
    }
    *r = &r[64..];
    let n_words = read_varint(r).map_err(|_| e())? as usize;
    let byte_len = n_words.checked_mul(2).ok_or_else(e)?;
    if r.len() < byte_len {
        return Err(e());
    }
    let wbuf = &r[..byte_len];
    *r = &r[byte_len..];

    let out_ptr = dst.as_mut_ptr();
    let mut ptr = wbuf.as_ptr();
    let end = unsafe { ptr.add(byte_len) };
    let tbl_ptr = tbl.as_ptr();
    let pb_u = PB as u32;
    let mask = (1u32 << pb_u) - 1;

    let mut i = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { decode_rans16_avx2_loop::<PB>(&mut states, &mut ptr, end, tbl_ptr, out_ptr, out_len) }
            } else if PB == 10 {
                unsafe { decode_rans16_scalar_loop::<10>(&mut states, &mut ptr, end, tbl_ptr, out_ptr, out_len) }
            } else {
                unsafe { decode_rans16_scalar_loop::<11>(&mut states, &mut ptr, end, tbl_ptr, out_ptr, out_len) }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            if PB == 10 {
                unsafe { decode_rans16_scalar_loop::<10>(&mut states, &mut ptr, end, tbl_ptr, out_ptr, out_len) }
            } else {
                unsafe { decode_rans16_scalar_loop::<11>(&mut states, &mut ptr, end, tbl_ptr, out_ptr, out_len) }
            }
        }
    };

    let mut bad = false;
    while i < out_len {
        let ent = tbl[(states[0] & mask) as usize];
        let f = ent & 0xFFF;
        unsafe {
            *out_ptr.add(i) = (ent >> 24) as u8;
        }
        let mut ns = f.wrapping_mul(states[0] >> pb_u).wrapping_add((ent >> 12) & 0xFFF);
        if ns < RANS_L {
            if (end as usize) - (ptr as usize) >= 2 {
                ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                ptr = unsafe { ptr.add(2) };
            } else {
                bad = true;
            }
        }
        states.rotate_left(1);
        states[15] = ns;
        i += 1;
    }
    if bad || ptr != end || states != [RANS_L; 16] {
        return Err(e());
    }
    Ok(())
}

// ---------------------------------------------------------------- deterministic KL clustering

/// 32-byte aligned column-major cluster cost table for AVX2 8-wide k-means.
#[repr(C, align(32))]
struct CostTable([[u32; 32]; 256]);

/// Thread-local scratch for clustering (zero heap allocations per segment).
struct ClusterScratch {
    chist: Box<[[u32; 256]; 32]>,
    ccost_t: Box<CostTable>,
    f_o1: Box<[[u32; 256]; 32]>,
    f_cl: Box<[[u32; 256]; 32]>,
    f_o2: Box<[[u32; 256]; 32]>,
    f_dr: Box<[[u32; 256]; 32]>,
    f_tmp: Box<[[u32; 256]; 32]>,
    sparse: Vec<(u8, u32)>,
}

impl ClusterScratch {
    fn new() -> ClusterScratch {
        ClusterScratch {
            chist: Box::new([[0u32; 256]; 32]),
            ccost_t: Box::new(CostTable([[0u32; 32]; 256])),
            f_o1: Box::new([[0u32; 256]; 32]),
            f_cl: Box::new([[0u32; 256]; 32]),
            f_o2: Box::new([[0u32; 256]; 32]),
            f_dr: Box::new([[0u32; 256]; 32]),
            f_tmp: Box::new([[0u32; 256]; 32]),
            sparse: Vec::with_capacity(4096),
        }
    }
}

/// AVX2 8-wide k-means row assignment (`k in {4, 8, 16, 32}`): bit-identical to scalar `u32` wrap math.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn best_cluster_avx2(entries: &[(u8, u32)], ccost_t: &CostTable, k: usize, sh: u32) -> usize {
    use std::arch::x86_64::*;
    let base = ccost_t.0.as_ptr() as *const u32;
    unsafe {
        if k == 32 {
            let mut c0 = _mm256_setzero_si256();
            let mut c1 = _mm256_setzero_si256();
            let mut c2 = _mm256_setzero_si256();
            let mut c3 = _mm256_setzero_si256();
            for &(c, v) in entries {
                let vv = _mm256_set1_epi32((v >> sh) as i32);
                let p = base.add((c as usize) * 32) as *const __m256i;
                c0 = _mm256_add_epi32(c0, _mm256_mullo_epi32(vv, _mm256_load_si256(p)));
                c1 = _mm256_add_epi32(c1, _mm256_mullo_epi32(vv, _mm256_load_si256(p.add(1))));
                c2 = _mm256_add_epi32(c2, _mm256_mullo_epi32(vv, _mm256_load_si256(p.add(2))));
                c3 = _mm256_add_epi32(c3, _mm256_mullo_epi32(vv, _mm256_load_si256(p.add(3))));
            }
            let mut costs = [0u32; 32];
            let cp = costs.as_mut_ptr() as *mut __m256i;
            _mm256_storeu_si256(cp, c0);
            _mm256_storeu_si256(cp.add(1), c1);
            _mm256_storeu_si256(cp.add(2), c2);
            _mm256_storeu_si256(cp.add(3), c3);
            let mut bcl = 0usize;
            let mut bc = costs[0];
            for cl in 1..32 {
                if costs[cl] < bc {
                    bc = costs[cl];
                    bcl = cl;
                }
            }
            bcl
        } else if k == 16 {
            let mut c0 = _mm256_setzero_si256();
            let mut c1 = _mm256_setzero_si256();
            for &(c, v) in entries {
                let vv = _mm256_set1_epi32((v >> sh) as i32);
                let p = base.add((c as usize) * 32) as *const __m256i;
                c0 = _mm256_add_epi32(c0, _mm256_mullo_epi32(vv, _mm256_load_si256(p)));
                c1 = _mm256_add_epi32(c1, _mm256_mullo_epi32(vv, _mm256_load_si256(p.add(1))));
            }
            let mut costs = [0u32; 16];
            let cp = costs.as_mut_ptr() as *mut __m256i;
            _mm256_storeu_si256(cp, c0);
            _mm256_storeu_si256(cp.add(1), c1);
            let mut bcl = 0usize;
            let mut bc = costs[0];
            for cl in 1..16 {
                if costs[cl] < bc {
                    bc = costs[cl];
                    bcl = cl;
                }
            }
            bcl
        } else {
            let mut c0 = _mm256_setzero_si256();
            for &(c, v) in entries {
                let vv = _mm256_set1_epi32((v >> sh) as i32);
                let p = base.add((c as usize) * 32) as *const __m256i;
                c0 = _mm256_add_epi32(c0, _mm256_mullo_epi32(vv, _mm256_load_si256(p)));
            }
            let mut costs = [0u32; 8];
            _mm256_storeu_si256(costs.as_mut_ptr() as *mut __m256i, c0);
            let mut bcl = 0usize;
            let mut bc = costs[0];
            for cl in 1..k {
                if costs[cl] < bc {
                    bc = costs[cl];
                    bcl = cl;
                }
            }
            bcl
        }
    }
}

fn best_cluster_scalar(entries: &[(u8, u32)], ccost_t: &CostTable, k: usize, sh: u32) -> usize {
    let mut costs = [0u32; 32];
    if sh == 0 {
        for &(c, v) in entries {
            let cc = &ccost_t.0[c as usize];
            for cl in 0..k {
                costs[cl] = costs[cl].wrapping_add(v.wrapping_mul(cc[cl]));
            }
        }
    } else {
        for &(c, v) in entries {
            let vs = v >> sh;
            let cc = &ccost_t.0[c as usize];
            for cl in 0..k {
                costs[cl] = costs[cl].wrapping_add(vs.wrapping_mul(cc[cl]));
            }
        }
    }
    let mut bcl = 0usize;
    let mut bc = costs[0];
    for cl in 1..k {
        if costs[cl] < bc {
            bc = costs[cl];
            bcl = cl;
        }
    }
    bcl
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_row_sparse_avx2(row: &[u32; 256], global_f: &mut [u32; 256], sparse: &mut Vec<(u8, u32)>) -> (u64, usize) {
    use std::arch::x86_64::*;
    let ptr = row.as_ptr();
    let zero = _mm256_setzero_si256();
    let mut s = 0u64;
    let mut nz = 0usize;
    let mut c = 0usize;
    unsafe {
        while c < 256 {
            let v = _mm256_loadu_si256(ptr.add(c) as *const __m256i);
            let z = _mm256_cmpeq_epi32(v, zero);
            let mut m = (!_mm256_movemask_ps(_mm256_castsi256_ps(z))) & 0xFF;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                let col = c + k;
                let val = *ptr.add(col);
                s += val as u64;
                nz += 1;
                *global_f.get_unchecked_mut(col) += val;
                sparse.push((col as u8, val));
            }
            c += 8;
        }
    }
    (s, nz)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1")]
unsafe fn scan_row_sparse_u16_avx2(row: &[u16; 256], global_f: &mut [u32; 256], sparse: &mut Vec<(u8, u32)>) -> (u64, usize) {
    use std::arch::x86_64::*;
    let ptr = row.as_ptr();
    let zero = _mm256_setzero_si256();
    let mut s = 0u64;
    let mut nz = 0usize;
    let mut c = 0usize;
    unsafe {
        while c < 256 {
            let v = _mm256_loadu_si256(ptr.add(c) as *const __m256i);
            let z = _mm256_cmpeq_epi16(v, zero);
            // Each nonzero u16 lane sets 2 adjacent bits; masking by 0x5555_5555 leaves 1 bit per lane!
            let mut m = (!(_mm256_movemask_epi8(z) as u32)) & 0x5555_5555;
            while m != 0 {
                let k = (m.trailing_zeros() >> 1) as usize;
                m &= m - 1;
                let col = c + k;
                let val = *ptr.add(col) as u32;
                s += val as u64;
                nz += 1;
                *global_f.get_unchecked_mut(col) += val;
                sparse.push((col as u8, val));
            }
            c += 16;
        }
    }
    (s, nz)
}

enum BigramRef<'a> {
    U16(&'a [[u16; 256]; 256]),
    U32(&'a [[u32; 256]; 256]),
}

/// Clusters 256 previous-byte rows into `k` (<= 32) contexts if unbiased Order-1 entropy
/// beats Order-0 by at least `min_gain_q12`. Computes row sums, sparse nonzeros, unbiased
/// Order-1 entropy, mutual-information seeding, and AVX2 column-major k-means iterations
/// in a single scan over active `hist` rows (67% less memory traffic than 3-pass scanning).
fn build_clusters_if_worth(
    hist: BigramRef<'_>,
    used: &[u64; 4],
    k: usize,
    iters: usize,
    h_o0: u64,
    min_gain_q12: u64,
    map: &mut [u8; 256],
    out_hist: &mut [[u32; 256]; 32],
    chist: &mut [[u32; 256]; 32],
    ccost_t: &mut CostTable,
    sparse: &mut Vec<(u8, u32)>,
) -> bool {
    debug_assert!(k <= 32);
    let mut row_sum = [0u64; 256];
    let mut global_f = [0u32; 256];
    let mut tot = 0u64;
    let mut active_rows = [0u8; 256];
    let mut nr = 0usize;
    let mut h_o1_unbiased = 0u64;
    let mut row_off = [0u32; 257];
    let mut row_to_idx = [0u8; 256];
    sparse.clear();

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi1");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    // Single pass over active rows only: collects `sparse`, `row_sum`, `global_f`, and unbiased O1 entropy!
    for (w, &bits) in used.iter().enumerate() {
        let mut b = bits;
        while b != 0 {
            let r = (w << 6) | b.trailing_zeros() as usize;
            b &= b - 1;
            let sp_start = sparse.len();
            let (s, nz) = match hist {
                BigramRef::U16(h16) => {
                    let row = &h16[r];
                    if use_avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe { scan_row_sparse_u16_avx2(row, &mut global_f, sparse) }
                        #[cfg(not(target_arch = "x86_64"))]
                        unreachable!()
                    } else {
                        let mut s = 0u64;
                        let mut nz = 0usize;
                        for c in 0..256 {
                            let v = row[c] as u32;
                            if v > 0 {
                                s += v as u64;
                                nz += 1;
                                global_f[c] += v;
                                sparse.push((c as u8, v));
                            }
                        }
                        (s, nz)
                    }
                }
                BigramRef::U32(h32) => {
                    let row = &h32[r];
                    if use_avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe { scan_row_sparse_avx2(row, &mut global_f, sparse) }
                        #[cfg(not(target_arch = "x86_64"))]
                        unreachable!()
                    } else {
                        let mut s = 0u64;
                        let mut nz = 0usize;
                        for c in 0..256 {
                            let v = row[c];
                            if v > 0 {
                                s += v as u64;
                                nz += 1;
                                global_f[c] += v;
                                sparse.push((c as u8, v));
                            }
                        }
                        (s, nz)
                    }
                }
            };
            row_sum[r] = s;
            tot += s;
            if s > 0 {
                row_off[nr] = sp_start as u32;
                row_to_idx[r] = nr as u8;
                active_rows[nr] = r as u8;
                nr += 1;
                if nz > 1 {
                    let ls = log2_q12(s);
                    let mut hr = 0u64;
                    for &(_, v) in &sparse[sp_start..] {
                        hr += v as u64 * (ls - log2_q12(v as u64));
                    }
                    h_o1_unbiased += hr + (nz - 1) as u64 * MM_Q12;
                }
            }
        }
    }
    row_off[nr] = sparse.len() as u32;
    if tot == 0 || k <= 1 || h_o0.saturating_sub(h_o1_unbiased) < min_gain_q12 {
        return false;
    }

    let mut active_cols = [0u8; 256];
    let mut nc = 0usize;
    let lt_tot = log2_q12(tot);
    let mut log_global = [0u64; 256];
    for c in 0..256 {
        if global_f[c] > 0 {
            active_cols[nc] = c as u8;
            nc += 1;
            log_global[c] = lt_tot - log2_q12(global_f[c] as u64);
        }
    }

    // Score each active row directly from `sparse` (no second 256x256 scan!)
    let mut scores = [(0u64, 0u8); 256];
    {
        for idx in 0..nr {
            let r = active_rows[idx] as usize;
            let rs = row_sum[r];
            let lr = log2_q12(rs);
            let mut gain = 0i64;
            for &(ca, v) in &sparse[row_off[idx] as usize..row_off[idx + 1] as usize] {
                let diff = log_global[ca as usize] as i64 - (lr - log2_q12(v as u64)) as i64;
                gain += v as i64 * diff;
            }
            scores[idx] = (gain.max(0) as u64, r as u8);
        }

        // Sort active rows descending by (score, row) deterministically
        for i in 1..nr {
            let x = scores[i];
            let mut j = i;
            while j > 0 && (scores[j - 1].0 < x.0 || (scores[j - 1].0 == x.0 && scores[j - 1].1 > x.1)) {
                scores[j] = scores[j - 1];
                j -= 1;
            }
            scores[j] = x;
        }

        // Seed centroids from `sparse`
        for cl in 0..k {
            chist[cl].fill(0);
        }
        let mut csum = [0u64; 32];
        map.fill((k - 1) as u8);
        for rank in 0..nr {
            let r = scores[rank].1 as usize;
            let cl = if rank < k - 1 { rank } else { k - 1 };
            map[r] = cl as u8;
            csum[cl] += row_sum[r];
            let idx = row_to_idx[r] as usize;
            let entries = &sparse[row_off[idx] as usize..row_off[idx + 1] as usize];
            let ch = &mut chist[cl];
            for &(c, v) in entries {
                ch[c as usize] += v;
            }
        }

        // Vectorized column-major KL-divergence k-means passes
        let mut next_csum = [0u64; 32];
        for iter in 0..iters {
            for cl in 0..k {
                let den = csum[cl] * 2 + (nc as u64).max(1);
                let ld = log2_q12(den);
                for &ca in &active_cols[..nc] {
                    let c = ca as usize;
                    let num = chist[cl][c] as u64 * 2 + 1;
                    ccost_t.0[c][cl] = ((ld - log2_q12(num)) >> 6) as u32;
                }
                out_hist[cl].fill(0);
                next_csum[cl] = 0;
            }
            for idx in 0..nr {
                let r = active_rows[idx] as usize;
                let entries = &sparse[row_off[idx] as usize..row_off[idx + 1] as usize];
                let rs = row_sum[r];
                let sh = if rs > 1_000_000 { 4u32 } else { 0u32 };
                let best_cl = if use_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe { best_cluster_avx2(entries, ccost_t, k, sh) }
                    #[cfg(not(target_arch = "x86_64"))]
                    unreachable!()
                } else {
                    best_cluster_scalar(entries, ccost_t, k, sh)
                };
                map[r] = best_cl as u8;
                next_csum[best_cl] += rs;
                let ch = &mut out_hist[best_cl];
                for &(c, v) in entries {
                    ch[c as usize] += v;
                }
            }
            if iter + 1 < iters {
                for cl in 0..k {
                    chist[cl] = out_hist[cl];
                    csum[cl] = next_csum[cl];
                }
            }
        }
    }
    true
}

/// Fast 4 KiB entropy check deciding whether stride-2 or stride-4 byte delta is worth
/// recording for this block (`>= 5%` lower Order-0 entropy than raw bytes).
fn probe_stride(sample: &[u8]) -> (bool, bool) {
    let s = &sample[..sample.len().min(4096)];
    if s.len() < 256 {
        return (false, false);
    }
    let mut f0 = [0u32; 256];
    let mut f2 = [0u32; 256];
    let mut f4 = [0u32; 256];
    for i in 4..s.len() {
        let b = s[i];
        f0[b as usize] += 1;
        f2[b.wrapping_sub(s[i - 2]) as usize] += 1;
        f4[b.wrapping_sub(s[i - 4]) as usize] += 1;
    }
    let (h0, _) = entropy_q12(&f0);
    if h0 == 0 {
        return (false, false);
    }
    let (h2, _) = entropy_q12(&f2);
    let (h4, _) = entropy_q12(&f4);
    let thresh = h0 / 20 * 19;
    (h2 < thresh, h4 < thresh)
}

// ---------------------------------------------------------------- encoder

/// Pre-extracted literal record for one segment (compact 4 bytes).
#[derive(Clone, Copy)]
struct LitRec {
    raw: u8,
    prev: u8,
    delta: u8,
    /// bits 0..=1: `pos & 3`
    /// bits 2..=3: kind (`0 = d0`, `1 = d1`, `2 = raw`)
    /// bits 4..=5: `c1` context (`0..=3`, filled in Pass 1 for `kind == 1`)
    meta: u8,
}

const KIND_D0: u8 = 0;
const KIND_D1: u8 = 1;
const KIND_RAW: u8 = 2;

/// L1-resident (26 KB) per-segment histograms accumulated directly during `push_run`,
/// eliminating a separate Pass 1 read+write sweep and all `kind` branches.
struct SegStats {
    f_o0: [u32; 256],
    f_d0: [[u32; 256]; 4],
    f_d1: [[u32; 256]; 4],
    f_raw0: [u32; 256],
    f_p4_nd0: [[u32; 256]; 16],
    n_d0: usize,
    n_d1: usize,
    n_raw_after_d: usize,
    c1: usize,
}

impl SegStats {
    fn new_boxed() -> Box<SegStats> {
        Box::new(SegStats {
            f_o0: [0; 256],
            f_d0: [[0; 256]; 4],
            f_d1: [[0; 256]; 4],
            f_raw0: [0; 256],
            f_p4_nd0: [[0; 256]; 16],
            n_d0: 0,
            n_d1: 0,
            n_raw_after_d: 0,
            c1: 0,
        })
    }

    fn reset(&mut self) {
        self.f_o0.fill(0);
        for a in &mut self.f_d0 {
            a.fill(0);
        }
        for a in &mut self.f_d1 {
            a.fill(0);
        }
        self.f_raw0.fill(0);
        for a in &mut self.f_p4_nd0 {
            a.fill(0);
        }
        self.n_d0 = 0;
        self.n_d1 = 0;
        self.n_raw_after_d = 0;
        self.c1 = 0;
    }
}

/// Encodes all literals of a block (`s[start..]`, sequences `seqs`) into `out` (cleared first).
/// If `packed` is true (known incompressible block), emits one raw segment at memcpy speed.
pub fn encode_lits_into(s: &[u8], start: usize, seqs: &[Seq], packed: bool, out: &mut Vec<u8>) {
    out.clear();
    let n = s.len() - start;
    // Count total literals
    let mut total_lits = 0usize;
    let mut pos = 0usize;
    for q in seqs {
        total_lits += q.lit as usize;
        pos += (q.lit + q.len) as usize;
    }
    total_lits += n - pos;

    if total_lits == 0 {
        write_varint(out, 0); // 0 segments
        return;
    }

    if packed {
        // Fast path for incompressible blocks: one RAW segment, straight memcpy
        out.reserve(total_lits + 16);
        write_varint(out, 1); // 1 segment
        write_varint(out, total_lits as u64);
        out.push(MODE_RAW);
        let mut ol = 0usize;
        for q in seqs {
            let l = q.lit as usize;
            if l > 0 {
                out.extend_from_slice(&s[start + ol..start + ol + l]);
            }
            ol += l + q.len as usize;
        }
        if ol < n {
            out.extend_from_slice(&s[start + ol..start + n]);
        }
        return;
    }

    // Stream one segment at a time so `RECS` (~1.2 MB) and `WORDS` (~600 KB) stay hot in
    // L2/L3 cache across all 23 threads instead of spilling 14 MB per thread to DRAM!
    thread_local! {
        static RECS: std::cell::RefCell<Vec<LitRec>> = const { std::cell::RefCell::new(Vec::new()) };
        static PREV2: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        static STRIDE2: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        static STRIDE4: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        static WORDS: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
        static STATS: std::cell::RefCell<Option<Box<SegStats>>> = const { std::cell::RefCell::new(None) };
    }

    let n_segs = if total_lits < SEG_TARGET * 3 / 2 {
        1
    } else {
        (total_lits / SEG_TARGET).clamp(2, MAX_SEGS)
    };
    let max_seg_len = total_lits.div_ceil(n_segs);
    let rec_prev2 = max_seg_len >= 65_536;
    let (try_s2, try_s4) = probe_stride(&s[start..start + n]);
    out.reserve(total_lits + 4096);
    write_varint(out, n_segs as u64);

    RECS.with(|rc| {
        WORDS.with(|wb| {
            let mut recs = rc.borrow_mut();
            let mut prev2 = PREV2.with(|x| std::mem::take(&mut *x.borrow_mut()));
            let mut stride2 = STRIDE2.with(|x| std::mem::take(&mut *x.borrow_mut()));
            let mut stride4 = STRIDE4.with(|x| std::mem::take(&mut *x.borrow_mut()));
            let mut words = wb.borrow_mut();
            let mut stats = STATS.with(|sb| sb.borrow_mut().take()).unwrap_or_else(SegStats::new_boxed);
            stats.reset();
            recs.clear();
            recs.reserve(max_seg_len);
            prev2.clear();
            if rec_prev2 {
                prev2.reserve(max_seg_len);
            }
            stride2.clear();
            if try_s2 {
                stride2.reserve(max_seg_len);
            }
            stride4.clear();
            if try_s4 {
                stride4.reserve(max_seg_len);
            }
            let sp = s.as_ptr();
            let mut seg = 0usize;
            let mut seg_target = (total_lits / n_segs).max(1);
            let mut seg_k = 0usize;
            let mut ol = 0usize;
            let mut last = 0usize;
            let mut reps = [1usize; REPS];

            let mut flush_seg = |recs: &mut Vec<LitRec>,
                                 prev2: &mut Vec<u8>,
                                 stride2: &mut Vec<u8>,
                                 stride4: &mut Vec<u8>,
                                 stats: &mut SegStats,
                                 seg: &mut usize,
                                 seg_k: &mut usize,
                                 seg_target: &mut usize| {
                unsafe {
                    recs.set_len(*seg_k);
                    if rec_prev2 {
                        prev2.set_len(*seg_k);
                    }
                    if try_s2 {
                        stride2.set_len(*seg_k);
                    }
                    if try_s4 {
                        stride4.set_len(*seg_k);
                    }
                }
                let p2_sl: &[u8] = if rec_prev2 { prev2 } else { &[] };
                let s2_sl: &[u8] = if try_s2 { stride2 } else { &[] };
                let s4_sl: &[u8] = if try_s4 { stride4 } else { &[] };
                encode_segment(recs, p2_sl, s2_sl, s4_sl, stats, &mut words, out);
                *seg += 1;
                *seg_k = 0;
                if *seg < n_segs {
                    stats.reset();
                    let a = *seg * total_lits / n_segs;
                    let b = (*seg + 1) * total_lits / n_segs;
                    *seg_target = b - a;
                    recs.clear();
                    if recs.capacity() < *seg_target {
                        recs.reserve(*seg_target);
                    }
                    if rec_prev2 {
                        prev2.clear();
                        if prev2.capacity() < *seg_target {
                            prev2.reserve(*seg_target);
                        }
                    }
                    if try_s2 {
                        stride2.clear();
                        if stride2.capacity() < *seg_target {
                            stride2.reserve(*seg_target);
                        }
                    }
                    if try_s4 {
                        stride4.clear();
                        if stride4.capacity() < *seg_target {
                            stride4.reserve(*seg_target);
                        }
                    }
                } else {
                    *seg_target = 0;
                }
            };

            // safety: total_lits is the exact sum of all literal runs; base + lit <= s.len();
            // when last != 0, last <= base; recs/prev2/stride buffers have capacity >= seg_target;
            // all histogram indices are bounded by mask/u8/D1_CLASS (< 4).
            unsafe {
                let mut push_run = |ol: usize, lit: usize, last: usize| {
                    let base = start + ol;
                    let mut j = 0usize;
                    while j < lit {
                        let take = (lit - j).min(seg_target - seg_k);
                        let end_j = j + take;
                        let rp = recs.as_mut_ptr();
                        if rec_prev2 {
                            let pp = prev2.as_mut_ptr().add(seg_k);
                            if ol + j >= 2 {
                                std::ptr::copy_nonoverlapping(sp.add(base + j - 2), pp, take);
                            } else {
                                for t in 0..take {
                                    let q = j + t;
                                    let p = ol + q;
                                    *pp.add(t) = if p < 2 { 0 } else { *sp.add(base + q - 2) };
                                }
                            }
                        }
                        if try_s2 {
                            let s2p = stride2.as_mut_ptr().add(seg_k);
                            for t in 0..take {
                                let q = j + t;
                                let p = ol + q;
                                let raw = *sp.add(base + q);
                                *s2p.add(t) = if p < 2 { raw } else { raw.wrapping_sub(*sp.add(base + q - 2)) };
                            }
                        }
                        if try_s4 {
                            let s4p = stride4.as_mut_ptr().add(seg_k);
                            for t in 0..take {
                                let q = j + t;
                                let p = ol + q;
                                let raw = *sp.add(base + q);
                                *s4p.add(t) = if p < 4 { raw } else { raw.wrapping_sub(*sp.add(base + q - 4)) };
                            }
                        }
                        if last == 0 {
                            stats.n_raw_after_d += end_j - j;
                            for q in j..end_j {
                                let p = ol + q;
                                let raw = *sp.add(base + q);
                                let prev = if p == 0 { 0 } else { *sp.add(base + q - 1) };
                                let pos4 = p & 3;
                                let p4c = (pos4 << 2) | (prev >> 6) as usize;
                                *stats.f_p4_nd0.get_unchecked_mut(p4c).get_unchecked_mut(raw as usize) += 1;
                                *stats.f_raw0.get_unchecked_mut(raw as usize) += 1;
                                rp.add(seg_k).write(LitRec { raw, prev, delta: 0, meta: (KIND_RAW << 2) | pos4 as u8 });
                                seg_k += 1;
                            }
                        } else {
                            let mut q = j;
                            if q == 0 {
                                let raw = *sp.add(base);
                                let prev = if ol == 0 { 0 } else { *sp.add(base - 1) };
                                let delta = raw.wrapping_sub(*sp.add(base - last));
                                let pos4 = ol & 3;
                                *stats.f_d0.get_unchecked_mut(pos4).get_unchecked_mut(delta as usize) += 1;
                                *stats.f_o0.get_unchecked_mut(raw as usize) += 1;
                                stats.n_d0 += 1;
                                rp.add(seg_k).write(LitRec { raw, prev, delta, meta: (KIND_D0 << 2) | pos4 as u8 });
                                seg_k += 1;
                                q = 1;
                            }
                            let d1_end = end_j.min(DLIT);
                            if q < d1_end {
                                stats.n_d1 += d1_end - q;
                                let mut c1 = stats.c1;
                                while q < d1_end {
                                    let p = ol + q;
                                    let raw = *sp.add(base + q);
                                    let prev = *sp.add(base + q - 1);
                                    let delta = raw.wrapping_sub(*sp.add(base + q - last));
                                    let pos4 = p & 3;
                                    let p4c = (pos4 << 2) | (prev >> 6) as usize;
                                    *stats.f_p4_nd0.get_unchecked_mut(p4c).get_unchecked_mut(raw as usize) += 1;
                                    *stats.f_d1.get_unchecked_mut(c1).get_unchecked_mut(delta as usize) += 1;
                                    rp.add(seg_k).write(LitRec {
                                        raw,
                                        prev,
                                        delta,
                                        meta: (KIND_D1 << 2) | pos4 as u8 | ((c1 as u8) << 4),
                                    });
                                    c1 = *D1_CLASS.get_unchecked(delta as usize) as usize;
                                    seg_k += 1;
                                    q += 1;
                                }
                                stats.c1 = c1;
                            }
                            if q < end_j {
                                stats.n_raw_after_d += end_j - q;
                                // 4-way unrolled raw literal ingest for long runs (dds-bc7/bc1/bsa)
                                while q + 4 <= end_j {
                                    let p0 = ol + q;
                                    let b_prev = *sp.add(base + q - 1);
                                    let w = (sp.add(base + q) as *const u32).read_unaligned().to_le();
                                    let r0 = w as u8;
                                    let r1 = (w >> 8) as u8;
                                    let r2 = (w >> 16) as u8;
                                    let r3 = (w >> 24) as u8;
                                    let pos0 = p0 & 3;
                                    let pos1 = (p0 + 1) & 3;
                                    let pos2 = (p0 + 2) & 3;
                                    let pos3 = (p0 + 3) & 3;
                                    *stats.f_p4_nd0.get_unchecked_mut((pos0 << 2) | (b_prev >> 6) as usize).get_unchecked_mut(r0 as usize) += 1;
                                    *stats.f_p4_nd0.get_unchecked_mut((pos1 << 2) | (r0 >> 6) as usize).get_unchecked_mut(r1 as usize) += 1;
                                    *stats.f_p4_nd0.get_unchecked_mut((pos2 << 2) | (r1 >> 6) as usize).get_unchecked_mut(r2 as usize) += 1;
                                    *stats.f_p4_nd0.get_unchecked_mut((pos3 << 2) | (r2 >> 6) as usize).get_unchecked_mut(r3 as usize) += 1;
                                    *stats.f_raw0.get_unchecked_mut(r0 as usize) += 1;
                                    *stats.f_raw0.get_unchecked_mut(r1 as usize) += 1;
                                    *stats.f_raw0.get_unchecked_mut(r2 as usize) += 1;
                                    *stats.f_raw0.get_unchecked_mut(r3 as usize) += 1;
                                    rp.add(seg_k).write(LitRec { raw: r0, prev: b_prev, delta: 0, meta: (KIND_RAW << 2) | pos0 as u8 });
                                    rp.add(seg_k + 1).write(LitRec { raw: r1, prev: r0, delta: 0, meta: (KIND_RAW << 2) | pos1 as u8 });
                                    rp.add(seg_k + 2).write(LitRec { raw: r2, prev: r1, delta: 0, meta: (KIND_RAW << 2) | pos2 as u8 });
                                    rp.add(seg_k + 3).write(LitRec { raw: r3, prev: r2, delta: 0, meta: (KIND_RAW << 2) | pos3 as u8 });
                                    seg_k += 4;
                                    q += 4;
                                }
                                while q < end_j {
                                    let p = ol + q;
                                    let raw = *sp.add(base + q);
                                    let prev = *sp.add(base + q - 1);
                                    let pos4 = p & 3;
                                    let p4c = (pos4 << 2) | (prev >> 6) as usize;
                                    *stats.f_p4_nd0.get_unchecked_mut(p4c).get_unchecked_mut(raw as usize) += 1;
                                    *stats.f_raw0.get_unchecked_mut(raw as usize) += 1;
                                    rp.add(seg_k).write(LitRec { raw, prev, delta: 0, meta: (KIND_RAW << 2) | pos4 as u8 });
                                    seg_k += 1;
                                    q += 1;
                                }
                            }
                        }
                        j = end_j;
                        if seg_k == seg_target {
                            flush_seg(&mut recs, &mut prev2, &mut stride2, &mut stride4, &mut stats, &mut seg, &mut seg_k, &mut seg_target);
                        }
                    }
                };

                for q in seqs {
                    let lit = q.lit as usize;
                    if lit > 0 {
                        push_run(ol, lit, last);
                    }
                    ol += lit;
                    let dc = q.dist as usize;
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
                    ol += q.len as usize;
                    last = d;
                }
                if ol < n {
                    push_run(ol, n - ol, last);
                }
                debug_assert_eq!(seg, n_segs);
            }
            PREV2.with(|x| *x.borrow_mut() = prev2);
            STRIDE2.with(|x| *x.borrow_mut() = stride2);
            STRIDE4.with(|x| *x.borrow_mut() = stride4);
            STATS.with(|sb| *sb.borrow_mut() = Some(stats));
        });
    });
}

#[cfg(test)]
pub fn encode_lits(s: &[u8], start: usize, seqs: &[Seq], packed: bool) -> Vec<u8> {
    let mut out = Vec::new();
    encode_lits_into(s, start, seqs, packed, &mut out);
    out
}

/// Encodes one literal segment choosing the strictly smallest among RAW, ORDER1 (up to k=32),
/// DELTA, POS4_RAW, POS4_DELTA, ORDER2 (clustered 4x8), STRIDE2, and STRIDE4.
fn encode_segment(recs: &[LitRec], prev2: &[u8], stride2: &[u8], stride4: &[u8], stats: &mut SegStats, words: &mut Vec<u16>, out: &mut Vec<u8>) {
    let m = recs.len();
    write_varint(out, m as u64);
    if m == 0 {
        out.push(MODE_RAW);
        return;
    }

    thread_local! {
        static BIGRAM16: std::cell::RefCell<Option<Box<[[u16; 256]; 256]>>> = const { std::cell::RefCell::new(None) };
        static BIGRAM2_16: std::cell::RefCell<Option<Box<[[u16; 256]; 256]>>> = const { std::cell::RefCell::new(None) };
        static BIGRAM: std::cell::RefCell<Option<Box<[[u32; 256]; 256]>>> = const { std::cell::RefCell::new(None) };
        static BIGRAM2: std::cell::RefCell<Option<Box<[[u32; 256]; 256]>>> = const { std::cell::RefCell::new(None) };
        static SCRATCH: std::cell::RefCell<Option<ClusterScratch>> = const { std::cell::RefCell::new(None) };
        static ENC_TBLS: std::cell::RefCell<Option<Box<[[EncSym; 256]; 40]>>> = const { std::cell::RefCell::new(None) };
    }

    let n_d0 = stats.n_d0;
    let n_d1 = stats.n_d1;
    let n_raw_after_d = stats.n_raw_after_d;
    // Finish `f_o0` from `f_p4_nd0` (4096 SIMD adds, < 1 us)
    for c in 0..16 {
        let row = &stats.f_p4_nd0[c];
        for s in 0..256 {
            stats.f_o0[s] += row[s];
        }
    }
    let f_o0 = &stats.f_o0;
    let f_d0 = &stats.f_d0;
    let f_d1 = &stats.f_d1;
    let f_raw0 = &stats.f_raw0;
    let f_p4_nd0 = &stats.f_p4_nd0;

    // Estimate bit costs (in Q12 bits, including estimated table header overhead: ~10 bits per nonzero sym + fixed hdr).
    let (h_o0, nz_o0) = entropy_q12(&f_o0);
    let raw_cost_q12 = (m as u64 * 8) << 12;
    let raw_thresh = raw_cost_q12 / 200 * 199;

    let mut h_p4_nd0 = 0u64;
    let mut nz_p4_nd0 = 0usize;
    for c in 0..16 {
        let (h, nz) = entropy_q12(&f_p4_nd0[c]);
        h_p4_nd0 += h;
        nz_p4_nd0 += nz;
    }

    // Quick random-data fast exit: if Order-0 and Pos4(non-d0) are flat noise and deltas are tiny, emit RAW immediately!
    let nd0_raw_thresh = ((m - n_d0) as u64 * 8) << 12;
    if stride2.is_empty() && stride4.is_empty() && h_o0 >= raw_thresh && h_p4_nd0 >= nd0_raw_thresh / 200 * 199 && n_d0 + n_d1 <= m / 32 {
        out.push(MODE_RAW);
        out.reserve(m);
        let base = out.len();
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            for (k, r) in recs.iter().enumerate() {
                *dst.add(k) = r.raw;
            }
            out.set_len(base + m);
        }
        return;
    }

    let mut h_d0 = 0u64;
    let mut nz_d0 = 0usize;
    if n_d0 > 0 {
        for c in 0..4 {
            let (h, nz) = entropy_q12(&f_d0[c]);
            h_d0 += h;
            nz_d0 += nz;
        }
    }
    let cost_p4_delta = if n_d0 > 0 {
        h_d0 + h_p4_nd0 + (((nz_d0 + nz_p4_nd0) as u64 * 10 + 320) << 12)
    } else {
        u64::MAX
    };

    // Pass 2 (only on compressible segments with m >= 4096): build 256 KB Order-1 bigram table
    // and cluster ONCE (reusing `map_o1` for MODE_DELTA and zero-alloc `ClusterScratch`!).
    let o1_k = if m < 4096 || (h_o0 >= raw_cost_q12 / 200 * 198 && h_p4_nd0 >= nd0_raw_thresh / 200 * 198) {
        1
    } else if m < 32_768 {
        8
    } else if m < 131_072 {
        16
    } else {
        32
    };
    let mut sc = SCRATCH.with(|s| s.borrow_mut().take()).unwrap_or_else(ClusterScratch::new);
    let mut map_o1 = [0u8; 256];
    let cost_o0_single = h_o0 + ((nz_o0 as u64 * 10 + 128) << 12);
    let mut o1_used_k = 1usize;
    let mut cost_o1 = cost_o0_single;
    sc.f_o1[0] = *f_o0;

    // Optional clustered Order-2 state (4 x 8 = 32 contexts)
    let mut map_o2_1 = [0u8; 256];
    let mut map_o2_2 = [0u8; 256];
    let mut cost_o2 = u64::MAX;

    enum HeldBigram {
        None,
        U16(Box<[[u16; 256]; 256]>),
        U32(Box<[[u32; 256]; 256]>),
    }
    let fits_u16 = f_o0.iter().all(|&c| c <= u16::MAX as u32);
    let mut hist_opt = HeldBigram::None;
    let mut used = [0u64; 4];

    if o1_k > 1 {
        let min_gain = ((m as u64) << 12) / 16;
        let map_bits = if o1_k <= 16 { 1024u64 } else { 2048u64 };
        let rp = recs.as_ptr();
        let clustered = if fits_u16 {
            // Half-size 128 KiB u16 bigram table (fits in L2, 2x faster AVX2 sparse scan & zeroing)
            let mut h16 = BIGRAM16.with(|b| b.borrow_mut().take()).unwrap_or_else(|| Box::new([[0u16; 256]; 256]));
            let hp = h16.as_mut_ptr() as *mut u16;
            unsafe {
                for i in 0..m {
                    let r = *rp.add(i);
                    let p = r.prev as usize;
                    used[p >> 6] |= 1u64 << (p & 63);
                    *hp.add((p << 8) | r.raw as usize) += 1;
                }
            }
            let ok = build_clusters_if_worth(
                BigramRef::U16(&h16),
                &used,
                o1_k,
                2,
                h_o0,
                min_gain,
                &mut map_o1,
                &mut sc.f_cl,
                &mut sc.chist,
                &mut sc.ccost_t,
                &mut sc.sparse,
            );
            hist_opt = HeldBigram::U16(h16);
            ok
        } else {
            let mut hist = BIGRAM.with(|b| b.borrow_mut().take()).unwrap_or_else(|| Box::new([[0u32; 256]; 256]));
            let hp = hist.as_mut_ptr() as *mut u32;
            unsafe {
                for i in 0..m {
                    let r = *rp.add(i);
                    let p = r.prev as usize;
                    used[p >> 6] |= 1u64 << (p & 63);
                    *hp.add((p << 8) | r.raw as usize) += 1;
                }
            }
            let ok = build_clusters_if_worth(
                BigramRef::U32(&hist),
                &used,
                o1_k,
                2,
                h_o0,
                min_gain,
                &mut map_o1,
                &mut sc.f_cl,
                &mut sc.chist,
                &mut sc.ccost_t,
                &mut sc.sparse,
            );
            hist_opt = HeldBigram::U32(hist);
            ok
        };
        if clustered {
            let mut h = 0u64;
            let mut nz = 0usize;
            for cl in 0..o1_k {
                let (hc, nzc) = entropy_q12(&sc.f_cl[cl]);
                h += hc;
                nz += nzc;
            }
            let c_cl = h + ((nz as u64 * 10 + map_bits + 256) << 12);
            if c_cl < cost_o1 {
                cost_o1 = c_cl;
                o1_used_k = o1_k;
                std::mem::swap(&mut sc.f_o1, &mut sc.f_cl);
            }
        }
    }

    // Estimate DELTA mode (`d0[pos&3]` + `d1[c1]` + raw reusing `map_o1` when clustered)
    // before ORDER2 so we can skip ORDER2 entirely when delta modes already dominate.
    let mut dr_used_k = 1usize;
    let cost_delta = if n_d0 + n_d1 > 0 {
        let mut h_d1 = 0u64;
        let mut nz_d1 = 0usize;
        for c in 0..4 {
            let (hc, nzc) = entropy_q12(&f_d1[c]);
            h_d1 += hc;
            nz_d1 += nzc;
        }
        let (h_raw0, nz_raw0) = entropy_q12(f_raw0);
        sc.f_dr[0] = *f_raw0;
        let mut h_r = h_raw0;
        let mut nz_r = nz_raw0;
        let mut map_bits = 0u64;
        let best_so_far = raw_thresh.min(cost_o1).min(cost_p4_delta);
        if o1_used_k > 1 && n_raw_after_d >= 4096 && h_d0 + h_d1 < best_so_far {
            for cl in 0..o1_used_k {
                sc.f_cl[cl].fill(0);
            }
            for r in recs.iter() {
                if (r.meta & 8) != 0 {
                    // safety: map_o1 values are in 0..o1_used_k <= 32
                    unsafe {
                        let cl = *map_o1.get_unchecked(r.prev as usize) as usize;
                        *sc.f_cl.get_unchecked_mut(cl).get_unchecked_mut(r.raw as usize) += 1;
                    }
                }
            }
            let mut h = 0u64;
            let mut nz = 0usize;
            for cl in 0..o1_used_k {
                let (hc, nzc) = entropy_q12(&sc.f_cl[cl]);
                h += hc;
                nz += nzc;
            }
            let mb = if o1_used_k <= 16 { 1024u64 } else { 2048u64 };
            let c_cl = h + ((nz as u64 * 10 + mb) << 12);
            let c_0 = h_raw0 + ((nz_raw0 as u64 * 10) << 12);
            if c_cl < c_0 {
                h_r = h;
                nz_r = nz;
                map_bits = mb;
                dr_used_k = o1_used_k;
                std::mem::swap(&mut sc.f_dr, &mut sc.f_cl);
            }
        }
        h_d0 + h_d1 + h_r + (((nz_d0 + nz_d1 + nz_r) as u64 * 10 + map_bits + 256) << 12)
    } else {
        u64::MAX
    };

    if !matches!(hist_opt, HeldBigram::None) {
        // Clustered Order-2 (4 prev2 x 8 prev1 = 32 contexts) on large strongly Order-1 segments,
        // skipped when DELTA/POS4_DELTA already beats ORDER1 by more than 5%.
        let best_d = cost_delta.min(cost_p4_delta);
        if m >= 65_536
            && o1_used_k >= 8
            && !prev2.is_empty()
            && cost_o1 < cost_o0_single
            && (cost_o1 as u128) * 100 <= (best_d as u128) * 105
        {
            let href = match &hist_opt {
                HeldBigram::U16(h) => BigramRef::U16(h),
                HeldBigram::U32(h) => BigramRef::U32(h),
                HeldBigram::None => unreachable!(),
            };
            let ok1 = if o1_used_k == 8 {
                map_o2_1 = map_o1;
                true
            } else {
                build_clusters_if_worth(
                    href,
                    &used,
                    8,
                    1,
                    h_o0,
                    0,
                    &mut map_o2_1,
                    &mut sc.f_tmp,
                    &mut sc.chist,
                    &mut sc.ccost_t,
                    &mut sc.sparse,
                )
            };
            if ok1 {
                let rp = recs.as_ptr();
                let pp = prev2.as_ptr();
                let mut used2 = [0u64; 4];
                let ok2 = if fits_u16 {
                    let mut h2 = BIGRAM2_16.with(|b| b.borrow_mut().take()).unwrap_or_else(|| Box::new([[0u16; 256]; 256]));
                    let hp = h2.as_mut_ptr() as *mut u16;
                    unsafe {
                        for i in 0..m {
                            let pi = *pp.add(i) as usize;
                            used2[pi >> 6] |= 1u64 << (pi & 63);
                            *hp.add((pi << 8) | (*rp.add(i)).raw as usize) += 1;
                        }
                    }
                    let ok = build_clusters_if_worth(
                        BigramRef::U16(&h2),
                        &used2,
                        4,
                        1,
                        h_o0,
                        0,
                        &mut map_o2_2,
                        &mut sc.f_tmp,
                        &mut sc.chist,
                        &mut sc.ccost_t,
                        &mut sc.sparse,
                    );
                    for (w, &bits) in used2.iter().enumerate() {
                        let mut b = bits;
                        while b != 0 {
                            let r = (w << 6) | b.trailing_zeros() as usize;
                            h2[r].fill(0);
                            b &= b - 1;
                        }
                    }
                    BIGRAM2_16.with(|b| *b.borrow_mut() = Some(h2));
                    ok
                } else {
                    let mut hist2 = BIGRAM2.with(|b| b.borrow_mut().take()).unwrap_or_else(|| Box::new([[0u32; 256]; 256]));
                    let hp = hist2.as_mut_ptr() as *mut u32;
                    unsafe {
                        for i in 0..m {
                            let pi = *pp.add(i) as usize;
                            used2[pi >> 6] |= 1u64 << (pi & 63);
                            *hp.add((pi << 8) | (*rp.add(i)).raw as usize) += 1;
                        }
                    }
                    let ok = build_clusters_if_worth(
                        BigramRef::U32(&hist2),
                        &used2,
                        4,
                        1,
                        h_o0,
                        0,
                        &mut map_o2_2,
                        &mut sc.f_tmp,
                        &mut sc.chist,
                        &mut sc.ccost_t,
                        &mut sc.sparse,
                    );
                    for (w, &bits) in used2.iter().enumerate() {
                        let mut b = bits;
                        while b != 0 {
                            let r = (w << 6) | b.trailing_zeros() as usize;
                            hist2[r].fill(0);
                            b &= b - 1;
                        }
                    }
                    BIGRAM2.with(|b| *b.borrow_mut() = Some(hist2));
                    ok
                };
                if ok2 {
                    for cl in 0..32 {
                        sc.f_o2[cl].fill(0);
                    }
                    unsafe {
                        let mut i = 0usize;
                        while i + 4 <= m {
                            let r0 = *rp.add(i);
                            let r1 = *rp.add(i + 1);
                            let r2 = *rp.add(i + 2);
                            let r3 = *rp.add(i + 3);
                            let c0 = ((*map_o2_2.get_unchecked(*pp.add(i) as usize) as usize) << 3) | (*map_o2_1.get_unchecked(r0.prev as usize) as usize);
                            let c1 = ((*map_o2_2.get_unchecked(*pp.add(i + 1) as usize) as usize) << 3) | (*map_o2_1.get_unchecked(r1.prev as usize) as usize);
                            let c2 = ((*map_o2_2.get_unchecked(*pp.add(i + 2) as usize) as usize) << 3) | (*map_o2_1.get_unchecked(r2.prev as usize) as usize);
                            let c3 = ((*map_o2_2.get_unchecked(*pp.add(i + 3) as usize) as usize) << 3) | (*map_o2_1.get_unchecked(r3.prev as usize) as usize);
                            *sc.f_o2.get_unchecked_mut(c0).get_unchecked_mut(r0.raw as usize) += 1;
                            *sc.f_o2.get_unchecked_mut(c1).get_unchecked_mut(r1.raw as usize) += 1;
                            *sc.f_o2.get_unchecked_mut(c2).get_unchecked_mut(r2.raw as usize) += 1;
                            *sc.f_o2.get_unchecked_mut(c3).get_unchecked_mut(r3.raw as usize) += 1;
                            i += 4;
                        }
                        while i < m {
                            let r = *rp.add(i);
                            let cl = ((*map_o2_2.get_unchecked(*pp.add(i) as usize) as usize) << 3) | (*map_o2_1.get_unchecked(r.prev as usize) as usize);
                            *sc.f_o2.get_unchecked_mut(cl).get_unchecked_mut(r.raw as usize) += 1;
                            i += 1;
                        }
                    }
                    let mut h = 0u64;
                    let mut nz = 0usize;
                    for cl in 0..32 {
                        let (hc, nzc) = entropy_q12(&sc.f_o2[cl]);
                        h += hc;
                        nz += nzc;
                    }
                    cost_o2 = h + ((nz as u64 * 10 + 1024 + 512 + 256) << 12);
                }
            }
        }
        match hist_opt {
            HeldBigram::U16(mut h16) => {
                for (w, &bits) in used.iter().enumerate() {
                    let mut b = bits;
                    while b != 0 {
                        let r = (w << 6) | b.trailing_zeros() as usize;
                        h16[r].fill(0);
                        b &= b - 1;
                    }
                }
                BIGRAM16.with(|b| *b.borrow_mut() = Some(h16));
            }
            HeldBigram::U32(mut hist) => {
                for (w, &bits) in used.iter().enumerate() {
                    let mut b = bits;
                    while b != 0 {
                        let r = (w << 6) | b.trailing_zeros() as usize;
                        hist[r].fill(0);
                        b &= b - 1;
                    }
                }
                BIGRAM.with(|b| *b.borrow_mut() = Some(hist));
            }
            HeldBigram::None => {}
        }
    }

    // Sample-gated STRIDE2 / STRIDE4 byte-delta modes
    let mut f_s2 = [[0u32; 256]; 2];
    let cost_s2 = if !stride2.is_empty() {
        for (r, &d) in recs.iter().zip(stride2.iter()) {
            f_s2[(r.meta & 1) as usize][d as usize] += 1;
        }
        let mut h = 0u64;
        let mut nz = 0usize;
        for c in 0..2 {
            let (hc, nzc) = entropy_q12(&f_s2[c]);
            h += hc;
            nz += nzc;
        }
        h + ((nz as u64 * 10 + 256) << 12)
    } else {
        u64::MAX
    };
    let mut f_s4 = [[0u32; 256]; 4];
    let cost_s4 = if !stride4.is_empty() {
        for (r, &d) in recs.iter().zip(stride4.iter()) {
            f_s4[(r.meta & 3) as usize][d as usize] += 1;
        }
        let mut h = 0u64;
        let mut nz = 0usize;
        for c in 0..4 {
            let (hc, nzc) = entropy_q12(&f_s4[c]);
            h += hc;
            nz += nzc;
        }
        h + ((nz as u64 * 10 + 256) << 12)
    } else {
        u64::MAX
    };

    // Only build `f_p4` (adding KIND_D0 records into `f_p4_nd0`) when MODE_POS4_RAW has a chance to win!
    let mut f_p4 = *f_p4_nd0;
    let best_non_p4raw = raw_thresh.min(cost_o1).min(cost_delta).min(cost_p4_delta).min(cost_o2).min(cost_s2).min(cost_s4);
    let cost_p4_raw = if n_d0 == 0 {
        h_p4_nd0 + ((nz_p4_nd0 as u64 * 10 + 256) << 12)
    } else if h_p4_nd0 + ((nz_p4_nd0 as u64 * 10 + 256) << 12) < best_non_p4raw {
        for r in recs.iter() {
            if (r.meta & 12) == 0 {
                let p4c = (((r.meta & 3) as usize) << 2) | (r.prev >> 6) as usize;
                unsafe { *f_p4.get_unchecked_mut(p4c).get_unchecked_mut(r.raw as usize) += 1 };
            }
        }
        let mut h_p4 = 0u64;
        let mut nz_p4 = 0usize;
        for c in 0..16 {
            let (h, nz) = entropy_q12(&f_p4[c]);
            h_p4 += h;
            nz_p4 += nz;
        }
        h_p4 + ((nz_p4 as u64 * 10 + 256) << 12)
    } else {
        u64::MAX
    };

    // Pick the strictly best mode (require 0.5% margin for ORDER2 over lighter modes)
    let mut best_mode = MODE_RAW;
    let mut best_cost = raw_thresh;
    if cost_o1 < best_cost {
        best_cost = cost_o1;
        best_mode = MODE_ORDER1;
    }
    if cost_delta < best_cost {
        best_cost = cost_delta;
        best_mode = MODE_DELTA;
    }
    if cost_p4_raw < best_cost {
        best_cost = cost_p4_raw;
        best_mode = MODE_POS4_RAW;
    }
    if cost_p4_delta < best_cost {
        best_cost = cost_p4_delta;
        best_mode = MODE_POS4_DELTA;
    }
    if cost_o2 < best_cost / 200 * 199 {
        best_cost = cost_o2;
        best_mode = MODE_ORDER2;
    }
    if cost_s2 < best_cost {
        best_cost = cost_s2;
        best_mode = MODE_STRIDE2;
    }
    if cost_s4 < best_cost {
        best_mode = MODE_STRIDE4;
    }

    if best_mode == MODE_RAW {
        out.push(MODE_RAW);
        out.reserve(m);
        let base = out.len();
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            for (k, r) in recs.iter().enumerate() {
                *dst.add(k) = r.raw;
            }
            out.set_len(base + m);
        }
        SCRATCH.with(|s| *s.borrow_mut() = Some(sc));
        return;
    }

    let f_o1 = &sc.f_o1;
    let f_dr = &sc.f_dr;
    let f_o2 = &sc.f_o2;

    // Build normalized tables, serialize header, and encode directly backwards from `recs`!
    let mut enc_tbls = ENC_TBLS.with(|b| b.borrow_mut().take()).unwrap_or_else(|| Box::new([[EncSym::default(); 256]; 40]));
    words.clear();
    // +2 spare for branchless speculative store when renorm == 0
    words.reserve(m + 2);
    let w_start = words.as_mut_ptr();
    let mut wp = w_start;

    out.push(best_mode);
    match best_mode {
        MODE_ORDER1 => {
            out.push(o1_used_k as u8);
            if o1_used_k > 1 {
                write_ctx_map(out, &map_o1, o1_used_k);
            }
            for cl in 0..o1_used_k {
                let norm = normalize_11(&f_o1[cl]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[cl]);
            }
        }
        MODE_DELTA => {
            out.push(dr_used_k as u8);
            if dr_used_k > 1 {
                write_ctx_map(out, &map_o1, dr_used_k);
            }
            for c in 0..4 {
                let norm = normalize_11(&f_d0[c]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[c]);
            }
            for c in 0..4 {
                let norm = normalize_11(&f_d1[c]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[4 + c]);
            }
            for cl in 0..dr_used_k {
                let norm = normalize_11(&f_dr[cl]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[8 + cl]);
            }
            if dr_used_k == 1 {
                map_o1 = [0u8; 256];
            }
        }
        MODE_POS4_RAW => {
            for c in 0..16 {
                let norm = normalize_11(&f_p4[c]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[c]);
            }
        }
        MODE_POS4_DELTA => {
            for c in 0..4 {
                let norm = normalize_11(&f_d0[c]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[c]);
            }
            for c in 0..16 {
                let norm = normalize_11(&f_p4_nd0[c]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[4 + c]);
            }
        }
        MODE_ORDER2 => {
            write_ctx_map(out, &map_o2_1, 8);
            for quad in map_o2_2.chunks_exact(4) {
                out.push((quad[0] & 3) | ((quad[1] & 3) << 2) | ((quad[2] & 3) << 4) | ((quad[3] & 3) << 6));
            }
            for cl in 0..32 {
                let norm = normalize_11(&f_o2[cl]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[cl]);
            }
        }
        MODE_STRIDE2 => {
            for c in 0..2 {
                let norm = normalize_11(&f_s2[c]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[c]);
            }
        }
        MODE_STRIDE4 => {
            for c in 0..4 {
                let norm = normalize_11(&f_s4[c]);
                write_table(out, &norm);
                build_enc_table(&norm, &mut enc_tbls[c]);
            }
        }
        _ => unreachable!(),
    }

    let (s0, s1) = {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("bmi2") {
            unsafe {
                encode_seg_bmi2(
                    best_mode, o1_used_k, recs, prev2, stride2, stride4, &map_o1, &map_o2_1, &map_o2_2, &enc_tbls, &mut wp,
                )
            }
        } else {
            unsafe {
                encode_seg_body(
                    best_mode, o1_used_k, recs, prev2, stride2, stride4, &map_o1, &map_o2_1, &map_o2_2, &enc_tbls, &mut wp,
                )
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe {
            encode_seg_body(
                best_mode, o1_used_k, recs, prev2, stride2, stride4, &map_o1, &map_o2_1, &map_o2_2, &enc_tbls, &mut wp,
            )
        }
    };

    let n_words = unsafe { wp.offset_from(w_start) as usize };
    unsafe { words.set_len(n_words) };
    // Emit header length, initial states (s0, s1), and words in reverse (forward decode order)
    ENC_TBLS.with(|b| *b.borrow_mut() = Some(enc_tbls));
    SCRATCH.with(|s| *s.borrow_mut() = Some(sc));
    let stream_bytes = 8 + n_words * 2;
    write_varint(out, stream_bytes as u64);
    out.reserve(stream_bytes);
    out.extend_from_slice(&s0.to_le_bytes());
    out.extend_from_slice(&s1.to_le_bytes());
    append_words_rev(&words, out);
}

/// BMI2-accelerated (`mulx` non-flag-clobbering dual 128-bit multiplies!) 2-state literal
/// encoder inner loop. Identical arithmetic to the portable scalar version.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn encode_seg_body(
    best_mode: u8,
    o1_used_k: usize,
    recs: &[LitRec],
    prev2: &[u8],
    stride2: &[u8],
    stride4: &[u8],
    map_o1: &[u8; 256],
    map_o2_1: &[u8; 256],
    map_o2_2: &[u8; 256],
    enc_tbls: &[[EncSym; 256]; 40],
    wp: &mut *mut u16,
) -> (u32, u32) {
    let m = recs.len();
    let mut s0 = RANS_L;
    let mut s1 = RANS_L;
    unsafe {
        match best_mode {
            MODE_ORDER1 => {
                let mut i = m;
                if o1_used_k == 1 {
                    let t0 = &enc_tbls[0];
                    if i & 1 == 1 {
                        i -= 1;
                        s0 = rans_put_raw(s0, t0.get_unchecked(recs.get_unchecked(i).raw as usize), wp);
                    }
                    while i >= 2 {
                        i -= 2;
                        let r1 = recs.get_unchecked(i + 1);
                        let r0 = recs.get_unchecked(i);
                        let (ns1, ns0) = rans_put_pair(
                            s1,
                            t0.get_unchecked(r1.raw as usize),
                            s0,
                            t0.get_unchecked(r0.raw as usize),
                            wp,
                        );
                        s1 = ns1;
                        s0 = ns0;
                    }
                } else {
                    if i & 1 == 1 {
                        i -= 1;
                        let r = recs.get_unchecked(i);
                        let c = *map_o1.get_unchecked(r.prev as usize) as usize;
                        s0 = rans_put_raw(s0, enc_tbls.get_unchecked(c).get_unchecked(r.raw as usize), wp);
                    }
                    while i >= 2 {
                        i -= 2;
                        let r1 = recs.get_unchecked(i + 1);
                        let r0 = recs.get_unchecked(i);
                        let c1 = *map_o1.get_unchecked(r1.prev as usize) as usize;
                        let c0 = *map_o1.get_unchecked(r0.prev as usize) as usize;
                        let (ns1, ns0) = rans_put_pair(
                            s1,
                            enc_tbls.get_unchecked(c1).get_unchecked(r1.raw as usize),
                            s0,
                            enc_tbls.get_unchecked(c0).get_unchecked(r0.raw as usize),
                            wp,
                        );
                        s1 = ns1;
                        s0 = ns0;
                    }
                }
            }
            MODE_DELTA => {
                let get_cs = |r: &LitRec| -> (usize, usize) {
                    let is_raw = (r.meta & 8) != 0;
                    let is_d1 = (r.meta & 4) != 0;
                    let d_ctx = if is_d1 { 4 + (r.meta >> 4) as usize } else { (r.meta & 3) as usize };
                    let r_ctx = 8 + *map_o1.get_unchecked(r.prev as usize) as usize;
                    let c = if is_raw { r_ctx } else { d_ctx };
                    let sym = if is_raw { r.raw as usize } else { r.delta as usize };
                    (c, sym)
                };
                let mut i = m;
                if i & 1 == 1 {
                    i -= 1;
                    let (c, sym) = get_cs(recs.get_unchecked(i));
                    s0 = rans_put_raw(s0, enc_tbls.get_unchecked(c).get_unchecked(sym), wp);
                }
                while i >= 2 {
                    i -= 2;
                    let (c1, sym1) = get_cs(recs.get_unchecked(i + 1));
                    let (c0, sym0) = get_cs(recs.get_unchecked(i));
                    let (ns1, ns0) = rans_put_pair(
                        s1,
                        enc_tbls.get_unchecked(c1).get_unchecked(sym1),
                        s0,
                        enc_tbls.get_unchecked(c0).get_unchecked(sym0),
                        wp,
                    );
                    s1 = ns1;
                    s0 = ns0;
                }
            }
            MODE_POS4_RAW => {
                let mut i = m;
                if i & 1 == 1 {
                    i -= 1;
                    let r = recs.get_unchecked(i);
                    let c = (((r.meta & 3) << 2) | (r.prev >> 6)) as usize;
                    s0 = rans_put_raw(s0, enc_tbls.get_unchecked(c).get_unchecked(r.raw as usize), wp);
                }
                while i >= 2 {
                    i -= 2;
                    let r1 = recs.get_unchecked(i + 1);
                    let r0 = recs.get_unchecked(i);
                    let c1 = (((r1.meta & 3) << 2) | (r1.prev >> 6)) as usize;
                    let c0 = (((r0.meta & 3) << 2) | (r0.prev >> 6)) as usize;
                    let (ns1, ns0) = rans_put_pair(
                        s1,
                        enc_tbls.get_unchecked(c1).get_unchecked(r1.raw as usize),
                        s0,
                        enc_tbls.get_unchecked(c0).get_unchecked(r0.raw as usize),
                        wp,
                    );
                    s1 = ns1;
                    s0 = ns0;
                }
            }
            MODE_POS4_DELTA => {
                let get_cs = |r: &LitRec| -> (usize, usize) {
                    let is_d0 = (r.meta & 12) == 0;
                    let d_ctx = (r.meta & 3) as usize;
                    let p4_ctx = 4 + (((r.meta & 3) << 2) | (r.prev >> 6)) as usize;
                    let c = if is_d0 { d_ctx } else { p4_ctx };
                    let sym = if is_d0 { r.delta as usize } else { r.raw as usize };
                    (c, sym)
                };
                let mut i = m;
                if i & 1 == 1 {
                    i -= 1;
                    let (c, sym) = get_cs(recs.get_unchecked(i));
                    s0 = rans_put_raw(s0, enc_tbls.get_unchecked(c).get_unchecked(sym), wp);
                }
                while i >= 2 {
                    i -= 2;
                    let (c1, sym1) = get_cs(recs.get_unchecked(i + 1));
                    let (c0, sym0) = get_cs(recs.get_unchecked(i));
                    let (ns1, ns0) = rans_put_pair(
                        s1,
                        enc_tbls.get_unchecked(c1).get_unchecked(sym1),
                        s0,
                        enc_tbls.get_unchecked(c0).get_unchecked(sym0),
                        wp,
                    );
                    s1 = ns1;
                    s0 = ns0;
                }
            }
            MODE_ORDER2 => {
                let mut i = m;
                if i & 1 == 1 {
                    i -= 1;
                    let r = recs.get_unchecked(i);
                    let p2 = *prev2.get_unchecked(i) as usize;
                    let c = ((*map_o2_2.get_unchecked(p2) as usize) << 3) | (*map_o2_1.get_unchecked(r.prev as usize) as usize);
                    s0 = rans_put_raw(s0, enc_tbls.get_unchecked(c).get_unchecked(r.raw as usize), wp);
                }
                while i >= 2 {
                    i -= 2;
                    let r1 = recs.get_unchecked(i + 1);
                    let r0 = recs.get_unchecked(i);
                    let p2_1 = *prev2.get_unchecked(i + 1) as usize;
                    let p2_0 = *prev2.get_unchecked(i) as usize;
                    let c1 = ((*map_o2_2.get_unchecked(p2_1) as usize) << 3) | (*map_o2_1.get_unchecked(r1.prev as usize) as usize);
                    let c0 = ((*map_o2_2.get_unchecked(p2_0) as usize) << 3) | (*map_o2_1.get_unchecked(r0.prev as usize) as usize);
                    let (ns1, ns0) = rans_put_pair(
                        s1,
                        enc_tbls.get_unchecked(c1).get_unchecked(r1.raw as usize),
                        s0,
                        enc_tbls.get_unchecked(c0).get_unchecked(r0.raw as usize),
                        wp,
                    );
                    s1 = ns1;
                    s0 = ns0;
                }
            }
            MODE_STRIDE2 => {
                let mut i = m;
                if i & 1 == 1 {
                    i -= 1;
                    let c = (recs.get_unchecked(i).meta & 1) as usize;
                    let sym = *stride2.get_unchecked(i) as usize;
                    s0 = rans_put_raw(s0, enc_tbls.get_unchecked(c).get_unchecked(sym), wp);
                }
                while i >= 2 {
                    i -= 2;
                    let c1 = (recs.get_unchecked(i + 1).meta & 1) as usize;
                    let c0 = (recs.get_unchecked(i).meta & 1) as usize;
                    let sym1 = *stride2.get_unchecked(i + 1) as usize;
                    let sym0 = *stride2.get_unchecked(i) as usize;
                    let (ns1, ns0) = rans_put_pair(
                        s1,
                        enc_tbls.get_unchecked(c1).get_unchecked(sym1),
                        s0,
                        enc_tbls.get_unchecked(c0).get_unchecked(sym0),
                        wp,
                    );
                    s1 = ns1;
                    s0 = ns0;
                }
            }
            MODE_STRIDE4 => {
                let mut i = m;
                if i & 1 == 1 {
                    i -= 1;
                    let c = (recs.get_unchecked(i).meta & 3) as usize;
                    let sym = *stride4.get_unchecked(i) as usize;
                    s0 = rans_put_raw(s0, enc_tbls.get_unchecked(c).get_unchecked(sym), wp);
                }
                while i >= 2 {
                    i -= 2;
                    let c1 = (recs.get_unchecked(i + 1).meta & 3) as usize;
                    let c0 = (recs.get_unchecked(i).meta & 3) as usize;
                    let sym1 = *stride4.get_unchecked(i + 1) as usize;
                    let sym0 = *stride4.get_unchecked(i) as usize;
                    let (ns1, ns0) = rans_put_pair(
                        s1,
                        enc_tbls.get_unchecked(c1).get_unchecked(sym1),
                        s0,
                        enc_tbls.get_unchecked(c0).get_unchecked(sym0),
                        wp,
                    );
                    s1 = ns1;
                    s0 = ns0;
                }
            }
            _ => unreachable!(),
        }
    }
    (s0, s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn encode_seg_bmi2(
    best_mode: u8,
    o1_used_k: usize,
    recs: &[LitRec],
    prev2: &[u8],
    stride2: &[u8],
    stride4: &[u8],
    map_o1: &[u8; 256],
    map_o2_1: &[u8; 256],
    map_o2_2: &[u8; 256],
    enc_tbls: &[[EncSym; 256]; 40],
    wp: &mut *mut u16,
) -> (u32, u32) {
    unsafe { encode_seg_body(best_mode, o1_used_k, recs, prev2, stride2, stride4, map_o1, map_o2_1, map_o2_2, enc_tbls, wp) }
}

/// 100% branchless, division-free single 11-bit rANS step (`x + cum + q * (SCALE - freq)`).
#[inline(always)]
unsafe fn rans_put_raw(mut x: u32, e: &EncSym, wp: &mut *mut u16) -> u32 {
    let renorm = (x > e.max_x) as usize;
    unsafe {
        **wp = x as u16;
        *wp = wp.add(renorm);
    }
    x >>= (renorm << 4) as u32;
    let q = ((((x as u64) << 1) as u128).wrapping_mul(e.rcp as u128) >> 64) as u32;
    x.wrapping_add(e.cum as u32).wrapping_add(q.wrapping_mul(e.neg_freq as u32))
}

/// Parallel-ILP branchless 2-state rANS step: updates `wp` once for both states so the
/// two independent 128-bit reciprocal multiplies run concurrently!
#[inline(always)]
unsafe fn rans_put_pair(s1: u32, e1: &EncSym, s0: u32, e0: &EncSym, wp: &mut *mut u16) -> (u32, u32) {
    let r1 = (s1 > e1.max_x) as usize;
    let r0 = (s0 > e0.max_x) as usize;
    unsafe {
        let p = *wp;
        *p = s1 as u16;
        *p.add(r1) = s0 as u16;
        *wp = p.add(r1 + r0);
    }
    let x1 = s1 >> ((r1 << 4) as u32);
    let x0 = s0 >> ((r0 << 4) as u32);
    let q1 = ((((x1 as u64) << 1) as u128).wrapping_mul(e1.rcp as u128) >> 64) as u32;
    let q0 = ((((x0 as u64) << 1) as u128).wrapping_mul(e0.rcp as u128) >> 64) as u32;
    let ns1 = x1.wrapping_add(e1.cum as u32).wrapping_add(q1.wrapping_mul(e1.neg_freq as u32));
    let ns0 = x0.wrapping_add(e0.cum as u32).wrapping_add(q0.wrapping_mul(e0.neg_freq as u32));
    (ns1, ns0)
}

fn write_ctx_map(out: &mut Vec<u8>, map: &[u8; 256], k: usize) {
    if k <= 16 {
        // Pack 2 nibbles per byte (128 bytes)
        for pair in map.chunks_exact(2) {
            out.push((pair[0] & 15) | ((pair[1] & 15) << 4));
        }
    } else {
        out.extend_from_slice(map);
    }
}

fn read_ctx_map(r: &mut &[u8], map: &mut [u8; 256], k: usize) -> Result<(), String> {
    let e = || "corrupt literal context map".to_string();
    if k <= 16 {
        if r.len() < 128 {
            return Err(e());
        }
        let (b, rest) = r.split_at(128);
        *r = rest;
        for (i, &byte) in b.iter().enumerate() {
            let a = byte & 15;
            let c = byte >> 4;
            if a as usize >= k || c as usize >= k {
                return Err(e());
            }
            map[i * 2] = a;
            map[i * 2 + 1] = c;
        }
    } else {
        if r.len() < 256 {
            return Err(e());
        }
        let (b, rest) = r.split_at(256);
        *r = rest;
        for (i, &v) in b.iter().enumerate() {
            if v as usize >= k {
                return Err(e());
            }
            map[i] = v;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- inline decoder

thread_local! {
    /// Reused flat decode table (up to 32 contexts * 2048 entries = 256 KB) per thread.
    static DEC_TBL: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Inline 2-state rANS literal decoder over a block's literal segments.
pub struct LitDec<'a> {
    rest: &'a [u8],
    segs_left: usize,
    /// Remaining literals in the active segment
    seg_rem: usize,
    mode: u8,
    n_ctx: usize,
    ctx_map: [u8; 256],
    ctx_map2: [u8; 256],
    /// Raw slice (for MODE_RAW) or rANS byte stream (for rANS modes)
    ptr: *const u8,
    end: *const u8,
    s0: u32,
    s1: u32,
    parity: bool,
    c1: usize,
    bad: bool,
    tbl: Vec<u32>,
}

impl Drop for LitDec<'_> {
    fn drop(&mut self) {
        let t = std::mem::take(&mut self.tbl);
        if !t.is_empty() {
            DEC_TBL.with(|x| *x.borrow_mut() = t);
        }
    }
}

impl<'a> LitDec<'a> {
    pub fn new(src: &'a [u8]) -> Result<LitDec<'a>, String> {
        let e = || "corrupt LZ block".to_string();
        let mut r = src;
        let n_segs = read_varint(&mut r).map_err(|_| e())? as usize;
        if n_segs > MAX_SEGS * 2 {
            return Err(e());
        }
        let tbl = DEC_TBL.with(|x| std::mem::take(&mut *x.borrow_mut()));
        let mut d = LitDec {
            rest: r,
            segs_left: n_segs,
            seg_rem: 0,
            mode: MODE_RAW,
            n_ctx: 0,
            ctx_map: [0; 256],
            ctx_map2: [0; 256],
            ptr: r.as_ptr(),
            end: r.as_ptr(),
            s0: RANS_L,
            s1: RANS_L,
            parity: false,
            c1: 0,
            bad: false,
            tbl,
        };
        if n_segs > 0 {
            d.load_segment()?;
        }
        Ok(d)
    }

    /// Consumes the current segment's end check and loads the next segment's tables and states.
    #[cold]
    #[inline(never)]
    fn load_segment(&mut self) -> Result<(), String> {
        let e = || "corrupt LZ block".to_string();
        if self.bad {
            return Err(e());
        }
        if self.segs_left == 0 {
            return Err(e());
        }
        self.segs_left -= 1;
        let mut r = self.rest;
        let seg_lits = read_varint(&mut r).map_err(|_| e())? as usize;
        let (&mode, rest) = r.split_first().ok_or_else(e)?;
        r = rest;
        self.seg_rem = seg_lits;
        self.mode = mode;
        self.parity = false;
        self.c1 = 0;

        if mode == MODE_RAW {
            if seg_lits > r.len() {
                return Err(e());
            }
            let (raw, tail) = r.split_at(seg_lits);
            self.ptr = raw.as_ptr();
            self.end = unsafe { raw.as_ptr().add(raw.len()) };
            self.rest = tail;
            return Ok(());
        }

        let n_tbls = match mode {
            MODE_ORDER1 => {
                let (&k, rest) = r.split_first().ok_or_else(e)?;
                r = rest;
                let k = k as usize;
                if k == 0 || k > 32 {
                    return Err(e());
                }
                self.n_ctx = k;
                if k > 1 {
                    read_ctx_map(&mut r, &mut self.ctx_map, k)?;
                } else {
                    self.ctx_map.fill(0);
                }
                k
            }
            MODE_DELTA => {
                let (&k, rest) = r.split_first().ok_or_else(e)?;
                r = rest;
                let k = k as usize;
                if k == 0 || k > 32 {
                    return Err(e());
                }
                self.n_ctx = k;
                if k > 1 {
                    read_ctx_map(&mut r, &mut self.ctx_map, k)?;
                } else {
                    self.ctx_map.fill(0);
                }
                8 + k
            }
            MODE_POS4_RAW => {
                self.n_ctx = 16;
                16
            }
            MODE_POS4_DELTA => {
                self.n_ctx = 20;
                20
            }
            MODE_ORDER2 => {
                read_ctx_map(&mut r, &mut self.ctx_map, 8)?;
                if r.len() < 64 {
                    return Err(e());
                }
                let (b, rest) = r.split_at(64);
                r = rest;
                for (i, &byte) in b.iter().enumerate() {
                    self.ctx_map2[i * 4] = byte & 3;
                    self.ctx_map2[i * 4 + 1] = (byte >> 2) & 3;
                    self.ctx_map2[i * 4 + 2] = (byte >> 4) & 3;
                    self.ctx_map2[i * 4 + 3] = byte >> 6;
                }
                self.n_ctx = 32;
                32
            }
            MODE_STRIDE2 => {
                self.n_ctx = 2;
                2
            }
            MODE_STRIDE4 => {
                self.n_ctx = 4;
                4
            }
            _ => return Err(e()),
        };

        let need = n_tbls << PROB_BITS;
        if self.tbl.len() < need {
            self.tbl.resize(need, 0);
        }
        let mut norm = [0u16; 256];
        for c in 0..n_tbls {
            read_table(&mut r, &mut norm)?;
            build_dec_table(&norm, &mut self.tbl[c << PROB_BITS..(c + 1) << PROB_BITS]);
        }
        let sbytes = read_varint(&mut r).map_err(|_| e())? as usize;
        if sbytes < 8 || sbytes > r.len() {
            return Err(e());
        }
        let (stream, tail) = r.split_at(sbytes);
        self.s0 = u32::from_le_bytes(stream[0..4].try_into().unwrap());
        self.s1 = u32::from_le_bytes(stream[4..8].try_into().unwrap());
        if self.s0 < RANS_L || self.s1 < RANS_L {
            return Err(e());
        }
        self.ptr = unsafe { stream.as_ptr().add(8) };
        self.end = unsafe { stream.as_ptr().add(stream.len()) };
        self.rest = tail;
        Ok(())
    }

    #[inline(always)]
    fn verify_seg_end(&self) -> Result<(), String> {
        if self.bad {
            return Err("corrupt LZ block".into());
        }
        if self.mode != MODE_RAW && (self.s0 != RANS_L || self.s1 != RANS_L || self.ptr != self.end) {
            return Err("corrupt LZ block".into());
        }
        Ok(())
    }

    /// Verifies all literal segments and bytes in the literal stream were consumed cleanly.
    pub fn finish(self) -> Result<(), String> {
        if self.seg_rem != 0 || self.segs_left != 0 || !self.rest.is_empty() {
            return Err("corrupt LZ block".into());
        }
        self.verify_seg_end()
    }

    /// Decodes one symbol from state `s` using context `ctx`, refilling 16 bits when needed.
    #[inline(always)]
    unsafe fn step_one(&mut self, ctx: usize, use_s1: bool) -> u8 {
        let s = if use_s1 { self.s1 } else { self.s0 };
        let e = unsafe { *self.tbl.get_unchecked((ctx << PROB_BITS) | (s & MASK) as usize) };
        let freq = e & 0xFFF;
        self.bad |= freq == 0;
        let bias = (e >> 12) & 0xFFF;
        let sym = (e >> 24) as u8;
        let mut ns = freq.wrapping_mul(s >> PROB_BITS).wrapping_add(bias);
        if ns < RANS_L {
            if (self.end as usize) - (self.ptr as usize) >= 2 {
                let w = unsafe { (self.ptr as *const u16).read_unaligned() }.to_le() as u32;
                self.ptr = unsafe { self.ptr.add(2) };
                ns = (ns << 16) | w;
            } else {
                self.bad = true;
            }
        }
        if use_s1 {
            self.s1 = ns;
        } else {
            self.s0 = ns;
        }
        sym
    }

    /// Decodes a literal run of `lit` bytes directly into `out[ol..ol + lit]`.
    /// `last` is the previous match distance (`0` if none yet); `hist` is the reference history.
    /// Safety: caller guarantees `ol + lit <= out_cap` (with 16 bytes spare) and `last <= hist.len() + ol`.
    #[inline(always)]
    pub unsafe fn decode_run(&mut self, o: *mut u8, ol: usize, lit: usize, last: usize, hist: &[u8]) -> Result<(), String> {
        if lit <= self.seg_rem {
            // Fast path: 99.99% of runs stay inside the active segment
            self.seg_rem -= lit;
            match self.mode {
                MODE_RAW => unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr, o.add(ol), lit);
                    self.ptr = self.ptr.add(lit);
                },
                MODE_ORDER1 => unsafe { self.dec_order1_off(o, ol, lit, 0) },
                MODE_DELTA => unsafe { self.dec_delta(o, ol, 0, lit, last, hist) },
                MODE_POS4_RAW => unsafe { self.dec_pos4_off(o, ol, lit, 0) },
                MODE_POS4_DELTA => unsafe { self.dec_pos4_delta(o, ol, 0, lit, last, hist) },
                MODE_ORDER2 => unsafe { self.dec_order2(o, ol, lit) },
                MODE_STRIDE2 => unsafe { self.dec_stride::<2>(o, ol, lit) },
                MODE_STRIDE4 => unsafe { self.dec_stride::<4>(o, ol, lit) },
                _ => return Err("corrupt LZ block".into()),
            }
            return Ok(());
        }
        unsafe { self.decode_run_slow(o, ol, lit, last, hist) }
    }

    #[cold]
    #[inline(never)]
    unsafe fn decode_run_slow(&mut self, o: *mut u8, ol: usize, lit: usize, last: usize, hist: &[u8]) -> Result<(), String> {
        let mut done = 0usize;
        while done < lit {
            if self.seg_rem == 0 {
                self.verify_seg_end()?;
                self.load_segment()?;
            }
            let take = (lit - done).min(self.seg_rem);
            self.seg_rem -= take;
            let cur_ol = ol + done;
            match self.mode {
                MODE_RAW => unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr, o.add(cur_ol), take);
                    self.ptr = self.ptr.add(take);
                },
                MODE_ORDER1 => unsafe { self.dec_order1_off(o, cur_ol, take, 0) },
                MODE_DELTA => unsafe { self.dec_delta(o, cur_ol, done, take, last, hist) },
                MODE_POS4_RAW => unsafe { self.dec_pos4_off(o, cur_ol, take, 0) },
                MODE_POS4_DELTA => unsafe { self.dec_pos4_delta(o, cur_ol, done, take, last, hist) },
                MODE_ORDER2 => unsafe { self.dec_order2(o, cur_ol, take) },
                MODE_STRIDE2 => unsafe { self.dec_stride::<2>(o, cur_ol, take) },
                MODE_STRIDE4 => unsafe { self.dec_stride::<4>(o, cur_ol, take) },
                _ => return Err("corrupt LZ block".into()),
            }
            done += take;
        }
        Ok(())
    }

    /// Tight 2-state interleaved decode loop for clustered Order-1 contexts starting at table `ctx_base`.
    #[inline(always)]
    unsafe fn dec_order1_off(&mut self, o: *mut u8, ol: usize, take: usize, ctx_base: usize) {
        let mut prev = if ol == 0 { 0u8 } else { unsafe { *o.add(ol - 1) } };
        let mut i = 0usize;
        let mut s0 = self.s0;
        let mut s1 = self.s1;
        let mut ptr = self.ptr;
        let end = self.end;
        let mut bad = self.bad;
        let mut parity = self.parity;
        let tbl = unsafe { self.tbl.as_ptr().add(ctx_base << PROB_BITS) };
        let cmap = &self.ctx_map;
        let single = self.n_ctx == 1;

        if parity && i < take {
            let ctx = if single { 0 } else { cmap[prev as usize] as usize };
            let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s1 & MASK) as usize) };
            let freq = e & 0xFFF;
            bad |= freq == 0;
            let b = (e >> 24) as u8;
            s1 = freq.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
            if s1 < RANS_L {
                if (end as usize) - (ptr as usize) >= 2 {
                    s1 = (s1 << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                    ptr = unsafe { ptr.add(2) };
                } else {
                    bad = true;
                }
            }
            unsafe { *o.add(ol) = b };
            prev = b;
            i += 1;
            parity = false;
        }

        // Fast 2-at-a-time (and 4-at-a-time for Order-0 `single`) unrolled branchless loop!
        if single {
            while i + 4 <= take && (end as usize) - (ptr as usize) >= 8 {
                let e0 = unsafe { *tbl.add((s0 & MASK) as usize) };
                let e1 = unsafe { *tbl.add((s1 & MASK) as usize) };
                let f0 = e0 & 0xFFF;
                let f1 = e1 & 0xFFF;
                bad |= (f0 == 0) | (f1 == 0);
                let b0 = (e0 >> 24) as u8;
                let b1 = (e1 >> 24) as u8;
                let ns0 = f0.wrapping_mul(s0 >> PROB_BITS).wrapping_add((e0 >> 12) & 0xFFF);
                let r0 = (ns0 < RANS_L) as u32;
                let m0 = 0u32.wrapping_sub(r0);
                let w0 = unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                let ptr1 = unsafe { ptr.add((r0 as usize) << 1) };
                s0 = (ns0 & !m0) | (((ns0 << 16) | w0) & m0);
                let ns1 = f1.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e1 >> 12) & 0xFFF);
                let r1 = (ns1 < RANS_L) as u32;
                let m1 = 0u32.wrapping_sub(r1);
                let w1 = unsafe { (ptr1 as *const u16).read_unaligned() }.to_le() as u32;
                let ptr2 = unsafe { ptr1.add((r1 as usize) << 1) };
                s1 = (ns1 & !m1) | (((ns1 << 16) | w1) & m1);

                let e2 = unsafe { *tbl.add((s0 & MASK) as usize) };
                let e3 = unsafe { *tbl.add((s1 & MASK) as usize) };
                let f2 = e2 & 0xFFF;
                let f3 = e3 & 0xFFF;
                bad |= (f2 == 0) | (f3 == 0);
                let b2 = (e2 >> 24) as u8;
                let b3 = (e3 >> 24) as u8;
                let ns2 = f2.wrapping_mul(s0 >> PROB_BITS).wrapping_add((e2 >> 12) & 0xFFF);
                let r2 = (ns2 < RANS_L) as u32;
                let m2 = 0u32.wrapping_sub(r2);
                let w2 = unsafe { (ptr2 as *const u16).read_unaligned() }.to_le() as u32;
                let ptr3 = unsafe { ptr2.add((r2 as usize) << 1) };
                s0 = (ns2 & !m2) | (((ns2 << 16) | w2) & m2);
                let ns3 = f3.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e3 >> 12) & 0xFFF);
                let r3 = (ns3 < RANS_L) as u32;
                let m3 = 0u32.wrapping_sub(r3);
                let w3 = unsafe { (ptr3 as *const u16).read_unaligned() }.to_le() as u32;
                s1 = (ns3 & !m3) | (((ns3 << 16) | w3) & m3);
                ptr = unsafe { ptr3.add((r3 as usize) << 1) };

                let packed = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16) | ((b3 as u32) << 24);
                unsafe { (o.add(ol + i) as *mut u32).write_unaligned(packed.to_le()) };
                prev = b3;
                i += 4;
            }
            while i + 2 <= take && (end as usize) - (ptr as usize) >= 4 {
                let e0 = unsafe { *tbl.add((s0 & MASK) as usize) };
                let e1 = unsafe { *tbl.add((s1 & MASK) as usize) };
                let f0 = e0 & 0xFFF;
                let f1 = e1 & 0xFFF;
                bad |= (f0 == 0) | (f1 == 0);
                let b0 = (e0 >> 24) as u8;
                let b1 = (e1 >> 24) as u8;
                let ns0 = f0.wrapping_mul(s0 >> PROB_BITS).wrapping_add((e0 >> 12) & 0xFFF);
                let r0 = (ns0 < RANS_L) as u32;
                let m0 = 0u32.wrapping_sub(r0);
                let w0 = unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                let ptr1 = unsafe { ptr.add((r0 as usize) << 1) };
                s0 = (ns0 & !m0) | (((ns0 << 16) | w0) & m0);
                let ns1 = f1.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e1 >> 12) & 0xFFF);
                let r1 = (ns1 < RANS_L) as u32;
                let m1 = 0u32.wrapping_sub(r1);
                let w1 = unsafe { (ptr1 as *const u16).read_unaligned() }.to_le() as u32;
                s1 = (ns1 & !m1) | (((ns1 << 16) | w1) & m1);
                ptr = unsafe { ptr1.add((r1 as usize) << 1) };
                unsafe {
                    *o.add(ol + i) = b0;
                    *o.add(ol + i + 1) = b1;
                }
                prev = b1;
                i += 2;
            }
        } else {
            while i + 2 <= take && (end as usize) - (ptr as usize) >= 4 {
                let c0 = cmap[prev as usize] as usize;
                let e0 = unsafe { *tbl.add((c0 << PROB_BITS) | (s0 & MASK) as usize) };
                let f0 = e0 & 0xFFF;
                let b0 = (e0 >> 24) as u8;
                let c1 = cmap[b0 as usize] as usize;
                let e1 = unsafe { *tbl.add((c1 << PROB_BITS) | (s1 & MASK) as usize) };
                let f1 = e1 & 0xFFF;
                let b1 = (e1 >> 24) as u8;
                bad |= (f0 == 0) | (f1 == 0);
                let ns0 = f0.wrapping_mul(s0 >> PROB_BITS).wrapping_add((e0 >> 12) & 0xFFF);
                let r0 = (ns0 < RANS_L) as u32;
                let m0 = 0u32.wrapping_sub(r0);
                let w0 = unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                let ptr1 = unsafe { ptr.add((r0 as usize) << 1) };
                s0 = (ns0 & !m0) | (((ns0 << 16) | w0) & m0);
                let ns1 = f1.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e1 >> 12) & 0xFFF);
                let r1 = (ns1 < RANS_L) as u32;
                let m1 = 0u32.wrapping_sub(r1);
                let w1 = unsafe { (ptr1 as *const u16).read_unaligned() }.to_le() as u32;
                s1 = (ns1 & !m1) | (((ns1 << 16) | w1) & m1);
                ptr = unsafe { ptr1.add((r1 as usize) << 1) };
                unsafe {
                    *o.add(ol + i) = b0;
                    *o.add(ol + i + 1) = b1;
                }
                prev = b1;
                i += 2;
            }
        }

        // Tail in local registers (avoids spilling back to self on every 1-byte run!)
        while i < take {
            let ctx = if single { 0 } else { cmap[prev as usize] as usize };
            let s = if parity { s1 } else { s0 };
            let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s & MASK) as usize) };
            let freq = e & 0xFFF;
            bad |= freq == 0;
            let b = (e >> 24) as u8;
            let mut ns = freq.wrapping_mul(s >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
            if ns < RANS_L {
                if (end as usize) - (ptr as usize) >= 2 {
                    ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                    ptr = unsafe { ptr.add(2) };
                } else {
                    bad = true;
                }
            }
            if parity { s1 = ns; } else { s0 = ns; }
            parity = !parity;
            unsafe { *o.add(ol + i) = b };
            prev = b;
            i += 1;
        }
        self.s0 = s0;
        self.s1 = s1;
        self.ptr = ptr;
        self.bad = bad;
        self.parity = parity;
    }

    #[inline(always)]
    unsafe fn dec_delta(&mut self, o: *mut u8, ol: usize, run_off: usize, take: usize, last: usize, hist: &[u8]) {
        let d_rem = if last == 0 { 0 } else { DLIT.saturating_sub(run_off).min(take) };
        if d_rem > 0 {
            let mut s0 = self.s0;
            let mut s1 = self.s1;
            let mut ptr = self.ptr;
            let end = self.end;
            let mut bad = self.bad;
            let mut parity = self.parity;
            let mut c1 = self.c1;
            let tbl = self.tbl.as_ptr();
            if last <= ol {
                // Fast path: all reference bytes are already in `o` (no hist branch, hoisted d0!)
                let src = unsafe { o.add(ol - last) };
                let dst = unsafe { o.add(ol) };
                let mut i = 0usize;
                if run_off == 0 {
                    let ctx = ol & 3;
                    let s = if parity { s1 } else { s0 };
                    let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s & MASK) as usize) };
                    let freq = e & 0xFFF;
                    bad |= freq == 0;
                    let dv = (e >> 24) as u8;
                    let mut ns = freq.wrapping_mul(s >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
                    if ns < RANS_L {
                        if (end as usize) - (ptr as usize) >= 2 {
                            ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                            ptr = unsafe { ptr.add(2) };
                        } else {
                            bad = true;
                        }
                    }
                    if parity { s1 = ns; } else { s0 = ns; }
                    parity = !parity;
                    unsafe { *dst = dv.wrapping_add(*src) };
                    i = 1;
                }
                if parity && i < d_rem {
                    let ctx = 4 + c1;
                    let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s1 & MASK) as usize) };
                    let freq = e & 0xFFF;
                    bad |= freq == 0;
                    let dv = (e >> 24) as u8;
                    let mut ns = freq.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
                    if ns < RANS_L {
                        if (end as usize) - (ptr as usize) >= 2 {
                            ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                            ptr = unsafe { ptr.add(2) };
                        } else {
                            bad = true;
                        }
                    }
                    s1 = ns;
                    parity = false;
                    c1 = D1_CLASS[dv as usize] as usize;
                    unsafe { *dst.add(i) = dv.wrapping_add(*src.add(i)) };
                    i += 1;
                }
                while i + 2 <= d_rem && (end as usize) - (ptr as usize) >= 4 {
                    let e0 = unsafe { *tbl.add(((4 + c1) << PROB_BITS) | (s0 & MASK) as usize) };
                    let f0 = e0 & 0xFFF;
                    let dv0 = (e0 >> 24) as u8;
                    let c1_next = D1_CLASS[dv0 as usize] as usize;
                    let e1 = unsafe { *tbl.add(((4 + c1_next) << PROB_BITS) | (s1 & MASK) as usize) };
                    let f1 = e1 & 0xFFF;
                    let dv1 = (e1 >> 24) as u8;
                    bad |= (f0 == 0) | (f1 == 0);
                    let ns0 = f0.wrapping_mul(s0 >> PROB_BITS).wrapping_add((e0 >> 12) & 0xFFF);
                    let r0 = (ns0 < RANS_L) as u32;
                    let m0 = 0u32.wrapping_sub(r0);
                    let w0 = unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                    let ptr1 = unsafe { ptr.add((r0 as usize) << 1) };
                    s0 = (ns0 & !m0) | (((ns0 << 16) | w0) & m0);
                    let ns1 = f1.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e1 >> 12) & 0xFFF);
                    let r1b = (ns1 < RANS_L) as u32;
                    let m1 = 0u32.wrapping_sub(r1b);
                    let w1 = unsafe { (ptr1 as *const u16).read_unaligned() }.to_le() as u32;
                    s1 = (ns1 & !m1) | (((ns1 << 16) | w1) & m1);
                    ptr = unsafe { ptr1.add((r1b as usize) << 1) };
                    c1 = D1_CLASS[dv1 as usize] as usize;
                    unsafe {
                        *dst.add(i) = dv0.wrapping_add(*src.add(i));
                        *dst.add(i + 1) = dv1.wrapping_add(*src.add(i + 1));
                    }
                    i += 2;
                }
                while i < d_rem {
                    let ctx = 4 + c1;
                    let s = if parity { s1 } else { s0 };
                    let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s & MASK) as usize) };
                    let freq = e & 0xFFF;
                    bad |= freq == 0;
                    let dv = (e >> 24) as u8;
                    let mut ns = freq.wrapping_mul(s >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
                    if ns < RANS_L {
                        if (end as usize) - (ptr as usize) >= 2 {
                            ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                            ptr = unsafe { ptr.add(2) };
                        } else {
                            bad = true;
                        }
                    }
                    if parity { s1 = ns; } else { s0 = ns; }
                    parity = !parity;
                    c1 = D1_CLASS[dv as usize] as usize;
                    unsafe { *dst.add(i) = dv.wrapping_add(*src.add(i)) };
                    i += 1;
                }
            } else {
                let base = hist.len();
                for i in 0..d_rem {
                    let cur = ol + i;
                    let ctx = if run_off + i == 0 { cur & 3 } else { 4 + c1 };
                    let s = if parity { s1 } else { s0 };
                    let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s & MASK) as usize) };
                    let freq = e & 0xFFF;
                    bad |= freq == 0;
                    let dv = (e >> 24) as u8;
                    let mut ns = freq.wrapping_mul(s >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
                    if ns < RANS_L {
                        if (end as usize) - (ptr as usize) >= 2 {
                            ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                            ptr = unsafe { ptr.add(2) };
                        } else {
                            bad = true;
                        }
                    }
                    if parity { s1 = ns; } else { s0 = ns; }
                    parity = !parity;
                    if run_off + i != 0 {
                        c1 = D1_CLASS[dv as usize] as usize;
                    }
                    let pb = if last <= cur {
                        unsafe { *o.add(cur - last) }
                    } else {
                        unsafe { *hist.get_unchecked(base - (last - cur)) }
                    };
                    unsafe { *o.add(cur) = dv.wrapping_add(pb) };
                }
            }
            self.s0 = s0;
            self.s1 = s1;
            self.ptr = ptr;
            self.bad = bad;
            self.parity = parity;
            self.c1 = c1;
        }
        if take > d_rem {
            // Remaining literals in this run are non-delta raw -> full 2-state unrolled loop!
            unsafe { self.dec_order1_off(o, ol + d_rem, take - d_rem, 8) };
        }
    }

    #[inline(always)]
    unsafe fn dec_pos4_off(&mut self, o: *mut u8, ol: usize, take: usize, ctx_base: usize) {
        let mut prev = if ol == 0 { 0u8 } else { unsafe { *o.add(ol - 1) } };
        let mut i = 0usize;
        let mut s0 = self.s0;
        let mut s1 = self.s1;
        let mut ptr = self.ptr;
        let end = self.end;
        let mut bad = self.bad;
        let mut parity = self.parity;
        let tbl = unsafe { self.tbl.as_ptr().add(ctx_base << PROB_BITS) };

        if parity && i < take {
            let ctx = ((ol & 3) << 2) | (prev >> 6) as usize;
            let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s1 & MASK) as usize) };
            let freq = e & 0xFFF;
            bad |= freq == 0;
            let b = (e >> 24) as u8;
            s1 = freq.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
            if s1 < RANS_L {
                if (end as usize) - (ptr as usize) >= 2 {
                    s1 = (s1 << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                    ptr = unsafe { ptr.add(2) };
                } else {
                    bad = true;
                }
            }
            unsafe { *o.add(ol) = b };
            prev = b;
            i += 1;
            parity = false;
        }
        while i + 2 <= take && (end as usize) - (ptr as usize) >= 4 {
            let p0 = ol + i;
            let c0 = ((p0 & 3) << 2) | (prev >> 6) as usize;
            let e0 = unsafe { *tbl.add((c0 << PROB_BITS) | (s0 & MASK) as usize) };
            let f0 = e0 & 0xFFF;
            let b0 = (e0 >> 24) as u8;
            let c1 = (((p0 + 1) & 3) << 2) | (b0 >> 6) as usize;
            let e1 = unsafe { *tbl.add((c1 << PROB_BITS) | (s1 & MASK) as usize) };
            let f1 = e1 & 0xFFF;
            let b1 = (e1 >> 24) as u8;
            bad |= (f0 == 0) | (f1 == 0);
            let ns0 = f0.wrapping_mul(s0 >> PROB_BITS).wrapping_add((e0 >> 12) & 0xFFF);
            let r0 = (ns0 < RANS_L) as u32;
            let m0 = 0u32.wrapping_sub(r0);
            let w0 = unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
            let ptr1 = unsafe { ptr.add((r0 as usize) << 1) };
            s0 = (ns0 & !m0) | (((ns0 << 16) | w0) & m0);
            let ns1 = f1.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e1 >> 12) & 0xFFF);
            let r1b = (ns1 < RANS_L) as u32;
            let m1 = 0u32.wrapping_sub(r1b);
            let w1 = unsafe { (ptr1 as *const u16).read_unaligned() }.to_le() as u32;
            s1 = (ns1 & !m1) | (((ns1 << 16) | w1) & m1);
            ptr = unsafe { ptr1.add((r1b as usize) << 1) };
            unsafe {
                *o.add(p0) = b0;
                *o.add(p0 + 1) = b1;
            }
            prev = b1;
            i += 2;
        }
        while i < take {
            let p = ol + i;
            let ctx = ((p & 3) << 2) | (prev >> 6) as usize;
            let s = if parity { s1 } else { s0 };
            let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s & MASK) as usize) };
            let freq = e & 0xFFF;
            bad |= freq == 0;
            let b = (e >> 24) as u8;
            let mut ns = freq.wrapping_mul(s >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
            if ns < RANS_L {
                if (end as usize) - (ptr as usize) >= 2 {
                    ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                    ptr = unsafe { ptr.add(2) };
                } else {
                    bad = true;
                }
            }
            if parity { s1 = ns; } else { s0 = ns; }
            parity = !parity;
            unsafe { *o.add(p) = b };
            prev = b;
            i += 1;
        }
        self.s0 = s0;
        self.s1 = s1;
        self.ptr = ptr;
        self.bad = bad;
        self.parity = parity;
    }

    #[inline(always)]
    unsafe fn dec_pos4_delta(&mut self, o: *mut u8, ol: usize, run_off: usize, take: usize, last: usize, hist: &[u8]) {
        let d_rem = if last != 0 && run_off == 0 && take > 0 { 1 } else { 0 };
        if d_rem == 1 {
            let base = hist.len();
            let dv = unsafe { self.step_one(ol & 3, self.parity) };
            self.parity = !self.parity;
            let pb = if last <= ol {
                unsafe { *o.add(ol - last) }
            } else {
                unsafe { *hist.get_unchecked(base - (last - ol)) }
            };
            unsafe { *o.add(ol) = dv.wrapping_add(pb) };
        }
        if take > d_rem {
            unsafe { self.dec_pos4_off(o, ol + d_rem, take - d_rem, 4) };
        }
    }

    /// Tight 2-state interleaved decode loop for clustered 4x8 Order-2 contexts.
    #[inline(always)]
    unsafe fn dec_order2(&mut self, o: *mut u8, ol: usize, take: usize) {
        let mut p1 = if ol == 0 { 0u8 } else { unsafe { *o.add(ol - 1) } };
        let mut p2 = if ol < 2 { 0u8 } else { unsafe { *o.add(ol - 2) } };
        let mut i = 0usize;
        let mut s0 = self.s0;
        let mut s1 = self.s1;
        let mut ptr = self.ptr;
        let end = self.end;
        let mut bad = self.bad;
        let mut parity = self.parity;
        let tbl = self.tbl.as_ptr();
        let cmap1 = &self.ctx_map;
        let cmap2 = &self.ctx_map2;

        if parity && i < take {
            let ctx = ((cmap2[p2 as usize] as usize) << 3) | (cmap1[p1 as usize] as usize);
            let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s1 & MASK) as usize) };
            let freq = e & 0xFFF;
            bad |= freq == 0;
            let b = (e >> 24) as u8;
            s1 = freq.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
            if s1 < RANS_L {
                if (end as usize) - (ptr as usize) >= 2 {
                    s1 = (s1 << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                    ptr = unsafe { ptr.add(2) };
                } else {
                    bad = true;
                }
            }
            unsafe { *o.add(ol) = b };
            p2 = p1;
            p1 = b;
            i += 1;
            parity = false;
        }
        while i + 2 <= take && (end as usize) - (ptr as usize) >= 4 {
            let c0 = ((cmap2[p2 as usize] as usize) << 3) | (cmap1[p1 as usize] as usize);
            let e0 = unsafe { *tbl.add((c0 << PROB_BITS) | (s0 & MASK) as usize) };
            let f0 = e0 & 0xFFF;
            let b0 = (e0 >> 24) as u8;
            let c1 = ((cmap2[p1 as usize] as usize) << 3) | (cmap1[b0 as usize] as usize);
            let e1 = unsafe { *tbl.add((c1 << PROB_BITS) | (s1 & MASK) as usize) };
            let f1 = e1 & 0xFFF;
            let b1 = (e1 >> 24) as u8;
            bad |= (f0 == 0) | (f1 == 0);
            let ns0 = f0.wrapping_mul(s0 >> PROB_BITS).wrapping_add((e0 >> 12) & 0xFFF);
            let r0 = (ns0 < RANS_L) as u32;
            let m0 = 0u32.wrapping_sub(r0);
            let w0 = unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
            let ptr1 = unsafe { ptr.add((r0 as usize) << 1) };
            s0 = (ns0 & !m0) | (((ns0 << 16) | w0) & m0);
            let ns1 = f1.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e1 >> 12) & 0xFFF);
            let r1 = (ns1 < RANS_L) as u32;
            let m1 = 0u32.wrapping_sub(r1);
            let w1 = unsafe { (ptr1 as *const u16).read_unaligned() }.to_le() as u32;
            s1 = (ns1 & !m1) | (((ns1 << 16) | w1) & m1);
            ptr = unsafe { ptr1.add((r1 as usize) << 1) };
            unsafe {
                *o.add(ol + i) = b0;
                *o.add(ol + i + 1) = b1;
            }
            p2 = b0;
            p1 = b1;
            i += 2;
        }
        while i < take {
            let ctx = ((cmap2[p2 as usize] as usize) << 3) | (cmap1[p1 as usize] as usize);
            let s = if parity { s1 } else { s0 };
            let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s & MASK) as usize) };
            let freq = e & 0xFFF;
            bad |= freq == 0;
            let b = (e >> 24) as u8;
            let mut ns = freq.wrapping_mul(s >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
            if ns < RANS_L {
                if (end as usize) - (ptr as usize) >= 2 {
                    ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                    ptr = unsafe { ptr.add(2) };
                } else {
                    bad = true;
                }
            }
            if parity { s1 = ns; } else { s0 = ns; }
            parity = !parity;
            unsafe { *o.add(ol + i) = b };
            p2 = p1;
            p1 = b;
            i += 1;
        }
        self.s0 = s0;
        self.s1 = s1;
        self.ptr = ptr;
        self.bad = bad;
        self.parity = parity;
    }

    /// Tight 2-state interleaved decode loop for stride-2 or stride-4 byte-delta modes.
    #[inline(always)]
    unsafe fn dec_stride<const STRIDE: usize>(&mut self, o: *mut u8, ol: usize, take: usize) {
        let mut i = 0usize;
        let mut s0 = self.s0;
        let mut s1 = self.s1;
        let mut ptr = self.ptr;
        let end = self.end;
        let mut bad = self.bad;
        let mut parity = self.parity;
        let tbl = self.tbl.as_ptr();
        let mask = STRIDE - 1;

        // Handle start-of-block boundary (`pos < STRIDE`) and odd parity safely
        while i < take && (parity || ol + i < STRIDE) {
            let pos = ol + i;
            let ctx = pos & mask;
            let s = if parity { s1 } else { s0 };
            let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s & MASK) as usize) };
            let freq = e & 0xFFF;
            bad |= freq == 0;
            let d = (e >> 24) as u8;
            let mut ns = freq.wrapping_mul(s >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
            if ns < RANS_L {
                if (end as usize) - (ptr as usize) >= 2 {
                    ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                    ptr = unsafe { ptr.add(2) };
                } else {
                    bad = true;
                }
            }
            if parity { s1 = ns; } else { s0 = ns; }
            parity = !parity;
            let raw = if pos < STRIDE { d } else { d.wrapping_add(unsafe { *o.add(pos - STRIDE) }) };
            unsafe { *o.add(pos) = raw };
            i += 1;
        }
        while i + 2 <= take && (end as usize) - (ptr as usize) >= 4 {
            let p0 = ol + i;
            let c0 = p0 & mask;
            let c1 = (p0 + 1) & mask;
            let e0 = unsafe { *tbl.add((c0 << PROB_BITS) | (s0 & MASK) as usize) };
            let e1 = unsafe { *tbl.add((c1 << PROB_BITS) | (s1 & MASK) as usize) };
            let f0 = e0 & 0xFFF;
            let f1 = e1 & 0xFFF;
            bad |= (f0 == 0) | (f1 == 0);
            let d0 = (e0 >> 24) as u8;
            let d1 = (e1 >> 24) as u8;
            let ns0 = f0.wrapping_mul(s0 >> PROB_BITS).wrapping_add((e0 >> 12) & 0xFFF);
            let r0 = (ns0 < RANS_L) as u32;
            let m0 = 0u32.wrapping_sub(r0);
            let w0 = unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
            let ptr1 = unsafe { ptr.add((r0 as usize) << 1) };
            s0 = (ns0 & !m0) | (((ns0 << 16) | w0) & m0);
            let ns1 = f1.wrapping_mul(s1 >> PROB_BITS).wrapping_add((e1 >> 12) & 0xFFF);
            let r1 = (ns1 < RANS_L) as u32;
            let m1 = 0u32.wrapping_sub(r1);
            let w1 = unsafe { (ptr1 as *const u16).read_unaligned() }.to_le() as u32;
            s1 = (ns1 & !m1) | (((ns1 << 16) | w1) & m1);
            ptr = unsafe { ptr1.add((r1 as usize) << 1) };
            unsafe {
                *o.add(p0) = d0.wrapping_add(*o.add(p0 - STRIDE));
                *o.add(p0 + 1) = d1.wrapping_add(*o.add(p0 + 1 - STRIDE));
            }
            i += 2;
        }
        while i < take {
            let pos = ol + i;
            let ctx = pos & mask;
            let s = if parity { s1 } else { s0 };
            let e = unsafe { *tbl.add((ctx << PROB_BITS) | (s & MASK) as usize) };
            let freq = e & 0xFFF;
            bad |= freq == 0;
            let d = (e >> 24) as u8;
            let mut ns = freq.wrapping_mul(s >> PROB_BITS).wrapping_add((e >> 12) & 0xFFF);
            if ns < RANS_L {
                if (end as usize) - (ptr as usize) >= 2 {
                    ns = (ns << 16) | unsafe { (ptr as *const u16).read_unaligned() }.to_le() as u32;
                    ptr = unsafe { ptr.add(2) };
                } else {
                    bad = true;
                }
            }
            if parity { s1 = ns; } else { s0 = ns; }
            parity = !parity;
            let raw = if pos < STRIDE { d } else { d.wrapping_add(unsafe { *o.add(pos - STRIDE) }) };
            unsafe { *o.add(pos) = raw };
            i += 1;
        }
        self.s0 = s0;
        self.s1 = s1;
        self.ptr = ptr;
        self.bad = bad;
        self.parity = parity;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rcp_division_exact() {
        for freq in 1..=SCALE as u16 {
            let e = EncSym::from_freq_pb::<11>(freq, 0);
            let f = freq as u32;
            let max_x = e.max_x;
            for &x in &[0u32, 1, f - 1, f, f + 1, max_x.saturating_sub(f), max_x - 1, max_x] {
                let q = ((((x as u64) << 1) as u128).wrapping_mul(e.rcp as u128) >> 64) as u32;
                assert_eq!(q, x / f, "pb=11 freq={freq} x={x}");
            }
            let step = (max_x / 97).max(1);
            let mut x = 0u32;
            while x <= max_x {
                let q = ((((x as u64) << 1) as u128).wrapping_mul(e.rcp as u128) >> 64) as u32;
                assert_eq!(q, x / f, "pb=11 freq={freq} x={x}");
                match x.checked_add(step) {
                    Some(nx) => x = nx,
                    None => break,
                }
            }
            if freq <= 1024 {
                let e10 = EncSym::from_freq_pb::<10>(freq, 0);
                for &x in &[0u32, 1, f - 1, f, f + 1, RANS_L, e10.max_x.saturating_sub(1), e10.max_x] {
                    let q = ((((x as u64) << 1) as u128).wrapping_mul(e10.rcp as u128) >> 64) as u32;
                    assert_eq!(q, x / f, "pb=10 freq={freq} x={x}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rans16_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut x = 123456789u64;
        let data: Vec<u8> = (0..10_000)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((x >> 58) as u8) & 31
            })
            .collect();
        let mut cnts = [0u32; 256];
        for &b in &data {
            cnts[b as usize] += 1;
        }
        fn check_pb<const PB_I: i32, const PB_U: u32>(data: &[u8], cnts: &[u32; 256]) {
            let norm = normalize_pb::<PB_U>(cnts);
            let mut tbl = vec![0u32; 1usize << PB_U];
            let mut tbl_s = vec![0u32; 1usize << PB_U];
            build_dec_table_pb::<PB_U>(&norm, &mut tbl);
            build_dec_table_scalar(&norm, &mut tbl_s);
            assert_eq!(tbl, tbl_s, "build_dec_table AVX2 vs scalar mismatch PB={PB_U}");
            let mut words = Vec::new();
            let mut stream = Vec::new();
            let mut stream_s = Vec::new();
            let mut lens: Vec<usize> = (0..=64).collect();
            lens.extend_from_slice(&[65, 79, 80, 95, 96, 255, 256, 1000, data.len()]);
            lens.retain(|&l| l <= data.len());
            for &len in &lens {
                stream.clear();
                stream_s.clear();
                rans16_encode_o0_pb::<PB_U>(&data[..len], &norm, &mut words, &mut stream);
                rans16_encode_o0_scalar::<PB_U>(&data[..len], &norm, &mut words, &mut stream_s);
                assert_eq!(stream, stream_s, "rans16 AVX2 encoder vs scalar mismatch PB={PB_U} len={len}");
                let mut r = &stream[..];
                let mut st_a = [0u32; 16];
                for j in 0..16 {
                    st_a[j] = u32::from_le_bytes([r[j * 4], r[j * 4 + 1], r[j * 4 + 2], r[j * 4 + 3]]);
                }
                r = &r[64..];
                let nw = read_varint(&mut r).unwrap() as usize;
                let wbuf = &r[..nw * 2];
                let mut st_s = st_a;
                let (mut pa, mut ps) = (wbuf.as_ptr(), wbuf.as_ptr());
                let end = unsafe { wbuf.as_ptr().add(wbuf.len()) };
                let (mut out_a, mut out_s) = (vec![0u8; len], vec![0u8; len]);
                let na = unsafe { decode_rans16_avx2_loop::<PB_I>(&mut st_a, &mut pa, end, tbl.as_ptr(), out_a.as_mut_ptr(), len) };
                let ns = unsafe { decode_rans16_scalar_loop::<PB_U>(&mut st_s, &mut ps, end, tbl.as_ptr(), out_s.as_mut_ptr(), len) };
                assert_eq!((na, st_a, pa, &out_a[..na]), (ns, st_s, ps, &out_s[..ns]));
                assert_eq!(&out_a[..na], &data[..na]);
            }
        }
        check_pb::<10, 10>(&data, &cnts);
        check_pb::<11, 11>(&data, &cnts);
        // Single-symbol alphabet check (freq == scale)
        let mut one_cnt = [0u32; 256];
        one_cnt[77] = 500;
        let ones = vec![77u8; 500];
        check_pb::<10, 10>(&ones, &one_cnt);
        check_pb::<11, 11>(&ones, &one_cnt);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cluster_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        let mut ccost = Box::new(CostTable([[0u32; 32]; 256]));
        for r in 0..256 {
            for cl in 0..32 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ccost.0[r][cl] = ((x >> 40) as u32) & 0xFFFF;
            }
        }
        let entries: Vec<(u8, u32)> = (0..120)
            .map(|i| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((i * 2 + 1) & 255) as u8, ((x >> 48) as u32) + 1)
            })
            .collect();
        for &k in &[4usize, 8, 16, 32] {
            for &sh in &[0u32, 4] {
                let a = unsafe { best_cluster_avx2(&entries, &ccost, k, sh) };
                let s = best_cluster_scalar(&entries, &ccost, k, sh);
                assert_eq!(a, s, "k={k} sh={sh}");
            }
        }
        // Verify AVX2 single-pass entropy_q12 & u16 sparse row scan match scalar
        let mut hist = [0u32; 256];
        let mut hist16 = [0u16; 256];
        for i in 0..256 {
            if i % 3 != 0 {
                let v = ((i * 97 + 13) & 4095) as u32;
                hist[i] = v;
                hist16[i] = v as u16;
            }
        }
        assert_eq!(unsafe { entropy_q12_avx2(&hist) }, entropy_q12_scalar(&hist));
        let (mut g1, mut g2) = ([0u32; 256], [0u32; 256]);
        let (mut sp1, mut sp2) = (Vec::new(), Vec::new());
        let r1 = unsafe { scan_row_sparse_u16_avx2(&hist16, &mut g1, &mut sp1) };
        let r2 = unsafe { scan_row_sparse_avx2(&hist, &mut g2, &mut sp2) };
        assert_eq!((r1, g1, sp1), (r2, g2, sp2));
    }

    #[test]
    fn table_roundtrip() {
        let mut x = 13u64;
        for kind in 0..8 {
            let mut counts = [0u32; 256];
            match kind {
                0 => {} // empty
                1 => counts[42] = 999, // single symbol
                2 => { counts[0] = 10000; counts[255] = 1; }
                _ => {
                    for c in &mut counts {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                        if (x >> 60) < kind as u64 {
                            *c = ((x >> 32) % 5000) as u32 + 1;
                        }
                    }
                }
            }
            let norm = normalize_11(&counts);
            let sum: u32 = norm.iter().map(|&v| v as u32).sum();
            assert!(sum == 0 || sum == SCALE);
            let mut buf = Vec::new();
            write_table(&mut buf, &norm);
            let mut r = &buf[..];
            let mut back = [0u16; 256];
            read_table(&mut r, &mut back).unwrap();
            assert!(r.is_empty());
            assert_eq!(back, norm);
        }
    }

    #[test]
    fn order2_and_stride_modes_roundtrip() {
        // 1. Large pseudo-English text (exercises k=32 / MODE_ORDER2)
        let mut text = Vec::with_capacity(200_000);
        let words = [b"the ".as_slice(), b"quick ", b"brown ", b"fox ", b"jumps ", b"over ", b"lazy ", b"dog. ", b"with ", b"that ", b"from ", b"this ", b"when ", b"where "];
        let mut x = 19u64;
        while text.len() < 200_000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            text.extend_from_slice(words[((x >> 32) as usize) % words.len()]);
        }
        // 2. Smooth 16-bit ramp + noise (exercises MODE_STRIDE2)
        let mut wave16 = Vec::with_capacity(100_000);
        for i in 0..50_000u32 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sample = ((i.wrapping_mul(17) & 0xFFFF) as i32 + ((x >> 58) as i32 - 32)) as u16;
            wave16.extend_from_slice(&sample.to_le_bytes());
        }
        // 3. Smooth 32-bit counters + noise (exercises MODE_STRIDE4)
        let mut wave32 = Vec::with_capacity(120_000);
        for i in 0..30_000u32 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = i.wrapping_mul(0x0101_0003).wrapping_add(((x >> 58) as u32) & 7);
            wave32.extend_from_slice(&v.to_le_bytes());
        }
        for (idx, data) in [&text[..], &wave16[..], &wave32[..]].iter().enumerate() {
            let enc = encode_lits(data, 0, &[], false);
            let mut dec = LitDec::new(&enc).unwrap();
            let mut out = vec![0u8; data.len() + 32];
            unsafe { dec.decode_run(out.as_mut_ptr(), 0, data.len(), 0, &[]).unwrap() };
            dec.finish().unwrap();
            assert_eq!(&out[..data.len()], *data, "idx={idx}");
            assert!(enc.len() < data.len(), "idx={idx} enc={} data={}", enc.len(), data.len());
        }
    }
}
