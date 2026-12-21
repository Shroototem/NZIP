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
