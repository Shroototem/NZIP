//! Clean-room lossless transcoder for Oodle Kraken (`0x8c 0x06`) and Oodle Mermaid
//! (`0x8c 0x0a` / `0x0c 0x0a`) streams embedded in game containers (Unreal Engine `.ucas` /
//! `.pak`, standalone Oodle files, etc.).
//!
//! Every transformed sub-block is verified bit-for-bit against the original compressed bytes
//! during compression; any unsupported or non-canonical sub-block falls back cleanly to
//! verbatim passthrough, guaranteeing 100% lossless round-trip on arbitrary inputs.
//!
//! Architecture inside one container block (up to 4 MiB):
//! - **Kraken `0x43` (whole-block 6-stream Huffman, e.g. neural network weights)**:
//!   Unpacks to raw bytes, auto-detects per-64KB FP32/FP16 alignment (`rotl32(1)` / `rotl16(1)`),
//!   splits into byte planes, and codes each plane with dual-vector 16-state AVX2 11-bit rANS
//!   (high-entropy mantissa planes fall back directly to RAW memcpy; non-float `0x43` blocks stay
//!   verbatim). Re-encodes bit-exact 6-stream Huffman on decode with BMI2 `shlx`/`shrx`.
//! - **Kraken LZ (`0x88` raw literals, `0x80` sub-literals — textures, HDR skyboxes, meshes)**:
//!   Keeps the Kraken LZ parse skeleton (`cmds + offs + lens + tail`) verbatim, tracks ONLY the
//!   uncompressed position `lp` via `cmds + lens` (zero LZ match copy, zero `raw_hist`, zero
//!   `dec_offs` computation!), skips low-gain blocks via a sampled Miller-Madow check, splits
//!   `0x88` and `0x80` literal streams, and encodes each with greedy-merged adaptive multi-segment
//!   `{RAW, O0, POS4, POS8, POS16}` + per-lane `{RAW, O0, DELTA}` dual-vector 16-state 10-bit rANS.
//!   Decompression decodes flat lanes into a persistent cache-staggered slab (with SSSE3 parallel
//!   prefix-sum undelta), scatters into `dec_lits` via branchless `lrl < 3` + AVX2/SSSE3 4-row
//!   transpose, and re-encodes bit-exact 3/6-stream Huffman.
//! - **Oodle Mermaid (`0x8c 0x0a` / `0x0c 0x0a`, e.g. Vulkan shaders) & Kraken `0x53`**:
//!   Unpacks 3/6-stream Huffman substreams (including 3-byte short headers `b0 >= 0x80`) into
//!   separate typed buckets (`lits`, `flags`, `offs`, `k53`) so `lz::compress` exploits cross-chunk
//!   redundancy across all chunks in the block.

use crate::codec::{entropy_milli, rd32};
use crate::container::{read_varint, write_varint};
use crate::rans::{
    SCALE, build_dec_table, build_dec_table_pb, entropy_q12, normalize_11, normalize_pb,
    rans16_decode_into, rans16_encode_o0_pb, read_table, read_table_pb, write_table,
    write_table_pb,
};
use std::borrow::Cow;
use std::cell::RefCell;

const WIRE_VER: u8 = 12;

const TAG_RAW: u8 = 0;
const TAG_K43: u8 = 1;
const TAG_KLZ: u8 = 2;
const TAG_HUFF_SUB: u8 = 3;

const SEG_RAW: u8 = 0;
const SEG_O0: u8 = 1;
const SEG_POS4: u8 = 2;
const SEG_POS8: u8 = 3;
const SEG_POS16: u8 = 4;

const LANE_RAW: u8 = 0;
const LANE_O0: u8 = 1;
const LANE_DELTA: u8 = 2;
const LANE_XOR: u8 = 3;

const SCALE_10: u32 = 1 << 10; // 1024 (single 4 KiB LUT -> 1/8 of L1d!)

const MAX_KRAKEN_OUT: usize = 131_072;
const POS16_LUT: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// Result of attempting Oodle Kraken/Mermaid transcoding on a container block.
pub enum OodleOutcome {
    /// Block was transcoded and shrank enough to emit as `KIND_OODLE`.
    Compressed(Vec<u8>),
    /// Block was predominantly valid Oodle ciphertext that did not compress further (skip full LZ).
    Incompressible,
    /// Block was not predominantly Oodle data (fall back to normal `lz::compress`).
    NotOodle,
}

// ---------------------------------------------------------------- fast block probe

/// Fast (~2 µs) deterministic check for Oodle Kraken (`8c 06`) or Mermaid (`8c 0a`)
/// streams inside a container block. Returns false immediately on non-Oodle data.
pub fn looks_like_oodle(data: &[u8]) -> bool {
    let n = data.len();
    if n < 512 {
        return false;
    }
    // Scan first 96 KiB (plus a mid-block slice if large) for >= 2 chained Oodle blocks.
    if probe_range(data, 0, n.min(96 << 10)) {
        return true;
    }
    if n > (256 << 10) {
        let mid = n / 2;
        if probe_range(data, mid, n.min(mid + (96 << 10))) {
            return true;
        }
    }
    false
}

#[inline(always)]
fn check_oodle_cand(data: &[u8], i: usize) -> bool {
    let n = data.len();
    let b0 = data[i];
    let b1 = data[i + 1];
    if b0 == 0x8c && b1 == 0x06 {
        if let Some(next) = valid_kraken_frame(data, i) {
            let mut p = next;
            let pad_lim = (p + 32).min(n);
            while p < pad_lim && !(data[p] == 0x8c && p + 1 < n && data[p + 1] == 0x06) {
                p += 1;
            }
            if p + 6 <= n && data[p] == 0x8c && data[p + 1] == 0x06 && valid_kraken_frame(data, p).is_some() {
                return true;
            }
            if next - i >= 4096 && strong_kraken_check(data, i, next) {
                return true;
            }
        }
    } else if (b0 == 0x8c || b0 == 0x0c) && b1 == 0x0a {
        if let Some(next) = valid_mermaid_frame(data, i) {
            let mut p = next;
            let pad_lim = (p + 32).min(n);
            while p < pad_lim && !((data[p] == 0x8c || data[p] == 0x0c) && p + 1 < n && data[p + 1] == 0x0a) {
                p += 1;
            }
            if p + 6 <= n
                && (data[p] == 0x8c || data[p] == 0x0c)
                && data[p + 1] == 0x0a
                && valid_mermaid_frame(data, p).is_some()
            {
                return true;
            }
        }
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn probe_range_avx2(data: &[u8], start: usize, end: usize) -> Option<bool> {
    use std::arch::x86_64::*;
    let ptr = data.as_ptr();
    let mut i = start;
    unsafe {
        let mask7f = _mm256_set1_epi8(0x7F);
        let c0c = _mm256_set1_epi8(0x0c);
        let c06 = _mm256_set1_epi8(0x06);
        let c0a = _mm256_set1_epi8(0x0a);
        while i + 39 <= end {
            let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(i + 1) as *const __m256i);
            let m0 = _mm256_cmpeq_epi8(_mm256_and_si256(v0, mask7f), c0c);
            let m1 = _mm256_or_si256(_mm256_cmpeq_epi8(v1, c06), _mm256_cmpeq_epi8(v1, c0a));
            let mut m = _mm256_movemask_epi8(_mm256_and_si256(m0, m1)) as u32;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                if check_oodle_cand(data, i + k) {
                    return Some(true);
                }
            }
            i += 32;
        }
    }
    while i + 8 <= end {
        let b0 = data[i];
        if (b0 & 0x7F) == 0x0c && (data[i + 1] == 0x06 || data[i + 1] == 0x0a) && check_oodle_cand(data, i) {
            return Some(true);
        }
        i += 1;
    }
    Some(false)
}

fn probe_range(data: &[u8], start: usize, end: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if end.saturating_sub(start) >= 64 && std::arch::is_x86_feature_detected!("avx2") {
        if let Some(hit) = unsafe { probe_range_avx2(data, start, end) } {
            return hit;
        }
    }
    let mut i = start;
    while i + 8 <= end {
        let b0 = data[i];
        if (b0 & 0x7F) == 0x0c && (data[i + 1] == 0x06 || data[i + 1] == 0x0a) && check_oodle_cand(data, i) {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn valid_kraken_frame(data: &[u8], p: usize) -> Option<usize> {
    if p + 6 > data.len() || data[p] != 0x8c || data[p + 1] != 0x06 {
        return None;
    }
    let qhdr = ((data[p + 2] as usize) << 16) | ((data[p + 3] as usize) << 8) | data[p + 4] as usize;
    if qhdr == 0x07_FFFF {
        return Some(p + 6);
    }
    if (qhdr >> 18) != 0 {
        return None;
    }
    let qlen = (qhdr & 0x3_FFFF) + 1;
    let end = p + 5 + qlen;
    if end > data.len() || qlen < 4 {
        return None;
    }
    let b5 = data[p + 5];
    match b5 {
        0x80 | 0x88 => {
            if qlen < 14 {
                return None;
            }
            let sublen = u16::from_be_bytes([data[p + 6], data[p + 7]]) as usize;
            if sublen + 3 == qlen { Some(end) } else { None }
        }
        0x40..=0x43 | 0x50..=0x53 => {
            let hdr = parse_sub_hdr(data, p + 5)?;
            if hdr.end == end && hdr.usz <= MAX_KRAKEN_OUT { Some(end) } else { None }
        }
        _ => None,
    }
}

fn strong_kraken_check(data: &[u8], p: usize, end: usize) -> bool {
    let b5 = data[p + 5];
    match b5 {
        0x40..=0x43 => {
            let Some(h) = parse_sub_hdr(data, p + 5) else { return false };
            h.end == end && decode_huff_new(&data[h.dp..h.end]).is_ok()
        }
        0x80 | 0x88 => {
            let mut pos = p + 16;
            for _ in 0..4 {
                let Some(h) = parse_sub_hdr(data, pos) else { return false };
                if h.end > end {
                    return false;
                }
                pos = h.end;
            }
            true
        }
        _ => false,
    }
}

#[inline]
fn valid_mermaid_frame(data: &[u8], p: usize) -> Option<usize> {
    if p + 8 > data.len() || (data[p] & 0x3F) != 0x0C || data[p + 1] != 0x0a {
        return None;
    }
    let qhdr = ((data[p + 2] as usize) << 16) | ((data[p + 3] as usize) << 8) | data[p + 4] as usize;
    if qhdr == 0x07_FFFF {
        return Some(p + 6);
    }
    if (qhdr >> 18) != 0 {
        return None;
    }
    let qlen = (qhdr & 0x3_FFFF) + 1;
    let end = p + 5 + qlen;
    if end > data.len() || qlen < 16 {
        return None;
    }
    let q = &data[p + 5..end];
    if q[0] != 0x80 && q[0] != 0x88 {
        return None;
    }
    let sqlen = u16::from_be_bytes([q[1], q[2]]) as usize;
    if 3 + sqlen > q.len() {
        return None;
    }
    // Verify at least one valid substream header at q[hdr_len] (11 for keyframe 0x8c, 3 for 0x0c)
    let hdr_len = if (data[p] & 0x80) != 0 { 11 } else { 3 };
    if hdr_len >= 3 + sqlen {
        return None;
    }
    let h = parse_sub_hdr(q, hdr_len)?;
    if h.end <= 3 + sqlen { Some(end) } else { None }
}

// ---------------------------------------------------------------- Oodle substream & Huffman codec

#[derive(Clone, Copy)]
pub(crate) struct SubHdr {
    pub(crate) t: u8,
    pub(crate) usz: usize,
    pub(crate) csz: usize,
    pub(crate) dp: usize,
    pub(crate) end: usize,
}

#[inline(always)]
pub(crate) fn parse_sub_hdr_bytes(sh: &[u8]) -> Option<(u8, usize, usize)> {
    let &b0 = sh.first()?;
    if (b0 & 0x80) == 0 {
        if sh.len() < 5 {
            return None;
        }
        let t = b0 >> 4;
        if !matches!(t, 2 | 3 | 4 | 5) || ((b0 >> 2) & 3) != 0 {
            return None;
        }
        let v = (((b0 & 3) as usize) << 16) | ((sh[1] as usize) << 8) | sh[2] as usize;
        let usz = (v >> 2) + 1;
        let csz = (((sh[2] & 3) as usize) << 16) | ((sh[3] as usize) << 8) | sh[4] as usize;
        if usz > MAX_KRAKEN_OUT {
            return None;
        }
        Some((t, usz, csz))
    } else {
        if sh.len() < 3 {
            return None;
        }
        let t = (b0 >> 4) & 7;
        if !matches!(t, 2 | 3 | 4 | 5) {
            return None;
        }
        let v = (((b0 & 0x0F) as usize) << 16) | ((sh[1] as usize) << 8) | sh[2] as usize;
        let csz = v & 0x3FF;
        let usz = csz + (v >> 10) + 1;
        if usz > MAX_KRAKEN_OUT {
            return None;
        }
        Some((t, usz, csz))
    }
}

#[inline(always)]
pub(crate) fn parse_sub_hdr(buf: &[u8], pos: usize) -> Option<SubHdr> {
    if pos + 2 > buf.len() {
        return None;
    }
    let b0 = buf[pos];
    if (b0 & 0x80) == 0 {
        let t = b0 >> 4;
        if t == 0 {
            if pos + 3 > buf.len() {
                return None;
            }
            let sz = (((b0 & 0x0F) as usize) << 16) | ((buf[pos + 1] as usize) << 8) | buf[pos + 2] as usize;
            let dp = pos + 3;
            let end = dp.checked_add(sz)?;
            if end > buf.len() {
                return None;
            }
            Some(SubHdr { t, usz: sz, csz: sz, dp, end })
        } else if matches!(t, 2 | 3 | 4 | 5) {
            if pos + 5 > buf.len() || ((b0 >> 2) & 3) != 0 {
                return None;
            }
            let v = (((b0 & 3) as usize) << 16) | ((buf[pos + 1] as usize) << 8) | buf[pos + 2] as usize;
            let usz = (v >> 2) + 1;
            let csz = (((buf[pos + 2] & 3) as usize) << 16) | ((buf[pos + 3] as usize) << 8) | buf[pos + 4] as usize;
            let dp = pos + 5;
            let end = dp.checked_add(csz)?;
            if end > buf.len() {
                return None;
            }
            Some(SubHdr { t, usz, csz, dp, end })
        } else {
            None
        }
    } else {
        let t = (b0 >> 4) & 7;
        if t == 0 {
            let sz = (((b0 & 0x0F) as usize) << 8) | buf[pos + 1] as usize;
            let dp = pos + 2;
            let end = dp.checked_add(sz)?;
            if end > buf.len() {
                return None;
            }
            Some(SubHdr { t, usz: sz, csz: sz, dp, end })
        } else if matches!(t, 2 | 3 | 4 | 5) {
            if pos + 3 > buf.len() {
                return None;
            }
            let v = (((b0 & 0x0F) as usize) << 16) | ((buf[pos + 1] as usize) << 8) | buf[pos + 2] as usize;
            let csz = v & 0x3FF;
            let usz = csz + (v >> 10) + 1;
            let dp = pos + 3;
            let end = dp.checked_add(csz)?;
            if end > buf.len() {
                return None;
            }
            Some(SubHdr { t, usz, csz, dp, end })
        } else {
            None
        }
    }
}

/// Forward (`REV = false`) or backward (`REV = true`) MSB-first bit reader.
struct MsbReader<'a, const REV: bool> {
    data: &'a [u8],
    pos: usize,
    limit: usize,
}

impl<'a, const REV: bool> MsbReader<'a, REV> {
    #[inline(always)]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, limit: data.len() * 8 }
    }

    #[inline(always)]
    fn word32(&self, bi: usize) -> u32 {
        let d = self.data;
        if REV {
            let idx = d.len() - bi;
            u32::from_be_bytes([d[idx - 1], d[idx - 2], d[idx - 3], d[idx - 4]])
        } else {
            u32::from_be_bytes([d[bi], d[bi + 1], d[bi + 2], d[bi + 3]])
        }
    }

    #[inline(always)]
    fn byte(&self, bi: usize) -> u8 {
        if REV { self.data[self.data.len() - 1 - bi] } else { self.data[bi] }
    }

    #[inline(always)]
    fn bits(&mut self, n: usize) -> Result<usize, ()> {
        if n == 0 {
            return Ok(0);
        }
        if self.pos + n > self.limit {
            return Err(());
        }
        let p = self.pos;
        let bi = p >> 3;
        if n <= 24 && bi + 4 <= self.data.len() {
            let shift = 32 - (p & 7) - n;
            self.pos = p + n;
            return Ok(((self.word32(bi) >> shift) & ((1u32 << n) - 1)) as usize);
        }
        let mut v = 0usize;
        let mut cur = p;
        for _ in 0..n {
            v = (v << 1) | (((self.byte(cur >> 3) >> (7 - (cur & 7))) & 1) as usize);
            cur += 1;
        }
        self.pos = cur;
        Ok(v)
    }

    #[inline(always)]
    fn unary0(&mut self) -> Result<usize, ()> {
        let mut p = self.pos;
        let bi = p >> 3;
        if bi + 4 <= self.data.len() {
            let lz = (self.word32(bi) << (p & 7)).leading_zeros() as usize;
            if lz <= 24 {
                self.pos = p + lz + 1;
                return Ok(lz);
            }
            return Err(());
        }
        let mut q = 0usize;
        while p < self.limit {
            let b = (self.byte(p >> 3) >> (7 - (p & 7))) & 1;
            p += 1;
            if b != 0 {
                self.pos = p;
                return Ok(q);
            }
            q += 1;
            if q > 24 {
                return Err(());
            }
        }
        Err(())
    }
}

/// Fast left-aligned 64-bit MSB bit-buffer for `decode_huff_new` (refills 32 bits at a time).
struct FastMsb<'a> {
    data: &'a [u8],
    byte_pos: usize,
    buf: u64,
    avail: u32,
}

impl<'a> FastMsb<'a> {
    #[inline(always)]
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, buf: 0, avail: 0 }
    }

    #[inline(always)]
    fn bytes_consumed(&self) -> usize {
        ((self.byte_pos * 8 - self.avail as usize) + 7) >> 3
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.avail <= 32 {
            let rem = self.data.len() - self.byte_pos;
            if rem >= 4 {
                let p = self.byte_pos;
                let w = u32::from_be_bytes([self.data[p], self.data[p + 1], self.data[p + 2], self.data[p + 3]]) as u64;
                self.buf |= w << (32 - self.avail);
                self.avail += 32;
                self.byte_pos = p + 4;
            } else {
                while self.avail <= 56 && self.byte_pos < self.data.len() {
                    self.buf |= (self.data[self.byte_pos] as u64) << (56 - self.avail);
                    self.avail += 8;
                    self.byte_pos += 1;
                }
            }
        }
    }

    #[inline(always)]
    fn bit(&mut self) -> Result<usize, ()> {
        self.refill();
        if self.avail == 0 {
            return Err(());
        }
        let v = (self.buf >> 63) as usize;
        self.buf <<= 1;
        self.avail -= 1;
        Ok(v)
    }

    #[inline(always)]
    fn bits(&mut self, n: usize) -> Result<usize, ()> {
        if n == 0 {
            return Ok(0);
        }
        self.refill();
        let nu = n as u32;
        if self.avail < nu {
            return Err(());
        }
        let v = (self.buf >> (64 - nu)) as usize;
        self.buf <<= nu;
        self.avail -= nu;
        Ok(v)
    }

    #[inline(always)]
    pub(crate) fn unary0(&mut self) -> Result<usize, ()> {
        self.refill();
        let lz = self.buf.leading_zeros();
        if lz >= self.avail || lz > 24 {
            return Err(());
        }
        let take = lz + 1;
        self.buf <<= take;
        self.avail -= take;
        Ok(lz as usize)
    }
}

/// Decodes Oodle's "New" Huffman code-length table (`bit 7 == 1`).
/// Returns `(code_lengths[256], table_byte_len)`.
pub(crate) fn decode_huff_new(pay: &[u8]) -> Result<([u8; 256], usize), ()> {
    if pay.len() < 2 || (pay[0] & 0x80) == 0 {
        return Err(());
    }
    let mut br = FastMsb::new(pay);
    let _is_new = br.bit()?;
    let rk = br.bits(3)?;
    if rk > 5 {
        return Err(());
    }
    let cnt = br.bits(8)? + 1;
    let mut cls = [0u8; 256];
    let mut qs_cl = [0u8; 256];

    if cnt == 256 {
        for i in 0..256 {
            qs_cl[i] = br.unary0()? as u8;
        }
        let mut avg = 32i32;
        let mut kraft = 0u32;
        if rk == 0 {
            for i in 0..256 {
                let v = qs_cl[i] as usize;
                let d = if (v & 1) == 0 { (v >> 1) as i32 } else { -(((v + 1) >> 1) as i32) };
                let cl = ((avg + 2) >> 2) + d;
                if !(1..=11).contains(&cl) {
                    return Err(());
                }
                cls[i] = cl as u8;
                kraft += 1u32 << (11 - cl);
                avg = cl + ((3 * avg + 1) >> 2);
            }
        } else {
            for i in 0..256 {
                let r = br.bits(rk)?;
                let v = ((qs_cl[i] as usize) << rk) | r;
                let d = if (v & 1) == 0 { (v >> 1) as i32 } else { -(((v + 1) >> 1) as i32) };
                let cl = ((avg + 2) >> 2) + d;
                if !(1..=11).contains(&cl) {
                    return Err(());
                }
                cls[i] = cl as u8;
                kraft += 1u32 << (11 - cl);
                avg = cl + ((3 * avg + 1) >> 2);
            }
        }
        if kraft != 2048 {
            return Err(());
        }
        return Ok((cls, br.bytes_consumed()));
    }

    let n_lim = cnt.min(257 - cnt);
    let num_pairs = if n_lim <= 1 {
        0
    } else {
        let k = (usize::BITS - 1 - n_lim.leading_zeros()) as usize;
        let u = (1usize << (k + 1)) - n_lim;
        let mut x = br.bits(k)?;
        if x >= u {
            x = ((x << 1) | br.bit()?) - u;
        }
        x
    };
    let fz = br.bit()?;
    let num_runs = num_pairs * 2 + fz;
    if num_runs > 256 {
        return Err(());
    }

    for i in 0..cnt {
        qs_cl[i] = br.unary0()? as u8;
    }
    let mut qs_sym = [0u8; 256];
    for i in 0..num_runs {
        let q = br.unary0()?;
        if q > 8 {
            return Err(());
        }
        qs_sym[i] = q as u8;
    }
    let mut rs_cl = [0u8; 256];
    if rk > 0 {
        for i in 0..cnt {
            rs_cl[i] = br.bits(rk)? as u8;
        }
    }

    let mut syms = [0u8; 256];
    let mut n_syms = 0usize;
    let mut sym_idx = 0usize;
    let mut is_zero = fz == 1;
    for i in 0..num_runs {
        let q = qs_sym[i] as usize;
        if is_zero {
            let rlen = (2usize << q) - 1 + br.bits(q + 1)?;
            sym_idx = sym_idx.checked_add(rlen).ok_or(())?;
            if sym_idx > 256 {
                return Err(());
            }
        } else {
            let rlen = (1usize << q) + br.bits(q)?;
            if n_syms + rlen > cnt || sym_idx + rlen > 256 {
                return Err(());
            }
            for k in 0..rlen {
                syms[n_syms + k] = (sym_idx + k) as u8;
            }
            n_syms += rlen;
            sym_idx += rlen;
        }
        is_zero = !is_zero;
    }
    let rem = cnt - n_syms;
    if sym_idx + rem > 256 {
        return Err(());
    }
    for k in 0..rem {
        syms[n_syms + k] = (sym_idx + k) as u8;
    }

    let mut avg = 32i32;
    let mut kraft = 0u32;
    for i in 0..cnt {
        let v = ((qs_cl[i] as usize) << rk) | (rs_cl[i] as usize);
        let d = if (v & 1) == 0 { (v >> 1) as i32 } else { -(((v + 1) >> 1) as i32) };
        let cl = ((avg + 2) >> 2) + d;
        if !(1..=11).contains(&cl) {
            return Err(());
        }
        cls[syms[i] as usize] = cl as u8;
        kraft += 1u32 << (11 - cl);
        avg = cl + ((3 * avg + 1) >> 2);
    }
    if kraft != 2048 {
        return Err(());
    }
    Ok((cls, br.bytes_consumed()))
}

const REV8: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut x = i as u8;
        x = ((x & 0xF0) >> 4) | ((x & 0x0F) << 4);
        x = ((x & 0xCC) >> 2) | ((x & 0x33) << 2);
        x = ((x & 0xAA) >> 1) | ((x & 0x55) << 1);
        t[i] = x;
        i += 1;
    }
    t
};

#[inline(always)]
fn bitrev(c: u32, len: u8) -> u32 {
    let r = ((REV8[(c & 255) as usize] as u32) << 8) | (REV8[(c >> 8) as usize] as u32);
    r >> (16 - len)
}

/// Builds 2048-entry decode LUT: `((sym as u16) << 4) | (len as u16)` in O(256 + 2048).
fn build_huff_dec_lut(cls: &[u8; 256], lut: &mut [u16; 2048]) {
    let mut bl_cnt = [0u16; 12];
    for &cl in cls {
        bl_cnt[cl as usize] += 1;
    }
    let mut next_code = [0u32; 12];
    let mut code = 0u32;
    for l in 1..=11 {
        next_code[l] = code;
        code = (code + bl_cnt[l] as u32) << 1;
    }
    let lut_ptr = lut.as_mut_ptr();
    for (sym, &cl) in cls.iter().enumerate() {
        if cl != 0 {
            let l = cl as usize;
            let c = next_code[l];
            next_code[l] = c + 1;
            let rev = bitrev(c, cl) as usize;
            let step = 1usize << l;
            let entry = ((sym as u16) << 4) | (cl as u16);
            // safety: rev < step <= 2048
            unsafe {
                if l == 11 {
                    *lut_ptr.add(rev) = entry;
                } else if l == 10 {
                    *lut_ptr.add(rev) = entry;
                    *lut_ptr.add(rev + 1024) = entry;
                } else if l == 9 {
                    *lut_ptr.add(rev) = entry;
                    *lut_ptr.add(rev + 512) = entry;
                    *lut_ptr.add(rev + 1024) = entry;
                    *lut_ptr.add(rev + 1536) = entry;
                } else {
                    let mut idx = rev;
                    let s4 = step * 4;
                    while idx + s4 <= 2048 {
                        *lut_ptr.add(idx) = entry;
                        *lut_ptr.add(idx + step) = entry;
                        *lut_ptr.add(idx + step * 2) = entry;
                        *lut_ptr.add(idx + step * 3) = entry;
                        idx += s4;
                    }
                    while idx < 2048 {
                        *lut_ptr.add(idx) = entry;
                        idx += step;
                    }
                }
            }
        }
    }
}

/// Builds 256-entry encode LUT: `((len as u32) << 16) | code_rev` in O(256).
pub(crate) fn build_huff_enc_lut(cls: &[u8; 256], enc: &mut [u32; 256]) {
    let mut bl_cnt = [0u16; 12];
    for &cl in cls {
        bl_cnt[cl as usize] += 1;
    }
    let mut next_code = [0u32; 12];
    let mut code = 0u32;
    for l in 1..=11 {
        next_code[l] = code;
        code = (code + bl_cnt[l] as u32) << 1;
    }
    for (sym, &cl) in cls.iter().enumerate() {
        if cl != 0 {
            let l = cl as usize;
            let c = next_code[l];
            next_code[l] = c + 1;
            enc[sym] = ((cl as u32) << 16) | bitrev(c, cl);
        } else {
            enc[sym] = 0;
        }
    }
}

#[inline(always)]
fn peek11_fwd(buf: &[u8], bp: usize) -> usize {
    let bi = bp >> 3;
    let bo = bp & 7;
    let v = if bi + 4 <= buf.len() {
        rd32(buf, bi)
    } else {
        let mut x = 0u32;
        if bi < buf.len() {
            x |= buf[bi] as u32;
        }
        if bi + 1 < buf.len() {
            x |= (buf[bi + 1] as u32) << 8;
        }
        if bi + 2 < buf.len() {
            x |= (buf[bi + 2] as u32) << 16;
        }
        x
    };
    ((v >> bo) & 0x7FF) as usize
}

/// Peek 11 bits LSB-first from byte-reversed `mid` (`mid[m-1]` is byte 0 of `s1`).
#[inline(always)]
fn peek11_rev(mid: &[u8], bp: usize) -> usize {
    let m = mid.len();
    let bi = bp >> 3;
    let bo = bp & 7;
    let v = if bi + 4 <= m {
        let off = m - bi - 4;
        // safety: off + 4 <= m
        u32::from_be(unsafe { (mid.as_ptr().add(off) as *const u32).read_unaligned() }.to_le())
    } else {
        let mut x = 0u32;
        if bi < m {
            x |= mid[m - 1 - bi] as u32;
        }
        if bi + 1 < m {
            x |= (mid[m - 2 - bi] as u32) << 8;
        }
        if bi + 2 < m {
            x |= (mid[m - 3 - bi] as u32) << 16;
        }
        x
    };
    ((v >> bo) & 0x7FF) as usize
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dec_huff_3_fast5_body(
    s0_ptr: *const u8,
    mid_ptr: *const u8,
    m: usize,
    lut: &[u16; 2048],
    out_ptr: *mut u8,
    triples: usize,
    s0_safe5: usize,
    mid_safe5: usize,
    bp0: &mut usize,
    bp1: &mut usize,
    bp2: &mut usize,
    oi: &mut usize,
    k: &mut usize,
) {
    let mut l_bp0 = *bp0;
    let mut l_bp1 = *bp1;
    let mut l_bp2 = *bp2;
    let mut l_oi = *oi;
    let mut l_k = *k;
    while l_k + 5 <= triples && l_bp0 < s0_safe5 && l_bp1 < mid_safe5 && l_bp2 < mid_safe5 {
        unsafe {
            let mut w0 = (s0_ptr.add(l_bp0 >> 3) as *const u64).read_unaligned().to_le() >> (l_bp0 & 7);
            let off1 = m - (l_bp1 >> 3) - 8;
            let mut w1 = u64::from_be((mid_ptr.add(off1) as *const u64).read_unaligned().to_le()) >> (l_bp1 & 7);
            let mut w2 = (mid_ptr.add(l_bp2 >> 3) as *const u64).read_unaligned().to_le() >> (l_bp2 & 7);

            macro_rules! step_triple {
                () => {{
                    let e0 = *lut.get_unchecked((w0 & 0x7FF) as usize);
                    let e1 = *lut.get_unchecked((w1 & 0x7FF) as usize);
                    let e2 = *lut.get_unchecked((w2 & 0x7FF) as usize);
                    let l0 = (e0 & 0xF) as u32;
                    let l1 = (e1 & 0xF) as u32;
                    let l2 = (e2 & 0xF) as u32;
                    w0 >>= l0;
                    w1 >>= l1;
                    w2 >>= l2;
                    l_bp0 += l0 as usize;
                    l_bp1 += l1 as usize;
                    l_bp2 += l2 as usize;
                    ((e0 >> 4) as u32, (e1 >> 4) as u32, (e2 >> 4) as u32)
                }};
            }
            let (a0, b0, c0) = step_triple!();
            let (a1, b1, c1) = step_triple!();
            let (a2, b2, c2) = step_triple!();
            let (a3, b3, c3) = step_triple!();
            let e0 = *lut.get_unchecked((w0 & 0x7FF) as usize);
            let e1 = *lut.get_unchecked((w1 & 0x7FF) as usize);
            let e2 = *lut.get_unchecked((w2 & 0x7FF) as usize);
            l_bp0 += (e0 & 0xF) as usize;
            l_bp1 += (e1 & 0xF) as usize;
            l_bp2 += (e2 & 0xF) as usize;
            let (a4, b4, c4) = ((e0 >> 4) as u32, (e1 >> 4) as u32, (e2 >> 4) as u32);
            // Pack 15 decoded bytes into 5 wide stores (3x u32 + u16 + u8) with zero overshoot!
            let dst = out_ptr.add(l_oi);
            (dst as *mut u32).write_unaligned((a0 | (b0 << 8) | (c0 << 16) | (a1 << 24)).to_le());
            (dst.add(4) as *mut u32).write_unaligned((b1 | (c1 << 8) | (a2 << 16) | (b2 << 24)).to_le());
            (dst.add(8) as *mut u32).write_unaligned((c2 | (a3 << 8) | (b3 << 16) | (c3 << 24)).to_le());
            (dst.add(12) as *mut u16).write_unaligned((a4 | (b4 << 8)) as u16);
            *dst.add(14) = c4 as u8;
        }
        l_oi += 15;
        l_k += 5;
    }
    *bp0 = l_bp0;
    *bp1 = l_bp1;
    *bp2 = l_bp2;
    *oi = l_oi;
    *k = l_k;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn dec_huff_3_fast5_bmi2(
    s0_ptr: *const u8,
    mid_ptr: *const u8,
    m: usize,
    lut: &[u16; 2048],
    out_ptr: *mut u8,
    triples: usize,
    s0_safe5: usize,
    mid_safe5: usize,
    bp0: &mut usize,
    bp1: &mut usize,
    bp2: &mut usize,
    oi: &mut usize,
    k: &mut usize,
) {
    unsafe {
        dec_huff_3_fast5_body(s0_ptr, mid_ptr, m, lut, out_ptr, triples, s0_safe5, mid_safe5, bp0, bp1, bp2, oi, k);
    }
}

/// Decodes Oodle 3-stream interleaved Huffman directly into `out_ptr[..usz]` (zero `mid` copy,
/// zero pre-zeroing!). Writes every byte `0..usz` before returning `Ok(())`.
/// When `CHECK_PAD` is true, also verifies that all unused trailing padding bits in the final
/// bytes of `s0`, `s1`, `s2` are zero — mathematically guaranteeing that `enc_huff_3(out)`
/// reproduces `data` bit-for-bit without running `enc_huff_3` during compression!
unsafe fn dec_huff_3_ptr<const CHECK_PAD: bool>(
    data: &[u8],
    lut: &[u16; 2048],
    out_ptr: *mut u8,
    usz: usize,
) -> Result<(), ()> {
    if data.len() < 2 {
        return Err(());
    }
    let len0 = u16::from_le_bytes([data[0], data[1]]) as usize;
    if 2 + len0 > data.len() {
        return Err(());
    }
    let s0 = &data[2..2 + len0];
    let mid = &data[2 + len0..];
    let s0_bits = s0.len() * 8;
    let mid_bits = mid.len() * 8;

    let mut bp0 = 0usize;
    let mut bp1 = 0usize;
    let mut bp2 = 0usize;
    let triples = usz / 3;
    let mut oi = 0usize;

    // Fast 5-triple (15-byte) 64-bit bit-buffer refill loop (BMI2 `shrx` removes `%cl` bottleneck!).
    let s0_safe5 = s0.len().saturating_sub(8) * 8;
    let mid_safe5 = mid.len().saturating_sub(8) * 8;
    let s0_safe = s0.len().saturating_sub(4) * 8;
    let mid_safe = mid.len().saturating_sub(4) * 8;
    let mut k = 0usize;
    let m = mid.len();
    let s0_ptr = s0.as_ptr();
    let mid_ptr = mid.as_ptr();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            unsafe {
                dec_huff_3_fast5_bmi2(
                    s0_ptr, mid_ptr, m, lut, out_ptr, triples, s0_safe5, mid_safe5,
                    &mut bp0, &mut bp1, &mut bp2, &mut oi, &mut k,
                );
            }
        } else {
            unsafe {
                dec_huff_3_fast5_body(
                    s0_ptr, mid_ptr, m, lut, out_ptr, triples, s0_safe5, mid_safe5,
                    &mut bp0, &mut bp1, &mut bp2, &mut oi, &mut k,
                );
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        dec_huff_3_fast5_body(
            s0_ptr, mid_ptr, m, lut, out_ptr, triples, s0_safe5, mid_safe5,
            &mut bp0, &mut bp1, &mut bp2, &mut oi, &mut k,
        );
    }
    while k < triples && bp0 < s0_safe && bp1 < mid_safe && bp2 < mid_safe {
        // safety: bp0 < (s0.len()-4)*8, bp1/bp2 < (mid.len()-4)*8, oi+3 <= usz
        unsafe {
            let v0 = ((s0_ptr.add(bp0 >> 3) as *const u32).read_unaligned().to_le() >> (bp0 & 7)) & 0x7FF;
            let e0 = *lut.get_unchecked(v0 as usize);
            bp0 += (e0 & 0xF) as usize;

            let off1 = m - (bp1 >> 3) - 4;
            let v1 = (u32::from_be((mid_ptr.add(off1) as *const u32).read_unaligned().to_le()) >> (bp1 & 7)) & 0x7FF;
            let e1 = *lut.get_unchecked(v1 as usize);
            bp1 += (e1 & 0xF) as usize;

            let v2 = ((mid_ptr.add(bp2 >> 3) as *const u32).read_unaligned().to_le() >> (bp2 & 7)) & 0x7FF;
            let e2 = *lut.get_unchecked(v2 as usize);
            bp2 += (e2 & 0xF) as usize;

            *out_ptr.add(oi) = (e0 >> 4) as u8;
            *out_ptr.add(oi + 1) = (e1 >> 4) as u8;
            *out_ptr.add(oi + 2) = (e2 >> 4) as u8;
        }
        oi += 3;
        k += 1;
    }

    // Safe tail for remaining triples
    while k < triples {
        if bp0 >= s0_bits || bp1 >= mid_bits || bp2 >= mid_bits {
            return Err(());
        }
        let e0 = lut[peek11_fwd(s0, bp0)];
        bp0 += (e0 & 0xF) as usize;
        let e1 = lut[peek11_rev(mid, bp1)];
        bp1 += (e1 & 0xF) as usize;
        let e2 = lut[peek11_fwd(mid, bp2)];
        bp2 += (e2 & 0xF) as usize;
        unsafe {
            *out_ptr.add(oi) = (e0 >> 4) as u8;
            *out_ptr.add(oi + 1) = (e1 >> 4) as u8;
            *out_ptr.add(oi + 2) = (e2 >> 4) as u8;
        }
        oi += 3;
        k += 1;
    }

    // Remainder 1 or 2 symbols (`s0`, then `s1`)
    if oi < usz {
        if bp0 >= s0_bits {
            return Err(());
        }
        let e0 = lut[peek11_fwd(s0, bp0)];
        bp0 += (e0 & 0xF) as usize;
        unsafe {
            *out_ptr.add(oi) = (e0 >> 4) as u8;
        }
        oi += 1;
    }
    if oi < usz {
        if bp1 >= mid_bits {
            return Err(());
        }
        let e1 = lut[peek11_rev(mid, bp1)];
        bp1 += (e1 & 0xF) as usize;
        unsafe {
            *out_ptr.add(oi) = (e1 >> 4) as u8;
        }
    }

    let u0 = (bp0 + 7) >> 3;
    let u1 = (bp1 + 7) >> 3;
    let u2 = (bp2 + 7) >> 3;
    if u0 != s0.len() || u1 + u2 != mid.len() {
        return Err(());
    }
    if CHECK_PAD {
        if (bp0 & 7) != 0 && (s0[u0 - 1] >> (bp0 & 7)) != 0 {
            return Err(());
        }
        if (bp1 & 7) != 0 && (mid[m - u1] >> (bp1 & 7)) != 0 {
            return Err(());
        }
        if (bp2 & 7) != 0 && (mid[u2 - 1] >> (bp2 & 7)) != 0 {
            return Err(());
        }
    }
    Ok(())
}

unsafe fn dec_huff_6_ptr<const CHECK_PAD: bool>(
    data: &[u8],
    lut: &[u16; 2048],
    out_ptr: *mut u8,
    usz: usize,
) -> Result<(), ()> {
    if data.len() < 3 {
        return Err(());
    }
    let hc = (data[0] as usize) | ((data[1] as usize) << 8) | ((data[2] as usize) << 16);
    if 3 + hc > data.len() {
        return Err(());
    }
    let h0 = (usz + 1) / 2;
    unsafe {
        dec_huff_3_ptr::<CHECK_PAD>(&data[3..3 + hc], lut, out_ptr, h0)?;
        dec_huff_3_ptr::<CHECK_PAD>(&data[3 + hc..], lut, out_ptr.add(h0), usz - h0)?;
    }
    Ok(())
}

#[cfg(test)]
#[inline]
fn dec_huff_3_exact(data: &[u8], lut: &[u16; 2048], out: &mut [u8]) -> Result<(), ()> {
    unsafe { dec_huff_3_ptr::<true>(data, lut, out.as_mut_ptr(), out.len()) }
}

#[cfg(test)]
#[inline]
fn dec_huff_6_exact(data: &[u8], lut: &[u16; 2048], out: &mut [u8]) -> Result<(), ()> {
    unsafe { dec_huff_6_ptr::<true>(data, lut, out.as_mut_ptr(), out.len()) }
}

/// Tree-parallel 5-symbol-per-flush bit-packing encoder body (62 <= 64 bits per flush!).
/// Compiled with BMI2 `shlx`/`shrx` on x86-64 with zero register spills.
#[inline(always)]
unsafe fn enc_huff_lane_raw_body(raw: &[u8], start: usize, enc: &[u32; 256], dst: *mut u8) -> usize {
    if raw.len() <= start {
        return 0;
    }
    let cnt = (raw.len() - start + 2) / 3;
    let ep = enc.as_ptr();
    unsafe {
        let mut p = raw.as_ptr().add(start);
        let mut d = dst;
        let mut acc = 0u64;
        let mut bits = 0u32;
        let mut rem = cnt;
        while rem >= 5 {
            let e0 = *ep.add(*p as usize);
            let e1 = *ep.add(*p.add(3) as usize);
            let e2 = *ep.add(*p.add(6) as usize);
            let e3 = *ep.add(*p.add(9) as usize);
            let e4 = *ep.add(*p.add(12) as usize);
            let l0 = e0 >> 16;
            let l1 = e1 >> 16;
            let l2 = e2 >> 16;
            let l3 = e3 >> 16;
            let l4 = e4 >> 16;
            let p01 = ((e0 as u16) as u64) | (((e1 as u16) as u64) << l0);
            let p23 = ((e2 as u16) as u64) | (((e3 as u16) as u64) << l2);
            let l01 = l0 + l1;
            let l23 = l2 + l3;
            let p0123 = p01 | (p23 << l01);
            let l0123 = l01 + l23;
            let p01234 = p0123 | (((e4 as u16) as u64) << l0123);
            acc |= p01234 << bits;
            bits += l0123 + l4;

            (d as *mut u64).write_unaligned(acc.to_le());
            let nb = (bits >> 3) as usize;
            d = d.add(nb);
            acc >>= (nb << 3) as u32;
            bits &= 7;
            p = p.add(15);
            rem -= 5;
        }
        while rem > 0 {
            let e = *ep.add(*p as usize);
            acc |= ((e as u16) as u64) << bits;
            bits += e >> 16;
            p = p.add(3);
            rem -= 1;
        }
        while bits >= 8 {
            *d = acc as u8;
            d = d.add(1);
            acc >>= 8;
            bits -= 8;
        }
        if bits > 0 {
            *d = acc as u8;
            d = d.add(1);
        }
        d.offset_from(dst) as usize
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline(never)]
unsafe fn enc_huff_lane_raw_bmi2(raw: &[u8], start: usize, enc: &[u32; 256], dst: *mut u8) -> usize {
    unsafe { enc_huff_lane_raw_body(raw, start, enc, dst) }
}

#[inline(never)]
unsafe fn enc_huff_lane_raw_scalar(raw: &[u8], start: usize, enc: &[u32; 256], dst: *mut u8) -> usize {
    unsafe { enc_huff_lane_raw_body(raw, start, enc, dst) }
}

#[inline(always)]
unsafe fn enc_huff_lane_raw(raw: &[u8], start: usize, enc: &[u32; 256], dst: *mut u8) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            return unsafe { enc_huff_lane_raw_bmi2(raw, start, enc, dst) };
        }
    }
    unsafe { enc_huff_lane_raw_scalar(raw, start, enc, dst) }
}

fn enc_huff_lane(raw: &[u8], start: usize, enc: &[u32; 256], dst_buf: &mut Vec<u8>) {
    dst_buf.clear();
    if raw.len() <= start {
        return;
    }
    let cnt = (raw.len() - start + 2) / 3;
    dst_buf.reserve((cnt * 11 + 7) / 8 + 16);
    unsafe {
        let len = enc_huff_lane_raw(raw, start, enc, dst_buf.as_mut_ptr());
        dst_buf.set_len(len);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_rev_bytes_avx2(src_base: *const u8, len: usize, mut dst: *mut u8) {
    use std::arch::x86_64::*;
    let rev = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    );
    unsafe {
        let mut src = src_base.add(len);
        let mut rem = len;
        while rem >= 32 {
            src = src.sub(32);
            let v = _mm256_loadu_si256(src as *const __m256i);
            let r = _mm256_permute2x128_si256::<0x01>(_mm256_shuffle_epi8(v, rev), _mm256_shuffle_epi8(v, rev));
            _mm256_storeu_si256(dst as *mut __m256i, r);
            dst = dst.add(32);
            rem -= 32;
        }
        while rem >= 8 {
            src = src.sub(8);
            (dst as *mut u64).write_unaligned((src as *const u64).read_unaligned().swap_bytes());
            dst = dst.add(8);
            rem -= 8;
        }
        while rem > 0 {
            src = src.sub(1);
            *dst = *src;
            dst = dst.add(1);
            rem -= 1;
        }
    }
}

#[inline(always)]
unsafe fn copy_rev_bytes(src_base: *const u8, len: usize, mut dst: *mut u8) {
    #[cfg(target_arch = "x86_64")]
    if len >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe { copy_rev_bytes_avx2(src_base, len, dst) };
        return;
    }
    unsafe {
        let mut src = src_base.add(len);
        let mut rem = len;
        while rem >= 8 {
            src = src.sub(8);
            (dst as *mut u64).write_unaligned((src as *const u64).read_unaligned().swap_bytes());
            dst = dst.add(8);
            rem -= 8;
        }
        while rem > 0 {
            src = src.sub(1);
            *dst = *src;
            dst = dst.add(1);
            rem -= 1;
        }
    }
}

/// Encodes Oodle 3-stream Huffman directly into `out` (zero `s0`/`s2` memcpy when capacity fits,
/// plus AVX2 32-byte reversal for `s1`).
pub(crate) fn enc_huff_3(
    raw: &[u8],
    enc: &[u32; 256],
    out: &mut Vec<u8>,
    s0_tmp: &mut Vec<u8>,
    s1_tmp: &mut Vec<u8>,
    s2_tmp: &mut Vec<u8>,
) {
    let max_total = 2 + (raw.len() * 11 + 7) / 8 + 48;
    enc_huff_lane(raw, 1, enc, s1_tmp);
    let len1 = s1_tmp.len();
    if out.capacity() - out.len() >= max_total {
        let base = out.len();
        unsafe {
            let p0 = out.as_mut_ptr().add(base);
            let len0 = enc_huff_lane_raw(raw, 0, enc, p0.add(2));
            (p0 as *mut u16).write_unaligned((len0 as u16).to_le());
            let p2 = p0.add(2 + len0);
            let len2 = enc_huff_lane_raw(raw, 2, enc, p2);
            copy_rev_bytes(s1_tmp.as_ptr(), len1, p2.add(len2));
            out.set_len(base + 2 + len0 + len2 + len1);
        }
        return;
    }
    enc_huff_lane(raw, 0, enc, s0_tmp);
    enc_huff_lane(raw, 2, enc, s2_tmp);
    let (len0, len2) = (s0_tmp.len(), s2_tmp.len());
    let total = 2 + len0 + len2 + len1;
    let base = out.len();
    out.reserve(total);
    unsafe {
        let mut dst = out.as_mut_ptr().add(base);
        (dst as *mut u16).write_unaligned((len0 as u16).to_le());
        dst = dst.add(2);
        std::ptr::copy_nonoverlapping(s0_tmp.as_ptr(), dst, len0);
        dst = dst.add(len0);
        std::ptr::copy_nonoverlapping(s2_tmp.as_ptr(), dst, len2);
        copy_rev_bytes(s1_tmp.as_ptr(), len1, dst.add(len2));
        out.set_len(base + total);
    }
}

pub(crate) fn enc_huff_6(
    raw: &[u8],
    enc: &[u32; 256],
    out: &mut Vec<u8>,
    s0_tmp: &mut Vec<u8>,
    s1_tmp: &mut Vec<u8>,
    s2_tmp: &mut Vec<u8>,
) {
    let hc_pos = out.len();
    out.extend_from_slice(&[0u8; 3]);
    let g0_start = out.len();
    let h0 = (raw.len() + 1) / 2;
    enc_huff_3(&raw[..h0], enc, out, s0_tmp, s1_tmp, s2_tmp);
    let hc = out.len() - g0_start;
    out[hc_pos] = hc as u8;
    out[hc_pos + 1] = (hc >> 8) as u8;
    out[hc_pos + 2] = (hc >> 16) as u8;
    enc_huff_3(&raw[h0..], enc, out, s0_tmp, s1_tmp, s2_tmp);
}

/// Appends a decoded Oodle substream (`t in {0, 2, 3(memset & RLE), 4, 5(multi-array)}`)
/// directly to `dst` with zero intermediate allocations for `t = 5`.
fn decode_substream_append(
    buf: &[u8],
    pos: usize,
    dst: &mut Vec<u8>,
    lut: &mut [u16; 2048],
    rle_tmp: &mut Vec<u8>,
) -> Result<usize, ()> {
    let h = parse_sub_hdr(buf, pos).ok_or(())?;
    if h.usz > MAX_KRAKEN_OUT {
        return Err(());
    }
    let pay = &buf[h.dp..h.end];
    match h.t {
        0 => {
            dst.extend_from_slice(pay);
            Ok(h.end)
        }
        3 if h.csz == 1 => {
            dst.resize(dst.len() + h.usz, pay[0]);
            Ok(h.end)
        }
        3 if h.csz > 1 => {
            // Oodle RLE substream: inner literal substream + reverse-stored command tail
            let ih = parse_sub_hdr(pay, 0).ok_or(())?;
            if ih.end >= pay.len() || ih.usz > h.usz || (ih.t == 3 && ih.csz > 1) {
                return Err(());
            }
            rle_tmp.clear();
            let mut dummy = Vec::new();
            let iend = decode_substream_append(pay, 0, rle_tmp, lut, &mut dummy)?;
            if iend >= pay.len() || rle_tmp.len() != ih.usz {
                return Err(());
            }
            let rem = &pay[iend..];
            let base = dst.len();
            dst.reserve(h.usz);
            let mut ip = 0usize;
            let mut cur = 0u8;
            let mut ri = rem.len();
            while ri > 0 {
                ri -= 1;
                let op = rem[ri];
                let (ll, rl) = if op >= 0x20 {
                    ((15 - (op & 15)) as usize, (op >> 4) as usize)
                } else if op >= 0x10 {
                    if ri == 0 {
                        return Err(());
                    }
                    ri -= 1;
                    let x = rem[ri];
                    ((x & 63) as usize, (((op & 15) as usize) << 2) | ((x >> 6) as usize))
                } else if op == 0x00 {
                    (15usize, 0usize)
                } else if op == 0x01 {
                    if ip >= rle_tmp.len() {
                        return Err(());
                    }
                    cur = rle_tmp[ip];
                    ip += 1;
                    continue;
                } else if op == 0x02 {
                    if ri == 0 {
                        return Err(());
                    }
                    ri -= 1;
                    (((rem[ri] as usize) + 1) * 64, 0usize)
                } else {
                    return Err(());
                };
                if ip + ll > rle_tmp.len() || (dst.len() - base) + ll + rl > h.usz {
                    return Err(());
                }
                if ll > 0 {
                    dst.extend_from_slice(&rle_tmp[ip..ip + ll]);
                    ip += ll;
                }
                if rl > 0 {
                    dst.resize(dst.len() + rl, cur);
                }
            }
            if ip != rle_tmp.len() || dst.len() - base != h.usz {
                return Err(());
            }
            Ok(h.end)
        }
        2 | 4 => {
            let (cls, tlen) = decode_huff_new(pay)?;
            if tlen >= pay.len() {
                return Err(());
            }
            build_huff_dec_lut(&cls, lut);
            let base = dst.len();
            dst.reserve(h.usz);
            unsafe {
                let p = dst.as_mut_ptr().add(base);
                if h.t == 2 {
                    dec_huff_3_ptr::<false>(&pay[tlen..], lut, p, h.usz)?;
                } else {
                    dec_huff_6_ptr::<false>(&pay[tlen..], lut, p, h.usz)?;
                }
                dst.set_len(base + h.usz);
            }
            Ok(h.end)
        }
        5 => {
            if pay.len() < 3 {
                return Err(());
            }
            let cnt = pay[0] as usize;
            if cnt == 0 || cnt > 63 {
                return Err(());
            }
            let base = dst.len();
            dst.reserve(h.usz);
            let mut p = 1usize;
            for _ in 0..cnt {
                p = decode_substream_append(pay, p, dst, lut, rle_tmp)?;
                if dst.len() - base > h.usz {
                    return Err(());
                }
            }
            if p != pay.len() || dst.len() - base != h.usz {
                return Err(());
            }
            Ok(h.end)
        }
        _ => Err(()),
    }
}

#[inline(always)]
fn decode_substream_into(
    buf: &[u8],
    pos: usize,
    dst: &mut Vec<u8>,
    lut: &mut [u16; 2048],
    rle_tmp: &mut Vec<u8>,
) -> Result<usize, ()> {
    dst.clear();
    decode_substream_append(buf, pos, dst, lut, rle_tmp)
}

/// Fast position-only Kraken LZ skeleton decoder: decodes `cmds`, `lens`, and ONLY decodes
/// `offs_raw` + jumps straight over offset bits when `lens` contains `255` (zero `dec_offs`!).
struct SkelPosDec {
    cmds: Vec<u8>,
    offs_raw: Vec<u8>,
    lens: Vec<u8>,
    v255_vals: Vec<u32>,
    rle_tmp: Vec<u8>,
}

impl SkelPosDec {
    fn new() -> Self {
        Self {
            cmds: Vec::new(),
            offs_raw: Vec::new(),
            lens: Vec::new(),
            v255_vals: Vec::new(),
            rle_tmp: Vec::new(),
        }
    }

    /// Fast decompress-only skeleton parser: decodes ONLY `cmds` and `lens` (NEVER touches
    /// `offs_raw` or `tail`, because `v255_vals` are stored directly in `TAG_KLZ` metadata!).
    fn decode_cmds_lens(&mut self, skel: &[u8], lut: &mut [u16; 2048]) -> Result<(), ()> {
        let p1 = decode_substream_into(skel, 0, &mut self.cmds, lut, &mut self.rle_tmp)?;
        let h_offs = parse_sub_hdr(skel, p1).ok_or(())?;
        let _p3 = decode_substream_into(skel, h_offs.end, &mut self.lens, lut, &mut self.rle_tmp)?;
        Ok(())
    }

    fn decode(&mut self, skel: &[u8], lut: &mut [u16; 2048]) -> Result<(), ()> {
        let p1 = decode_substream_into(skel, 0, &mut self.cmds, lut, &mut self.rle_tmp)?;
        let h_offs = parse_sub_hdr(skel, p1).ok_or(())?;
        let p3 = decode_substream_into(skel, h_offs.end, &mut self.lens, lut, &mut self.rle_tmp)?;
        self.v255_vals.clear();
        if !self.lens.contains(&255) {
            return Ok(());
        }
        let p2 = decode_substream_into(skel, p1, &mut self.offs_raw, lut, &mut self.rle_tmp)?;
        debug_assert_eq!(p2, h_offs.end);
        let tail = &skel[p3..];
        if tail.is_empty() {
            return Err(());
        }
        let mut fwd = MsbReader::<false>::new(tail);
        let mut rev = MsbReader::<true>::new(tail);
        let zq = rev.unary0()?;
        if zq > 16 {
            return Err(());
        }
        let nv255 = ((1usize << zq) | rev.bits(zq)?) - 1;
        // Skip offset bits in O(1) additions without decoding individual offset values!
        let mut skip_fwd = 0usize;
        let mut skip_rev = 0usize;
        let mut i = 0usize;
        let n_offs = self.offs_raw.len();
        while i + 2 <= n_offs {
            let b0 = self.offs_raw[i];
            let b1 = self.offs_raw[i + 1];
            if b0 >= 0xF0 || b1 >= 0xF0 {
                return Err(());
            }
            skip_fwd += (b0 >> 4) as usize + 4;
            skip_rev += (b1 >> 4) as usize + 4;
            i += 2;
        }
        if i < n_offs {
            let b0 = self.offs_raw[i];
            if b0 >= 0xF0 {
                return Err(());
            }
            skip_fwd += (b0 >> 4) as usize + 4;
        }
        fwd.pos = fwd.pos.checked_add(skip_fwd).ok_or(())?;
        rev.pos = rev.pos.checked_add(skip_rev).ok_or(())?;
        if fwd.pos > fwd.limit || rev.pos > rev.limit {
            return Err(());
        }
        self.v255_vals.reserve(nv255);
        for j in 0..nv255 {
            let (q, rem) = if (j & 1) == 0 {
                let q = fwd.unary0()?;
                if q > 12 {
                    return Err(());
                }
                (q, fwd.bits(q + 6)?)
            } else {
                let q = rev.unary0()?;
                if q > 12 {
                    return Err(());
                }
                (q, rev.bits(q + 6)?)
            };
            self.v255_vals.push(((64usize << q) - 64 + rem) as u32);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- plane & POS16 16-state rANS

/// Encodes a flat slice `syms` with single-table Order-0 16-state 11-bit rANS (or RAW if not smaller).
fn encode_plane_fast(syms: &[u8], words: &mut Vec<u16>, out: &mut Vec<u8>) {
    if syms.len() < 128 {
        out.push(0);
        out.extend_from_slice(syms);
        return;
    }
    let sample = &syms[..syms.len().min(32 << 10)];
    if entropy_milli(sample) > 7940 {
        out.push(0);
        out.extend_from_slice(syms);
        return;
    }
    let mut cnts = [0u32; 256];
    for &b in syms {
        cnts[b as usize] += 1;
    }
    let (h_q12, _) = entropy_q12(&cnts);
    if ((h_q12 >> 15) as usize) + 350 >= syms.len() {
        out.push(0);
        out.extend_from_slice(syms);
        return;
    }
    let norm = normalize_11(&cnts);

    let start = out.len();
    out.push(1);
    write_table(out, &norm);
    rans16_encode_o0_pb::<11>(syms, &norm, words, out);
    if out.len() - start >= syms.len() + 1 {
        out.truncate(start);
        out.push(0);
        out.extend_from_slice(syms);
    }
}

/// Decodes an 11-bit `k43` plane zero-copy into `stream` (RAW) or into reusable scratch `buf`.
fn decode_plane_fast_into<'a: 'b, 'b>(
    r: &mut &'a [u8],
    out_len: usize,
    buf: &'b mut Vec<u8>,
) -> Result<&'b [u8], String> {
    let e = || "corrupt oodle plane".to_string();
    if out_len == 0 {
        return Ok(&[]);
    }
    if out_len > (16 << 20) {
        return Err(e());
    }
    let (&mode, rest) = r.split_first().ok_or_else(e)?;
    *r = rest;
    if mode == 0 {
        if r.len() < out_len {
            return Err(e());
        }
        let slice = &r[..out_len];
        *r = &r[out_len..];
        return Ok(slice);
    }
    if mode != 1 {
        return Err(e());
    }
    let mut norm = [0u16; 256];
    read_table(r, &mut norm)?;
    if norm.iter().map(|&f| f as u32).sum::<u32>() != SCALE {
        return Err(e());
    }
    let mut tbl = [0u32; SCALE as usize];
    build_dec_table(&norm, &mut tbl);
    buf.clear();
    buf.reserve(out_len);
    let dst = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr(), out_len) };
    rans16_decode_into::<11>(r, &tbl, dst)?;
    unsafe {
        buf.set_len(out_len);
    }
    Ok(&buf[..out_len])
}

#[cfg(test)]
fn decode_plane_fast(r: &mut &[u8], out_len: usize) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let s = decode_plane_fast_into(r, out_len, &mut buf)?;
    Ok(s.to_vec())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn undelta_ssse3(dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let v_last = _mm_set1_epi8(15);
    let mut carry = _mm_setzero_si128();
    let mut p = dst.as_mut_ptr();
    let n = dst.len();
    let n16 = n & !15;
    let end16 = unsafe { p.add(n16) };
    while p < end16 {
        unsafe {
            let mut x = _mm_loadu_si128(p as *const __m128i);
            x = _mm_add_epi8(x, _mm_slli_si128::<1>(x));
            x = _mm_add_epi8(x, _mm_slli_si128::<2>(x));
            x = _mm_add_epi8(x, _mm_slli_si128::<4>(x));
            x = _mm_add_epi8(x, _mm_slli_si128::<8>(x));
            x = _mm_add_epi8(x, carry);
            _mm_storeu_si128(p as *mut __m128i, x);
            carry = _mm_shuffle_epi8(x, v_last);
            p = p.add(16);
        }
    }
    let mut acc = if n16 > 0 { dst[n16 - 1] } else { 0 };
    for b in &mut dst[n16..] {
        acc = acc.wrapping_add(*b);
        *b = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn unxor_ssse3(dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let v_last = _mm_set1_epi8(15);
    let mut carry = _mm_setzero_si128();
    let mut p = dst.as_mut_ptr();
    let n16 = dst.len() & !15;
    let end16 = unsafe { p.add(n16) };
    while p < end16 {
        unsafe {
            let mut x = _mm_loadu_si128(p as *const __m128i);
            x = _mm_xor_si128(x, _mm_slli_si128::<1>(x));
            x = _mm_xor_si128(x, _mm_slli_si128::<2>(x));
            x = _mm_xor_si128(x, _mm_slli_si128::<4>(x));
            x = _mm_xor_si128(x, _mm_slli_si128::<8>(x));
            x = _mm_xor_si128(x, carry);
            _mm_storeu_si128(p as *mut __m128i, x);
            carry = _mm_shuffle_epi8(x, v_last);
            p = p.add(16);
        }
    }
    let mut acc = if n16 > 0 { dst[n16 - 1] } else { 0 };
    for b in &mut dst[n16..] {
        acc ^= *b;
        *b = acc;
    }
}

/// Decodes one flat 10-bit 16-state lane (`RAW`, `O0`, `DELTA`, or `XOR`) directly into `dst[..llen]`.
fn decode_lane_10_into_slab(
    r: &mut &[u8],
    dst: &mut [u8],
    tbl: &mut [u32; SCALE_10 as usize],
) -> Result<(*const u8, *const u8), String> {
    let e = || "corrupt oodle lane".to_string();
    let out_len = dst.len();
    if out_len == 0 {
        let p = dst.as_ptr();
        return Ok((p, p));
    }
    let (&mode, rest) = r.split_first().ok_or_else(e)?;
    *r = rest;
    if mode == LANE_RAW {
        if r.len() < out_len {
            return Err(e());
        }
        dst.copy_from_slice(&r[..out_len]);
        *r = &r[out_len..];
        let p = dst.as_ptr();
        return Ok((p, unsafe { p.add(out_len) }));
    }
    if !matches!(mode, LANE_O0 | LANE_DELTA | LANE_XOR) {
        return Err(e());
    }
    let mut norm = [0u16; 256];
    read_table_pb::<10>(r, &mut norm)?;
    if norm.iter().map(|&f| f as u32).sum::<u32>() != SCALE_10 {
        return Err(e());
    }
    build_dec_table_pb::<10>(&norm, tbl);
    rans16_decode_into::<10>(r, tbl, dst)?;
    if mode == LANE_DELTA {
        #[cfg(target_arch = "x86_64")]
        if out_len >= 16 && std::arch::is_x86_feature_detected!("ssse3") {
            unsafe { undelta_ssse3(dst) };
        } else {
            let mut acc = 0u8;
            for b in dst.iter_mut() {
                acc = acc.wrapping_add(*b);
                *b = acc;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut acc = 0u8;
            for b in dst.iter_mut() {
                acc = acc.wrapping_add(*b);
                *b = acc;
            }
        }
    } else if mode == LANE_XOR {
        #[cfg(target_arch = "x86_64")]
        if out_len >= 16 && std::arch::is_x86_feature_detected!("ssse3") {
            unsafe { unxor_ssse3(dst) };
        } else {
            let mut acc = 0u8;
            for b in dst.iter_mut() {
                acc ^= *b;
                *b = acc;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut acc = 0u8;
            for b in dst.iter_mut() {
                acc ^= *b;
                *b = acc;
            }
        }
    }
    let p = dst.as_ptr();
    Ok((p, unsafe { p.add(out_len) }))
}

/// Multi-segment per-lane flat 8-state 10-bit POS16 decoder backed by a persistent high-water
/// initialized contiguous slab (`+MAX_KRAKEN_OUT` safe guard tail -> 100% of in-segment Kraken
/// blocks hit `replay_klz_k_fast::<K>` with zero per-run bounds checks and post-block `ptrs <= ends`!).
struct PosLaneDec<'a, 'b> {
    r: &'a [u8],
    segs_left: usize,
    seg_rem: usize,
    k: usize,
    k_shift: u32,
    has_seg: bool,
    min_rem: usize,
    ptrs: [*const u8; 16],
    ends: [*const u8; 16],
    slab: &'b mut Vec<u8>,
}

impl<'a, 'b> PosLaneDec<'a, 'b> {
    fn new(
        stream: &'a [u8],
        slab: &'b mut Vec<u8>,
        tbl10: &mut [u32; SCALE_10 as usize],
    ) -> Result<Self, String> {
        let e = || "corrupt oodle pos stream".to_string();
        let mut r = stream;
        let n_segs = read_varint(&mut r).map_err(|_| e())? as usize;
        if n_segs > 4096 {
            return Err(e());
        }
        let mut dec = Self {
            r,
            segs_left: n_segs,
            seg_rem: 0,
            k: 0,
            k_shift: 0,
            has_seg: false,
            min_rem: 0,
            ptrs: [std::ptr::null(); 16],
            ends: [std::ptr::null(); 16],
            slab,
        };
        if n_segs > 0 {
            dec.load_next_seg(tbl10)?;
        }
        Ok(dec)
    }

    fn verify_cur_seg_done(&self) -> Result<(), String> {
        if !self.has_seg {
            return Ok(());
        }
        if self.seg_rem != 0 {
            return Err("corrupt oodle pos segment".into());
        }
        let lanes = self.k.max(1);
        for lane in 0..lanes {
            if self.ptrs[lane] != self.ends[lane] {
                return Err("corrupt oodle pos lane tail".into());
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn refresh_min_rem(&mut self) -> usize {
        let mut m = usize::MAX;
        for lane in 0..self.k {
            let rem = (self.ends[lane] as usize) - (self.ptrs[lane] as usize);
            if rem < m {
                m = rem;
            }
        }
        self.min_rem = m;
        m
    }

    #[cold]
    #[inline(never)]
    fn load_next_seg(&mut self, tbl10: &mut [u32; SCALE_10 as usize]) -> Result<(), String> {
        self.verify_cur_seg_done()?;
        let e = || "corrupt oodle pos segment header".to_string();
        if self.segs_left == 0 {
            return Err(e());
        }
        self.segs_left -= 1;
        let seg_len = read_varint(&mut self.r).map_err(|_| e())? as usize;
        if seg_len > (16 << 20) {
            return Err(e());
        }
        let (&mode, rest) = self.r.split_first().ok_or_else(e)?;
        self.r = rest;
        self.seg_rem = seg_len;
        self.has_seg = true;

        match mode {
            SEG_RAW => {
                if self.r.len() < seg_len {
                    return Err(e());
                }
                let p = self.r.as_ptr();
                self.r = &self.r[seg_len..];
                self.k = 0;
                self.k_shift = 0;
                self.ptrs[0] = p;
                self.ends[0] = unsafe { p.add(seg_len) };
                self.min_rem = seg_len;
                Ok(())
            }
            SEG_O0 => {
                let need = seg_len + 64;
                if self.slab.len() < need {
                    self.slab.resize(need, 0);
                }
                let (p, end) = decode_lane_10_into_slab(&mut self.r, &mut self.slab[..seg_len], tbl10)?;
                self.k = 1;
                self.k_shift = 0;
                self.ptrs[0] = p;
                self.ends[0] = end;
                self.min_rem = seg_len;
                Ok(())
            }
            SEG_POS4 | SEG_POS8 | SEG_POS16 => {
                let (k, shift) = match mode {
                    SEG_POS4 => (4usize, 2u32),
                    SEG_POS8 => (8usize, 3u32),
                    SEG_POS16 => (16usize, 4u32),
                    _ => unreachable!(),
                };
                // High-water initialized slab with `+MAX_KRAKEN_OUT` guard tail: never shrinks, so
                // zeroed once per worker thread and EVERY lane read up to `lit_usz` stays in-bounds!
                let need = seg_len + 4096 + MAX_KRAKEN_OUT;
                if self.slab.len() < need {
                    self.slab.resize(need, 0);
                }
                let mut sum_len = 0usize;
                let mut used = 0usize;
                let mut min_rem = usize::MAX;
                for lane in 0..k {
                    let llen = read_varint(&mut self.r).map_err(|_| e())? as usize;
                    sum_len = sum_len.checked_add(llen).ok_or_else(e)?;
                    if sum_len > seg_len {
                        return Err(e());
                    }
                    // Stagger consecutive lanes by +192 bytes (3 cache lines) to kill 8-way L1d set conflicts!
                    let base_off = (used + 192) & !63;
                    let (p, end) =
                        decode_lane_10_into_slab(&mut self.r, &mut self.slab[base_off..base_off + llen], tbl10)?;
                    self.ptrs[lane] = p;
                    self.ends[lane] = end;
                    used = base_off + llen;
                    if llen < min_rem {
                        min_rem = llen;
                    }
                }
                if sum_len != seg_len {
                    return Err(e());
                }
                self.k = k;
                self.k_shift = shift;
                self.min_rem = min_rem;
                Ok(())
            }
            _ => Err(e()),
        }
    }

    fn finish(&self) -> Result<(), String> {
        self.verify_cur_seg_done()?;
        if self.segs_left != 0 || !self.r.is_empty() {
            return Err("corrupt oodle pos stream tail".into());
        }
        Ok(())
    }
}

/// Fast per-block float transform mode selection for Kraken `0x43` blocks.
/// Returns `0` (raw), `1..=4` (FP32 align 0..3 + rotl32(1) + 4 planes), or `5..=6` (FP16 align 0..1 + rotl16(1) + 2 planes).
fn detect_k43_float_mode(raw: &[u8]) -> u8 {
    if raw.len() < 4096 {
        return 0;
    }
    let samp_len = raw.len().min(16384) & !3;
    let s = &raw[..samp_len];
    let mut f0 = [0u32; 256];
    let mut f4 = [[0u32; 256]; 4];
    for (i, ch) in s.chunks_exact(4).enumerate() {
        let _ = i;
        f4[0][ch[0] as usize] += 1;
        f4[1][ch[1] as usize] += 1;
        f4[2][ch[2] as usize] += 1;
        f4[3][ch[3] as usize] += 1;
    }
    for c in 0..256 {
        f0[c] = f4[0][c] + f4[1][c] + f4[2][c] + f4[3][c];
    }
    let (h0, _) = entropy_q12(&f0);
    if h0 == 0 {
        return 0;
    }
    let h_lanes: [u64; 4] = std::array::from_fn(|a| entropy_q12(&f4[a]).0);
    let sum4: u64 = h_lanes.iter().sum();

    // Also check stride 2 (FP16)
    let mut f2 = [[0u32; 256]; 2];
    for c in 0..256 {
        f2[0][c] = f4[0][c] + f4[2][c];
        f2[1][c] = f4[1][c] + f4[3][c];
    }
    let h2_0 = entropy_q12(&f2[0]).0;
    let h2_1 = entropy_q12(&f2[1]).0;
    let sum2 = h2_0 + h2_1;

    // Require at least 3% entropy reduction over order-0 to justify float split
    let thresh = h0 * 97 / 100;
    if sum4 < thresh && sum4 <= sum2 * 99 / 100 {
        // Pick lowest-entropy lane as exponent+sign byte (byte 3 of LE FP32 -> align = (min_lane + 1) % 4)
        let min_lane = (0..4).min_by_key(|&a| h_lanes[a]).unwrap();
        let align = (min_lane + 1) & 3;
        return 1 + align as u8;
    }
    if sum2 < thresh {
        let min_lane = if h2_0 < h2_1 { 0 } else { 1 };
        let align = (min_lane + 1) & 1;
        return 5 + align as u8;
    }
    0
}

// ---------------------------------------------------------------- Way 3 literal encoder & scratch

struct PosEncScratch {
    h16_pool: Vec<[[u32; 256]; 16]>,
    lanes16: [Vec<u8>; 16],
    lanes_alt: [Vec<u8>; 8],
    xf_buf: Vec<u8>,
    words: Vec<u16>,
    tmp: Vec<u8>,
}

impl PosEncScratch {
    fn new() -> Self {
        Self {
            h16_pool: Vec::new(),
            lanes16: Default::default(),
            lanes_alt: Default::default(),
            xf_buf: Vec::new(),
            words: Vec::new(),
            tmp: Vec::new(),
        }
    }
}

struct CompressScratch {
    meta: Vec<u8>,
    raw_stream: Vec<u8>,
    skel_stream: Vec<u8>,
    klz88_syms: Vec<u8>,
    klz88_pos: Vec<u8>,
    klz80_syms: Vec<u8>,
    klz80_pos: Vec<u8>,
    k43_raw: Vec<u8>,
    p4: [Vec<u8>; 4],
    p2: [Vec<u8>; 2],
    huff_buckets: [Vec<u8>; 4],
    dec_tmp: Vec<u8>,
    dec_lits: Vec<u8>,
    part_dec: Vec<u8>,
    lit_desc: Vec<u8>,
    skel_pos: SkelPosDec,
    pos_enc: PosEncScratch,
}

impl CompressScratch {
    fn new() -> Self {
        Self {
            meta: Vec::new(),
            raw_stream: Vec::new(),
            skel_stream: Vec::new(),
            klz88_syms: Vec::new(),
            klz88_pos: Vec::new(),
            klz80_syms: Vec::new(),
            klz80_pos: Vec::new(),
            k43_raw: Vec::new(),
            p4: Default::default(),
            p2: Default::default(),
            huff_buckets: Default::default(),
            dec_tmp: Vec::new(),
            dec_lits: Vec::new(),
            part_dec: Vec::new(),
            lit_desc: Vec::new(),
            skel_pos: SkelPosDec::new(),
            pos_enc: PosEncScratch::new(),
        }
    }

    fn clear_for_block(&mut self) {
        self.meta.clear();
        self.raw_stream.clear();
        self.skel_stream.clear();
        self.klz88_syms.clear();
        self.klz88_pos.clear();
        self.klz80_syms.clear();
        self.klz80_pos.clear();
        self.k43_raw.clear();
        for p in &mut self.p4 {
            p.clear();
        }
        for p in &mut self.p2 {
            p.clear();
        }
        for b in &mut self.huff_buckets {
            b.clear();
        }
    }
}

struct DecompressScratch {
    s0_tmp: Vec<u8>,
    s1_tmp: Vec<u8>,
    s2_tmp: Vec<u8>,
    k43_tmp: Vec<u8>,
    k43_planes: [Vec<u8>; 7],
    dec_lits: Vec<u8>,
    skel_pos: SkelPosDec,
    tbl10: Box<[u32; SCALE_10 as usize]>,
    slab88: Vec<u8>,
    slab80: Vec<u8>,
}

impl DecompressScratch {
    fn new() -> Self {
        Self {
            s0_tmp: Vec::new(),
            s1_tmp: Vec::new(),
            s2_tmp: Vec::new(),
            k43_tmp: Vec::new(),
            k43_planes: Default::default(),
            dec_lits: Vec::with_capacity(MAX_KRAKEN_OUT + 64),
            skel_pos: SkelPosDec::new(),
            tbl10: Box::new([0u32; SCALE_10 as usize]),
            slab88: Vec::new(),
            slab80: Vec::new(),
        }
    }
}

thread_local! {
    static COMP_SCRATCH: RefCell<CompressScratch> = RefCell::new(CompressScratch::new());
    static DEC_SCRATCH: RefCell<DecompressScratch> = RefCell::new(DecompressScratch::new());
}

#[inline(always)]
fn lane_o0_cost(hist: &[u32; 256]) -> u64 {
    let mut n = 0u64;
    for &c in hist {
        n += c as u64;
    }
    if n == 0 {
        return 2;
    }
    let raw_cost = n + 3;
    if n < 128 {
        return raw_cost;
    }
    let (h, nz) = entropy_q12(hist);
    let ovh = if nz <= 1 { 70 } else { 213 };
    let c0 = (h >> 15) + ovh;
    c0.min(raw_cost)
}

/// Evaluates `{RAW, O0, POS4, POS8, POS16}` directly from a `16 x 256` position histogram
/// with per-lane RAW fallback, returning `(best_mode, est_bytes)`.
fn pick_best_pos_mode(h16: &[[u32; 256]; 16], n: usize) -> (u8, u64) {
    if n < 256 {
        return (SEG_RAW, n as u64);
    }
    let mut best_mode = SEG_RAW;
    let mut best_cost = n as u64 + 1;

    // POS16
    let mut cost_p16 = 2u64;
    for r in 0..16 {
        cost_p16 += lane_o0_cost(&h16[r]);
    }
    if cost_p16 < best_cost {
        best_cost = cost_p16;
        best_mode = SEG_POS16;
    }

    // POS8
    let mut h8 = [[0u32; 256]; 8];
    let mut cost_p8 = 2u64;
    for r in 0..8 {
        for c in 0..256 {
            h8[r][c] = h16[r][c] + h16[r + 8][c];
        }
        cost_p8 += lane_o0_cost(&h8[r]);
    }
    if cost_p8 < best_cost {
        best_cost = cost_p8;
        best_mode = SEG_POS8;
    }

    // POS4
    let mut h4 = [[0u32; 256]; 4];
    let mut cost_p4 = 2u64;
    for r in 0..4 {
        for c in 0..256 {
            h4[r][c] = h8[r][c] + h8[r + 4][c];
        }
        cost_p4 += lane_o0_cost(&h4[r]);
    }
    if cost_p4 < best_cost {
        best_cost = cost_p4;
        best_mode = SEG_POS4;
    }

    // O0
    let mut h1 = [0u32; 256];
    for c in 0..256 {
        h1[c] = h4[0][c] + h4[1][c] + h4[2][c] + h4[3][c];
    }
    let cost_o0 = lane_o0_cost(&h1);
    if cost_o0 < best_cost {
        best_cost = cost_o0;
        best_mode = SEG_O0;
    }

    (best_mode, best_cost)
}

/// AVX2 32-byte parallel delta/xor histogramming with 4-way unrolled tables (zero loop-carried
/// `prev` dependency, zero store-forwarding stalls!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hist_delta_xor_avx2(ln: &[u8], cnt_del: &mut [u32; 256], cnt_xor: &mut [u32; 256]) {
    use std::arch::x86_64::*;
    let mut td = [[0u32; 256]; 4];
    let mut tx = [[0u32; 256]; 4];
    let mut prev_v = _mm256_setzero_si256();
    let ptr = ln.as_ptr();
    let n = ln.len();
    let mut i = 0usize;
    let mut d32 = [0u64; 4];
    let mut x32 = [0u64; 4];
    unsafe {
        while i + 32 <= n {
            let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            // Shift `v` left by 1 byte across 128-bit lanes, bringing previous vector's byte 31 into byte 0!
            let carry = _mm256_permute2x128_si256::<0x21>(prev_v, v);
            let shifted = _mm256_alignr_epi8::<15>(v, carry);
            prev_v = v;
            let vd = _mm256_sub_epi8(v, shifted);
            let vx = _mm256_xor_si256(v, shifted);
            _mm256_storeu_si256(d32.as_mut_ptr() as *mut __m256i, vd);
            _mm256_storeu_si256(x32.as_mut_ptr() as *mut __m256i, vx);
            for k in 0..4 {
                let dw = d32[k].to_le();
                let xw = x32[k].to_le();
                *td[0].get_unchecked_mut((dw & 0xff) as usize) += 1;
                *td[1].get_unchecked_mut(((dw >> 8) & 0xff) as usize) += 1;
                *td[2].get_unchecked_mut(((dw >> 16) & 0xff) as usize) += 1;
                *td[3].get_unchecked_mut(((dw >> 24) & 0xff) as usize) += 1;
                *td[0].get_unchecked_mut(((dw >> 32) & 0xff) as usize) += 1;
                *td[1].get_unchecked_mut(((dw >> 40) & 0xff) as usize) += 1;
                *td[2].get_unchecked_mut(((dw >> 48) & 0xff) as usize) += 1;
                *td[3].get_unchecked_mut((dw >> 56) as usize) += 1;

                *tx[0].get_unchecked_mut((xw & 0xff) as usize) += 1;
                *tx[1].get_unchecked_mut(((xw >> 8) & 0xff) as usize) += 1;
                *tx[2].get_unchecked_mut(((xw >> 16) & 0xff) as usize) += 1;
                *tx[3].get_unchecked_mut(((xw >> 24) & 0xff) as usize) += 1;
                *tx[0].get_unchecked_mut(((xw >> 32) & 0xff) as usize) += 1;
                *tx[1].get_unchecked_mut(((xw >> 40) & 0xff) as usize) += 1;
                *tx[2].get_unchecked_mut(((xw >> 48) & 0xff) as usize) += 1;
                *tx[3].get_unchecked_mut((xw >> 56) as usize) += 1;
            }
            i += 32;
        }
    }
    let mut prev = if i > 0 { ln[i - 1] } else { 0 };
    while i < n {
        let b = ln[i];
        td[0][b.wrapping_sub(prev) as usize] += 1;
        tx[0][(b ^ prev) as usize] += 1;
        prev = b;
        i += 1;
    }
    for s in 0..256 {
        cnt_del[s] = td[0][s] + td[1][s] + td[2][s] + td[3][s];
        cnt_xor[s] = tx[0][s] + tx[1][s] + tx[2][s] + tx[3][s];
    }
}

/// AVX2 32-byte parallel forward delta (`IS_XOR == false`) or xor (`IS_XOR == true`) transform.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transform_lane_avx2<const IS_XOR: bool>(ln: &[u8], dst: *mut u8) {
    use std::arch::x86_64::*;
    let mut prev_v = _mm256_setzero_si256();
    let ptr = ln.as_ptr();
    let n = ln.len();
    let mut i = 0usize;
    unsafe {
        while i + 32 <= n {
            let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let carry = _mm256_permute2x128_si256::<0x21>(prev_v, v);
            let shifted = _mm256_alignr_epi8::<15>(v, carry);
            prev_v = v;
            let r = if IS_XOR { _mm256_xor_si256(v, shifted) } else { _mm256_sub_epi8(v, shifted) };
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, r);
            i += 32;
        }
        let mut prev = if i > 0 { *ptr.add(i - 1) } else { 0 };
        while i < n {
            let b = *ptr.add(i);
            *dst.add(i) = if IS_XOR { b ^ prev } else { b.wrapping_sub(prev) };
            prev = b;
            i += 1;
        }
    }
}

/// Evaluates `{RAW, O0, DELTA, XOR}` for one flat lane, returning `(lane_mode, est_cost, winning_hist)`.
fn eval_lane_delta(ln: &[u8], h_o0: &[u32; 256]) -> (u8, u64, [u32; 256]) {
    let n = ln.len();
    if n == 0 {
        return (LANE_RAW, 1, [0u32; 256]);
    }
    let mut best_mode = LANE_RAW;
    let mut best_cost = n as u64 + 3;
    let mut best_hist = [0u32; 256];
    if n < 128 {
        return (best_mode, best_cost, best_hist);
    }
    let (h0, nz0) = entropy_q12(h_o0);
    let c0 = (h0 >> 15) + if nz0 <= 1 { 70 } else { 213 };
    if c0 < best_cost {
        best_cost = c0;
        best_mode = LANE_O0;
        best_hist = *h_o0;
    }
    if n >= 256 && nz0 > 2 {
        let mut cnt_del = [0u32; 256];
        let mut cnt_xor = [0u32; 256];
        #[cfg(target_arch = "x86_64")]
        let done_simd = if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { hist_delta_xor_avx2(ln, &mut cnt_del, &mut cnt_xor) };
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done_simd = false;
        if !done_simd {
            let mut prev = 0u8;
            for &b in ln {
                cnt_del[b.wrapping_sub(prev) as usize] += 1;
                cnt_xor[(b ^ prev) as usize] += 1;
                prev = b;
            }
        }
        let (hd, nzd) = entropy_q12(&cnt_del);
        let cd = (hd >> 15) + if nzd <= 1 { 70 } else { 213 };
        if cd < best_cost {
            best_cost = cd;
            best_mode = LANE_DELTA;
            best_hist = cnt_del;
        }
        let (hx, nzx) = entropy_q12(&cnt_xor);
        let cx = (hx >> 15) + if nzx <= 1 { 70 } else { 213 };
        if cx < best_cost {
            best_cost = cx;
            best_mode = LANE_XOR;
            best_hist = cnt_xor;
        }
    }
    (best_mode, best_cost, best_hist)
}

/// Pre-sized 4-way unrolled raw-pointer lane splitter (zero per-byte `.push()` capacity checks!).
fn split_lanes_fast<const K: usize>(
    syms: &[u8],
    pos16: &[u8],
    lens: &[usize; K],
    dst: &mut [Vec<u8>],
) {
    let mut wptrs = [std::ptr::null_mut::<u8>(); K];
    for r in 0..K {
        dst[r].clear();
        dst[r].reserve(lens[r]);
        wptrs[r] = dst[r].as_mut_ptr();
    }
    let mask = K - 1;
    let sp = syms.as_ptr();
    let pp = pos16.as_ptr();
    let n = syms.len();
    unsafe {
        let mut i = 0usize;
        while i + 4 <= n {
            let sv = (sp.add(i) as *const u32).read_unaligned().to_le();
            let pv = (pp.add(i) as *const u32).read_unaligned().to_le();
            let l0 = (pv as usize) & mask;
            let wp0 = *wptrs.get_unchecked(l0);
            *wp0 = sv as u8;
            *wptrs.get_unchecked_mut(l0) = wp0.add(1);

            let l1 = ((pv >> 8) as usize) & mask;
            let wp1 = *wptrs.get_unchecked(l1);
            *wp1 = (sv >> 8) as u8;
            *wptrs.get_unchecked_mut(l1) = wp1.add(1);

            let l2 = ((pv >> 16) as usize) & mask;
            let wp2 = *wptrs.get_unchecked(l2);
            *wp2 = (sv >> 16) as u8;
            *wptrs.get_unchecked_mut(l2) = wp2.add(1);

            let l3 = ((pv >> 24) as usize) & mask;
            let wp3 = *wptrs.get_unchecked(l3);
            *wp3 = (sv >> 24) as u8;
            *wptrs.get_unchecked_mut(l3) = wp3.add(1);

            i += 4;
        }
        while i < n {
            let lane = (*pp.add(i) as usize) & mask;
            let wp = *wptrs.get_unchecked(lane);
            *wp = *sp.add(i);
            *wptrs.get_unchecked_mut(lane) = wp.add(1);
            i += 1;
        }
        for r in 0..K {
            dst[r].set_len(lens[r]);
        }
    }
}

/// Encodes one flat lane using `{RAW, O0, DELTA, XOR}` + 10-bit 16-state AVX2 rANS.
fn encode_lane_10(
    ln: &[u8],
    mode: u8,
    hist: &[u32; 256],
    xf_buf: &mut Vec<u8>,
    words: &mut Vec<u16>,
    out: &mut Vec<u8>,
) {
    if ln.is_empty() {
        return;
    }
    if mode == LANE_RAW || ln.len() < 128 {
        out.push(LANE_RAW);
        out.extend_from_slice(ln);
        return;
    }
    let start = out.len();
    out.push(mode);
    let norm = normalize_pb::<10>(hist);
    write_table_pb::<10>(out, &norm);
    let src: &[u8] = if mode == LANE_DELTA || mode == LANE_XOR {
        xf_buf.clear();
        xf_buf.reserve(ln.len());
        let dp = xf_buf.as_mut_ptr();
        unsafe {
            #[cfg(target_arch = "x86_64")]
            let done_avx2 = if ln.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
                if mode == LANE_DELTA {
                    transform_lane_avx2::<false>(ln, dp);
                } else {
                    transform_lane_avx2::<true>(ln, dp);
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done_avx2 = false;
            if !done_avx2 {
                let mut prev = 0u8;
                if mode == LANE_DELTA {
                    for (i, &b) in ln.iter().enumerate() {
                        *dp.add(i) = b.wrapping_sub(prev);
                        prev = b;
                    }
                } else {
                    for (i, &b) in ln.iter().enumerate() {
                        *dp.add(i) = b ^ prev;
                        prev = b;
                    }
                }
            }
            xf_buf.set_len(ln.len());
        }
        xf_buf
    } else {
        ln
    };
    rans16_encode_o0_pb::<10>(src, &norm, words, out);
    if out.len() - start >= ln.len() + 1 {
        out.truncate(start);
        out.push(LANE_RAW);
        out.extend_from_slice(ln);
    }
}

/// Encodes one Kraken LZ literal stream (`0x88` or `0x80`) using greedy-merged adaptive
/// multi-segment per-lane `{RAW, O0, POS4, POS8, POS16}` with per-lane `{RAW, O0, DELTA}`
/// 10-bit 8-state rANS, prefixed with byte length!
fn encode_pos_stream(syms: &[u8], pos16: &[u8], pe: &mut PosEncScratch, out: &mut Vec<u8>) {
    let n = syms.len();
    if n == 0 {
        write_varint(out, 1);
        out.push(0); // n_segs = 0
        return;
    }

    const CHUNK: usize = 131_072;
    struct Seg {
        start: usize,
        end: usize,
        mode: u8,
        cost: u64,
        h_idx: usize,
    }

    pe.h16_pool.clear();
    let mut segs: Vec<Seg> = Vec::with_capacity(16);
    let mut cur = 0usize;
    let sp = syms.as_ptr();
    let pp = pos16.as_ptr();
    while cur < n {
        let mut end = (cur + CHUNK).min(n);
        if n - end < CHUNK / 2 {
            end = n;
        }
        let mut h16 = [[0u32; 256]; 16];
        unsafe {
            let mut i = cur;
            while i + 4 <= end {
                let sv = (sp.add(i) as *const u32).read_unaligned().to_le();
                let pv = (pp.add(i) as *const u32).read_unaligned().to_le();
                *h16.get_unchecked_mut((pv & 15) as usize).get_unchecked_mut((sv & 0xff) as usize) += 1;
                *h16.get_unchecked_mut(((pv >> 8) & 15) as usize).get_unchecked_mut(((sv >> 8) & 0xff) as usize) += 1;
                *h16.get_unchecked_mut(((pv >> 16) & 15) as usize).get_unchecked_mut(((sv >> 16) & 0xff) as usize) += 1;
                *h16.get_unchecked_mut(((pv >> 24) & 15) as usize).get_unchecked_mut((sv >> 24) as usize) += 1;
                i += 4;
            }
            while i < end {
                let lane = (*pp.add(i) as usize) & 15;
                let s = *sp.add(i) as usize;
                *h16.get_unchecked_mut(lane).get_unchecked_mut(s) += 1;
                i += 1;
            }
        }
        let (mode, cost) = pick_best_pos_mode(&h16, end - cur);
        if let Some(prev) = segs.last_mut() {
            let ph = &pe.h16_pool[prev.h_idx];
            let mut comb = [[0u32; 256]; 16];
            for r in 0..16 {
                for c in 0..256 {
                    comb[r][c] = ph[r][c] + h16[r][c];
                }
            }
            let comb_n = end - prev.start;
            if comb_n <= 524_288 {
                let (comb_mode, comb_cost) = pick_best_pos_mode(&comb, comb_n);
                if comb_cost <= prev.cost + cost + 128 {
                    prev.end = end;
                    prev.mode = comb_mode;
                    prev.cost = comb_cost;
                    pe.h16_pool[prev.h_idx] = comb;
                    cur = end;
                    continue;
                }
            }
        }
        let h_idx = pe.h16_pool.len();
        pe.h16_pool.push(h16);
        segs.push(Seg { start: cur, end, mode, cost, h_idx });
        cur = end;
    }

    pe.tmp.clear();
    if pe.tmp.capacity() < n + 4096 {
        pe.tmp.reserve(n + 4096 - pe.tmp.capacity());
    }
    write_varint(&mut pe.tmp, segs.len() as u64);
    for seg in &segs {
        let seg_syms = &syms[seg.start..seg.end];
        let seg_pos = &pos16[seg.start..seg.end];
        let slen = seg_syms.len();
        write_varint(&mut pe.tmp, slen as u64);
        let seg_body_start = pe.tmp.len();
        if slen < 128 {
            pe.tmp.push(SEG_RAW);
            pe.tmp.extend_from_slice(seg_syms);
            continue;
        }
        let h16 = &pe.h16_pool[seg.h_idx];
        let mut lens16 = [0usize; 16];
        for r in 0..16 {
            let mut s = 0usize;
            for &c in &h16[r] {
                s += c as usize;
            }
            lens16[r] = s;
        }
        let raw_seg_cost = slen as u64 + 1;

        // Candidate A: k = 16 with per-lane {RAW, O0, DELTA} (skip redundant k=16 split on pure O0/POS4!)
        let mut best_k = 0usize;
        let mut best_cost = raw_seg_cost;
        let mut modes16 = [LANE_RAW; 16];
        let mut hists16 = [[0u32; 256]; 16];
        if slen >= 4096 && (seg.mode == SEG_POS16 || seg.mode == SEG_POS8) {
            split_lanes_fast::<16>(seg_syms, seg_pos, &lens16, &mut pe.lanes16);
            let mut cost16 = 2u64;
            for r in 0..16 {
                let (m, c, h) = eval_lane_delta(&pe.lanes16[r], &h16[r]);
                modes16[r] = m;
                hists16[r] = h;
                cost16 += c;
            }
            if cost16 < best_cost {
                best_cost = cost16;
                best_k = 16;
            }
        }

        // Candidate B: histogram winner `seg.mode` (if k in {1, 4, 8}) with per-lane {RAW, O0, DELTA}
        let alt_k = match seg.mode {
            SEG_O0 => 1usize,
            SEG_POS4 => 4usize,
            SEG_POS8 => 8usize,
            _ => 0usize,
        };
        let mut modes_alt = [LANE_RAW; 8];
        let mut hists_alt = [[0u32; 256]; 8];
        if alt_k == 1 {
            let mut h1 = [0u32; 256];
            for r in 0..16 {
                for c in 0..256 {
                    h1[c] += h16[r][c];
                }
            }
            let (m, c, h) = eval_lane_delta(seg_syms, &h1);
            modes_alt[0] = m;
            hists_alt[0] = h;
            if c < best_cost {
                best_k = 1;
            }
        } else if alt_k == 4 || alt_k == 8 {
            let mask = alt_k - 1;
            let mut folded = [[0u32; 256]; 8];
            for r in 0..16 {
                let dst = r & mask;
                for c in 0..256 {
                    folded[dst][c] += h16[r][c];
                }
            }
            if alt_k == 4 {
                let mut l4 = [0usize; 4];
                for r in 0..16 {
                    l4[r & 3] += lens16[r];
                }
                split_lanes_fast::<4>(seg_syms, seg_pos, &l4, &mut pe.lanes_alt[..4]);
            } else {
                let mut l8 = [0usize; 8];
                for r in 0..16 {
                    l8[r & 7] += lens16[r];
                }
                split_lanes_fast::<8>(seg_syms, seg_pos, &l8, &mut pe.lanes_alt);
            }
            let mut cost_alt = 2u64;
            for r in 0..alt_k {
                let (m, c, h) = eval_lane_delta(&pe.lanes_alt[r], &folded[r]);
                modes_alt[r] = m;
                hists_alt[r] = h;
                cost_alt += c;
            }
            if cost_alt < best_cost {
                best_k = alt_k;
            }
        }

        match best_k {
            0 => {
                pe.tmp.push(SEG_RAW);
                pe.tmp.extend_from_slice(seg_syms);
            }
            1 => {
                pe.tmp.push(SEG_O0);
                encode_lane_10(seg_syms, modes_alt[0], &hists_alt[0], &mut pe.xf_buf, &mut pe.words, &mut pe.tmp);
            }
            4 | 8 => {
                pe.tmp.push(if best_k == 4 { SEG_POS4 } else { SEG_POS8 });
                for r in 0..best_k {
                    let ln = &pe.lanes_alt[r];
                    write_varint(&mut pe.tmp, ln.len() as u64);
                    encode_lane_10(ln, modes_alt[r], &hists_alt[r], &mut pe.xf_buf, &mut pe.words, &mut pe.tmp);
                }
            }
            16 => {
                pe.tmp.push(SEG_POS16);
                for r in 0..16 {
                    let ln = &pe.lanes16[r];
                    write_varint(&mut pe.tmp, ln.len() as u64);
                    encode_lane_10(ln, modes16[r], &hists16[r], &mut pe.xf_buf, &mut pe.words, &mut pe.tmp);
                }
            }
            _ => unreachable!(),
        }

        if pe.tmp.len() - seg_body_start >= slen + 1 {
            pe.tmp.truncate(seg_body_start);
            pe.tmp.push(SEG_RAW);
            pe.tmp.extend_from_slice(seg_syms);
        }
    }

    write_varint(out, pe.tmp.len() as u64);
    out.extend_from_slice(&pe.tmp);
}

// ---------------------------------------------------------------- block compressor

/// Helper: compress sub-buffer with `lz::compress` only if sample entropy <= `max_ent` and smaller.
fn write_maybe_lz_thresh(dst: &mut Vec<u8>, src: &[u8], max_ent: u32) {
    write_varint(dst, src.len() as u64);
    if src.is_empty() {
        return;
    }
    let sample = &src[..src.len().min(64 << 10)];
    if max_ent > 0 && src.len() >= 128 && entropy_milli(sample) <= max_ent {
        let z = crate::lz::compress(src);
        if z.len() < src.len() {
            dst.push(1);
            write_varint(dst, z.len() as u64);
            dst.extend_from_slice(&z);
            return;
        }
    }
    dst.push(0);
    dst.extend_from_slice(src);
}

/// Zero-copy when stored raw (`flag == 0`), LZ-decompresses only when `flag == 1`.
fn read_maybe_lz<'a>(r: &mut &'a [u8]) -> Result<Cow<'a, [u8]>, String> {
    let e = || "corrupt oodle sub-stream".to_string();
    let raw_len = read_varint(r).map_err(|_| e())? as usize;
    if raw_len == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    if raw_len > (16 << 20) {
        return Err(e());
    }
    let (&flag, rest) = r.split_first().ok_or_else(e)?;
    *r = rest;
    match flag {
        0 => {
            if r.len() < raw_len {
                return Err(e());
            }
            let s = &r[..raw_len];
            *r = &r[raw_len..];
            Ok(Cow::Borrowed(s))
        }
        1 => {
            let clen = read_varint(r).map_err(|_| e())? as usize;
            if r.len() < clen {
                return Err(e());
            }
            let v = crate::lz::decompress(&r[..clen], raw_len)?;
            *r = &r[clen..];
            Ok(Cow::Owned(v))
        }
        _ => Err(e()),
    }
}

/// Attempts to parse and decode a single `t in {2, 4}` New Huffman substream with exact canonical
/// trailing-zero verification (`dec_huff_*_exact` mathematically guarantees bit-exact re-encoding!).
/// Supports both 5-byte long headers (`b0 < 0x80`) and 3-byte short headers (`b0 >= 0x80`).
pub(crate) fn try_unpack_huff_sub<'a>(
    buf: &'a [u8],
    pos: usize,
    limit: usize,
    lut: &mut [u16; 2048],
    dec_out: &mut Vec<u8>,
) -> Option<(&'a [u8], &'a [u8], usize)> {
    let h = parse_sub_hdr(buf, pos)?;
    if h.end > limit || !matches!(h.t, 2 | 4) || h.csz < 8 || h.usz > MAX_KRAKEN_OUT {
        return None;
    }
    let pay = &buf[h.dp..h.end];
    if (pay[0] & 0x80) == 0 {
        return None;
    }
    let (cls, tlen) = decode_huff_new(pay).ok()?;
    if tlen >= pay.len() {
        return None;
    }
    build_huff_dec_lut(&cls, lut);
    dec_out.clear();
    dec_out.reserve(h.usz);
    let orig_huff = &pay[tlen..];
    unsafe {
        if h.t == 2 {
            dec_huff_3_ptr::<true>(orig_huff, lut, dec_out.as_mut_ptr(), h.usz).ok()?;
        } else {
            dec_huff_6_ptr::<true>(orig_huff, lut, dec_out.as_mut_ptr(), h.usz).ok()?;
        }
        dec_out.set_len(h.usz);
    }
    Some((&buf[pos..h.dp], &pay[..tlen], h.end))
}

/// Attempts to compress `data` using the Oodle Kraken/Mermaid transcoder.
/// Returns `OodleOutcome::Compressed` when at least one Oodle block was transformed and shrunk
/// enough to beat raw storage, `OodleOutcome::Incompressible` when predominantly Oodle ciphertext
/// did not compress further (so the caller can skip full LZ), or `OodleOutcome::NotOodle`.
pub fn compress(data: &[u8]) -> OodleOutcome {
    let n = data.len();
    if n < 512 {
        return OodleOutcome::NotOodle;
    }

    COMP_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let sc = &mut *sc_guard;
        sc.clear_for_block();
        let mut lut = [0u16; 2048];
        let mut n_spans = 0u64;
        let mut n_transformed = 0usize;
        let mut n_valid_oodle = 0usize;
        let mut raw_pending_start = 0usize;

        let flush_raw = |from: usize, to: usize, meta: &mut Vec<u8>, raw_stream: &mut Vec<u8>, n_spans: &mut u64| {
            if to > from {
                meta.push(TAG_RAW);
                write_varint(meta, (to - from) as u64);
                raw_stream.extend_from_slice(&data[from..to]);
                *n_spans += 1;
            }
        };

        let mut p = 0usize;
        while p + 8 <= n {
            if data[p] == 0x8c && data[p + 1] == 0x06 {
                if let Some(blk_end) = valid_kraken_frame(data, p) {
                    let qhdr_bytes = [data[p + 2], data[p + 3], data[p + 4]];
                    let qhdr =
                        ((qhdr_bytes[0] as usize) << 16) | ((qhdr_bytes[1] as usize) << 8) | qhdr_bytes[2] as usize;
                    if qhdr == 0x07_FFFF {
                        p += 1;
                        continue;
                    }
                    let b5 = data[p + 5];
                    // --- Case 1: Kraken 0x40..=0x43 whole-block 6-stream Huffman ---
                    if matches!(b5, 0x40..=0x43) {
                        if let Some((sh, tbl, sub_end)) =
                            try_unpack_huff_sub(data, p + 5, blk_end, &mut lut, &mut sc.dec_tmp)
                        {
                            if sub_end == blk_end {
                                let fmode = detect_k43_float_mode(&sc.dec_tmp);
                                if fmode == 0 {
                                    n_valid_oodle += 1;
                                    p = blk_end;
                                    continue;
                                }
                                flush_raw(raw_pending_start, p, &mut sc.meta, &mut sc.raw_stream, &mut n_spans);
                                sc.meta.push(TAG_K43);
                                sc.meta.extend_from_slice(&qhdr_bytes);
                                sc.meta.extend_from_slice(sh);
                                write_varint(&mut sc.meta, tbl.len() as u64);
                                sc.meta.extend_from_slice(tbl);
                                sc.meta.push(fmode);
                                match fmode {
                                    0 => sc.k43_raw.extend_from_slice(&sc.dec_tmp),
                                    1..=4 => {
                                        let align = (fmode - 1) as usize;
                                        sc.meta.extend_from_slice(&sc.dec_tmp[..align]);
                                        let body = &sc.dec_tmp[align..];
                                        let n4 = body.len() / 4;
                                        let tail = &body[n4 * 4..];
                                        sc.meta.push(tail.len() as u8);
                                        sc.meta.extend_from_slice(tail);
                                        for ch in body[..n4 * 4].chunks_exact(4) {
                                            let b = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])
                                                .rotate_left(1)
                                                .to_le_bytes();
                                            sc.p4[0].push(b[0]);
                                            sc.p4[1].push(b[1]);
                                            sc.p4[2].push(b[2]);
                                            sc.p4[3].push(b[3]);
                                        }
                                    }
                                    5..=6 => {
                                        let align = (fmode - 5) as usize;
                                        sc.meta.extend_from_slice(&sc.dec_tmp[..align]);
                                        let body = &sc.dec_tmp[align..];
                                        let n2 = body.len() / 2;
                                        let tail = &body[n2 * 2..];
                                        sc.meta.push(tail.len() as u8);
                                        sc.meta.extend_from_slice(tail);
                                        for ch in body[..n2 * 2].chunks_exact(2) {
                                            let b = u16::from_le_bytes([ch[0], ch[1]]).rotate_left(1).to_le_bytes();
                                            sc.p2[0].push(b[0]);
                                            sc.p2[1].push(b[1]);
                                        }
                                    }
                                    _ => unreachable!(),
                                }
                                n_spans += 1;
                                n_transformed += 1;
                                p = blk_end;
                                raw_pending_start = p;
                                continue;
                            }
                        }
                    }
                    // --- Case 2: Kraken LZ (0x88 / 0x80) ---
                    else if (b5 == 0x80 || b5 == 0x88) && blk_end - p >= 24 {
                        match try_process_klz(&data[p..blk_end], &mut lut, sc) {
                            KlzResult::Processed(skel_slice) => {
                                flush_raw(raw_pending_start, p, &mut sc.meta, &mut sc.raw_stream, &mut n_spans);
                                sc.meta.push(TAG_KLZ);
                                sc.meta.extend_from_slice(&qhdr_bytes);
                                sc.meta.push(b5);
                                sc.meta.extend_from_slice(&data[p + 8..p + 16]); // init8
                                sc.meta.extend_from_slice(&sc.lit_desc);
                                write_varint(&mut sc.meta, skel_slice.len() as u64);
                                write_varint(&mut sc.meta, sc.skel_pos.v255_vals.len() as u64);
                                for &v in &sc.skel_pos.v255_vals {
                                    write_varint(&mut sc.meta, v as u64);
                                }
                                sc.skel_stream.extend_from_slice(skel_slice);
                                n_spans += 1;
                                n_transformed += 1;
                                p = blk_end;
                                raw_pending_start = p;
                                continue;
                            }
                            KlzResult::SkipValid => {
                                n_valid_oodle += 1;
                                p = blk_end;
                                continue;
                            }
                            KlzResult::Invalid => {}
                        }
                    }
                    // --- Case 3: Kraken 0x50..=0x53 Multi-Array ---
                    else if matches!(b5, 0x50..=0x53) {
                        if let Some(sh) = parse_sub_hdr(data, p + 5) {
                            if sh.end == blk_end && sh.csz >= 3 {
                                let cnt = data[sh.dp] as usize;
                                if (1..=63).contains(&cnt) {
                                    let mut sp = sh.dp + 1;
                                    let mut sub_spans: Vec<(usize, usize, Option<(&[u8], usize, usize)>)> = Vec::new();
                                    let mut parts_dec: Vec<Vec<u8>> = Vec::new();
                                    let mut unpacked_any = false;
                                    let mut ok53 = true;
                                    for _ in 0..cnt {
                                        let Some(ih) = parse_sub_hdr(data, sp) else {
                                            ok53 = false;
                                            break;
                                        };
                                        if ih.end > blk_end {
                                            ok53 = false;
                                            break;
                                        }
                                        if matches!(ih.t, 2 | 4) {
                                            if let Some((ish, itbl, iend)) =
                                                try_unpack_huff_sub(data, sp, blk_end, &mut lut, &mut sc.dec_tmp)
                                            {
                                                sub_spans.push((sp, iend, Some((ish, ih.dp, itbl.len()))));
                                                parts_dec.push(sc.dec_tmp.clone());
                                                unpacked_any = true;
                                                sp = iend;
                                                continue;
                                            }
                                        }
                                        sub_spans.push((sp, ih.end, None));
                                        sp = ih.end;
                                    }
                                    if ok53 && sp == blk_end && unpacked_any {
                                        let mut di = 0usize;
                                        for (s0, s1, hinfo) in sub_spans {
                                            if let Some((ish, tbl_off, tlen)) = hinfo {
                                                flush_raw(
                                                    raw_pending_start,
                                                    s0,
                                                    &mut sc.meta,
                                                    &mut sc.raw_stream,
                                                    &mut n_spans,
                                                );
                                                sc.meta.push(TAG_HUFF_SUB);
                                                sc.meta.extend_from_slice(ish);
                                                write_varint(&mut sc.meta, tlen as u64);
                                                sc.meta.extend_from_slice(&data[tbl_off..tbl_off + tlen]);
                                                sc.meta.push(3);
                                                sc.huff_buckets[3].extend_from_slice(&parts_dec[di]);
                                                di += 1;
                                                n_spans += 1;
                                                n_transformed += 1;
                                                raw_pending_start = s1;
                                            }
                                        }
                                        p = blk_end;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (data[p] == 0x8c || data[p] == 0x0c) && data[p + 1] == 0x0a {
                // --- Case 4: Oodle Mermaid (Vulkan shaders) ---
                if let Some(blk_end) = valid_mermaid_frame(data, p) {
                    let is_key = (data[p] & 0x80) != 0;
                    let prev_transformed = n_transformed;
                    let q = &data[p + 5..blk_end];
                    let mut qp = 0usize;
                    let mut sq_idx = 0usize;
                    while qp + 3 <= q.len() && (q[qp] == 0x80 || q[qp] == 0x88) {
                        let sqlen = u16::from_be_bytes([q[qp + 1], q[qp + 2]]) as usize;
                        let sq_end = qp + 3 + sqlen;
                        if sq_end > q.len() {
                            break;
                        }
                        let hdr_len = if is_key && sq_idx == 0 && qp + 11 <= sq_end { 11 } else { 3 };
                        let mut sp = qp + hdr_len;
                        for bucket in 0..2u8 {
                            if sp + 3 > sq_end {
                                break;
                            }
                            let Some(h) = parse_sub_hdr(q, sp) else { break };
                            if h.end > sq_end {
                                break;
                            }
                            let (abs_try, lim_try) = if matches!(h.t, 2 | 4) {
                                (p + 5 + sp, p + 5 + sq_end)
                            } else if h.t == 3 && h.csz > 5 {
                                (p + 5 + h.dp, p + 5 + h.end)
                            } else {
                                sp = h.end;
                                continue;
                            };
                            if let Some((ish, itbl, iend)) =
                                try_unpack_huff_sub(data, abs_try, lim_try, &mut lut, &mut sc.dec_tmp)
                            {
                                flush_raw(raw_pending_start, abs_try, &mut sc.meta, &mut sc.raw_stream, &mut n_spans);
                                sc.meta.push(TAG_HUFF_SUB);
                                sc.meta.extend_from_slice(ish);
                                write_varint(&mut sc.meta, itbl.len() as u64);
                                sc.meta.extend_from_slice(itbl);
                                sc.meta.push(bucket);
                                sc.huff_buckets[bucket as usize].extend_from_slice(&sc.dec_tmp);
                                n_spans += 1;
                                n_transformed += 1;
                                raw_pending_start = iend;
                            }
                            sp = h.end;
                        }
                        let off_pos = if sp + 2 <= sq_end && q[sp] == 0xFF && q[sp + 1] == 0xFF {
                            Some(sp + 2)
                        } else if sp + 4 <= sq_end && q[sp + 2] == 0xFF && q[sp + 3] == 0xFF {
                            Some(sp + 4)
                        } else {
                            None
                        };
                        if let Some(op) = off_pos {
                            let abs_op = p + 5 + op;
                            if let Some((ish, itbl, iend)) =
                                try_unpack_huff_sub(data, abs_op, p + 5 + sq_end, &mut lut, &mut sc.dec_tmp)
                            {
                                flush_raw(raw_pending_start, abs_op, &mut sc.meta, &mut sc.raw_stream, &mut n_spans);
                                sc.meta.push(TAG_HUFF_SUB);
                                sc.meta.extend_from_slice(ish);
                                write_varint(&mut sc.meta, itbl.len() as u64);
                                sc.meta.extend_from_slice(itbl);
                                sc.meta.push(2);
                                sc.huff_buckets[2].extend_from_slice(&sc.dec_tmp);
                                n_spans += 1;
                                n_transformed += 1;
                                raw_pending_start = iend;
                            }
                        }
                        qp = sq_end;
                        sq_idx += 1;
                    }
                    if n_transformed > prev_transformed {
                        p = blk_end;
                        continue;
                    }
                }
            }
            p += 1;
        }

        if n_transformed == 0 {
            return if n_valid_oodle > 0 {
                OodleOutcome::Incompressible
            } else {
                OodleOutcome::NotOodle
            };
        }
        flush_raw(raw_pending_start, n, &mut sc.meta, &mut sc.raw_stream, &mut n_spans);

        // Serialize final payload into a pooled buffer to avoid 4 MiB mmap/munmap churn!
        let mut out = crate::pool::take(n);
        out.push(WIRE_VER);
        write_varint(&mut out, n_spans);
        write_maybe_lz_thresh(&mut out, &sc.meta, 0);
        write_maybe_lz_thresh(&mut out, &sc.raw_stream, 6800);
        write_maybe_lz_thresh(&mut out, &sc.skel_stream, 0);

        let sc_ref = sc;
        write_varint(&mut out, sc_ref.k43_raw.len() as u64);
        if !sc_ref.k43_raw.is_empty() {
            encode_plane_fast(&sc_ref.k43_raw, &mut sc_ref.pos_enc.words, &mut out);
        }
        for j in 0..4 {
            write_varint(&mut out, sc_ref.p4[j].len() as u64);
            if !sc_ref.p4[j].is_empty() {
                encode_plane_fast(&sc_ref.p4[j], &mut sc_ref.pos_enc.words, &mut out);
            }
        }
        for j in 0..2 {
            write_varint(&mut out, sc_ref.p2[j].len() as u64);
            if !sc_ref.p2[j].is_empty() {
                encode_plane_fast(&sc_ref.p2[j], &mut sc_ref.pos_enc.words, &mut out);
            }
        }

        encode_pos_stream(&sc_ref.klz88_syms, &sc_ref.klz88_pos, &mut sc_ref.pos_enc, &mut out);
        encode_pos_stream(&sc_ref.klz80_syms, &sc_ref.klz80_pos, &mut sc_ref.pos_enc, &mut out);

        for bkt in &sc_ref.huff_buckets {
            write_maybe_lz_thresh(&mut out, bkt, 7960);
        }

        let min_save = if n >= (256 << 10) { 512 } else { 1 };
        if out.len() + min_save <= n {
            OodleOutcome::Compressed(out)
        } else {
            crate::pool::give(out);
            if sc_ref.raw_stream.len() * 2 < n {
                OodleOutcome::Incompressible
            } else {
                OodleOutcome::NotOodle
            }
        }
    })
}

enum KlzResult<'a> {
    Processed(&'a [u8]),
    SkipValid,
    Invalid,
}

/// Processes one Kraken LZ (`0x80` / `0x88`) block with ZERO LZ replay (`raw_hist`/`copy_match`
/// completely eliminated!): tracks ONLY `lp & 15` using 128-bit `POS16_LUT` copies, and skips
/// individual low-gain blocks so incompressible Oodle data stays verbatim in `raw_stream`.
fn try_process_klz<'a>(blk: &'a [u8], lut: &mut [u16; 2048], sc: &mut CompressScratch) -> KlzResult<'a> {
    let b5 = blk[5];
    let Some(h0) = parse_sub_hdr(blk, 16) else {
        return KlzResult::Invalid;
    };
    if h0.usz > MAX_KRAKEN_OUT || h0.usz < 16 {
        return KlzResult::Invalid;
    }

    // 1. Decode + exact canonical verify literal substream
    sc.lit_desc.clear();
    sc.dec_lits.clear();
    let orig_lit_net: usize;
    match h0.t {
        0 => {
            sc.lit_desc.push(0);
            sc.lit_desc.extend_from_slice(&blk[16..h0.dp]);
            sc.dec_lits.extend_from_slice(&blk[h0.dp..h0.end]);
            orig_lit_net = h0.csz;
        }
        2 | 4 => {
            let Some((sh, tbl, _)) = try_unpack_huff_sub(blk, 16, blk.len(), lut, &mut sc.dec_lits) else {
                return KlzResult::Invalid;
            };
            sc.lit_desc.push(1);
            sc.lit_desc.extend_from_slice(sh);
            write_varint(&mut sc.lit_desc, tbl.len() as u64);
            sc.lit_desc.extend_from_slice(tbl);
            orig_lit_net = h0.csz.saturating_sub(tbl.len());
        }
        5 => {
            let pay = &blk[h0.dp..h0.end];
            if pay.len() < 3 {
                return KlzResult::Invalid;
            }
            let cnt = pay[0] as usize;
            if !(1..=63).contains(&cnt) {
                return KlzResult::Invalid;
            }
            sc.lit_desc.push(2);
            sc.lit_desc.extend_from_slice(&blk[16..h0.dp]);
            sc.lit_desc.push(cnt as u8);
            let mut sp = 1usize;
            let mut net = 0usize;
            for _ in 0..cnt {
                let Some(ih) = parse_sub_hdr(pay, sp) else {
                    return KlzResult::Invalid;
                };
                match ih.t {
                    0 => {
                        sc.lit_desc.push(0);
                        sc.lit_desc.extend_from_slice(&pay[sp..ih.dp]);
                        sc.dec_lits.extend_from_slice(&pay[ih.dp..ih.end]);
                        net += ih.csz;
                        sp = ih.end;
                    }
                    3 if ih.csz == 1 => {
                        sc.lit_desc.push(3);
                        sc.lit_desc.extend_from_slice(&pay[sp..ih.dp]);
                        sc.lit_desc.push(pay[ih.dp]);
                        sc.dec_lits.resize(sc.dec_lits.len() + ih.usz, pay[ih.dp]);
                        sp = ih.end;
                    }
                    2 | 4 => {
                        let Some((ish, itbl, iend)) =
                            try_unpack_huff_sub(pay, sp, pay.len(), lut, &mut sc.part_dec)
                        else {
                            return KlzResult::Invalid;
                        };
                        sc.lit_desc.push(1);
                        sc.lit_desc.extend_from_slice(ish);
                        write_varint(&mut sc.lit_desc, itbl.len() as u64);
                        sc.lit_desc.extend_from_slice(itbl);
                        sc.dec_lits.extend_from_slice(&sc.part_dec);
                        net += ih.csz.saturating_sub(itbl.len());
                        sp = iend;
                    }
                    _ => return KlzResult::Invalid,
                }
            }
            if sp != pay.len() || sc.dec_lits.len() != h0.usz {
                return KlzResult::Invalid;
            }
            orig_lit_net = net;
        }
        _ => return KlzResult::Invalid,
    }

    // 2. Decode position-only skeleton (`cmds`, `lens`, and `v255` only if `255` in `lens`!)
    let skel_slice = &blk[h0.end..];
    if sc.skel_pos.decode(skel_slice, lut).is_err() {
        return KlzResult::Invalid;
    }

    // 3. Walk `cmds` advancing `lp` and filling `(lp & 15)` via 128-bit `POS16_LUT` writes!
    let lit_len = sc.dec_lits.len();
    let (dst_syms, dst_pos) = if b5 == 0x88 {
        (&mut sc.klz88_syms, &mut sc.klz88_pos)
    } else {
        (&mut sc.klz80_syms, &mut sc.klz80_pos)
    };
    let pos_mark = dst_pos.len();
    dst_pos.reserve(lit_len + 16);

    let p_ptr = dst_pos.as_mut_ptr();
    let mut p_len = pos_mark;
    let mut lp = 8usize;
    let mut liti = 0usize;
    let mut li = 0usize;
    let mut vi = 0usize;
    let mut ok = true;
    let cmds = &sc.skel_pos.cmds;
    let lens = &sc.skel_pos.lens;
    let v255 = &sc.skel_pos.v255_vals;
    let lut_ptr = POS16_LUT.as_ptr();

    for &c in cmds {
        let lrl0 = (c & 3) as usize;
        let lrl = if lrl0 < 3 {
            // 100% branchless 0/1/2-byte POS16_LUT write (hits ~85% of Kraken commands!)
            if liti + lrl0 > lit_len {
                ok = false;
                break;
            }
            unsafe {
                (p_ptr.add(p_len) as *mut u16)
                    .write_unaligned((lut_ptr.add(lp & 15) as *const u16).read_unaligned());
            }
            p_len += lrl0;
            lrl0
        } else {
            let Some(&v) = lens.get(li) else { ok = false; break };
            li += 1;
            let mut ex = v as usize;
            if v == 255 {
                let Some(&vv) = v255.get(vi) else { ok = false; break };
                vi += 1;
                ex += vv as usize;
            }
            let lrl = 3 + ex;
            if liti + lrl > lit_len {
                ok = false;
                break;
            }
            let mut rem_l = lrl;
            let mut cur_lp = lp;
            unsafe {
                while rem_l > 0 {
                    let take = rem_l.min(16);
                    (p_ptr.add(p_len) as *mut u128)
                        .write_unaligned((lut_ptr.add(cur_lp & 15) as *const u128).read_unaligned());
                    p_len += take;
                    cur_lp += take;
                    rem_l -= take;
                }
            }
            lrl
        };
        let mut ml = ((c >> 2) & 15) as usize;
        if ml == 15 {
            let Some(&v) = lens.get(li) else { ok = false; break };
            li += 1;
            let mut ex = v as usize;
            if v == 255 {
                let Some(&vv) = v255.get(vi) else { ok = false; break };
                vi += 1;
                ex += vv as usize;
            }
            ml = 15 + ex;
        }
        ml += 2;
        if lp + lrl + ml > MAX_KRAKEN_OUT {
            ok = false;
            break;
        }
        lp += lrl + ml;
        liti += lrl;
    }

    if ok {
        let rem = lit_len - liti;
        if lp + rem > MAX_KRAKEN_OUT || li != lens.len() || vi != v255.len() {
            ok = false;
        } else if rem > 0 {
            let mut rem_l = rem;
            let mut cur_lp = lp;
            unsafe {
                while rem_l > 0 {
                    let take = rem_l.min(16);
                    (p_ptr.add(p_len) as *mut u128)
                        .write_unaligned((lut_ptr.add(cur_lp & 15) as *const u128).read_unaligned());
                    p_len += take;
                    cur_lp += take;
                    rem_l -= take;
                }
            }
        }
    }

    if !ok {
        return KlzResult::Invalid;
    }
    if lit_len < 256 || orig_lit_net < 256 {
        return KlzResult::SkipValid;
    }
    unsafe {
        dst_pos.set_len(p_len);
    }

    // 4. Fast per-block Miller-Madow gain check (up to 4x4 KiB evenly spaced sample):
    // skip individual Kraken blocks that don't beat Oodle's Huffman by >= ~2.3% (after rANS+meta overhead).
    let blk_pos = &dst_pos[pos_mark..p_len];
    let blk_lits = &sc.dec_lits;
    let ranges: [(usize, usize); 4];
    let n_ranges: usize;
    let samp_n: usize;
    if lit_len <= 16_384 {
        ranges = [(0, lit_len), (0, 0), (0, 0), (0, 0)];
        n_ranges = 1;
        samp_n = lit_len;
    } else {
        let span = lit_len - 4096;
        let o1 = span / 3;
        let o2 = (span * 2) / 3;
        ranges = [(0, 4096), (o1, o1 + 4096), (o2, o2 + 4096), (span, lit_len)];
        n_ranges = 4;
        samp_n = 16_384;
    }
    let mut h16 = [[0u32; 256]; 16];
    unsafe {
        let lp_ptr = blk_pos.as_ptr();
        let ls_ptr = blk_lits.as_ptr();
        for &(s, e) in &ranges[..n_ranges] {
            for i in s..e {
                let lane = (*lp_ptr.add(i) as usize) & 15;
                let sym = *ls_ptr.add(i) as usize;
                *h16.get_unchecked_mut(lane).get_unchecked_mut(sym) += 1;
            }
        }
    }
    let v255_ovh = (sc.skel_pos.v255_vals.len() as u64) * 2;
    let mut h16_q12 = 0u64;
    for r in 0..16 {
        let (h, nz) = entropy_q12(&h16[r]);
        h16_q12 += h + (nz.saturating_sub(1) as u64) * 2955;
    }
    let est16 = ((h16_q12 >> 15) * (lit_len as u64)) / (samp_n as u64) + 64 + v255_ovh;
    let thresh = (orig_lit_net - (orig_lit_net >> 7)) as u64;
    if est16 >= thresh {
        let mut h8_q12 = 0u64;
        for r in 0..8 {
            let mut h8 = [0u32; 256];
            for c in 0..256 {
                h8[c] = h16[r][c] + h16[r + 8][c];
            }
            let (h, nz) = entropy_q12(&h8);
            h8_q12 += h + (nz.saturating_sub(1) as u64) * 2955;
        }
        let est8 = ((h8_q12 >> 15) * (lit_len as u64)) / (samp_n as u64) + 40 + v255_ovh;
        if est8 >= thresh {
            // Also check 16-lane DELTA so smooth gradient textures aren't skipped!
            let mut hd16 = [[0u32; 256]; 16];
            unsafe {
                let lp_ptr = blk_pos.as_ptr();
                let ls_ptr = blk_lits.as_ptr();
                for &(s, e) in &ranges[..n_ranges] {
                    let mut prev = [0u8; 16];
                    for i in s..e {
                        let lane = (*lp_ptr.add(i) as usize) & 15;
                        let sym = *ls_ptr.add(i);
                        let d = sym.wrapping_sub(*prev.get_unchecked(lane)) as usize;
                        *prev.get_unchecked_mut(lane) = sym;
                        *hd16.get_unchecked_mut(lane).get_unchecked_mut(d) += 1;
                    }
                }
            }
            let mut hd16_q12 = 0u64;
            for r in 0..16 {
                let (h, nz) = entropy_q12(&hd16[r]);
                hd16_q12 += h + (nz.saturating_sub(1) as u64) * 2955;
            }
            let est_d16 = ((hd16_q12 >> 15) * (lit_len as u64)) / (samp_n as u64) + 64 + v255_ovh;
            if est_d16 >= thresh {
                dst_pos.truncate(pos_mark);
                return KlzResult::SkipValid;
            }
        }
    }

    dst_syms.extend_from_slice(&sc.dec_lits);
    KlzResult::Processed(skel_slice)
}

// ---------------------------------------------------------------- block decompressor

/// Checked byte-by-byte fallback scatter when near segment end or on corrupt lane counts.
#[cold]
#[inline(never)]
unsafe fn scatter_lanes_checked(
    dec: &mut PosLaneDec<'_, '_>,
    mut dst: *mut u8,
    mut cur_lp: usize,
    take: usize,
) -> Result<(), String> {
    let mask = dec.k - 1;
    for _ in 0..take {
        let idx = cur_lp & mask;
        let p = dec.ptrs[idx];
        if p == dec.ends[idx] {
            return Err("corrupt oodle lane underflow".into());
        }
        unsafe {
            *dst = *p;
            dec.ptrs[idx] = p.add(1);
            dst = dst.add(1);
        }
        cur_lp += 1;
    }
    dec.refresh_min_rem();
    Ok(())
}

/// General scatter helper used by the cold segment-crossing path and unit tests.
#[inline(always)]
unsafe fn scatter_lanes_run(
    dec: &mut PosLaneDec<'_, '_>,
    mut dst: *mut u8,
    mut cur_lp: usize,
    take: usize,
) -> Result<(), String> {
    let k = dec.k;
    if k <= 1 {
        let p = dec.ptrs[0];
        if (dec.ends[0] as usize) - (p as usize) < take {
            return Err("corrupt oodle lane underflow".into());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(p, dst, take);
            dec.ptrs[0] = p.add(take);
        }
        return Ok(());
    }
    let need_per_lane = (take + k - 1) >> dec.k_shift;
    if dec.min_rem < need_per_lane && dec.refresh_min_rem() < need_per_lane {
        return unsafe { scatter_lanes_checked(dec, dst, cur_lp, take) };
    }
    dec.min_rem -= need_per_lane;
    let mask = k - 1;
    let ptrs = &mut dec.ptrs;
    let mut rem = take;
    unsafe {
        while rem >= 4 {
            let i0 = cur_lp & mask;
            let i1 = (cur_lp + 1) & mask;
            let i2 = (cur_lp + 2) & mask;
            let i3 = (cur_lp + 3) & mask;
            let p0 = *ptrs.get_unchecked(i0);
            let p1 = *ptrs.get_unchecked(i1);
            let p2 = *ptrs.get_unchecked(i2);
            let p3 = *ptrs.get_unchecked(i3);
            let w = (*p0 as u32) | ((*p1 as u32) << 8) | ((*p2 as u32) << 16) | ((*p3 as u32) << 24);
            *ptrs.get_unchecked_mut(i0) = p0.add(1);
            *ptrs.get_unchecked_mut(i1) = p1.add(1);
            *ptrs.get_unchecked_mut(i2) = p2.add(1);
            *ptrs.get_unchecked_mut(i3) = p3.add(1);
            (dst as *mut u32).write_unaligned(w.to_le());
            dst = dst.add(4);
            cur_lp += 4;
            rem -= 4;
        }
        while rem > 0 {
            let idx = cur_lp & mask;
            let p = *ptrs.get_unchecked(idx);
            *dst = *p;
            *ptrs.get_unchecked_mut(idx) = p.add(1);
            dst = dst.add(1);
            cur_lp += 1;
            rem -= 1;
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
const ROT4_SHUF: [[u8; 16]; 4] = {
    let mut t = [[0u8; 16]; 4];
    let mut r = 0usize;
    while r < 4 {
        let mut row = 0usize;
        while row < 4 {
            let mut j = 0usize;
            while j < 4 {
                t[r][row * 4 + j] = (row * 4 + ((r + j) & 3)) as u8;
                j += 1;
            }
            row += 1;
        }
        r += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const ROT8_SHUF: [[u8; 16]; 8] = {
    let mut t = [[0u8; 16]; 8];
    let mut r = 0usize;
    while r < 8 {
        let mut row = 0usize;
        while row < 2 {
            let mut j = 0usize;
            while j < 8 {
                t[r][row * 8 + j] = (row * 8 + ((r + j) & 7)) as u8;
                j += 1;
            }
            row += 1;
        }
        r += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
const ROT16_SHUF: [[u8; 16]; 16] = {
    let mut t = [[0u8; 16]; 16];
    let mut r = 0usize;
    while r < 16 {
        let mut j = 0usize;
        while j < 16 {
            t[r][j] = ((r + j) & 15) as u8;
            j += 1;
        }
        r += 1;
    }
    t
};

/// Outlined cold AVX2/SSSE3 4-row transpose helper for long runs (`lrl >= 16/32`) and block tails.
/// Marking `#[cold] #[inline(never)]` keeps `replay_klz_k_fast`'s hot `lrl < 32` loop register-clean!
#[inline(always)]
unsafe fn scatter_tail_scalar<const K: usize>(
    ptrs: &mut [*const u8; K],
    mut dst: *mut u8,
    mut cur: usize,
    mut rem: usize,
) -> *mut u8 {
    let mask = K - 1;
    unsafe {
        while rem >= 4 {
            let (i0, i1, i2, i3) = (cur & mask, (cur + 1) & mask, (cur + 2) & mask, (cur + 3) & mask);
            let (p0, p1, p2, p3) = (
                *ptrs.get_unchecked(i0),
                *ptrs.get_unchecked(i1),
                *ptrs.get_unchecked(i2),
                *ptrs.get_unchecked(i3),
            );
            let w = (*p0 as u32) | ((*p1 as u32) << 8) | ((*p2 as u32) << 16) | ((*p3 as u32) << 24);
            *ptrs.get_unchecked_mut(i0) = p0.add(1);
            *ptrs.get_unchecked_mut(i1) = p1.add(1);
            *ptrs.get_unchecked_mut(i2) = p2.add(1);
            *ptrs.get_unchecked_mut(i3) = p3.add(1);
            (dst as *mut u32).write_unaligned(w.to_le());
            dst = dst.add(4);
            cur += 4;
            rem -= 4;
        }
        if rem >= 2 {
            let (i0, i1) = (cur & mask, (cur + 1) & mask);
            let (p0, p1) = (*ptrs.get_unchecked(i0), *ptrs.get_unchecked(i1));
            *ptrs.get_unchecked_mut(i0) = p0.add(1);
            *ptrs.get_unchecked_mut(i1) = p1.add(1);
            (dst as *mut u16).write_unaligned(((*p0 as u16) | ((*p1 as u16) << 8)).to_le());
            dst = dst.add(2);
            cur += 2;
            rem -= 2;
        }
        if rem != 0 {
            let i0 = cur & mask;
            let p0 = *ptrs.get_unchecked(i0);
            *dst = *p0;
            *ptrs.get_unchecked_mut(i0) = p0.add(1);
            dst = dst.add(1);
        }
    }
    dst
}

#[inline(always)]
unsafe fn gather8(ptrs: &[*const u8], off: usize) -> u64 {
    unsafe {
        (*ptrs[off] as u64)
            | ((*ptrs[off + 1] as u64) << 8)
            | ((*ptrs[off + 2] as u64) << 16)
            | ((*ptrs[off + 3] as u64) << 24)
            | ((*ptrs[off + 4] as u64) << 32)
            | ((*ptrs[off + 5] as u64) << 40)
            | ((*ptrs[off + 6] as u64) << 48)
            | ((*ptrs[off + 7] as u64) << 56)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cold]
#[inline(never)]
unsafe fn scatter_big_avx2<const K: usize>(
    ptrs: &mut [*const u8; K],
    mut dst: *mut u8,
    mut cur: usize,
    mut rem: usize,
) -> *mut u8 {
    use std::arch::x86_64::*;
    macro_rules! load4 {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {
            _mm_unpacklo_epi16(
                _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((ptrs[$a] as *const i32).read_unaligned()),
                    _mm_cvtsi32_si128((ptrs[$b] as *const i32).read_unaligned()),
                ),
                _mm_unpacklo_epi8(
                    _mm_cvtsi32_si128((ptrs[$c] as *const i32).read_unaligned()),
                    _mm_cvtsi32_si128((ptrs[$d] as *const i32).read_unaligned()),
                ),
            )
        };
    }
    unsafe {
        if K == 4 {
            if rem >= 16 {
                let sh = _mm_loadu_si128(ROT4_SHUF.as_ptr().add(cur & 3) as *const __m128i);
                while rem >= 16 {
                    let t = load4!(0, 1, 2, 3);
                    for r in 0..4 {
                        ptrs[r] = ptrs[r].add(4);
                    }
                    _mm_storeu_si128(dst as *mut __m128i, _mm_shuffle_epi8(t, sh));
                    dst = dst.add(16);
                    cur += 16;
                    rem -= 16;
                }
            }
            if rem >= 4 {
                let rot = ((cur & 3) * 8) as u32;
                while rem >= 4 {
                    let w = (*ptrs[0] as u32)
                        | ((*ptrs[1] as u32) << 8)
                        | ((*ptrs[2] as u32) << 16)
                        | ((*ptrs[3] as u32) << 24);
                    for r in 0..4 {
                        ptrs[r] = ptrs[r].add(1);
                    }
                    (dst as *mut u32).write_unaligned(w.rotate_right(rot).to_le());
                    dst = dst.add(4);
                    cur += 4;
                    rem -= 4;
                }
            }
        } else if K == 8 {
            if rem >= 32 {
                let sh = _mm_loadu_si128(ROT8_SHUF.as_ptr().add(cur & 7) as *const __m128i);
                while rem >= 32 {
                    let (t03, t47) = (load4!(0, 1, 2, 3), load4!(4, 5, 6, 7));
                    for r in 0..8 {
                        ptrs[r] = ptrs[r].add(4);
                    }
                    _mm_storeu_si128(dst as *mut __m128i, _mm_shuffle_epi8(_mm_unpacklo_epi32(t03, t47), sh));
                    _mm_storeu_si128(dst.add(16) as *mut __m128i, _mm_shuffle_epi8(_mm_unpackhi_epi32(t03, t47), sh));
                    dst = dst.add(32);
                    cur += 32;
                    rem -= 32;
                }
            }
            if rem >= 8 {
                let rot = ((cur & 7) * 8) as u32;
                while rem >= 8 {
                    let w = gather8(ptrs, 0);
                    for r in 0..8 {
                        ptrs[r] = ptrs[r].add(1);
                    }
                    (dst as *mut u64).write_unaligned(w.rotate_right(rot).to_le());
                    dst = dst.add(8);
                    cur += 8;
                    rem -= 8;
                }
            }
        } else if rem >= 16 {
            let sh = _mm_loadu_si128(ROT16_SHUF.as_ptr().add(cur & 15) as *const __m128i);
            while rem >= 64 {
                let (t03, t47, t8b, tcf) = (load4!(0, 1, 2, 3), load4!(4, 5, 6, 7), load4!(8, 9, 10, 11), load4!(12, 13, 14, 15));
                for r in 0..16 {
                    ptrs[r] = ptrs[r].add(4);
                }
                let (lo01, lo23) = (_mm_unpacklo_epi32(t03, t47), _mm_unpackhi_epi32(t03, t47));
                let (hi01, hi23) = (_mm_unpacklo_epi32(t8b, tcf), _mm_unpackhi_epi32(t8b, tcf));
                _mm_storeu_si128(dst as *mut __m128i, _mm_shuffle_epi8(_mm_unpacklo_epi64(lo01, hi01), sh));
                _mm_storeu_si128(dst.add(16) as *mut __m128i, _mm_shuffle_epi8(_mm_unpackhi_epi64(lo01, hi01), sh));
                _mm_storeu_si128(dst.add(32) as *mut __m128i, _mm_shuffle_epi8(_mm_unpacklo_epi64(lo23, hi23), sh));
                _mm_storeu_si128(dst.add(48) as *mut __m128i, _mm_shuffle_epi8(_mm_unpackhi_epi64(lo23, hi23), sh));
                dst = dst.add(64);
                cur += 64;
                rem -= 64;
            }
            while rem >= 16 {
                let v = _mm_set_epi64x(gather8(ptrs, 8) as i64, gather8(ptrs, 0) as i64);
                for r in 0..16 {
                    ptrs[r] = ptrs[r].add(1);
                }
                _mm_storeu_si128(dst as *mut __m128i, _mm_shuffle_epi8(v, sh));
                dst = dst.add(16);
                cur += 16;
                rem -= 16;
            }
        }
        scatter_tail_scalar::<K>(ptrs, dst, cur, rem)
    }
}

/// Outlined cold portable helper for long runs and tails.
#[cold]
#[inline(never)]
unsafe fn scatter_big_scalar<const K: usize>(
    ptrs: &mut [*const u8; K],
    mut dst: *mut u8,
    mut cur: usize,
    mut rem: usize,
) -> *mut u8 {
    unsafe {
        if K == 8 && rem >= 8 {
            let rot = ((cur & 7) * 8) as u32;
            while rem >= 8 {
                let w = gather8(ptrs, 0);
                for r in 0..8 {
                    ptrs[r] = ptrs[r].add(1);
                }
                (dst as *mut u64).write_unaligned(w.rotate_right(rot).to_le());
                dst = dst.add(8);
                cur += 8;
                rem -= 8;
            }
        } else if K == 4 && rem >= 4 {
            let rot = ((cur & 3) * 8) as u32;
            while rem >= 4 {
                let w = (*ptrs[0] as u32)
                    | ((*ptrs[1] as u32) << 8)
                    | ((*ptrs[2] as u32) << 16)
                    | ((*ptrs[3] as u32) << 24);
                for r in 0..4 {
                    ptrs[r] = ptrs[r].add(1);
                }
                (dst as *mut u32).write_unaligned(w.rotate_right(rot).to_le());
                dst = dst.add(4);
                cur += 4;
                rem -= 4;
            }
        }
        scatter_tail_scalar::<K>(ptrs, dst, cur, rem)
    }
}

#[inline(always)]
unsafe fn scatter_big<const K: usize>(
    ptrs: &mut [*const u8; K],
    dst: *mut u8,
    cur: usize,
    rem: usize,
    use_avx2: bool,
) -> *mut u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2 {
            return unsafe { scatter_big_avx2::<K>(ptrs, dst, cur, rem) };
        }
    }
    let _ = use_avx2;
    unsafe { scatter_big_scalar::<K>(ptrs, dst, cur, rem) }
}

/// Specialized zero-aliasing, jump-table-free scatter for `K in {4, 8, 16}`:
/// - `lrl in {0, 1, 2}` runs 100% branchlessly (zero `jmp *%rcx` mispredicts!).
/// - Short `lrl in 3..big_thresh` runs inline with zero GPR spills.
/// - Long `lrl >= big_thresh` & block tail delegate to outlined `scatter_big_avx2::<K>`.
#[inline(never)]
fn replay_klz_k_fast<const K: usize>(
    lit_usz: usize,
    skel_pos: &SkelPosDec,
    dec_lits: &mut Vec<u8>,
    dec: &mut PosLaneDec<'_, '_>,
) -> Result<(), String> {
    let bad = || "corrupt oodle block".to_string();
    dec_lits.clear();
    dec_lits.reserve(lit_usz + 16);
    let mut ptrs = [std::ptr::null::<u8>(); K];
    ptrs.copy_from_slice(&dec.ptrs[..K]);
    let mask = K - 1;
    let big_thresh = if K == 4 { 16usize } else { 32usize };
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let d_base = dec_lits.as_mut_ptr();
    let mut dst = d_base;
    let d_end = unsafe { d_base.add(lit_usz) };
    let mut lp = 8usize;
    let mut l_ptr = skel_pos.lens.as_ptr();
    let l_end = unsafe { l_ptr.add(skel_pos.lens.len()) };
    let mut v_ptr = skel_pos.v255_vals.as_ptr();
    let v_end = unsafe { v_ptr.add(skel_pos.v255_vals.len()) };

    for &c in &skel_pos.cmds {
        let lrl0 = (c & 3) as usize;
        if lrl0 < 3 {
            // 100% branchless for lrl in {0, 1, 2}! Safe because dec_lits has +16 slack
            // and the slab has >= 192B initialized padding / +MAX_KRAKEN_OUT guard after every lane.
            unsafe {
                let i0 = lp & mask;
                let i1 = (lp + 1) & mask;
                let p0 = *ptrs.get_unchecked(i0);
                let p1 = *ptrs.get_unchecked(i1);
                let w = (*p0 as u16) | ((*p1 as u16) << 8);
                (dst as *mut u16).write_unaligned(w.to_le());
                *ptrs.get_unchecked_mut(i0) = p0.add((lrl0 != 0) as usize);
                *ptrs.get_unchecked_mut(i1) = p1.add(lrl0 >> 1);
                dst = dst.add(lrl0);
            }
            if dst > d_end {
                return Err(bad());
            }
            lp += lrl0;
        } else {
            if l_ptr == l_end {
                return Err(bad());
            }
            let mut v = unsafe { *l_ptr } as usize;
            l_ptr = unsafe { l_ptr.add(1) };
            if v == 255 {
                if v_ptr == v_end {
                    return Err(bad());
                }
                v += unsafe { *v_ptr } as usize;
                v_ptr = unsafe { v_ptr.add(1) };
            }
            let lrl = 3 + v;
            if (d_end as usize) - (dst as usize) < lrl {
                return Err(bad());
            }
            if lrl >= big_thresh {
                dst = unsafe { scatter_big::<K>(&mut ptrs, dst, lp, lrl, use_avx2) };
            } else {
                let mut rem = lrl;
                let mut cur = lp;
                unsafe {
                    while rem >= 4 {
                        let i0 = cur & mask;
                        let i1 = (cur + 1) & mask;
                        let i2 = (cur + 2) & mask;
                        let i3 = (cur + 3) & mask;
                        let p0 = *ptrs.get_unchecked(i0);
                        let p1 = *ptrs.get_unchecked(i1);
                        let p2 = *ptrs.get_unchecked(i2);
                        let p3 = *ptrs.get_unchecked(i3);
                        let w = (*p0 as u32)
                            | ((*p1 as u32) << 8)
                            | ((*p2 as u32) << 16)
                            | ((*p3 as u32) << 24);
                        *ptrs.get_unchecked_mut(i0) = p0.add(1);
                        *ptrs.get_unchecked_mut(i1) = p1.add(1);
                        *ptrs.get_unchecked_mut(i2) = p2.add(1);
                        *ptrs.get_unchecked_mut(i3) = p3.add(1);
                        (dst as *mut u32).write_unaligned(w.to_le());
                        dst = dst.add(4);
                        cur += 4;
                        rem -= 4;
                    }
                    if rem != 0 {
                        // Branchless 1, 2, or 3 byte tail!
                        let i0 = cur & mask;
                        let i1 = (cur + 1) & mask;
                        let i2 = (cur + 2) & mask;
                        let p0 = *ptrs.get_unchecked(i0);
                        let p1 = *ptrs.get_unchecked(i1);
                        let p2 = *ptrs.get_unchecked(i2);
                        let w = (*p0 as u32) | ((*p1 as u32) << 8) | ((*p2 as u32) << 16);
                        (dst as *mut u32).write_unaligned(w.to_le());
                        *ptrs.get_unchecked_mut(i0) = p0.add(1);
                        *ptrs.get_unchecked_mut(i1) = p1.add((rem >= 2) as usize);
                        *ptrs.get_unchecked_mut(i2) = p2.add((rem == 3) as usize);
                        dst = dst.add(rem);
                    }
                }
            }
            lp += lrl;
        }
        let mut ml = ((c >> 2) & 15) as usize;
        if ml == 15 {
            if l_ptr == l_end {
                return Err(bad());
            }
            let mut v = unsafe { *l_ptr } as usize;
            l_ptr = unsafe { l_ptr.add(1) };
            if v == 255 {
                if v_ptr == v_end {
                    return Err(bad());
                }
                v += unsafe { *v_ptr } as usize;
                v_ptr = unsafe { v_ptr.add(1) };
            }
            ml = 15 + v;
        }
        lp += ml + 2;
    }

    let rem = (d_end as usize) - (dst as usize);
    if lp + rem > MAX_KRAKEN_OUT {
        return Err(bad());
    }
    if rem > 0 {
        let _ = unsafe { scatter_big::<K>(&mut ptrs, dst, lp, rem, use_avx2) };
    }

    for r in 0..K {
        if ptrs[r] > dec.ends[r] {
            return Err(bad());
        }
    }
    dec.ptrs[..K].copy_from_slice(&ptrs);
    dec.seg_rem -= lit_usz;
    unsafe {
        dec_lits.set_len(lit_usz);
    }
    Ok(())
}

/// Cold path when a 64 KB Kraken block crosses a segment boundary, nears segment end, or uses `v255`.
#[cold]
#[inline(never)]
fn replay_klz_lanes_slow(
    lit_usz: usize,
    skel_pos: &SkelPosDec,
    dec_lits: &mut Vec<u8>,
    dec: &mut PosLaneDec<'_, '_>,
    tbl10: &mut [u32; SCALE_10 as usize],
) -> Result<(), String> {
    let bad = || "corrupt oodle block".to_string();
    dec_lits.clear();
    dec_lits.reserve(lit_usz + 16);
    let d_base = dec_lits.as_mut_ptr();
    let mut d_len = 0usize;
    let mut lp = 8usize;
    let mut li = 0usize;
    let mut vi = 0usize;

    let pull = |dec: &mut PosLaneDec<'_, '_>,
                tbl10: &mut [u32; SCALE_10 as usize],
                mut cur_lp: usize,
                mut d_off: usize,
                mut need: usize|
     -> Result<(), String> {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        while need > 0 {
            if dec.seg_rem == 0 {
                dec.load_next_seg(tbl10)?;
            }
            let take = need.min(dec.seg_rem);
            if dec.k >= 4 && take >= 32 {
                let need_per_lane = (take + dec.k - 1) >> dec.k_shift;
                if dec.min_rem >= need_per_lane || dec.refresh_min_rem() >= need_per_lane {
                    dec.min_rem -= need_per_lane;
                    unsafe {
                        match dec.k {
                            4 => {
                                let mut p = [dec.ptrs[0], dec.ptrs[1], dec.ptrs[2], dec.ptrs[3]];
                                scatter_big::<4>(&mut p, d_base.add(d_off), cur_lp, take, use_avx2);
                                dec.ptrs[..4].copy_from_slice(&p);
                            }
                            8 => {
                                let mut p = [std::ptr::null(); 8];
                                p.copy_from_slice(&dec.ptrs[..8]);
                                scatter_big::<8>(&mut p, d_base.add(d_off), cur_lp, take, use_avx2);
                                dec.ptrs[..8].copy_from_slice(&p);
                            }
                            16 => {
                                let mut p = dec.ptrs;
                                scatter_big::<16>(&mut p, d_base.add(d_off), cur_lp, take, use_avx2);
                                dec.ptrs = p;
                            }
                            _ => scatter_lanes_run(dec, d_base.add(d_off), cur_lp, take)?,
                        }
                    }
                    dec.seg_rem -= take;
                    cur_lp += take;
                    d_off += take;
                    need -= take;
                    continue;
                }
            }
            unsafe {
                scatter_lanes_run(dec, d_base.add(d_off), cur_lp, take)?;
            }
            dec.seg_rem -= take;
            cur_lp += take;
            d_off += take;
            need -= take;
        }
        Ok(())
    };

    for &c in &skel_pos.cmds {
        let mut lrl = (c & 3) as usize;
        if lrl == 3 {
            let &v = skel_pos.lens.get(li).ok_or_else(bad)?;
            li += 1;
            let mut ex = v as usize;
            if v == 255 {
                ex += *skel_pos.v255_vals.get(vi).ok_or_else(bad)? as usize;
                vi += 1;
            }
            lrl = 3 + ex;
        }
        let mut ml = ((c >> 2) & 15) as usize;
        if ml == 15 {
            let &v = skel_pos.lens.get(li).ok_or_else(bad)?;
            li += 1;
            let mut ex = v as usize;
            if v == 255 {
                ex += *skel_pos.v255_vals.get(vi).ok_or_else(bad)? as usize;
                vi += 1;
            }
            ml = 15 + ex;
        }
        ml += 2;
        if d_len + lrl > lit_usz || lp + lrl + ml > MAX_KRAKEN_OUT {
            return Err(bad());
        }
        if lrl > 0 {
            pull(dec, tbl10, lp, d_len, lrl)?;
            lp += lrl;
            d_len += lrl;
        }
        lp += ml;
    }

    let rem = lit_usz - d_len;
    if lp + rem > MAX_KRAKEN_OUT {
        return Err(bad());
    }
    if rem > 0 {
        pull(dec, tbl10, lp, d_len, rem)?;
        d_len += rem;
    }
    unsafe {
        dec_lits.set_len(d_len);
    }
    if dec.seg_rem == 0 && dec.segs_left > 0 {
        dec.load_next_seg(tbl10)?;
    }
    Ok(())
}

/// Fast zero-LZ-replay Kraken LZ literal scatter from flat decoded lanes directly into `dec_lits`.
#[inline(always)]
fn replay_klz_lanes(
    lit_usz: usize,
    skel_pos: &SkelPosDec,
    dec_lits: &mut Vec<u8>,
    dec: &mut PosLaneDec<'_, '_>,
    tbl10: &mut [u32; SCALE_10 as usize],
) -> Result<(), String> {
    if lit_usz <= dec.seg_rem {
        if dec.k <= 1 {
            dec_lits.clear();
            dec_lits.reserve(lit_usz + 16);
            unsafe {
                scatter_lanes_run(dec, dec_lits.as_mut_ptr(), 8, lit_usz)?;
                dec_lits.set_len(lit_usz);
            }
            dec.seg_rem -= lit_usz;
            if dec.seg_rem == 0 && dec.segs_left > 0 {
                dec.load_next_seg(tbl10)?;
            }
            return Ok(());
        }
        if lit_usz <= MAX_KRAKEN_OUT {
            match dec.k {
                4 => replay_klz_k_fast::<4>(lit_usz, skel_pos, dec_lits, dec)?,
                8 => replay_klz_k_fast::<8>(lit_usz, skel_pos, dec_lits, dec)?,
                16 => replay_klz_k_fast::<16>(lit_usz, skel_pos, dec_lits, dec)?,
                _ => unreachable!(),
            }
            if dec.seg_rem == 0 && dec.segs_left > 0 {
                dec.load_next_seg(tbl10)?;
            }
            return Ok(());
        }
    }
    replay_klz_lanes_slow(lit_usz, skel_pos, dec_lits, dec, tbl10)
}

/// Reconstructs exact original block bytes from a `KIND_OODLE` payload.
pub fn decompress(data: &[u8], raw_len: usize) -> Result<Vec<u8>, String> {
    let bad = || "corrupt oodle block".to_string();
    let mut r = data;
    let (&ver, rest) = r.split_first().ok_or_else(bad)?;
    r = rest;
    if ver != WIRE_VER {
        return Err("unsupported oodle block version".into());
    }
    let n_spans = read_varint(&mut r).map_err(|_| bad())? as usize;
    let meta_vec = read_maybe_lz(&mut r)?;
    let raw_vec = read_maybe_lz(&mut r)?;
    let skel_vec = read_maybe_lz(&mut r)?;

    DEC_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let sc_ref = &mut *sc_guard;

        // Decode k43 planes into thread-local reusable scratch buffers (zero mmap/zero-fill!)
        let [b_k43, b_p4_0, b_p4_1, b_p4_2, b_p4_3, b_p2_0, b_p2_1] = &mut sc_ref.k43_planes;
        let k43_raw_len = read_varint(&mut r).map_err(|_| bad())? as usize;
        let k43_raw = decode_plane_fast_into(&mut r, k43_raw_len, b_k43)?;
        let p4_0_len = read_varint(&mut r).map_err(|_| bad())? as usize;
        let p4_0 = decode_plane_fast_into(&mut r, p4_0_len, b_p4_0)?;
        let p4_1_len = read_varint(&mut r).map_err(|_| bad())? as usize;
        let p4_1 = decode_plane_fast_into(&mut r, p4_1_len, b_p4_1)?;
        let p4_2_len = read_varint(&mut r).map_err(|_| bad())? as usize;
        let p4_2 = decode_plane_fast_into(&mut r, p4_2_len, b_p4_2)?;
        let p4_3_len = read_varint(&mut r).map_err(|_| bad())? as usize;
        let p4_3 = decode_plane_fast_into(&mut r, p4_3_len, b_p4_3)?;
        let p4 = [p4_0, p4_1, p4_2, p4_3];
        let p2_0_len = read_varint(&mut r).map_err(|_| bad())? as usize;
        let p2_0 = decode_plane_fast_into(&mut r, p2_0_len, b_p2_0)?;
        let p2_1_len = read_varint(&mut r).map_err(|_| bad())? as usize;
        let p2_1 = decode_plane_fast_into(&mut r, p2_1_len, b_p2_1)?;
        let p2 = [p2_0, p2_1];

        // Slice the two length-prefixed Kraken LZ POS16 literal streams (0x88 and 0x80)
        let len88 = read_varint(&mut r).map_err(|_| bad())? as usize;
        if r.len() < len88 {
            return Err(bad());
        }
        let stream88 = &r[..len88];
        r = &r[len88..];

        let len80 = read_varint(&mut r).map_err(|_| bad())? as usize;
        if r.len() < len80 {
            return Err(bad());
        }
        let stream80 = &r[..len80];
        r = &r[len80..];

        // Decode Mermaid / 0x53 buckets
        let mut huff_buckets: [Cow<'_, [u8]>; 4] =
            [Cow::Borrowed(&[]), Cow::Borrowed(&[]), Cow::Borrowed(&[]), Cow::Borrowed(&[])];
        for bkt in &mut huff_buckets {
            *bkt = read_maybe_lz(&mut r)?;
        }
        if !r.is_empty() {
            return Err(bad());
        }

        let mut dec88 = PosLaneDec::new(stream88, &mut sc_ref.slab88, &mut sc_ref.tbl10)?;
        let mut dec80 = PosLaneDec::new(stream80, &mut sc_ref.slab80, &mut sc_ref.tbl10)?;

        // Reconstruct exact output block (exact-fit `pool::take(raw_len)` hits 4 MiB pool!)
        let mut out = crate::pool::take(raw_len);
        let mut mr: &[u8] = &meta_vec;
        let mut raw_pos = 0usize;
        let mut skel_pos = 0usize;
        let mut k43_raw_pos = 0usize;
        let mut p4_pos = 0usize;
        let mut p2_pos = 0usize;
        let mut bkt_pos = [0usize; 4];

        let mut lut = [0u16; 2048];
        let mut enc = [0u32; 256];
        #[derive(Clone, Copy)]
        enum LitPart<'a> {
            Raw(&'a [u8], usize),
            Memset(&'a [u8], usize, u8),
            Huff(&'a [u8], u8, usize, &'a [u8]),
        }
        let mut parts: Vec<LitPart<'_>> = Vec::with_capacity(16);

        for _ in 0..n_spans {
            let (&tag, rest) = mr.split_first().ok_or_else(bad)?;
            mr = rest;
            match tag {
                TAG_RAW => {
                    let len = read_varint(&mut mr).map_err(|_| bad())? as usize;
                    if raw_pos + len > raw_vec.len() {
                        return Err(bad());
                    }
                    out.extend_from_slice(&raw_vec[raw_pos..raw_pos + len]);
                    raw_pos += len;
                }
                TAG_K43 => {
                    if mr.len() < 4 {
                        return Err(bad());
                    }
                    let qhdr = &mr[0..3];
                    mr = &mr[3..];
                    let sh_len = if (mr[0] & 0x80) != 0 { 3 } else { 5 };
                    if mr.len() < sh_len {
                        return Err(bad());
                    }
                    let sh = &mr[..sh_len];
                    mr = &mr[sh_len..];
                    let (_sub_t, sub_usz, _sub_csz) = parse_sub_hdr_bytes(sh).ok_or_else(bad)?;
                    let tlen = read_varint(&mut mr).map_err(|_| bad())? as usize;
                    if mr.len() < tlen + 1 {
                        return Err(bad());
                    }
                    let tbl = &mr[..tlen];
                    let fmode = mr[tlen];
                    mr = &mr[tlen + 1..];

                    sc_ref.k43_tmp.clear();
                    sc_ref.k43_tmp.reserve(sub_usz);
                    match fmode {
                        0 => {
                            if k43_raw_pos + sub_usz > k43_raw.len() {
                                return Err(bad());
                            }
                            sc_ref.k43_tmp.extend_from_slice(&k43_raw[k43_raw_pos..k43_raw_pos + sub_usz]);
                            k43_raw_pos += sub_usz;
                        }
                        1..=4 => {
                            let align = (fmode - 1) as usize;
                            if mr.len() < align + 1 {
                                return Err(bad());
                            }
                            sc_ref.k43_tmp.extend_from_slice(&mr[..align]);
                            let t_len = mr[align] as usize;
                            mr = &mr[align + 1..];
                            if mr.len() < t_len || sub_usz < align + t_len || (sub_usz - align - t_len) % 4 != 0 {
                                return Err(bad());
                            }
                            let tail = &mr[..t_len];
                            mr = &mr[t_len..];
                            let n4 = (sub_usz - align - t_len) / 4;
                            if p4_pos + n4 > p4[0].len()
                                || p4_pos + n4 > p4[1].len()
                                || p4_pos + n4 > p4[2].len()
                                || p4_pos + n4 > p4[3].len()
                            {
                                return Err(bad());
                            }
                            let base = sc_ref.k43_tmp.len();
                            unsafe {
                                let dst = sc_ref.k43_tmp.as_mut_ptr().add(base);
                                let q0 = p4[0].as_ptr().add(p4_pos);
                                let q1 = p4[1].as_ptr().add(p4_pos);
                                let q2 = p4[2].as_ptr().add(p4_pos);
                                let q3 = p4[3].as_ptr().add(p4_pos);
                                for i in 0..n4 {
                                    let v = u32::from_le_bytes([*q0.add(i), *q1.add(i), *q2.add(i), *q3.add(i)])
                                        .rotate_right(1);
                                    (dst.add(i * 4) as *mut u32).write_unaligned(v.to_le());
                                }
                                sc_ref.k43_tmp.set_len(base + n4 * 4);
                            }
                            p4_pos += n4;
                            sc_ref.k43_tmp.extend_from_slice(tail);
                        }
                        5..=6 => {
                            let align = (fmode - 5) as usize;
                            if mr.len() < align + 1 {
                                return Err(bad());
                            }
                            sc_ref.k43_tmp.extend_from_slice(&mr[..align]);
                            let t_len = mr[align] as usize;
                            mr = &mr[align + 1..];
                            if mr.len() < t_len || sub_usz < align + t_len || (sub_usz - align - t_len) % 2 != 0 {
                                return Err(bad());
                            }
                            let tail = &mr[..t_len];
                            mr = &mr[t_len..];
                            let n2 = (sub_usz - align - t_len) / 2;
                            if p2_pos + n2 > p2[0].len() || p2_pos + n2 > p2[1].len() {
                                return Err(bad());
                            }
                            let base = sc_ref.k43_tmp.len();
                            unsafe {
                                let dst = sc_ref.k43_tmp.as_mut_ptr().add(base);
                                let q0 = p2[0].as_ptr().add(p2_pos);
                                let q1 = p2[1].as_ptr().add(p2_pos);
                                for i in 0..n2 {
                                    let v = u16::from_le_bytes([*q0.add(i), *q1.add(i)]).rotate_right(1);
                                    (dst.add(i * 2) as *mut u16).write_unaligned(v.to_le());
                                }
                                sc_ref.k43_tmp.set_len(base + n2 * 2);
                            }
                            p2_pos += n2;
                            sc_ref.k43_tmp.extend_from_slice(tail);
                        }
                        _ => return Err(bad()),
                    }

                    let (cls, parsed_tlen) = decode_huff_new(tbl).map_err(|_| bad())?;
                    if parsed_tlen != tlen {
                        return Err(bad());
                    }
                    build_huff_enc_lut(&cls, &mut enc);
                    out.extend_from_slice(&[0x8c, 0x06]);
                    out.extend_from_slice(qhdr);
                    out.extend_from_slice(sh);
                    out.extend_from_slice(tbl);
                    enc_huff_6(
                        &sc_ref.k43_tmp,
                        &enc,
                        &mut out,
                        &mut sc_ref.s0_tmp,
                        &mut sc_ref.s1_tmp,
                        &mut sc_ref.s2_tmp,
                    );
                }
                TAG_HUFF_SUB => {
                    if mr.is_empty() {
                        return Err(bad());
                    }
                    let sh_len = if (mr[0] & 0x80) != 0 { 3 } else { 5 };
                    if mr.len() < sh_len {
                        return Err(bad());
                    }
                    let sh = &mr[..sh_len];
                    mr = &mr[sh_len..];
                    let (sub_t, sub_usz, _sub_csz) = parse_sub_hdr_bytes(sh).ok_or_else(bad)?;
                    let tlen = read_varint(&mut mr).map_err(|_| bad())? as usize;
                    if mr.len() < tlen + 1 {
                        return Err(bad());
                    }
                    let tbl = &mr[..tlen];
                    let bkt = mr[tlen] as usize;
                    mr = &mr[tlen + 1..];
                    if bkt >= 4 || bkt_pos[bkt] + sub_usz > huff_buckets[bkt].len() {
                        return Err(bad());
                    }
                    let src_bytes = &huff_buckets[bkt][bkt_pos[bkt]..bkt_pos[bkt] + sub_usz];
                    bkt_pos[bkt] += sub_usz;
                    let (cls, parsed_tlen) = decode_huff_new(tbl).map_err(|_| bad())?;
                    if parsed_tlen != tlen {
                        return Err(bad());
                    }
                    build_huff_enc_lut(&cls, &mut enc);
                    out.extend_from_slice(sh);
                    out.extend_from_slice(tbl);
                    if sub_t == 2 {
                        enc_huff_3(
                            src_bytes,
                            &enc,
                            &mut out,
                            &mut sc_ref.s0_tmp,
                            &mut sc_ref.s1_tmp,
                            &mut sc_ref.s2_tmp,
                        );
                    } else {
                        enc_huff_6(
                            src_bytes,
                            &enc,
                            &mut out,
                            &mut sc_ref.s0_tmp,
                            &mut sc_ref.s1_tmp,
                            &mut sc_ref.s2_tmp,
                        );
                    }
                }
                TAG_KLZ => {
                    if mr.len() < 13 {
                        return Err(bad());
                    }
                    let qhdr = &mr[0..3];
                    let qlen = (((qhdr[0] as usize) << 16) | ((qhdr[1] as usize) << 8) | qhdr[2] as usize) & 0x3_FFFF;
                    let qlen = qlen + 1;
                    if qlen < 14 {
                        return Err(bad());
                    }
                    let b5 = mr[3];
                    let init8 = &mr[4..12];
                    let lit_kind = mr[12];
                    mr = &mr[13..];

                    let mut outer_t5_hdr: Option<(&[u8], u8)> = None;
                    parts.clear();
                    let lit_usz: usize;

                    match lit_kind {
                        0 => {
                            if mr.is_empty() {
                                return Err(bad());
                            }
                            let sh_len = if (mr[0] & 0x80) != 0 { 2 } else { 3 };
                            if mr.len() < sh_len {
                                return Err(bad());
                            }
                            let rh = &mr[..sh_len];
                            mr = &mr[sh_len..];
                            let sz = if sh_len == 2 {
                                (((rh[0] & 0x0F) as usize) << 8) | rh[1] as usize
                            } else {
                                (((rh[0] & 0x0F) as usize) << 16) | ((rh[1] as usize) << 8) | rh[2] as usize
                            };
                            lit_usz = sz;
                            parts.push(LitPart::Raw(rh, sz));
                        }
                        1 => {
                            if mr.is_empty() {
                                return Err(bad());
                            }
                            let sh_len = if (mr[0] & 0x80) != 0 { 3 } else { 5 };
                            if mr.len() < sh_len {
                                return Err(bad());
                            }
                            let hh = &mr[..sh_len];
                            mr = &mr[sh_len..];
                            let (sub_t, sub_usz, _) = parse_sub_hdr_bytes(hh).ok_or_else(bad)?;
                            let tlen = read_varint(&mut mr).map_err(|_| bad())? as usize;
                            if mr.len() < tlen {
                                return Err(bad());
                            }
                            let tbl = &mr[..tlen];
                            mr = &mr[tlen..];
                            lit_usz = sub_usz;
                            parts.push(LitPart::Huff(hh, sub_t, sub_usz, tbl));
                        }
                        2 => {
                            if mr.is_empty() {
                                return Err(bad());
                            }
                            let sh_len = if (mr[0] & 0x80) != 0 { 3 } else { 5 };
                            if mr.len() < sh_len + 1 {
                                return Err(bad());
                            }
                            let oh = &mr[..sh_len];
                            let cnt = mr[sh_len];
                            mr = &mr[sh_len + 1..];
                            let (_, osub_usz, _) = parse_sub_hdr_bytes(oh).ok_or_else(bad)?;
                            outer_t5_hdr = Some((oh, cnt));
                            let mut sum_u = 0usize;
                            for _ in 0..cnt {
                                let (&pk, rest) = mr.split_first().ok_or_else(bad)?;
                                mr = rest;
                                match pk {
                                    0 => {
                                        if mr.is_empty() {
                                            return Err(bad());
                                        }
                                        let p_len = if (mr[0] & 0x80) != 0 { 2 } else { 3 };
                                        if mr.len() < p_len {
                                            return Err(bad());
                                        }
                                        let prh = &mr[..p_len];
                                        mr = &mr[p_len..];
                                        let sz = if p_len == 2 {
                                            (((prh[0] & 0x0F) as usize) << 8) | prh[1] as usize
                                        } else {
                                            (((prh[0] & 0x0F) as usize) << 16)
                                                | ((prh[1] as usize) << 8)
                                                | prh[2] as usize
                                        };
                                        sum_u += sz;
                                        parts.push(LitPart::Raw(prh, sz));
                                    }
                                    3 => {
                                        if mr.is_empty() {
                                            return Err(bad());
                                        }
                                        let p_len = if (mr[0] & 0x80) != 0 { 3 } else { 5 };
                                        if mr.len() < p_len + 1 {
                                            return Err(bad());
                                        }
                                        let pmh = &mr[..p_len];
                                        let val = mr[p_len];
                                        mr = &mr[p_len + 1..];
                                        let (_, ps_usz, _) = parse_sub_hdr_bytes(pmh).ok_or_else(bad)?;
                                        sum_u += ps_usz;
                                        parts.push(LitPart::Memset(pmh, ps_usz, val));
                                    }
                                    1 => {
                                        if mr.is_empty() {
                                            return Err(bad());
                                        }
                                        let p_len = if (mr[0] & 0x80) != 0 { 3 } else { 5 };
                                        if mr.len() < p_len {
                                            return Err(bad());
                                        }
                                        let phh = &mr[..p_len];
                                        mr = &mr[p_len..];
                                        let (ps_t, ps_usz, _) = parse_sub_hdr_bytes(phh).ok_or_else(bad)?;
                                        let tlen = read_varint(&mut mr).map_err(|_| bad())? as usize;
                                        if mr.len() < tlen {
                                            return Err(bad());
                                        }
                                        let tbl = &mr[..tlen];
                                        mr = &mr[tlen..];
                                        sum_u += ps_usz;
                                        parts.push(LitPart::Huff(phh, ps_t, ps_usz, tbl));
                                    }
                                    _ => return Err(bad()),
                                }
                            }
                            if sum_u != osub_usz {
                                return Err(bad());
                            }
                            lit_usz = osub_usz;
                        }
                        _ => return Err(bad()),
                    }

                    let skel_len = read_varint(&mut mr).map_err(|_| bad())? as usize;
                    let nv255 = read_varint(&mut mr).map_err(|_| bad())? as usize;
                    if nv255 > MAX_KRAKEN_OUT {
                        return Err(bad());
                    }
                    sc_ref.skel_pos.v255_vals.clear();
                    if nv255 > 0 {
                        sc_ref.skel_pos.v255_vals.reserve(nv255);
                        for _ in 0..nv255 {
                            let vv = read_varint(&mut mr).map_err(|_| bad())?;
                            if vv > MAX_KRAKEN_OUT as u64 {
                                return Err(bad());
                            }
                            sc_ref.skel_pos.v255_vals.push(vv as u32);
                        }
                    }
                    if skel_pos + skel_len > skel_vec.len() {
                        return Err(bad());
                    }
                    let skel_slice = &skel_vec[skel_pos..skel_pos + skel_len];
                    skel_pos += skel_len;

                    let dec = if b5 == 0x88 { &mut dec88 } else { &mut dec80 };
                    if lit_usz > dec.seg_rem || dec.k >= 2 {
                        sc_ref.skel_pos.decode_cmds_lens(skel_slice, &mut lut).map_err(|_| bad())?;
                    }
                    replay_klz_lanes(lit_usz, &sc_ref.skel_pos, &mut sc_ref.dec_lits, dec, &mut sc_ref.tbl10)?;

                    // Write reconstructed Kraken LZ block!
                    out.extend_from_slice(&[0x8c, 0x06]);
                    out.extend_from_slice(qhdr);
                    out.push(b5);
                    out.extend_from_slice(&((qlen - 3) as u16).to_be_bytes());
                    out.extend_from_slice(init8);
                    if let Some((oh, cnt)) = outer_t5_hdr {
                        out.extend_from_slice(oh);
                        out.push(cnt);
                    }
                    let mut lpos_cur = 0usize;
                    for part in &parts {
                        match *part {
                            LitPart::Raw(rh, sz) => {
                                out.extend_from_slice(rh);
                                out.extend_from_slice(&sc_ref.dec_lits[lpos_cur..lpos_cur + sz]);
                                lpos_cur += sz;
                            }
                            LitPart::Memset(mh, sz, val) => {
                                out.extend_from_slice(mh);
                                out.push(val);
                                lpos_cur += sz;
                            }
                            LitPart::Huff(hh, t, sz, tbl) => {
                                let (cls, parsed_tlen) = decode_huff_new(tbl).map_err(|_| bad())?;
                                if parsed_tlen != tbl.len() {
                                    return Err(bad());
                                }
                                build_huff_enc_lut(&cls, &mut enc);
                                out.extend_from_slice(hh);
                                out.extend_from_slice(tbl);
                                if t == 2 {
                                    enc_huff_3(
                                        &sc_ref.dec_lits[lpos_cur..lpos_cur + sz],
                                        &enc,
                                        &mut out,
                                        &mut sc_ref.s0_tmp,
                                        &mut sc_ref.s1_tmp,
                                        &mut sc_ref.s2_tmp,
                                    );
                                } else {
                                    enc_huff_6(
                                        &sc_ref.dec_lits[lpos_cur..lpos_cur + sz],
                                        &enc,
                                        &mut out,
                                        &mut sc_ref.s0_tmp,
                                        &mut sc_ref.s1_tmp,
                                        &mut sc_ref.s2_tmp,
                                    );
                                }
                                lpos_cur += sz;
                            }
                        }
                    }
                    out.extend_from_slice(skel_slice);
                }
                _ => return Err(bad()),
            }
        }

        dec88.finish()?;
        dec80.finish()?;
        if !mr.is_empty() || out.len() != raw_len {
            return Err(bad());
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huff_3_and_6_roundtrip() {
        let mut cls = [0u8; 256];
        for i in 0..16 {
            cls[i] = 4;
        }
        let mut enc = [0u32; 256];
        let mut lut = [0u16; 2048];
        build_huff_enc_lut(&cls, &mut enc);
        build_huff_dec_lut(&cls, &mut lut);
        let mut s0 = Vec::new();
        let mut s1 = Vec::new();
        let mut s2 = Vec::new();
        for &n in &[0usize, 1, 2, 3, 4, 5, 6, 7, 14, 15, 16, 17, 31, 32, 33, 64, 1000, 65536] {
            let src: Vec<u8> = (0..n).map(|i| ((i * 7 + 3) & 15) as u8).collect();
            // Verify fast dual-stream + AVX2 reverse path matches fallback single-lane path identically
            let mut c3_fast = Vec::with_capacity(n * 2 + 64);
            enc_huff_3(&src, &enc, &mut c3_fast, &mut s0, &mut s1, &mut s2);
            let mut c3_small = Vec::new();
            enc_huff_3(&src, &enc, &mut c3_small, &mut s0, &mut s1, &mut s2);
            assert_eq!(c3_fast, c3_small, "3-stream dual-stream vs single-lane mismatch n={n}");
            let mut d3 = vec![0u8; n];
            dec_huff_3_exact(&c3_fast, &lut, &mut d3).unwrap();
            assert_eq!(d3, src, "3-stream n={n}");

            let mut c6 = Vec::with_capacity(n * 2 + 64);
            enc_huff_6(&src, &enc, &mut c6, &mut s0, &mut s1, &mut s2);
            let mut d6 = vec![0u8; n];
            dec_huff_6_exact(&c6, &lut, &mut d6).unwrap();
            assert_eq!(d6, src, "6-stream n={n}");
        }
    }

    #[test]
    fn plane_and_pos16_rans_roundtrip() {
        let mut x = 42u64;
        let mut data = Vec::with_capacity(200_000);
        let mut pos16 = Vec::with_capacity(200_000);
        for i in 0..200_000usize {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let lane = (i + 8) & 15;
            // Switch distribution mid-stream to force multi-segment adaptive split!
            let b = if i < 100_000 {
                if lane < 4 {
                    (lane as u8 * 5).wrapping_add((x >> 61) as u8)
                } else {
                    (lane as u8 * 13).wrapping_add((x >> 58) as u8)
                }
            } else {
                200u8.wrapping_sub(lane as u8 * 7).wrapping_add((x >> 60) as u8)
            };
            data.push(b);
            pos16.push(lane as u8);
        }
        // Test 4-state plane_fast (multiple sizes covering all n % 4 remainders)
        for &len in &[129usize, 130, 131, 132, 100_000] {
            let mut enc = Vec::new();
            let mut words = Vec::new();
            encode_plane_fast(&data[..len], &mut words, &mut enc);
            let mut r = &enc[..];
            let back = decode_plane_fast(&mut r, len).unwrap();
            assert!(r.is_empty());
            assert_eq!(&*back, &data[..len]);
        }

        // Test multi-segment adaptive encode_pos_stream + PosLaneDec (8-state AVX2 + scalar) across splits!
        let mut enc = Vec::new();
        let mut pe = PosEncScratch::new();
        encode_pos_stream(&data, &pos16, &mut pe, &mut enc);
        let mut r = &enc[..];
        let slen = read_varint(&mut r).unwrap() as usize;
        assert_eq!(slen, r.len());
        let mut tbl10 = Box::new([0u32; SCALE_10 as usize]);
        let mut slab = Vec::new();
        let mut dec = PosLaneDec::new(r, &mut slab, &mut tbl10).unwrap();

        let mut out = vec![0u8; data.len()];
        let mut off = 0usize;
        let mut step = 1usize;
        while off < data.len() {
            let mut need = step.min(data.len() - off);
            while need > 0 {
                if dec.seg_rem == 0 {
                    dec.load_next_seg(&mut tbl10).unwrap();
                }
                let take = need.min(dec.seg_rem);
                unsafe {
                    scatter_lanes_run(&mut dec, out.as_mut_ptr().add(off), off + 8, take).unwrap();
                }
                dec.seg_rem -= take;
                off += take;
                need -= take;
            }
            step = (step % 13) + 1;
        }
        dec.finish().unwrap();
        assert_eq!(out, data);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn undelta_and_scatter_simd_match_scalar() {
        if std::arch::is_x86_feature_detected!("ssse3") {
            let mut lens: Vec<usize> = (0..=64).collect();
            lens.push(4_097);
            for len in lens {
                let src: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 255) as u8).collect();
                let mut simd = src.clone();
                unsafe { undelta_ssse3(&mut simd) };
                let mut scal = src.clone();
                let mut acc = 0u8;
                for b in &mut scal {
                    acc = acc.wrapping_add(*b);
                    *b = acc;
                }
                assert_eq!(simd, scal, "undelta len={len}");

                let mut simd_x = src.clone();
                unsafe { unxor_ssse3(&mut simd_x) };
                let mut scal_x = src.clone();
                let mut xacc = 0u8;
                for b in &mut scal_x {
                    xacc ^= *b;
                    *b = xacc;
                }
                assert_eq!(simd_x, scal_x, "unxor len={len}");

                if std::arch::is_x86_feature_detected!("avx2") {
                    let (mut hd_a, mut hx_a) = ([0u32; 256], [0u32; 256]);
                    unsafe { hist_delta_xor_avx2(&src, &mut hd_a, &mut hx_a) };
                    let (mut hd_s, mut hx_s) = ([0u32; 256], [0u32; 256]);
                    let mut p = 0u8;
                    let mut td_s = vec![0u8; len];
                    let mut tx_s = vec![0u8; len];
                    for (i, &b) in src.iter().enumerate() {
                        td_s[i] = b.wrapping_sub(p);
                        tx_s[i] = b ^ p;
                        hd_s[td_s[i] as usize] += 1;
                        hx_s[tx_s[i] as usize] += 1;
                        p = b;
                    }
                    assert_eq!((hd_a, hx_a), (hd_s, hx_s), "hist_delta_xor len={len}");
                    let mut td_a = vec![0u8; len];
                    let mut tx_a = vec![0u8; len];
                    unsafe {
                        transform_lane_avx2::<false>(&src, td_a.as_mut_ptr());
                        transform_lane_avx2::<true>(&src, tx_a.as_mut_ptr());
                    }
                    assert_eq!(td_a, td_s, "transform_delta len={len}");
                    assert_eq!(tx_a, tx_s, "transform_xor len={len}");
                }
            }
        }
        // Verify t=3 RLE substream decoding (`lit_run`, `0x01` switch, `0x20..`, `0x10..`)
        {
            // inner = [0xAA, 1, 2, 3, 4], rev ops = [0x01 (cur=0xAA), 0x3D (ll=2, rl=3), 0x10 0x02 (ll=2, rl=0)]
            // -> [1, 2, 0xAA, 0xAA, 0xAA, 3, 4] (usz = 7)
            let inner = [0xAAu8, 1, 2, 3, 4];
            let mut pay = vec![0x80, 5]; // short t=0 raw header (len=5)
            pay.extend_from_slice(&inner);
            pay.extend_from_slice(&[0x02, 0x10, 0x3D, 0x01]); // reversed ops
            let sh = make_long_sub_hdr(3, 7, pay.len());
            let mut buf = sh.to_vec();
            buf.extend_from_slice(&pay);
            let mut dst = Vec::new();
            let mut lut = [0u16; 2048];
            let mut rle_tmp = Vec::new();
            let end = decode_substream_into(&buf, 0, &mut dst, &mut lut, &mut rle_tmp).unwrap();
            assert_eq!(end, buf.len());
            assert_eq!(dst, [1, 2, 0xAA, 0xAA, 0xAA, 3, 4]);
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            fn check_k<const K: usize>() {
                let lanes: Vec<Vec<u8>> = (0..K)
                    .map(|r| (0..256usize).map(|j| ((r * 17 + j * 13 + 5) & 255) as u8).collect())
                    .collect();
                for start_cur in 0..K {
                    for rem in 0..=200usize {
                        let mut ptrs_a = [std::ptr::null::<u8>(); K];
                        let mut ptrs_s = [std::ptr::null::<u8>(); K];
                        for r in 0..K {
                            ptrs_a[r] = lanes[r].as_ptr();
                            ptrs_s[r] = lanes[r].as_ptr();
                        }
                        let mut out_a = vec![0xA5u8; rem + 16];
                        let mut out_s = vec![0xA5u8; rem + 16];
                        let end_a = unsafe { scatter_big_avx2::<K>(&mut ptrs_a, out_a.as_mut_ptr(), start_cur, rem) };
                        let end_s = unsafe { scatter_big_scalar::<K>(&mut ptrs_s, out_s.as_mut_ptr(), start_cur, rem) };
                        assert_eq!(unsafe { end_a.offset_from(out_a.as_ptr()) } as usize, rem);
                        assert_eq!(unsafe { end_s.offset_from(out_s.as_ptr()) } as usize, rem);
                        assert_eq!(out_a[..rem], out_s[..rem], "K={K} cur={start_cur} rem={rem}");
                        assert_eq!(ptrs_a, ptrs_s, "K={K} ptrs cur={start_cur} rem={rem}");
                    }
                }
            }
            check_k::<4>();
            check_k::<8>();
            check_k::<16>();
        }
    }

    fn build_uniform256_huff_table() -> Vec<u8> {
        // New Huffman table: is_new=1, rk=0, cnt=256 (0xFF), 256 unary0=0 (all 1-bits -> cl=8 for every sym).
        let mut t = vec![0xFFu8; 34];
        t[0] = 0x8F;
        t[33] = 0xF0;
        let (cls, tlen) = decode_huff_new(&t).unwrap();
        assert_eq!(tlen, 34);
        assert!(cls.iter().all(|&c| c == 8));
        t
    }

    fn make_long_sub_hdr(t: u8, usz: usize, csz: usize) -> [u8; 5] {
        let v = (usz - 1) << 2;
        [
            (t << 4) | ((v >> 16) as u8 & 3),
            ((v >> 8) & 0xFF) as u8,
            (v as u8 & 0xFC) | ((csz >> 16) as u8 & 3),
            ((csz >> 8) & 0xFF) as u8,
            (csz & 0xFF) as u8,
        ]
    }

    fn make_short_sub_hdr(t: u8, usz: usize, csz: usize) -> [u8; 3] {
        let diff = usz - csz - 1;
        let v = (diff << 10) | csz;
        [0x80 | (t << 4) | ((v >> 16) as u8 & 0x0F), ((v >> 8) & 0xFF) as u8, (v & 0xFF) as u8]
    }

    fn build_synthetic_k43_block(raw: &[u8]) -> Vec<u8> {
        let tbl = build_uniform256_huff_table();
        let (cls, _) = decode_huff_new(&tbl).unwrap();
        let mut enc = [0u32; 256];
        build_huff_enc_lut(&cls, &mut enc);
        let mut body = tbl;
        let (mut s0, mut s1, mut s2) = (Vec::new(), Vec::new(), Vec::new());
        enc_huff_6(raw, &enc, &mut body, &mut s0, &mut s1, &mut s2);
        let sh = make_long_sub_hdr(4, raw.len(), body.len());
        let qlen = sh.len() + body.len();
        let qhdr = qlen - 1;
        let mut blk = Vec::with_capacity(5 + qlen);
        blk.extend_from_slice(&[0x8c, 0x06, (qhdr >> 16) as u8, (qhdr >> 8) as u8, qhdr as u8]);
        blk.extend_from_slice(&sh);
        blk.extend_from_slice(&body);
        blk
    }

    fn build_synthetic_klz88_block(lits: &[u8]) -> Vec<u8> {
        let tbl = build_uniform256_huff_table();
        let (cls, _) = decode_huff_new(&tbl).unwrap();
        let mut enc = [0u32; 256];
        build_huff_enc_lut(&cls, &mut enc);
        let (mut s0, mut s1, mut s2) = (Vec::new(), Vec::new(), Vec::new());

        let mut lit_pay = tbl.clone();
        enc_huff_6(lits, &enc, &mut lit_pay, &mut s0, &mut s1, &mut s2);
        let h0 = make_long_sub_hdr(4, lits.len(), lit_pay.len());

        // Construct valid commands with a v255 long literal run (lrl=300) + short runs,
        // wrapped in a `t=5` Multi-Array using a 3-byte short header (`b0 >= 0x80`)!
        let mut cmds = Vec::new();
        let mut lens = Vec::new();
        // cmd 0: lrl=3 -> lens=255 + v255=42 -> lrl=300, ml=2 (0+2)
        cmds.push(3u8);
        lens.push(255u8);
        // cmd 1..30: lrl=1,2,3 (short), ml=2..6
        for j in 0..30u8 {
            let lrl = j & 3;
            let ml_code = (j % 5) << 2;
            cmds.push(lrl | ml_code);
            if lrl == 3 {
                lens.push(5 + (j & 7));
            }
        }
        // Encode cmds as `t=5` (cnt=1, short header `b0 >= 0x80` `t=0` raw!)
        let mut cmds_pay = Vec::new();
        cmds_pay.push(1); // cnt = 1
        cmds_pay.push(0x80 | ((cmds.len() >> 8) as u8 & 0x0F));
        cmds_pay.push((cmds.len() & 0xFF) as u8);
        cmds_pay.extend_from_slice(&cmds);
        let h1 = make_long_sub_hdr(5, cmds.len(), cmds_pay.len());

        // offs_raw: empty t=0
        let h2 = [0x00, 0x00, 0x00];
        // lens: t=0 raw
        let h3 = [0x00, (lens.len() >> 8) as u8, (lens.len() & 0xFF) as u8];
        // tail for 1 v255 value (= 42):
        //   fwd (MSB): q=0 (`1` bit) + 6 bits `42` (`101010`) -> `1_101010_0` = 0xD4
        //   rev (MSB from last byte): nv255=1 -> zq=1 (`01`), bits(1)=`0` -> `(1<<1)|0 - 1 = 1` -> `010_00000` = 0x40
        let tail = [0xD4u8, 0x40u8];

        let mut body = Vec::new();
        body.extend_from_slice(&[0u8; 8]); // init8
        body.extend_from_slice(&h0);
        body.extend_from_slice(&lit_pay);
        body.extend_from_slice(&h1);
        body.extend_from_slice(&cmds_pay);
        body.extend_from_slice(&h2);
        body.extend_from_slice(&h3);
        body.extend_from_slice(&lens);
        body.extend_from_slice(&tail);

        let sublen = body.len();
        let qlen = sublen + 3;
        let qhdr = qlen - 1;
        let mut blk = Vec::with_capacity(5 + qlen);
        blk.extend_from_slice(&[0x8c, 0x06, (qhdr >> 16) as u8, (qhdr >> 8) as u8, qhdr as u8]);
        blk.push(0x88);
        blk.extend_from_slice(&(sublen as u16).to_be_bytes());
        blk.extend_from_slice(&body);
        blk
    }

    #[test]
    fn synthetic_k43_klz_and_corrupt_inputs() {
        // Verify short header helper round-trips through parse_sub_hdr
        let sh3 = make_short_sub_hdr(2, 500, 300);
        let mut buf3 = sh3.to_vec();
        buf3.resize(3 + 300, 0);
        let parsed = parse_sub_hdr(&buf3, 0).unwrap();
        assert_eq!((parsed.t, parsed.usz, parsed.csz, parsed.dp, parsed.end), (2, 500, 300, 3, 303));

        // 1. Build a container buffer containing two FP32 Kraken 0x43 blocks + two structured Kraken LZ 0x88 blocks!
        let mut fp32_raw = Vec::with_capacity(16_384);
        for i in 0..4096u32 {
            let f = 1.0f32 + ((i & 63) as f32) * 0.001;
            fp32_raw.extend_from_slice(&f.to_le_bytes());
        }
        let k43_blk = build_synthetic_k43_block(&fp32_raw);

        let mut klz_lits = Vec::with_capacity(16_384);
        for i in 0..16_384usize {
            let lane = (i + 8) & 15;
            klz_lits.push((lane as u8).wrapping_mul(11).wrapping_add(((i >> 4) & 3) as u8));
        }
        let klz_blk = build_synthetic_klz88_block(&klz_lits);

        let mut raw_container = Vec::new();
        raw_container.extend_from_slice(&k43_blk);
        raw_container.extend_from_slice(&klz_blk);
        raw_container.extend_from_slice(&k43_blk);
        raw_container.extend_from_slice(&klz_blk);

        assert!(looks_like_oodle(&raw_container));
        let comp = match compress(&raw_container) {
            OodleOutcome::Compressed(c) => c,
            _ => panic!("expected synthetic Oodle container to compress"),
        };
        assert!(comp.len() < raw_container.len());
        let back = decompress(&comp, raw_container.len()).unwrap();
        assert_eq!(back, raw_container);

        // 2. Corrupt-input robustness: bad version, wrong raw_len, truncations, flips, and garbage must Err (never panic/OOM)!
        assert!(decompress(&[], 100).is_err());
        let mut bad_ver = comp.clone();
        bad_ver[0] = WIRE_VER.wrapping_add(1);
        assert!(decompress(&bad_ver, raw_container.len()).is_err());
        assert!(decompress(&comp, raw_container.len() + 1).is_err());
        assert!(decompress(&comp, raw_container.len() - 1).is_err());

        // Truncations across the payload
        let step = (comp.len() / 64).max(1);
        for cut in (0..comp.len()).step_by(step) {
            assert!(decompress(&comp[..cut], raw_container.len()).is_err(), "cut={cut}");
        }
        // Single-byte mutations across the payload
        for pos in (0..comp.len()).step_by(step) {
            let mut mut_buf = comp.clone();
            mut_buf[pos] ^= 0xFF;
            if let Ok(out) = decompress(&mut_buf, raw_container.len()) {
                assert_ne!(out, raw_container);
            }
        }
        // Deterministic pseudo-random garbage with valid WIRE_VER prefix
        let mut rng = 0xDEADBEEF_CAFEBABEu64;
        for trial in 0..32usize {
            let len = 1 + (trial * 73) % 512;
            let mut g = Vec::with_capacity(len);
            g.push(WIRE_VER);
            for _ in 1..len {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                g.push((rng >> 56) as u8);
            }
            let _ = decompress(&g, 4096);
        }
    }
}
