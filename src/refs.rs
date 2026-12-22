//! Reference blocks: a block may copy from one earlier stretch of the stream (up to REF
//! bytes, from within the archive's window before it), found from the content alone.
//! Builds of the same code, sessions of a tool's cache, versions of a file: their bytes
//! repeat far apart, often broken every few dozen bytes by a counter or an index, so
//! neither whole-chunk dedup nor a block's own history finds them.
//!
//! Finding the stretch: sampled anchors (positions picked by their bytes) keyed by the 16
//! bytes there, in a table of the newest earlier position of each key; a block's anchors
//! vote for the 256 KB pieces their keys were last seen in, and the best run of REF bytes
//! wins, if enough of the block lines up with it. The stream is cut into epochs of GAP
//! bytes; a block sees exactly the anchors of the epochs two and more before its own (see
//! `Finder`), so the archive never depends on timing, and the blocks of an epoch vote and
//! go into the table side by side.
//!
//! Compression keeps the newest stream bytes in lazily allocated chunks; decompression
//! keeps zero-copy `Arc<Buf>` references to already-decoded blocks.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::pool::Buf;

/// Most bytes a block copies from.
pub const REF: u64 = 4 << 20;
/// The epoch: a reference ends at least this far before its block.
const GAP: u64 = 8 << 20;
/// A block's level: how many blocks must be decoded one after another before it. It may
/// grow by one per SPAN of stream (as much as 24 threads decode at once), so waiting for
/// references never holds up more than a part of the threads.
const SPAN: u64 = 96 << 20;
/// Stretches start at multiples of 2^PIECE_BITS.
const PIECE_BITS: u32 = 18;
/// Largest window, and the share of the RAM budget it may take.
const MAX_WINDOW: u64 = 2 << 30;
const WINDOW_SHARE: u64 = 16;
/// About one position in 2^ANCHOR_BITS is an anchor.
const ANCHOR_BITS: u32 = 8;

/// A reference costs time on both sides, so it must promise a gain: at least this many
/// thousandths of the block between neighbour anchors that both lie in the stretch, at
/// distances within DRIFT of each other (real copies line up; common phrases do not).
const LINED: usize = 10;
const DRIFT: u64 = 64;
/// Fewest votes a stretch needs (and at least one anchor in 64 of the block's).
const MIN_VOTES: u32 = 32;

/// Dev timers (NZ_REFSTAT): anchors, waiting to vote, voting, ring waits, inserting.
#[cfg(feature = "tune")]
pub static T: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
#[cfg(feature = "tune")]
pub fn tick(i: usize, t0: std::time::Instant) {
    T[i].fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
}
#[cfg(feature = "tune")]
pub fn report() {
    if crate::sys::dev_flag("NZ_REFSTAT") {
        let n = ["anchors", "ready wait", "vote", "ring wait", "insert"];
        let v: Vec<String> = (0..5).map(|i| format!("{} {} ms", n[i], T[i].load(Relaxed) / 1000)).collect();
        eprintln!("refs: {}", v.join(", "));
    }
}

fn gap() -> u64 {
    crate::sys::dev_num("NZ_GAP", GAP >> 20) << 20
}

fn span() -> u64 {
    crate::sys::dev_num("NZ_SPAN", SPAN >> 20) << 20
}

/// Streams up to this long get no references.
pub fn min_gap() -> u64 {
    gap()
}

fn ref_bytes() -> u64 {
    crate::sys::dev_num("NZ_REF", REF >> 20).clamp(1, REF >> 20) << 20
}

fn anchor_bits() -> u32 {
    crate::sys::dev_num("NZ_ABITS", ANCHOR_BITS)
}

/// The window for a new archive: as the RAM budget allows (0: no references).
pub fn window() -> u64 {
    let w = (crate::sys::mem_budget() / WINDOW_SHARE).min(MAX_WINDOW) & !((1 << 20) - 1);
    crate::sys::dev_num("NZ_WINDOW", w >> 20) << 20
}

/// Chunk size of the compress ring: lazily allocated so short streams do not map or unmap
/// gigabytes of unused memory.
const RING_CHUNK: usize = 16 << 20;

/// The newest stream bytes on compression: position `p` sits in chunk `(p % cap) / RING_CHUNK`.
/// Chunks are allocated uninitialized (never zero-filled); readers only touch bytes below `st.0`.
pub struct Ring {
    chunks: Box<[OnceLock<Box<[std::mem::MaybeUninit<u8>]>>]>,
    cap: u64,
    /// stream bytes complete in the ring below `done`, and finished blocks past it
    st: Mutex<(u64, Vec<(u64, u64)>)>,
    cv: Condvar,
}

impl Ring {
    /// `span`: stream bytes of the blocks in flight at once.
    pub fn new(window: u64, span: u64) -> Ring {
        let need = (window + span + REF).max(RING_CHUNK as u64);
        let nchunks = need.div_ceil(RING_CHUNK as u64) as usize;
        let cap = (nchunks as u64) * (RING_CHUNK as u64);
        let chunks: Vec<OnceLock<Box<[std::mem::MaybeUninit<u8>]>>> = (0..nchunks).map(|_| OnceLock::new()).collect();
        Ring { chunks: chunks.into_boxed_slice(), cap, st: Mutex::new((0, Vec::new())), cv: Condvar::new() }
    }

    #[inline(always)]
    fn chunk(&self, idx: usize) -> *mut u8 {
        let b = self.chunks[idx].get_or_init(|| {
            let mut v = Box::new_uninit_slice(RING_CHUNK);
            // safety: `huge_pages` only calls `madvise(MADV_HUGEPAGE)` and never reads bytes
            let raw = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, RING_CHUNK) };
            crate::sys::huge_pages(raw);
            v
        });
        b.as_ptr() as *mut u8
    }

    /// Block bytes `b` at stream offset `at` (blocks in any order; each once).
    pub fn put(&self, at: u64, b: &[u8]) {
        let mut i = 0usize;
        while i < b.len() {
            let pos = (at + i as u64) % self.cap;
            let ci = (pos / RING_CHUNK as u64) as usize;
            let off = (pos % RING_CHUNK as u64) as usize;
            let k = (b.len() - i).min(RING_CHUNK - off);
            let ch = self.chunk(ci);
            // safety: each ring byte is written by the one block whose bytes go there now;
            // readers only read bytes below `done` that no block in flight writes over
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().add(i), ch.add(off), k) };
            i += k;
        }
        let mut st = self.st.lock().unwrap();
        st.1.push((at, at + b.len() as u64));
        let mut moved = false;
        while let Some(j) = st.1.iter().position(|r| r.0 == st.0) {
            st.0 = st.1.swap_remove(j).1;
            moved = true;
        }
        drop(st);
        if moved {
            self.cv.notify_all();
        }
    }

    /// Copies stream bytes [s, e) into `out` (replacing its contents), once every byte below `e` is in.
    pub fn get_into(&self, s: u64, e: u64, holding: bool, out: &mut Vec<u8>) {
        #[cfg(feature = "tune")]
        let t0 = std::time::Instant::now();
        let mut st = self.st.lock().unwrap();
        if st.0 < e {
            drop(st);
            crate::par::waiting(holding, || {
                let mut st = self.st.lock().unwrap();
                while st.0 < e {
                    st = self.cv.wait(st).unwrap();
                }
            });
            st = self.st.lock().unwrap();
        }
        drop(st);
        #[cfg(feature = "tune")]
        tick(3, t0);
        out.clear();
        let len = (e - s) as usize;
        if out.capacity() < len {
            out.reserve(len);
        }
        let mut p = s;
        while p < e {
            let pos = p % self.cap;
            let ci = (pos / RING_CHUNK as u64) as usize;
            let off = (pos % RING_CHUNK as u64) as usize;
            let k = ((e - p) as usize).min(RING_CHUNK - off);
            let ch = self.chunk(ci);
            // safety: `e <= st.0` ensures every byte in `[off, off + k)` was initialized by `put`
            let slice = unsafe { std::slice::from_raw_parts(ch.add(off) as *const u8, k) };
            out.extend_from_slice(slice);
            p += k as u64;
        }
    }
}

/// Zero-copy decode ring: holds `Arc<Buf>` references to decoded blocks indexed by stream
/// offset so `get(s, e)` unblocks as soon as the exact blocks covering `[s, e)` are decoded
/// (never stalled by unrelated slow blocks earlier in the stream!).
pub struct DecRing {
    pub window: u64,
    keep: u64,
    st: Mutex<DecRingState>,
    cv: Condvar,
}

struct DecRingState {
    /// Contiguous decoded prefix (used only to safely evict blocks strictly older than `keep`)
    done: u64,
    /// All currently retained decoded blocks keyed by start stream offset
    blocks: BTreeMap<u64, Arc<Buf>>,
    /// Stretches that are never decoded (start, end): `done` passes over them
    gaps: BTreeMap<u64, u64>,
}

/// Borrowed or assembled history slice returned by `DecRing::get`.
pub enum DecHist {
    /// Zero-copy slice inside one decoded block
    Single(Arc<Buf>, usize, usize),
    /// Assembled into a pooled/owned buffer when the stretch spans blocks
    Owned(Vec<u8>),
}

impl std::ops::Deref for DecHist {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            DecHist::Single(b, s, e) => &b[*s..*e],
            DecHist::Owned(v) => v,
        }
    }
}

impl DecRing {
    pub fn new(window: u64, span: u64) -> DecRing {
        DecRing {
            window,
            keep: window + span + REF,
            st: Mutex::new(DecRingState { done: 0, blocks: BTreeMap::new(), gaps: BTreeMap::new() }),
            cv: Condvar::new(),
        }
    }

    /// True if `blocks` contiguously covers every byte in `[s, e)`.
    fn covers(blocks: &BTreeMap<u64, Arc<Buf>>, s: u64, e: u64) -> bool {
        let mut p = s;
        // Start from the greatest block with start <= s
        let Some((&first_o, first_b)) = blocks.range(..=s).next_back() else {
            return false;
        };
        if first_o + first_b.len() as u64 <= p {
            return false;
        }
        p = first_o + first_b.len() as u64;
        if p >= e {
            return true;
        }
        for (&o, b) in blocks.range(p..) {
            if o != p {
                return false;
            }
            p = o + b.len() as u64;
            if p >= e {
                return true;
            }
        }
        false
    }

    /// Before the first `put`: only the blocks at `v` (start, end; in order) will come.
    pub fn skip(&self, v: impl Iterator<Item = (u64, u64)>) {
        let mut st = self.st.lock().unwrap();
        let mut p = 0;
        for (s, e) in v {
            if s > p {
                st.gaps.insert(p, s);
            }
            p = e;
        }
        st.done = st.gaps.get(&0).copied().unwrap_or(0);
    }

    /// Registers a decoded block `b` at stream offset `at` (zero copy).
    pub fn put(&self, at: u64, b: Arc<Buf>) {
        let mut st = self.st.lock().unwrap();
        st.blocks.insert(at, b);
        if at == st.done {
            while let Some(end) = st.blocks.get(&st.done).map(|b| st.done + b.len() as u64).or_else(|| st.gaps.get(&st.done).copied()) {
                st.done = end;
            }
        }
        // Evict blocks strictly older than `keep` before the contiguous prefix `done`
        let cutoff = st.done.saturating_sub(self.keep);
        let mut dropped: Vec<Arc<Buf>> = Vec::new();
        while let Some((&o, blk)) = st.blocks.first_key_value() {
            if o + blk.len() as u64 <= cutoff {
                dropped.push(st.blocks.pop_first().unwrap().1);
            } else {
                break;
            }
        }
        drop(st);
        self.cv.notify_all();
        // Return evicted buffers to the pool outside the lock
        drop(dropped);
    }

    /// Fetches stream bytes `[s, e)` as soon as the exact blocks covering `[s, e)` are decoded.
    pub fn get(&self, s: u64, e: u64, holding: bool) -> DecHist {
        let mut st = self.st.lock().unwrap();
        if !Self::covers(&st.blocks, s, e) {
            drop(st);
            crate::par::waiting(holding, || {
                let mut st = self.st.lock().unwrap();
                while !Self::covers(&st.blocks, s, e) {
                    st = self.cv.wait(st).unwrap();
                }
            });
            st = self.st.lock().unwrap();
        }
        let (&first_o, first_b) = st.blocks.range(..=s).next_back().unwrap();
        if first_o <= s && e <= first_o + first_b.len() as u64 {
            let b = first_b.clone();
            let a = (s - first_o) as usize;
            let z = (e - first_o) as usize;
            drop(st);
            return DecHist::Single(b, a, z);
        }
        // Spans 2+ blocks: grab Arc clones under the lock, copy outside the lock
        let mut parts: Vec<(Arc<Buf>, usize, usize)> = Vec::with_capacity(4);
        let a0 = (s - first_o) as usize;
        let take0 = ((e - s) as usize).min(first_b.len() - a0);
        parts.push((first_b.clone(), a0, a0 + take0));
        let mut p = s + take0 as u64;
        for (&o, b) in st.blocks.range(p..) {
            if p >= e {
                break;
            }
            let a = (p - o) as usize;
            let take = ((e - p) as usize).min(b.len() - a);
            parts.push((b.clone(), a, a + take));
            p += take as u64;
        }
        drop(st);
        let mut out = crate::pool::take((e - s) as usize);
        for (b, a, z) in parts {
            out.extend_from_slice(&b[a..z]);
        }
        DecHist::Owned(out)
    }
}

impl Drop for DecHist {
    fn drop(&mut self) {
        if let DecHist::Owned(v) = self {
            crate::pool::give(std::mem::take(v));
        }
    }
}

/// The anchor table, and which blocks have voted and been put in.
///
/// The stream is cut into epochs of `gap` bytes. A block of epoch E sees the blocks of
/// epochs up to E-2, once they are all in; the blocks of an epoch go in once every block
/// up to the next epoch's end has voted. So a vote sees exactly the epochs up to E-2,
/// whatever the timing, and an entry keeps the newest position of its key (an atomic max),
/// in whatever order blocks go in.
pub struct Finder {
    t: Box<[AtomicU64]>,
    bits: u32,
    window: u64,
    gap: u64,
    span: u64,
    st: Mutex<Sched>,
    cv: Condvar,
}

#[derive(Default)]
struct Sched {
    /// blocks from number `base` on, None until it comes; `base` is the first not in
    blocks: VecDeque<Option<Blk>>,
    base: u64,
    /// (at, end, level) of the newest blocks with a reference, sorted
    levels: VecDeque<(u64, u64, u64)>,
}

#[derive(Clone)]
struct Blk {
    at: u64,
    end: u64,
    voted: bool,
    /// 0: not in, 1: going in, 2: in
    state: u8,
    an: Arc<Vec<(u32, u64)>>,
}

/// The anchors of `b`: (offset, key of the 16 bytes there). A cheap test on 4 bytes picks
/// them; none within 8 bytes of the last (runs of one byte would make every position one).
pub fn anchors(b: &[u8]) -> Vec<(u32, u64)> {
    let bits = anchor_bits();
    #[cfg(target_arch = "x86_64")]
    if (1..32).contains(&bits) && has_avx2() {
        // safety: AVX2 detected above
        return unsafe { anchors_avx2(b, bits) };
    }
    anchors_scalar(b, bits)
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    static H: OnceLock<bool> = OnceLock::new();
    *H.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[inline(always)]
fn anchor_key(b: &[u8], i: usize) -> u64 {
    let x = crate::codec::rd64(b, i).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ crate::codec::rd64(b, i + 8).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    x ^ (x >> 29)
}

const ANCHOR_ADD: u32 = 0x85EB_CA6B;

fn anchors_scalar(b: &[u8], bits: u32) -> Vec<(u32, u64)> {
    let mut v = Vec::with_capacity(b.len() >> bits);
    if b.len() < 16 {
        return v;
    }
    let lim = 1u32 << (32 - bits);
    // Adding ANCHOR_ADD ensures zero runs (common in binaries/objects) never hash to 0 and
    // flood the anchor list or contend on a single table entry.
    let hit = |x: u64| (x as u32).wrapping_mul(0x9E37_79B1).wrapping_add(ANCHOR_ADD) < lim;
    let mut next = 0usize;
    let mut take = |i: usize, v: &mut Vec<(u32, u64)>| {
        if i >= next && hit(crate::codec::rd32(b, i) as u64) {
            v.push((i as u32, anchor_key(b, i)));
            next = i + 8;
        }
    };
    let n = b.len() - 16;
    let mut i = 0;
    while i + 8 <= n {
        let (w, w2) = (crate::codec::rd64(b, i), crate::codec::rd64(b, i + 4));
        let any = hit(w) | hit(w >> 8) | hit(w >> 16) | hit(w >> 24) | hit(w2) | hit(w2 >> 8) | hit(w2 >> 16) | hit(w2 >> 24);
        if any {
            for j in i..i + 8 {
                take(j, &mut v);
            }
        }
        i += 8;
    }
    while i < n {
        take(i, &mut v);
        i += 1;
    }
    v
}

/// AVX2 version of `anchors_scalar`: evaluates 16 consecutive overlapping 4-byte hashes per
/// iteration and produces the bit-for-bit identical anchor list.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn anchors_avx2(b: &[u8], bits: u32) -> Vec<(u32, u64)> {
    use std::arch::x86_64::*;
    let mut v = Vec::with_capacity(b.len() >> bits);
    if b.len() < 16 {
        return v;
    }
    let lim = 1u32 << (32 - bits);
    let top_mask_u32 = !(lim - 1);
    let n = b.len() - 16;
    let mut next = 0usize;
    let mut i = 0usize;

    // safety: AVX2 is enabled via target_feature; all loads read within `b` (i + 24 <= b.len())
    unsafe {
        let shuf = _mm256_setr_epi8(
            0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6,
            4, 5, 6, 7, 5, 6, 7, 8, 6, 7, 8, 9, 7, 8, 9, 10,
        );
        let mul = _mm256_set1_epi32(0x9E37_79B1u32 as i32);
        let add = _mm256_set1_epi32(ANCHOR_ADD as i32);
        let mask = _mm256_set1_epi32(top_mask_u32 as i32);
        let zero = _mm256_setzero_si256();
        let ptr = b.as_ptr();

        while i + 16 <= n {
            let v0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(ptr.add(i) as *const __m128i));
            let v1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(ptr.add(i + 8) as *const __m128i));
            let w0 = _mm256_shuffle_epi8(v0, shuf);
            let w1 = _mm256_shuffle_epi8(v1, shuf);
            let p0 = _mm256_add_epi32(_mm256_mullo_epi32(w0, mul), add);
            let p1 = _mm256_add_epi32(_mm256_mullo_epi32(w1, mul), add);
            let eq0 = _mm256_cmpeq_epi32(_mm256_and_si256(p0, mask), zero);
            let eq1 = _mm256_cmpeq_epi32(_mm256_and_si256(p1, mask), zero);
            let mut m = (_mm256_movemask_ps(_mm256_castsi256_ps(eq0)) as u32)
                | ((_mm256_movemask_ps(_mm256_castsi256_ps(eq1)) as u32) << 8);
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                m &= m - 1;
                let p = i + k;
                if p >= next {
                    v.push((p as u32, anchor_key(b, p)));
                    next = p + 8;
                }
            }
            i += 16;
        }
    }
    while i < n {
        if i >= next && crate::codec::rd32(b, i).wrapping_mul(0x9E37_79B1).wrapping_add(ANCHOR_ADD) < lim {
            v.push((i as u32, anchor_key(b, i)));
            next = i + 8;
        }
        i += 1;
    }
    v
}

/// The stretch of up to REF bytes in [lo, hi), outside `forbidden` (sorted), that holds the
/// most `votes` (sorted): (start, end, votes); ties: the newest.
fn best_stretch(votes: &[u64], lo: u64, hi: u64, forbidden: &[(u64, u64)]) -> (u64, u64, u32) {
    let rbytes = ref_bytes();
    let mut best = (0, 0, 0u32);
    let mut span = |sa: u64, sb: u64| {
        let sub = &votes[votes.partition_point(|&v| v < sa)..];
        let sub = &sub[..sub.partition_point(|&v| v < sb)];
        let (mut j, mut z, mut last) = (0, 0, u64::MAX);
        for &v in sub {
            let s = (v & !((1u64 << PIECE_BITS) - 1)).max(sa);
            let e = (s + rbytes).min(sb);
            if s == last || e <= s + (64 << 10) {
                continue;
            }
            last = s;
            while j < sub.len() && sub[j] < s {
                j += 1;
            }
            while z < sub.len() && sub[z] < e {
                z += 1;
            }
            if (z - j) as u32 >= best.2 {
                best = (s, e, (z - j) as u32);
            }
        }
    };
    let mut cur = lo;
    for &(a, b) in forbidden {
        if a > cur {
            span(cur, a);
        }
        cur = cur.max(b);
    }
    if cur < hi {
        span(cur, hi);
    }
    best
}

impl Finder {
    pub fn new(window: u64) -> Finder {
        // one entry per two anchors the window holds; zeroed memory is mapped as it is used
        let bits = (63 - ((window >> (anchor_bits() + 1)).max(1 << 16)).leading_zeros()).min(28);
        let mut t: Box<[u64]> = vec![0u64; 1 << bits].into_boxed_slice();
        // safety: the u64s as bytes
        crate::sys::huge_pages(unsafe { std::slice::from_raw_parts_mut(t.as_mut_ptr() as *mut u8, t.len() * 8) });
        // safety: AtomicU64 has the layout of u64
        let t = unsafe { Box::from_raw(Box::into_raw(t) as *mut [AtomicU64]) };
        Finder { t, bits, window, gap: gap(), span: span(), st: Mutex::new(Sched::default()), cv: Condvar::new() }
    }

    /// Block `k` (blocks counted in stream order) at stream range `[at, end)` with anchors
    /// `an`: the stretch `[s, e)` it copies from, if any. Every block calls this once.
    pub fn pick(&self, k: u64, at: u64, end: u64, an: Vec<(u32, u64)>) -> Option<(u64, u64, u32)> {
        let an = Arc::new(an);
        let forbidden: Vec<(u64, u64)>;
        {
            let mut st = self.st.lock().unwrap();
            let i = (k - st.base) as usize;
            if st.blocks.len() <= i {
                st.blocks.resize(i + 1, None);
            }
            st.blocks[i] = Some(Blk { at, end, voted: false, state: 0, an: an.clone() });
            // a block waiting for this one to come may go on
            self.cv.notify_all();
            st = self.insert_ready(st);
            if !self.ready(&st, k, at) {
                drop(st);
                #[cfg(feature = "tune")]
                let t0 = std::time::Instant::now();
                crate::par::waiting(false, || {
                    let mut st = self.st.lock().unwrap();
                    while !self.ready(&st, k, at) {
                        let (g, any) = self.insert_some(st);
                        st = g;
                        if !any && !self.ready(&st, k, at) {
                            st = self.cv.wait(st).unwrap();
                        }
                    }
                });
                #[cfg(feature = "tune")]
                tick(1, t0);
                st = self.st.lock().unwrap();
            }
            // stretches of blocks whose level is as high as this block's may get (blocks a
            // whole span back never are)
            let hi = self.hi(at);
            forbidden = st.levels.iter().filter(|x| x.2 > at / self.span && x.0 < hi).map(|x| (x.0, x.1.min(hi))).collect();
        }
        #[cfg(feature = "tune")]
        let t0 = std::time::Instant::now();
        let r = self.vote(at, &an, &forbidden);
        #[cfg(feature = "tune")]
        tick(2, t0);
        let mut st = self.st.lock().unwrap();
        let i = (k - st.base) as usize;
        if let Some(b) = st.blocks[i].as_mut() {
            b.voted = true;
        }
        if let Some((s, e, ..)) = r {
            let lv = 1 + st.levels.iter().filter(|x| x.0 < e && x.1 > s).map(|x| x.2).max().unwrap_or(0);
            let p = st.levels.partition_point(|x| x.0 < at);
            st.levels.insert(p, (at, end, lv));
            // those out of every later block's window are never asked for
            let oldest = st.blocks.iter().flatten().find(|b| !b.voted).map_or(at, |b| b.at).min(at);
            let keep = oldest.saturating_sub(self.window);
            while st.levels.front().is_some_and(|x| x.1 <= keep) {
                st.levels.pop_front();
            }
        }
        // Any block waiting on `voted` / insertion of this epoch may now proceed
        self.cv.notify_all();
        drop(self.insert_ready(st));
        r
    }

    /// The end of what a block at `at` sees: its epoch's start less one epoch.
    fn hi(&self, at: u64) -> u64 {
        (at / self.gap).saturating_sub(1) * self.gap
    }

    /// Whether every block of the epochs up to two before that of `at` is in.
    fn ready(&self, st: &Sched, k: u64, at: u64) -> bool {
        let e = at / self.gap;
        e < 2 || st.base >= k || matches!(st.blocks.front(), Some(Some(b)) if b.at / self.gap + 1 >= e)
    }

    /// The last epoch whose blocks may go in now: every block of the next one has voted
    /// (and no more of them will come). None: not even the first.
    fn last_open(&self, st: &Sched) -> Option<u64> {
        let mut last = None;
        for b in st.blocks.iter() {
            match b {
                Some(b) if b.voted => last = Some((b.at / self.gap, b.end / self.gap)),
                Some(b) => return (b.at / self.gap).checked_sub(2),
                None => break,
            }
        }
        last.and_then(|(e, end)| e.checked_sub(if end > e { 1 } else { 2 }))
    }

    /// Puts in the blocks that may go in now. Any thread, several at once.
    fn insert_ready<'a>(&'a self, st: std::sync::MutexGuard<'a, Sched>) -> std::sync::MutexGuard<'a, Sched> {
        let mut st = st;
        loop {
            let (g, any) = self.insert_some(st);
            st = g;
            if !any {
                return st;
            }
        }
    }

    /// `insert_ready` of one block: whether there was one.
    fn insert_some<'a>(&'a self, mut st: std::sync::MutexGuard<'a, Sched>) -> (std::sync::MutexGuard<'a, Sched>, bool) {
        {
            let Some(open) = self.last_open(&st) else { return (st, false) };
            let mut pick = None;
            for (i, b) in st.blocks.iter().enumerate() {
                match b {
                    Some(b) if b.at / self.gap > open => break,
                    Some(b) if b.state == 0 => {
                        pick = Some((i, b.at, b.an.clone()));
                        break;
                    }
                    Some(_) => {}
                    None => break,
                }
            }
            let Some((i, a, an)) = pick else { return (st, false) };
            st.blocks[i].as_mut().unwrap().state = 1;
            let n = st.base + i as u64;
            drop(st);
            #[cfg(feature = "tune")]
            let t0 = std::time::Instant::now();
            self.insert(a, &an);
            #[cfg(feature = "tune")]
            tick(4, t0);
            st = self.st.lock().unwrap();
            let k = (n - st.base) as usize;
            st.blocks[k].as_mut().unwrap().state = 2;
            while matches!(st.blocks.front(), Some(Some(b)) if b.state == 2) {
                st.blocks.pop_front();
                st.base += 1;
            }
            self.cv.notify_all();
        }
        (st, true)
    }

    fn slot(&self, key: u64) -> (&AtomicU64, u64) {
        (&self.t[(key as usize) & ((1 << self.bits) - 1)], (key >> 40) & 0xFF_FFFF)
    }

    /// Starts loading the table entry of `key`.
    #[inline(always)]
    fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let p = self.slot(key).0 as *const AtomicU64 as *const i8;
            // safety: a prefetch of a valid address
            unsafe { std::arch::x86_64::_mm_prefetch(p, std::arch::x86_64::_MM_HINT_T0) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    fn vote(&self, at: u64, an: &[(u32, u64)], forbidden: &[(u64, u64)]) -> Option<(u64, u64, u32)> {
        let lo = at.saturating_sub(self.window);
        let hi = self.hi(at);
        if hi <= lo {
            return None;
        }
        let mut votes: Vec<u64> = Vec::with_capacity(an.len());
        for (j, &(_, k)) in an.iter().enumerate() {
            if let Some(&(_, n)) = an.get(j + 16) {
                self.prefetch(n);
            }
            let (e, tag) = self.slot(k);
            let e = e.load(Relaxed);
            let src = e >> 24;
            if e != 0 && e & 0xFF_FFFF == tag && src >= lo && src < hi {
                votes.push(src);
            }
        }
        votes.sort_unstable();
        let r = best_stretch(&votes, lo, hi, forbidden);
        if r.2 < MIN_VOTES || (r.2 as usize) < an.len() / 64 {
            return None;
        }
        // bytes between neighbour anchors that both lie in the stretch at one distance
        let (mut lined, mut last_d, mut last_i) = (0u32, 0u64, 0u32);
        for &(i, k) in an {
            let (e, tag) = self.slot(k);
            let e = e.load(Relaxed);
            let src = e >> 24;
            if e & 0xFF_FFFF == tag && src >= r.0 && src < r.1 {
                let d = at + i as u64 - src;
                if d.abs_diff(last_d) <= crate::sys::dev_num("NZ_DRIFT", DRIFT) {
                    lined += i - last_i;
                }
                (last_d, last_i) = (d, i);
            }
        }
        (lined as usize * 1000 >= an.len() * 256 * crate::sys::dev_num("NZ_LINED", LINED)).then_some(r)
    }

    fn insert(&self, at: u64, an: &[(u32, u64)]) {
        for (j, &(i, k)) in an.iter().enumerate() {
            if let Some(&(_, n)) = an.get(j + 16) {
                self.prefetch(n);
            }
            let (e, tag) = self.slot(k);
            let val = ((at + i as u64) & ((1 << 40) - 1)) << 24 | tag;
            // Skip RFO/CAS when a newer position is already stored (common for repeated keys)
            if e.load(Relaxed) < val {
                e.fetch_max(val, Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_simd_matches_scalar() {
        let mut x = 123456789u64;
        let data: Vec<u8> = (0..200_000)
            .map(|i| {
                if (i / 500) % 7 == 0 {
                    0
                } else {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                }
            })
            .collect();
        for bits in [6u32, 7, 8, 9, 10] {
            for len in [0usize, 15, 16, 17, 31, 32, 33, 1000, 200_000] {
                let s = anchors_scalar(&data[..len], bits);
                #[cfg(target_arch = "x86_64")]
                if has_avx2() {
                    let a = unsafe { anchors_avx2(&data[..len], bits) };
                    assert_eq!(a, s, "bits={bits} len={len}");
                }
            }
        }
    }

    /// Picks depend on the content only, whatever order blocks come in and whichever thread
    /// is late, end two epochs back, and never chain deeper than one level per SPAN.
    #[test]
    fn picks_do_not_depend_on_timing() {
        const N: usize = 60;
        const B: usize = 4 << 20;
        // blocks that repeat one of three stretches, so every one has a reference to take
        let part = |seed: u64| -> Vec<u8> {
            let mut x = seed;
            (0..B)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                })
                .collect()
        };
        let an: Vec<Vec<(u32, u64)>> = (1..4u64).map(|s| anchors(&part(s * 0x9E37_79B9))).collect();
        let run = |threads: usize| -> Vec<Option<(u64, u64, u32)>> {
            let f = Finder::new(1 << 30);
            let next = std::sync::atomic::AtomicUsize::new(0);
            let out = Mutex::new(vec![None; N]);
            std::thread::scope(|sc| {
                for t in 0..threads {
                    let (f, next, out, an) = (&f, &next, &out, &an);
                    sc.spawn(move || {
                        loop {
                            let k = next.fetch_add(1, Relaxed);
                            if k >= N {
                                break;
                            }
                            if (k * 7 + t) % 5 == 0 {
                                std::thread::sleep(std::time::Duration::from_millis(2));
                            }
                            let at = (k * B) as u64;
                            let r = f.pick(k as u64, at, at + B as u64, an[k % 3].clone());
                            out.lock().unwrap()[k] = r;
                        }
                    });
                }
            });
            out.into_inner().unwrap()
        };
        let one = run(1);
        assert!(one.iter().filter(|r| r.is_some()).count() > N / 2);
        let mut level = vec![0u64; N];
        for (k, r) in one.iter().enumerate() {
            let Some((s, e, _)) = *r else { continue };
            let at = (k * B) as u64;
            assert!(e - s <= REF && e <= (at / GAP - 1) * GAP);
            level[k] = 1 + (s as usize / B..(e as usize).div_ceil(B)).map(|j| level[j]).max().unwrap();
            assert!(level[k] <= 1 + at / SPAN, "block {k} level {}", level[k]);
        }
        for threads in [2, 7, 24] {
            assert_eq!(run(threads), one, "{threads} threads");
        }
    }
}
