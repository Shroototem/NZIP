//! Repeated content across the files of a folder, beyond whole-file duplicates.
//!
//! Files are cut into content-defined chunks (gear rolling hash, ~256 bytes on average, so a
//! boundary depends only on the bytes around it and survives insertions earlier in the
//! file). A chunk whose bytes already appeared earlier in the stream becomes a copy of that
//! spot; neighbouring copies merge into runs, and every run is confirmed byte by byte.
//! Unpacking rebuilds copies from the files already written, so they cost no RAM and the
//! compressor never sees them. LZ windows reach megabytes back; this reaches across the
//! whole folder (rebuilt programs, per-profile copies of the same libraries, ...).

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::Path;

const AVG_BITS_DEFAULT: u32 = 8;

/// log2 of the average chunk size (dev override: NZ_CDC).
fn avg_bits() -> u32 {
    #[cfg(feature = "tune")]
    {
        static B: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        return *B.get_or_init(|| crate::sys::dev_num("NZ_CDC", AVG_BITS_DEFAULT));
    }
    #[cfg(not(feature = "tune"))]
    AVG_BITS_DEFAULT
}
/// Smaller files are left whole.
pub const MIN_FILE: u64 = 16 << 10;

/// A piece of a file: bytes carried in the stream, or a copy of `len` bytes from offset
/// `off` of the earlier entry `src` (or of the same file, further back).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seg {
    Lit(u64),
    Copy { src: usize, off: u64, len: u64 },
}

impl Seg {
    pub fn len(&self) -> u64 {
        match *self {
            Seg::Lit(l) => l,
            Seg::Copy { len, .. } => len,
        }
    }
}

const fn gear_table() -> [u64; 256] {
    let mut t = [0u64; 256];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut i = 0;
    while i < 256 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        t[i] = s;
        i += 1;
    }
    t
}

static GEAR: [u64; 256] = gear_table();

/// Content key of a chunk (64-bit; equal keys are only candidates, see `confirm`).
pub fn chunk_key(c: &[u8]) -> u64 {
    let (mut x, mut y) = (0xcbf2_9ce4_8422_2325u64, 0x8422_2325_cbf2_9ce4u64);
    // two independent chains, alternate words each: twice the speed of one chain
    let mut w = c.chunks_exact(16);
    for v in &mut w {
        let a = u64::from_le_bytes(v[..8].try_into().unwrap());
        let b = u64::from_le_bytes(v[8..].try_into().unwrap());
        x = (x ^ a).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
        y = (y ^ b).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(31);
    }
    for &b in w.remainder() {
        x = (x ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    let k = x ^ y.rotate_left(17) ^ (c.len() as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    k ^ (k >> 29)
}

/// End of the chunk starting at `s` in `b` (`last`: no more bytes follow `b`), or None if
/// more bytes are needed to find it. (The plain reference for the chunker's fast path.)
#[cfg(test)]
fn chunk_end(b: &[u8], s: usize, last: bool) -> Option<usize> {
    let bits = avg_bits();
    let (min_chunk, max_chunk) = (1usize << (bits - 2), 1usize << (bits + 3));
    let lim = (s + max_chunk).min(b.len());
    // the hash only depends on the last 64 bytes, so it starts just before MIN_CHUNK
    let mut i = s + min_chunk.saturating_sub(64);
    if i >= lim {
        return if lim - s == max_chunk || last { Some(lim) } else { None };
    }
    let mut h = 0u64;
    while i < lim {
        h = (h << 1).wrapping_add(GEAR[b[i] as usize]);
        i += 1;
        if i - s >= min_chunk && h >> (64 - bits) == 0 {
            return Some(i);
        }
    }
    if lim - s == max_chunk || last { Some(lim) } else { None }
}

/// The chunks of a file in order: (key, length) (the plain reference for `chunk_round`).
#[cfg(test)]
fn chunk_file(p: &Path, size: u64) -> io::Result<Vec<(u64, u32)>> {
    use std::io::Read;
    let mut f = File::open(p)?.take(size);
    let mut out = Vec::with_capacity((size >> avg_bits()) as usize + 1);
    let mut buf = vec![0u8; 4 << 20];
    let mut have = 0usize;
    let mut eof = false;
    loop {
        while !eof && have < buf.len() {
            let n = f.read(&mut buf[have..])?;
            if n == 0 {
                eof = true;
            }
            have += n;
        }
        let b = &buf[..have];
        let mut s = 0;
        while s < have {
            match chunk_end(b, s, eof) {
                Some(e) => {
                    out.push((chunk_key(&b[s..e]), (e - s) as u32));
                    s = e;
                }
                None => break,
            }
        }
        if eof {
            return Ok(out);
        }
        buf.copy_within(s..have, 0);
        have -= s;
    }
}

/// Positions (`base` + index + 1) in `b[from..]` after which the gear hash of the bytes so
/// far has its top `bits` bits clear. The hash only remembers the last 64 bytes, so four
/// lanes, each started 64 bytes early, run side by side (the hash is a serial chain of
/// one shift and one add per byte) and give the same positions as one pass from b[0].
fn gear_cands(b: &[u8], from: usize, bits: u32, base: u64, out: &mut Vec<u64>) {
    // the shift as a constant: with it in a register the loop ran out of registers and
    // kept a hash on the stack (a store and a load in its chain every byte)
    match bits {
        6 => gear_k::<58>(b, from, base, out),
        7 => gear_k::<57>(b, from, base, out),
        8 => gear_k::<56>(b, from, base, out),
        9 => gear_k::<55>(b, from, base, out),
        10 => gear_k::<54>(b, from, base, out),
        11 => gear_k::<53>(b, from, base, out),
        12 => gear_k::<52>(b, from, base, out),
        _ => gear_k::<56>(b, from, base, out),
    }
}

/// `gear_cands` for a hash that must have its top `64 - SH` bits zero.
fn gear_k<const SH: u32>(b: &[u8], from: usize, base: u64, out: &mut Vec<u64>) {
    let g = |h: u64, c: u8| (h << 1).wrapping_add(GEAR[c as usize]);
    let warm = |p: usize| b[p.saturating_sub(64)..p].iter().fold(0u64, |h, &c| g(h, c));
    let q = (b.len() - from) / 4;
    let p = [from, from + q, from + 2 * q, from + 3 * q];
    let (mut h0, mut h1, mut h2, mut h3) = (warm(p[0]), warm(p[1]), warm(p[2]), warm(p[3]));
    let mut v: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::with_capacity((q >> (64 - SH)) * 2 + 8));
    let gt = GEAR.as_ptr();
    let s0 = b[p[0]..].as_ptr();
    for j in 0..q {
        // safety: p[0] + j + 3q < p[3] + q <= b.len(), and a byte indexes the 256 entries
        unsafe {
            h0 = (h0 << 1).wrapping_add(*gt.add(*s0.add(j) as usize));
            h1 = (h1 << 1).wrapping_add(*gt.add(*s0.add(j + q) as usize));
            h2 = (h2 << 1).wrapping_add(*gt.add(*s0.add(j + 2 * q) as usize));
            h3 = (h3 << 1).wrapping_add(*gt.add(*s0.add(j + 3 * q) as usize));
        }
        if (h0 >> SH == 0) | (h1 >> SH == 0) | (h2 >> SH == 0) | (h3 >> SH == 0) {
            push4(&mut v, [h0, h1, h2, h3], base + (p[0] + j) as u64 + 1, q as u64, SH);
        }
    }
    for x in &v {
        out.extend_from_slice(x);
    }
    for (i, &c) in b.iter().enumerate().skip(p[3] + q) {
        h3 = g(h3, c);
        if h3 >> SH == 0 {
            out.push(base + i as u64 + 1);
        }
    }
}

/// The lanes of `hs` at a candidate (lane k is `at + k * q`), out of the hot loop.
#[cold]
#[inline(never)]
fn push4(v: &mut [Vec<u64>; 4], hs: [u64; 4], at: u64, q: u64, sh: u32) {
    for k in 0..4 {
        if hs[k] >> sh == 0 {
            v[k].push(at + k as u64 * q);
        }
    }
}

/// Bytes per chunking job: small enough that a slice stays in cache from reading to
/// hashing to keying.
pub const SLICE: u64 = 4 << 20;

/// One slice's chunks, found as if a chunk began at the slice start: (start, key, len),
/// and the candidate positions (see `chunk_round`).
pub struct SliceChunks {
    starts: Vec<u64>,
    keys: Vec<(u64, u32)>,
    cands: Vec<u64>,
}

/// The bytes [b0, b1) of a file of `size` bytes that `chunk_slice` needs for slice [s, e).
pub fn slice_window(s: u64, e: u64, size: u64) -> (u64, u64) {
    let max_chunk = 1u64 << (avg_bits() + 3);
    (s.saturating_sub(64), (e + max_chunk).min(size))
}

/// The chunks of slice [s, e) of a file of `size` bytes, from its bytes `b` = [b0, b1) (see
/// `slice_window`).
pub fn chunk_slice(b: &[u8], b0: u64, s: u64, e: u64, size: u64) -> SliceChunks {
    let bits = avg_bits();
    let (min_chunk, max_chunk) = (1u64 << (bits - 2), 1u64 << (bits + 3));
    let b1 = b0 + b.len() as u64;
    // candidates in (s, b1]
    let mut cands = Vec::with_capacity(((b1 - s) >> bits) as usize * 2 + 8);
    gear_cands(b, (s - b0) as usize, bits, b0, &mut cands);
    // chunks from s, those that start before e
    let (mut starts, mut keys) = (Vec::new(), Vec::new());
    let mut p0 = s;
    let mut ci = 0;
    while p0 < e {
        while ci < cands.len() && cands[ci] < p0 + min_chunk {
            ci += 1;
        }
        let lim = (p0 + max_chunk).min(size);
        let end = if ci < cands.len() && cands[ci] <= lim { cands[ci] } else { lim };
        starts.push(p0);
        keys.push((chunk_key(&b[(p0 - b0) as usize..(end - b0) as usize]), (end - p0) as u32));
        p0 = end;
    }
    SliceChunks { starts, keys, cands }
}

/// A file's chunks from its slices' (in order; `d`: the file's bytes).
pub fn join(d: &[u8], slices: impl Iterator<Item = SliceChunks>) -> Vec<(u64, u32)> {
    let bits = avg_bits();
    let (min_chunk, max_chunk) = (1u64 << (bits - 2), 1u64 << (bits + 3));
    let size = d.len() as u64;
    let mut keys: Vec<(u64, u32)> = Vec::with_capacity((size >> bits) as usize + 1);
    let mut at = 0u64; // the real chain: next chunk starts here
    for sl in slices {
        // follow the real chain over the slice's candidates until it meets one of the
        // slice's own chunk starts
        let mut ci = 0;
        loop {
            if let Ok(i) = sl.starts.binary_search(&at) {
                keys.extend_from_slice(&sl.keys[i..]);
                let (last_start, last) = (sl.starts[sl.starts.len() - 1], sl.keys[sl.keys.len() - 1]);
                at = last_start + last.1 as u64;
                break;
            }
            if sl.starts.last().is_none_or(|&l| at > l) {
                break; // the chain skipped past this slice's chunk starts
            }
            while ci < sl.cands.len() && sl.cands[ci] < at + min_chunk {
                ci += 1;
            }
            let lim = (at + max_chunk).min(size);
            let end = if ci < sl.cands.len() && sl.cands[ci] <= lim { sl.cands[ci] } else { lim };
            keys.push((chunk_key(&d[at as usize..end as usize]), (end - at) as u32));
            at = end;
        }
    }
    keys
}

/// The slices [s, e) a file of `size` bytes is chunked in.
pub fn slices(size: u64) -> impl Iterator<Item = (u64, u64)> {
    let n = size.div_ceil(SLICE).max(1);
    (0..n).map(move |k| (k * SLICE, ((k + 1) * SLICE).min(size)))
}

/// `chunk_file` for every file of a round at once (its bytes in memory), with the same
/// chunks. A boundary depends only on the 64 bytes before it (the gear hash forgets older
/// bytes) and on the minimum / maximum chunk length since the previous boundary. So every
/// slice of every file is hashed and keyed on its own thread, as if a chunk started at the
/// slice start; joining the slices in order, the real chain soon lands on one of the
/// slice's boundaries, and from there on the slice's chunks are the real ones (the few
/// before are keyed again).
fn chunk_round(round: &[&[u8]], threads: usize) -> Vec<Vec<(u64, u32)>> {
    let jobs: Vec<(usize, u64, u64)> = round.iter().enumerate().flat_map(|(k, d)| slices(d.len() as u64).map(move |(s, e)| (k, s, e))).collect();
    let done: Vec<SliceChunks> = crate::par::map(&jobs, threads, |&(k, s, e)| {
        let size = round[k].len() as u64;
        let (b0, b1) = slice_window(s, e, size);
        chunk_slice(&round[k][b0 as usize..b1 as usize], b0, s, e, size)
    });
    let mut it = done.into_iter();
    round.iter().map(|d| join(d, it.by_ref().take(slices(d.len() as u64).count()))).collect()
}

/// The chunks of each of a round's files (in memory), for `Dedup::round`. Needs nothing
/// from earlier rounds, so the next round is chunked while this one is looked up.
pub fn chunk(round: &[&[u8]], threads: usize) -> Vec<Vec<(u64, u32)>> {
    chunk_round(round, threads)
}

fn read_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    crate::sys::read_at(f, buf, off)
}

/// Chunk index: open addressing over u64 slots holding a 24-bit key fingerprint and the
/// chunk's 40-bit offset (+1) in the files' stream. 8 bytes per chunk, sized from the
/// input and capped by the RAM budget; when full, new chunks are no longer indexed.
/// A fingerprint match is only a candidate (`confirm` compares the bytes).
struct Index {
    slots: Vec<u64>,
    used: usize,
}

impl Index {
    fn new(chunks: u64) -> Index {
        // all shards together: at most a quarter of the RAM budget (this was per shard, so a
        // big folder on a small machine could ask for more than all of its RAM)
        let max = ((crate::sys::mem_budget() / 4 / 8 / SHARDS as u64).max(1 << 17).next_power_of_two() / 2).max(1 << 16);
        let cap = (chunks + chunks / 2).next_power_of_two().clamp(1 << 16, max);
        Index { slots: vec![0; cap as usize], used: 0 }
    }
    #[inline(always)]
    fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let i = key as usize & (self.slots.len() - 1);
            std::arch::x86_64::_mm_prefetch(self.slots.as_ptr().add(i) as *const i8, std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }
    /// The offset of an earlier chunk with this key, else indexes `pos` under it.
    fn find_or_insert(&mut self, key: u64, pos: u64) -> Option<u64> {
        let mask = self.slots.len() - 1;
        let fp = key >> 40;
        let mut i = key as usize & mask;
        loop {
            let v = self.slots[i];
            if v == 0 {
                if self.used < self.slots.len() / 8 * 7 && pos < (1 << 40) - 1 {
                    self.slots[i] = fp << 40 | (pos + 1);
                    self.used += 1;
                }
                return None;
            }
            if v >> 40 == fp {
                return Some((v & ((1 << 40) - 1)) - 1);
            }
            i = (i + 1) & mask;
        }
    }
}

/// Copies from earlier in the same file must be at least this long: short ones break the
/// coder's context for little gain. Small chunks pay off
/// across files, where no coder can reach.
const SELF_MIN: u64 = 8 << 10;

fn push_lit(segs: &mut Vec<Seg>, len: u64) {
    if let Some(Seg::Lit(l)) = segs.last_mut() {
        *l += len;
    } else {
        segs.push(Seg::Lit(len));
    }
}

fn push_copy(segs: &mut Vec<Seg>, src: usize, off: u64, len: u64) {
    if let Some(Seg::Copy { src: s, off: o, len: l }) = segs.last_mut() {
        if *s == src && *o + *l == off {
            *l += len;
            return;
        }
    }
    segs.push(Seg::Copy { src, off, len });
}

/// Files a copy-checking job keeps open at once.
const OPEN_PER_JOB: usize = 16;

/// Index shards (a power of two).
const SHARDS: usize = 64;

/// Repeated chunks across the files of a folder, found round by round in stream order
/// (a round's results are final once `round` returns, so its files can be packed while
/// later rounds are still being read). The answers do not depend on how the files are cut
/// into rounds: every chunk meets the index in stream order either way.
pub struct Dedup {
    shards: Vec<std::sync::Mutex<Index>>,
    /// every file so far: (entry index, path, offset in the file, length; a file too big
    /// for one round comes in several parts), and its offset in the files' stream
    files: Vec<(usize, std::path::PathBuf, u64, u64)>,
    starts: Vec<u64>,
    /// the unpacked bundles so far, by entry: their offsets are in the expanded bytes
    maps: HashMap<usize, std::sync::Arc<crate::unity::Map>>,
    /// their blocks last unpacked to compare copies with
    blocks: std::sync::Arc<crate::unity::Shared>,
    total: u64,
    t0: std::time::Instant,
}

impl Dedup {
    /// `est_total`: about how many bytes all rounds hold (sizes the index).
    pub fn new(est_total: u64) -> Dedup {
        // the index in shards by key: a chunk only meets earlier chunks with its own key, so
        // the shards run in parallel, each in stream order, with the same answers
        let shards = (0..SHARDS).map(|_| std::sync::Mutex::new(Index::new((est_total >> avg_bits()) / SHARDS as u64))).collect();
        Dedup { shards, files: Vec::new(), starts: Vec::new(), maps: HashMap::new(), blocks: std::sync::Arc::new(crate::unity::Shared::new(crate::unity::SHARED_CAP())), total: 0, t0: std::time::Instant::now() }
    }

    /// The pieces of the next files (entry index, path, offset, length: a whole file or a
    /// part of one; in stream order), for each that has at least one copy. Copies only point at pieces that stay literal in
    /// their file, earlier in the stream. `maps`: per file, its unpacking if it is an
    /// unpacked bundle (its `data` and lengths are then the expanded bytes; it never copies
    /// from itself).
    pub fn round(&mut self, round: &[(usize, &Path, u64, u64)], data: &[&[u8]], maps: &[Option<std::sync::Arc<crate::unity::Map>>], chunks: Vec<Vec<(u64, u32)>>, threads: usize) -> io::Result<Vec<Option<Vec<Seg>>>> {
        let o0 = self.files.len();
        for (f, m) in round.iter().zip(maps) {
            if let Some(m) = m {
                self.maps.insert(f.0, m.clone());
            }
        }
        for f in round {
            self.starts.push(self.total);
            self.total += f.3;
            self.files.push((f.0, f.1.to_path_buf(), f.2, f.3));
        }
        let (files, starts, shards, t0, packed, blocks) = (&self.files, &self.starts, &self.shards, self.t0, &self.maps, &self.blocks);
        let shard_of = |key: u64| ((key >> 34) as usize) & (SHARDS - 1);
        let tm = crate::sys::dev_flag("NZ_DDT");
        let lapt = |w: &str| {
            if tm {
                eprintln!("    {w} {}", crate::sys::fixed(t0.elapsed().as_micros(), 1_000_000, 3));
            }
        };
        lapt("chunked");
        // the round's chunks in parts of about equal count (a part may span files or cover
        // part of one big file), each sorted into the shards in order: (key, stream offset,
        // chunk). The parts' first offsets come from one pass over the lengths.
        let counts: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
        let nk: usize = counts.iter().sum();
        let part = nk.div_ceil(threads * 2).max(1 << 14);
        // (file, chunk in file, stream offset, global chunk index) where each part starts
        let mut heads: Vec<(usize, usize, u64, usize)> = Vec::with_capacity(nk / part + 1);
        {
            let mut k = 0usize;
            for (j, c) in chunks.iter().enumerate() {
                let mut at = starts[o0 + j];
                for (i, &(_, len)) in c.iter().enumerate() {
                    if k % part == 0 {
                        heads.push((j, i, at, k));
                    }
                    at += len as u64;
                    k += 1;
                }
            }
        }
        lapt("keys");
        let parts: Vec<Vec<Vec<(u64, u64, u32)>>> = crate::par::map(&heads, threads, |&(mut j, mut i, mut at, k0)| {
            let n = part.min(nk - k0);
            let mut by: Vec<Vec<(u64, u64, u32)>> = vec![Vec::with_capacity(n / SHARDS * 2); SHARDS];
            for k in k0..k0 + n {
                while i >= chunks[j].len() {
                    j += 1;
                    i = 0;
                    at = starts[o0 + j];
                }
                let (key, len) = chunks[j][i];
                by[shard_of(key)].push((key, at, k as u32));
                at += len as u64;
                i += 1;
            }
            by
        });
        lapt("by");
        // per chunk: the earlier position + 1, or 0 (zeroed memory comes free from the OS)
        let mut found_mem = vec![0u64; nk];
        // safety: AtomicU64 has the size and alignment of u64, and found_mem is not used
        // otherwise while `found` lives
        let found: &[std::sync::atomic::AtomicU64] = unsafe { &*(found_mem.as_mut_slice() as *mut [u64] as *const [std::sync::atomic::AtomicU64]) };
        let ids: Vec<usize> = (0..SHARDS).collect();
        crate::par::map(&ids, threads, |&sh| {
            let mut ix = shards[sh].lock().unwrap();
            for p in &parts {
                let v = &p[sh];
                for (i, &(key, at, k)) in v.iter().enumerate() {
                    if let Some(&(next, ..)) = v.get(i + 8) {
                        ix.prefetch(next);
                    }
                    if let Some(pos) = ix.find_or_insert(key, at) {
                        found[k as usize].store(pos + 1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        });
        lapt("hits");
        let mut kbase = Vec::with_capacity(counts.len());
        let mut acc = 0;
        for &c in &counts {
            kbase.push(acc);
            acc += c;
        }
        lapt("found");
        let fis: Vec<usize> = (0..chunks.len()).collect();
        let res = crate::par::map(&fis, threads, |&j| {
            let ch = &chunks[j];
            let fi = o0 + j;
            let mut segs = Vec::new();
            for (i, &(_, len)) in ch.iter().enumerate() {
                let len = len as u64;
                match found[kbase[j] + i].load(std::sync::atomic::Ordering::Relaxed) {
                    0 => push_lit(&mut segs, len),
                    pos1 => {
                        let pos = pos1 - 1;
                        let sf = starts.partition_point(|&x| x <= pos) - 1;
                        push_copy(&mut segs, files[sf].0, files[sf].2 + pos - starts[sf], len);
                    }
                }
            }
            // every copy is kept, even a near one: the LZ coder only sees its own block;
            // short copies within the file go back to it
            let mut kept = Vec::with_capacity(segs.len());
            for g in segs {
                match g {
                    Seg::Copy { src, off, len } => {
                        if src == files[fi].0 && (len < SELF_MIN || packed.contains_key(&src)) {
                            push_lit(&mut kept, len);
                        } else {
                            push_copy(&mut kept, src, off, len);
                        }
                    }
                    Seg::Lit(l) => push_lit(&mut kept, l),
                }
            }
            if kept.iter().any(|g| matches!(g, Seg::Copy { .. })) { Some(kept) } else { None }
        });
        let out = res;
            let path_of = |e: usize| files[files.partition_point(|f| f.0 < e)].1.as_path();
        // every copy is compared with its source on its own: all files' copies, in groups,
        // on every thread (a few big files would leave most threads idle)
        let mut items: Vec<(usize, u64, usize, u64, u64)> = Vec::new(); // (file, at, src, off, len)
        for (fi, segs) in out.iter().enumerate() {
            let mut at = 0u64;
            for g in segs.iter().flatten() {
                if let Seg::Copy { src, off, len } = *g {
                    items.push((o0 + fi, at, src, off, len));
                }
                at += g.len();
            }
        }
        if tm {
            eprintln!("  dedup: {} copies, {} MB to confirm", items.len(), items.iter().map(|i| i.4).sum::<u64>() >> 20);
        }
        // compared in source order: a group reads each source (an unpacked bundle's block)
        // once, not once per copy
        let mut keyed: Vec<(u128, u64)> = items.iter().enumerate().map(|(k, it)| (((it.2 as u128) << 64) | it.3 as u128, k as u64)).collect();
        crate::sys::sort_keyed(&mut keyed);
        let order: Vec<u32> = keyed.iter().map(|k| k.1 as u32).collect();
        let mut groups: Vec<&[u32]> = Vec::new();
        let (mut g0, mut bytes) = (0usize, 0u64);
        for (k, &it) in order.iter().enumerate() {
            bytes += items[it as usize].4;
            if bytes >= 4 << 20 || k - g0 >= 1024 {
                groups.push(&order[g0..=k]);
                (g0, bytes) = (k + 1, 0);
            }
        }
        if g0 < order.len() {
            groups.push(&order[g0..]);
        }
        // bytes [off, off + len) of entry `e` if this round holds them in memory
        // (`round` is ordered by entry index and offset, so binary search finds it in O(log n))
        let in_round = |e: usize, off: u64, len: u64| -> Option<&[u8]> {
            let mut k = round.partition_point(|x| x.0 < e);
            while k < round.len() && round[k].0 == e {
                let (_, _, o, l) = round[k];
                if o <= off && off + len <= o + l {
                    return Some(&data[k][(off - o) as usize..(off - o + len) as usize]);
                }
                k += 1;
            }
            None
        };
        let ok: Vec<Result<Vec<bool>, (usize, io::Error)>> = crate::par::map(&groups, threads, |g| {
            let mut open: HashMap<usize, File> = HashMap::new();
            let mut scratch = vec![0u8; 1 << 20];
            // Small read-ahead buffer for tiny copies from earlier rounds: items are sorted by
            // (src, off), so nearby copies from the same file hit this buffer instead of doing
            // one pread syscall per ~300-byte copy.
            const CBUF: usize = 64 << 10;
            let mut cbuf = vec![0u8; CBUF];
            let mut csrc: usize = usize::MAX;
            let mut coff: u64 = 0;
            let mut clen: usize = 0;
            let mut cache = crate::unity::SharedView { shared: blocks.clone(), packed: Vec::new() };
            let mut r = Vec::with_capacity(g.len());
            for &it in g.iter() {
                let (fi, at, src, off, len) = items[it as usize];
                let j = fi - o0;
                let own = &data[j][at as usize..(at + len) as usize];
                let same = match in_round(src, off, len) {
                    Some(s) => s == own,
                    None => {
                        if !open.contains_key(&src) {
                            // a few handles per job: jobs run on every thread, and the process
                            // may only hold so many files open
                            if open.len() >= OPEN_PER_JOB {
                                open.clear();
                            }
                            open.insert(src, File::open(path_of(src)).map_err(|x| (fi, x))?);
                        }
                        match packed.get(&src) {
                            Some(m) => same_unp(own, m, &open[&src], off, &mut scratch, &mut cache).map_err(|x| (fi, x))?,
                            None if len <= CBUF as u64 => {
                                if csrc == src && off >= coff && off + len <= coff + clen as u64 {
                                    let s0 = (off - coff) as usize;
                                    cbuf[s0..s0 + len as usize] == *own
                                } else {
                                    let n = read_some_at(&open[&src], &mut cbuf, off).map_err(|x| (fi, x))?;
                                    csrc = src;
                                    coff = off;
                                    clen = n;
                                    if n < len as usize {
                                        return Err((fi, io::ErrorKind::UnexpectedEof.into()));
                                    }
                                    cbuf[..len as usize] == *own
                                }
                            }
                            None => same_at(own, &open[&src], off, &mut scratch).map_err(|x| (fi, x))?,
                        }
                    }
                };
                r.push(same);
            }
            Ok(r)
        });
        let mut verdict = vec![false; items.len()];
        for (r, g) in ok.into_iter().zip(&groups) {
            match r {
                Ok(v) => {
                    for (&it, same) in g.iter().zip(v) {
                        verdict[it as usize] = same;
                    }
                }
                Err((fi, e)) => return Err(io::Error::new(e.kind(), format!("{}: {e}", files[fi].1.display()))),
            }
        }
        let mut verdict = verdict.into_iter();
        let res = out
            .into_iter()
            .map(|segs| {
                let segs = segs?;
                let mut kept = Vec::with_capacity(segs.len());
                for g in segs {
                    match g {
                        Seg::Copy { src, off, len } if verdict.next().unwrap_or(false) => push_copy(&mut kept, src, off, len),
                        g => push_lit(&mut kept, g.len()),
                    }
                }
                kept.iter().any(|g| matches!(g, Seg::Copy { .. })).then_some(kept)
            })
            .collect();
        if tm {
            eprintln!("  dedup: confirmed at {}s", crate::sys::fixed(t0.elapsed().as_micros(), 1_000_000, 3));
        }
        if tm {
            eprintln!("  dedup: {} files {} MB so far", self.files.len(), self.total >> 20);
        }
        Ok(res)
    }
}

/// Compares `a` with the same number of expanded bytes at `off` of bundle `b`.
fn same_unp(a: &[u8], m: &crate::unity::Map, b: &File, off: u64, buf: &mut [u8], cache: &mut impl crate::unity::Blocks) -> io::Result<bool> {
    let mut done = 0usize;
    while done < a.len() {
        let k = (a.len() - done).min(buf.len());
        m.read(b, off + done as u64, &mut buf[..k], cache)?;
        if a[done..done + k] != buf[..k] {
            return Ok(false);
        }
        done += k;
    }
    Ok(true)
}

/// Reads up to `buf.len()` bytes at `off` (stops at EOF).
fn read_some_at(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    crate::sys::read_some_at(f, buf, off)
}

/// Compares `a` with the same number of bytes at `off` of `b`.
fn same_at(a: &[u8], b: &File, off: u64, buf: &mut [u8]) -> io::Result<bool> {
    let mut done = 0usize;
    while done < a.len() {
        let k = (a.len() - done).min(buf.len());
        read_at(b, &mut buf[..k], off + done as u64)?;
        if a[done..done + k] != buf[..k] {
            return Ok(false);
        }
        done += k;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    #[test]
    fn big_file_chunks_match() {
        let mut x = 5u64;
        let mut v: Vec<u8> = (0..11_000_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 7) as u8 * 31
            })
            .collect();
        let rep = v[100_000..900_000].to_vec();
        v.extend_from_slice(&rep);
        v.extend(std::iter::repeat_n(0u8, 200_000));
        let p = std::env::temp_dir().join(format!("nzip-dedup-test-{}", std::process::id()));
        std::fs::write(&p, &v).unwrap();
        let a = super::chunk_file(&p, v.len() as u64).unwrap();
        // a file cut in several slices, and small files next to it
        let q = p.with_extension("small");
        std::fs::write(&q, &v[..300_000]).unwrap();
        let b = super::chunk_file(&q, 300_000).unwrap();
        let r = super::chunk_round(&[&v[..], &v[..300_000], &v[..]], 4);
        assert!(r[0] == a && r[1] == b && r[2] == a);
        let _ = std::fs::remove_file(&q);
        let _ = std::fs::remove_file(&p);
    }
}
