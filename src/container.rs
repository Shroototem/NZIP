//! Archive format and the parallel block pipeline.
//!
//! ```text
//! header : "NZIP" ver:u8 flags:u8 total_len:u64le window:u64le block_size:varint
//!          [mode:varint, the permission bits, with FLAG_MODE]
//!          (total_len and window, the farthest any block reaches back, are written last:
//!          they are known only at the end)
//! block  : kind:u8 raw_len:varint (1 or more) comp_len:varint crc32:u32le payload[comp_len]
//! end    : kind = 0
//! trailer: crc32:u32le of the header, "NZHC" (archives of older builds have none, and those
//!          builds do not look past the end)
//! LZ payload   : lz stream (lz.rs)
//! ref payload  : back:varint len:varint lz stream whose history is the stream bytes
//!                [start - back, start - back + len) before the block (refs.rs)
//! side record  : kind 10, payload = inner kind (stored / LZ) + data: a folder round's
//!                file list, for the unpacker (not stream bytes)
//! ```
//! Blocks are read, compressed on every core and written in order, so memory stays bounded
//! for any input size. A block depends at most on one earlier stretch of the stream within
//! the header's window (refs.rs); the decoder picks its own thread count from its free RAM
//! and always gets identical bytes.

use crate::codec::is_high_entropy;
use crate::par;
use std::io::{self, Read, Seek, Write};

pub const MAGIC: &[u8; 4] = b"NZIP";
pub const VERSION: u8 = 25;
/// Ends the trailer. Without one an archive ends in KIND_END, a 0.
const TRAILER: &[u8; 4] = b"NZHC";
/// Oldest version that still unpacks (23: no permissions).
const OLDEST: u8 = 23;
pub const FLAG_DIR: u8 = 1;
/// The archive keeps permissions: the packed file's or folder's follow in the header.
const FLAG_MODE: u8 = 2;

const KIND_END: u8 = 0;
const KIND_STORED: u8 = 1;
const KIND_LZ: u8 = 5;
/// LZ block whose matches may also copy from an earlier stretch of the stream.
const KIND_REF: u8 = 6;
/// Oodle Kraken/Mermaid lossless transcoded block (oodle.rs).
const KIND_OODLE: u8 = 7;
/// Side record (not stream bytes): a folder round's manifest, for the unpacker; payload
/// = inner kind (KIND_STORED / KIND_LZ) + data.
const KIND_SIDE: u8 = 10;
/// Largest side record.
const MAX_SIDE: usize = 1 << 30;

pub struct Options {
    pub threads: usize,
    pub verbose: bool,
}

pub fn write_varint(w: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 127) as u8;
        v >>= 7;
        if v == 0 {
            w.push(b);
            return;
        }
        w.push(b | 128);
    }
}

pub fn read_varint<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let mut b = [0u8];
        r.read_exact(&mut b)?;
        v |= ((b[0] & 127) as u64) << shift;
        if b[0] < 128 {
            return Ok(v);
        }
    }
    Err(bad("bad varint"))
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

/// Peak bytes one worker needs for a block of `len` (compress or decompress).
pub fn block_mem(len: usize) -> u64 {
    len as u64 * 3 + (1 << 20)
}

/// Default block size. Blocks are independent (no matches across them), so bigger ones
/// compress a little better but leave cores idle on small inputs.
pub const BLOCK_SIZE: usize = 4 << 20;

/// Blocks that can be in flight within the memory budget (at least 1).
pub fn fit_threads(want: usize, per_block: u64) -> usize {
    let fit = (crate::sys::mem_budget() / per_block.max(1)) as usize;
    want.min(fit).max(1)
}

struct Packed {
    kind: u8,
    raw_len: usize,
    crc: u32,
    data: Vec<u8>,
    note: &'static str,
    ref_back: u64,
}

fn stored(data: &[u8], crc: u32, note: &'static str) -> Packed {
    let mut v = crate::pool::take(data.len());
    v.extend_from_slice(data);
    Packed { kind: KIND_STORED, raw_len: data.len(), crc, data: v, note, ref_back: 0 }
}

/// CPU use (percent of the threads) under which blocks get the strong match finder.
const LOAD_PCT: u64 = 50;
/// How long the disk must have left to read for a block to be strong: a few times a
/// strong block's time.
const DISK_LEFT_US: u64 = 300_000;

/// The process's CPU use over the last stretch of wall time (about WINDOW_US).
struct Load {
    cap: u64,
    max_pct: u64,
    /// (wall, cpu) µs at the window's start, and the use measured over the last window
    at: Option<(std::time::Instant, u64)>,
    pct: u64,
}

/// Long enough to average over the bursts in which planned rounds hand out their blocks.
const WINDOW_US: u64 = 1_000_000;

impl Load {
    fn new(threads: usize, max_pct: u64) -> Load {
        Load { cap: threads as u64, max_pct, at: crate::sys::cpu_time_us().map(|c| (std::time::Instant::now(), c)), pct: 100 }
    }

    /// Whether the use is under the share (false while unknown: the first window).
    fn low(&mut self) -> bool {
        let Some((t0, c0)) = self.at else { return false };
        let w = t0.elapsed().as_micros() as u64;
        if w >= WINDOW_US {
            let Some(c) = crate::sys::cpu_time_us() else { return false };
            self.pct = c.saturating_sub(c0) * 100 / (w * self.cap).max(1);
            self.at = Some((std::time::Instant::now(), c));
        }
        self.pct < self.max_pct
    }
}

/// `strong`: with the slower match finder (cores are idle otherwise).
/// `oodle_hint`: `Some(true/false)` if `looks_like_oodle(data)` was already checked by the caller.
fn pack_block(data: &[u8], threads: usize, strong: bool, oodle_hint: Option<bool>) -> Packed {
    let crc = crate::codec::crc32_par(data, threads);
    if data.is_empty() {
        return stored(data, crc, "");
    }
    if oodle_hint.unwrap_or_else(|| crate::oodle::looks_like_oodle(data)) {
        match crate::oodle::compress(data) {
            crate::oodle::OodleOutcome::Compressed(z) => {
                return Packed { kind: KIND_OODLE, raw_len: data.len(), crc, data: z, note: "oodle", ref_back: 0 };
            }
            crate::oodle::OodleOutcome::Incompressible => {
                if let Some(z) = crate::lz::compress_sparse(data, 0).filter(|z| z.len() < data.len()) {
                    return Packed { kind: KIND_LZ, raw_len: data.len(), crc, data: z, note: "repeats", ref_back: 0 };
                }
                return stored(data, crc, "incompressible");
            }
            crate::oodle::OodleOutcome::NotOodle => {}
        }
    }
    // Already-compressed data (JPEG, MP4, zip, ...) looks random: only long repeats in it
    // pay (the same zip entry twice), else it is stored at memcpy speed.
    if is_high_entropy(data, 1 << 20, 7990) {
        if let Some(z) = crate::lz::compress_sparse(data, 0).filter(|z| z.len() < data.len()) {
            return Packed { kind: KIND_LZ, raw_len: data.len(), crc, data: z, note: "repeats", ref_back: 0 };
        }
        return stored(data, crc, "incompressible");
    }
    let out = if strong { crate::lz::compress_strong(data) } else { crate::lz::compress(data) };
    if out.len() >= data.len() {
        crate::pool::give(out);
        return stored(data, crc, "expanded");
    }
    Packed { kind: KIND_LZ, raw_len: data.len(), crc, data: out, note: if strong { "lz strong" } else { "lz" }, ref_back: 0 }
}

/// `pack_block` of `data` with history in `buf[..h]` (and `data` appended at `buf[h..]`).
/// When `data` is linked x86-64 code and only a modest share of its anchors matched `hist`
/// (`votes * 5 < n_an`), its branch filter runs on `buf[h..]`: the code then packs better,
/// and the rest still matches the history.
fn pack_ref_buf(buf: &mut Vec<u8>, h: usize, back: u64, data: &[u8], votes: u32, n_an: usize, threads: usize, strong: bool, oodle_hint: Option<bool>) -> Packed {
    if data.is_empty() {
        return pack_block(data, threads, strong, oodle_hint);
    }
    let crc = crate::codec::crc32_par(data, threads);
    if (votes as usize) * 5 < n_an && oodle_hint.unwrap_or_else(|| crate::oodle::looks_like_oodle(data)) {
        if let crate::oodle::OodleOutcome::Compressed(z) = crate::oodle::compress(data) {
            return Packed { kind: KIND_OODLE, raw_len: data.len(), crc, data: z, note: "oodle", ref_back: 0 };
        }
    }
    buf.extend_from_slice(data);
    let random = is_high_entropy(data, 1 << 20, 7990);
    let flt = if !random && (votes as usize) * 5 < n_an {
        crate::filter::detect_filter(data)
    } else {
        crate::filter::FILTER_NONE
    };
    if flt != crate::filter::FILTER_NONE {
        crate::filter::encode(flt, &mut buf[h..]);
    }
    let z = if random {
        match crate::lz::compress_sparse(buf, h) {
            Some(z) => z,
            None => return stored(data, crc, "incompressible"),
        }
    } else {
        crate::lz::compress_from_filtered(buf, h, strong, flt)
    };
    let mut out = crate::pool::take(z.len() + 12);
    write_varint(&mut out, back);
    write_varint(&mut out, h as u64);
    out.extend_from_slice(&z);
    crate::pool::give(z);
    if out.len() >= data.len() {
        crate::pool::give(out);
        return stored(data, crc, "expanded");
    }
    Packed { kind: KIND_REF, raw_len: data.len(), crc, data: out, note: if strong { "ref strong" } else { "ref" }, ref_back: back }
}

pub struct Stats {
    pub in_bytes: u64,
    pub out_bytes: u64,
    pub blocks: usize,
    /// largest block actually written
    pub largest: u64,
}

/// Input of `compress`: a stream read at any offset, from any thread (each block worker
/// reads its own block, so reading runs on every core). A folder's stream grows while it
/// is packed (archive.rs plans it round by round).
pub trait Source: Sync {
    /// Fills `buf` with the bytes at `off` (an error if they are not all there).
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()>;
    /// Waits until the bytes up to and past `upto` are known, or the stream is complete;
    /// then its length, if it is complete.
    fn wait(&self, upto: u64) -> io::Result<Option<u64>>;
    /// Block cuts strictly between `from` and `to`: (offset, CUT_*). Complete for any range
    /// that `wait` has covered.
    fn cuts(&self, from: u64, to: u64) -> Vec<(u64, u8)>;
    /// Whether the disk will still be reading for `us` microseconds or more (at its rate
    /// so far); false where unknown.
    fn reading_for(&self, _us: u64) -> bool {
        false
    }
    /// Dev statistics: the block of stream bytes [at, at + len) packed to `packed` bytes.
    #[cfg(feature = "tune")]
    fn block_done(&self, _at: u64, _len: usize, _packed: usize) {}
    /// Side records from the `from`-th on, as far as known: (stream offset, bytes). Each
    /// goes into the archive before the block holding that offset (a folder round's
    /// manifest, before the round's bytes). Known for any offset that `wait` has covered.
    fn sides(&self, _from: usize) -> Vec<(u64, std::sync::Arc<Vec<u8>>)> {
        Vec::new()
    }
    /// The bytes at `off` where they already sit in memory in one piece (a folder round's
    /// bytes), so the block is packed from there without a copy; None: use `read_at`.
    fn slice(&self, _off: u64, _len: usize) -> Option<Held> {
        None
    }
}

/// Bytes kept in memory by a `Source` (see `Source::slice`).
pub type Held = Box<dyn std::ops::Deref<Target = [u8]> + Send + Sync>;

/// Where `decompress` writes: the stream, and side records (folder manifests).
pub trait Sink: Write {
    fn side(&mut self, _: &[u8]) -> io::Result<()> {
        Err(bad("unexpected folder manifest"))
    }
    /// A decoded block (shared ownership, so a sink or ring can keep it without copying).
    fn block(&mut self, d: std::sync::Arc<crate::pool::Buf>) -> io::Result<()> {
        self.write_all(&d)
    }
    /// Memory the sink may hold (blocks kept or queued), taken from the budget first.
    fn holds(&self) -> u64 {
        0
    }
}

impl<S: Sink + ?Sized> Sink for &mut S {
    fn side(&mut self, d: &[u8]) -> io::Result<()> {
        (**self).side(d)
    }
    fn block(&mut self, d: std::sync::Arc<crate::pool::Buf>) -> io::Result<()> {
        (**self).block(d)
    }
    fn holds(&self) -> u64 {
        (**self).holds()
    }
}
/// testing: side records are checked (CRC) and dropped
impl Sink for io::Sink {
    fn side(&mut self, _: &[u8]) -> io::Result<()> {
        Ok(())
    }
    fn block(&mut self, _: std::sync::Arc<crate::pool::Buf>) -> io::Result<()> {
        Ok(())
    }
}
impl Sink for Vec<u8> {}

impl Source for Vec<u8> {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        let s = self.get(off as usize..off as usize + buf.len()).ok_or(io::ErrorKind::UnexpectedEof)?;
        buf.copy_from_slice(s);
        Ok(())
    }
    fn wait(&self, _: u64) -> io::Result<Option<u64>> {
        Ok(Some(self.len() as u64))
    }
    fn cuts(&self, _: u64, _: u64) -> Vec<(u64, u8)> {
        Vec::new()
    }
}

/// A file starts here: a block may end here.
pub const CUT_FILE: u8 = 0;
/// The kind of data changes here (another file type, an ELF section): a block that holds
/// enough ends here.
pub const CUT_TYPE: u8 = 1;

/// One file of known length.
pub struct FileSource(pub std::fs::File, pub u64);

impl Source for FileSource {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        crate::sys::read_at(&self.0, buf, off)
    }
    fn wait(&self, _: u64) -> io::Result<Option<u64>> {
        Ok(Some(self.1))
    }
    fn cuts(&self, _: u64, _: u64) -> Vec<(u64, u8)> {
        Vec::new()
    }
}

/// Compresses `input` into `out`; the header gets the stream length at the end.
/// `mode`: the packed file's or folder's own permission bits (None: none are kept).
pub fn compress<W: Write + Seek + Send>(input: &dyn Source, flags: u8, mode: Option<u32>, mut out: W, o: &Options) -> io::Result<Stats> {
    let bs = BLOCK_SIZE;
    let threads = o.threads.max(1);
    // blocks in flight: limited by free RAM
    let workers = fit_threads(threads, block_mem(bs));
    let mut hdr = Vec::new();
    hdr.extend_from_slice(MAGIC);
    hdr.push(VERSION);
    hdr.push(flags | if mode.is_some() { FLAG_MODE } else { 0 });
    let total_at = hdr.len();
    hdr.extend_from_slice(&[0; 8]); // the stream length, written at the end
    hdr.extend_from_slice(&[0; 8]); // exact max reference back-distance used, written at the end
    write_varint(&mut hdr, bs as u64);
    if let Some(m) = mode {
        write_varint(&mut hdr, m as u64);
    }
    let mut window = crate::refs::window();
    let known_total = input.wait(0).ok().flatten();
    // no ring and table for a stream too short to have references
    if window > 0 {
        if let Some(kt) = known_total {
            if kt <= 2 * crate::refs::min_gap() {
                window = 0;
            } else {
                window = window.min(kt);
            }
        }
    }
    // Single-block fast path for small non-directory inputs (<= BLOCK_SIZE): skips spawning
    // `nz-write` and up to `workers` pipeline threads for 3-4x lower latency on small files.
    if (flags & FLAG_DIR) == 0 && window == 0 && known_total.is_some_and(|kt| kt <= bs as u64) && input.sides(0).is_empty() {
        let total = known_total.unwrap() as usize;
        out.write_all(&hdr)?;
        let mut st = Stats { in_bytes: 0, out_bytes: hdr.len() as u64, blocks: 0, largest: 0 };
        if total > 0 {
            let strong_mode = crate::sys::dev_num("NZ_STRONG", 1u32);
            let strong = strong_mode == 2;
            let p = if let Some(b) = input.slice(0, total) {
                pack_block(&b, 1, strong, None)
            } else {
                let mut b = vec![0u8; total];
                input.read_at(0, &mut b)?;
                pack_block(&b, 1, strong, None)
            };
            let mut bh = Vec::with_capacity(24);
            bh.push(p.kind);
            write_varint(&mut bh, p.raw_len as u64);
            write_varint(&mut bh, p.data.len() as u64);
            bh.extend_from_slice(&p.crc.to_le_bytes());
            out.write_all(&bh)?;
            out.write_all(&p.data)?;
            st.out_bytes += (bh.len() + p.data.len()) as u64;
            st.in_bytes = p.raw_len as u64;
            st.blocks = 1;
            st.largest = p.raw_len as u64;
            if o.verbose {
                eprintln!("  block {:>4}: {:>11} -> {:>11} {}", st.blocks, p.raw_len, p.data.len(), p.note);
            }
            crate::progress::block(p.raw_len as u64, p.data.len() as u64);
            crate::pool::give(p.data);
        }
        out.write_all(&[KIND_END])?;
        st.out_bytes += 1;
        hdr[total_at..total_at + 8].copy_from_slice(&st.in_bytes.to_le_bytes());
        hdr[total_at + 8..total_at + 16].copy_from_slice(&0u64.to_le_bytes());
        out.write_all(&crate::codec::crc32(&hdr).to_le_bytes())?;
        out.write_all(TRAILER)?;
        st.out_bytes += 8;
        out.seek(io::SeekFrom::Start(0))?;
        out.write_all(&hdr)?;
        out.seek(io::SeekFrom::End(0))?;
        out.flush()?;
        return Ok(st);
    }
    // Avoid spawning more worker threads than blocks on medium single-file inputs
    let workers = if (flags & FLAG_DIR) == 0 {
        if let Some(kt) = known_total {
            workers.min(kt.div_ceil(bs as u64).max(1) as usize)
        } else {
            workers
        }
    } else {
        workers
    };
    out.write_all(&hdr)?;
    let mut st = Stats { in_bytes: 0, out_bytes: hdr.len() as u64, blocks: 0, largest: 0 };
    // a preferred cut is taken once the block holds at least this much
    let min_fill = (bs as u64 / 4).min(4 << 20).max(1);
    let mut pos = 0u64;

    let mut eof = false;
    let mut nblock = 0usize;
    let verbose = o.verbose;
    // finished blocks wait for a slow one before them (they are written in order): let
    // more of them wait, as RAM allows, so the threads keep working meanwhile
    let spare = crate::sys::mem_budget().saturating_sub(workers as u64 * block_mem(bs));
    let ahead = ((spare / bs as u64) as usize).clamp(workers, 4 * workers);
    // blocks are written on a thread of their own: writing hundreds of MB is serial work
    // that would otherwise hold up handing out the next blocks
    let (tx, rx) = par::channel::<(u64, Packed)>(ahead);
    // the newest stream bytes and the anchors, for reference blocks
    let refs = (window > 0).then(|| (crate::refs::Ring::new(window, (workers + ahead + 2) as u64 * bs as u64), crate::refs::Finder::new(window)));
    let refs = &refs;
    let stm = &mut st;
    std::thread::scope(|sc| {
        let writer = par::spawn_in(sc, "nz-write", move || -> io::Result<()> {
            let put = |out: &mut W, p: &Packed| -> io::Result<u64> {
                let mut h = Vec::with_capacity(24);
                h.push(p.kind);
                write_varint(&mut h, p.raw_len as u64);
                write_varint(&mut h, p.data.len() as u64);
                h.extend_from_slice(&p.crc.to_le_bytes());
                out.write_all(&h)?;
                out.write_all(&p.data)?;
                Ok((h.len() + p.data.len()) as u64)
            };
            // side records up to (not including) offset `end` go in first
            let mut next_side = 0usize;
            let mut sides = |out: &mut W, end: Option<u64>, stm: &mut Stats| -> io::Result<()> {
                for (at, m) in input.sides(next_side) {
                    if end.is_some_and(|e| at >= e) {
                        break;
                    }
                    let z = crate::lz::compress(&m);
                    let mut data = Vec::with_capacity(z.len().min(m.len()) + 1);
                    if z.len() < m.len() {
                        data.push(KIND_LZ);
                        data.extend_from_slice(&z);
                    } else {
                        data.push(KIND_STORED);
                        data.extend_from_slice(&m);
                    }
                    let p = Packed { kind: KIND_SIDE, raw_len: m.len(), crc: crate::codec::crc32(&m), data, note: "manifest", ref_back: 0 };
                    stm.out_bytes += put(out, &p)?;
                    next_side += 1;
                }
                Ok(())
            };
            let mut max_back = 0u64;
            for (at, p) in rx {
                sides(&mut out, Some(at + p.raw_len as u64), stm)?;
                stm.out_bytes += put(&mut out, &p)?;
                stm.in_bytes += p.raw_len as u64;
                stm.blocks += 1;
                stm.largest = stm.largest.max(p.raw_len as u64);
                max_back = max_back.max(p.ref_back);
                if verbose {
                    eprintln!("  block {:>4}: {:>11} -> {:>11} {}", stm.blocks, p.raw_len, p.data.len(), p.note);
                }
                crate::pool::give(p.data);
            }
            sides(&mut out, None, stm)?;
            out.write_all(&[KIND_END])?;
            stm.out_bytes += 1;
            // the stream length and exact max reference window into the header
            hdr[total_at..total_at + 8].copy_from_slice(&stm.in_bytes.to_le_bytes());
            hdr[total_at + 8..total_at + 16].copy_from_slice(&max_back.to_le_bytes());
            out.write_all(&crate::codec::crc32(&hdr).to_le_bytes())?;
            out.write_all(TRAILER)?;
            stm.out_bytes += 8;
            out.seek(io::SeekFrom::Start(0))?;
            out.write_all(&hdr)?;
            out.seek(io::SeekFrom::End(0))?;
            out.flush()
        });
        // whether the cores are mostly idle (see `Load`). Dev override NZ_STRONG: 0 never,
        // 2 always
        let max_pct = crate::sys::dev_num("NZ_IDLE", LOAD_PCT);
        let load = std::sync::Mutex::new(Load::new(threads, max_pct));
        let strong_mode = crate::sys::dev_num("NZ_STRONG", 1u32);
        let r = par::pipeline(
            workers,
            ahead,
            false,
            || {
                if eof {
                    return Ok(None);
                }
                let end = pos + bs as u64;
                // the bytes up to the block's farthest end must be planned (or the stream
                // complete), so the cut below never depends on timing
                let fin = input.wait(end)?;
                let ahead = input.cuts(pos, end);
                // a change of file type ends the block (once it holds min_fill); otherwise the
                // block takes as many whole files as fit, cutting a file only if it must
                let want = match ahead.iter().find(|c| c.1 == CUT_TYPE && c.0 >= pos + min_fill) {
                    Some(c) => c.0 - pos,
                    None if fin.is_some_and(|t| end >= t) => bs as u64,
                    None => ahead.iter().filter(|c| c.0 >= pos + bs as u64 / 2).last().map_or(bs as u64, |c| c.0 - pos),
                };
                let want = fin.map_or(want, |t| want.min(t.saturating_sub(pos))) as usize;
                if want == 0 {
                    eof = true;
                    return Ok(None);
                }
                let at = pos;
                pos += want as u64;
                nblock += 1;
                // strong blocks only while the disk has a while left to read: a strong block
                // still running when the reading ends would end the run late
                let tail = !input.reading_for(DISK_LEFT_US);
                Ok(Some((at, want, tail, nblock as u64 - 1)))
            },
            |(at, want, tail, k): (u64, usize, bool, u64)| -> io::Result<(u64, Packed)> {
                // cores idle meanwhile (blocks wait on the disk): this block gets the strong
                // match finder. Idle is measured as the process's CPU time over the last
                // stretch of wall time (cores in use come and go in bursts, as each planned
                // round hands out its blocks at once): strong while under a share of the
                // cores. Strong blocks raise the share, so it settles near that share.
                let strong = match strong_mode {
                    0 => false,
                    2 => true,
                    _ => !tail && load.lock().unwrap().low(),
                };
                // one read buffer and one ref assembly buffer per thread, reused: fresh ones
                // would be faulted in page by page or reallocated on every ref block
                thread_local! {
                    static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                    static REF_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                // the block's bytes into the ring, then its turn to pick a reference
                // (a block that cannot be read still takes both, so none waits on it)
                // (reading, the ring and the pick run before the block takes its CPU token:
                // blocks reach their pick in stream order, none waiting on one that waits
                // for a token)
                let pack = |b: &[u8]| -> Packed {
                    let Some((ring, fd)) = refs else { return par::with_token(|| pack_block(b, threads, strong, None)) };
                    ring.put(at, b);
                    // Oodle ciphertext blocks are transcoded independently by KIND_OODLE and never
                    // benefit from ciphertext-level refs anchors; skipping anchor hashing/waiting
                    // here is 100% deterministic and eliminates wasted refs work on .ucas/.pak streams.
                    let is_oodle = crate::oodle::looks_like_oodle(b);
                    if is_oodle {
                        fd.pick(k, at, at + b.len() as u64, Vec::new());
                        return par::with_token(|| pack_block(b, threads, strong, Some(true)));
                    }
                    #[cfg(feature = "tune")]
                    let t0 = std::time::Instant::now();
                    let an = crate::refs::anchors(b);
                    let n_an = an.len();
                    #[cfg(feature = "tune")]
                    crate::refs::tick(0, t0);
                    let pick = fd.pick(k, at, at + b.len() as u64, an);
                    match pick {
                        Some((s, e, votes)) => REF_BUF.with(|rb| {
                            let mut rb = rb.borrow_mut();
                            let need = (e - s) as usize + b.len();
                            rb.clear();
                            if rb.capacity() < need {
                                rb.reserve(need);
                            }
                            ring.get_into(s, e, false, &mut rb);
                            let h = rb.len();
                            par::with_token(|| pack_ref_buf(&mut rb, h, at - s, b, votes, n_an, threads, strong, Some(false)))
                        }),
                        None => par::with_token(|| pack_block(b, threads, strong, Some(false))),
                    }
                };
                let failed = |e: io::Error| -> io::Error {
                    if let Some((ring, fd)) = refs {
                        ring.skip(at, at + want as u64);
                        fd.pick(k, at, at + want as u64, Vec::new());
                    }
                    e
                };
                if let Some(b) = input.slice(at, want) {
                    let p = pack(&b);
                    #[cfg(feature = "tune")]
                    input.block_done(at, want, p.data.len());
                    crate::progress::block(want as u64, p.data.len() as u64);
                    return Ok((at, p));
                }
                BUF.with(|buf| {
                    let mut b = buf.borrow_mut();
                    if b.len() < want {
                        b.resize(want, 0);
                    }
                    let slice = &mut b[..want];
                    input.read_at(at, slice).map_err(failed)?;
                    let p = pack(slice);
                    #[cfg(feature = "tune")]
                    input.block_done(at, want, p.data.len());
                    crate::progress::block(want as u64, p.data.len() as u64);
                    Ok((at, p))
                })
            },
            |p: io::Result<(u64, Packed)>| tx.send(p?).map_err(|_| io::Error::other("writer stopped")),
        );
        drop(tx);
        #[cfg(feature = "tune")]
        crate::refs::report();
        let w = writer.join().unwrap_or_else(|_| Err(io::Error::other("writer panicked")));
        // a writer error explains a "writer stopped" from the pipeline
        w.and(r)
    })?;
    Ok(st)
}

pub struct Header {
    /// permission bits of the packed file or folder, if the archive keeps any
    pub mode: Option<u32>,
    pub flags: u8,
    pub total: u64,
    pub block_size: u64,
    /// how far back reference blocks reach (0: none)
    pub window: u64,
}

pub fn read_header<R: Read>(r: &mut R) -> io::Result<Header> {
    let mut m = [0u8; 4];
    r.read_exact(&mut m)?;
    if &m != MAGIC {
        return Err(bad("not an nzip archive"));
    }
    let ver = read_u8(r)?;
    if !(OLDEST..=VERSION).contains(&ver) {
        return Err(bad(&format!("archive version {ver} is not supported (this build reads {OLDEST} to {VERSION})")));
    }
    let flags = read_u8(r)?;
    let mut t = [0u8; 8];
    r.read_exact(&mut t)?;
    let total = u64::from_le_bytes(t);
    r.read_exact(&mut t)?;
    let window = u64::from_le_bytes(t);
    let block_size = read_varint(r)?;
    let mode = if flags & FLAG_MODE != 0 { Some(read_varint(r)?) } else { None };
    if window > 1 << 40 || mode.is_some_and(|m| m > 0o7777) {
        return Err(bad("corrupt archive header"));
    }
    Ok(Header { mode: mode.map(|m| m as u32), flags, total, block_size, window })
}

/// Archive bytes readable at any offset, so every worker reads its own blocks.
pub trait At: Sync {
    fn size(&self) -> u64;
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()>;
    /// Direct slice access when the archive already sits in memory (zero-copy).
    fn slice(&self, _off: u64, _len: usize) -> Option<&[u8]> {
        None
    }
}

/// An open archive file and its length.
pub struct AtFile(pub std::fs::File, pub u64);

impl At for AtFile {
    fn size(&self) -> u64 {
        self.1
    }
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        crate::sys::read_at(&self.0, buf, off)
    }
}

impl At for Vec<u8> {
    fn size(&self) -> u64 {
        self.len() as u64
    }
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        let s = usize::try_from(off).ok().and_then(|o| self.get(o..o.checked_add(buf.len())?)).ok_or(io::ErrorKind::UnexpectedEof)?;
        buf.copy_from_slice(s);
        Ok(())
    }
    fn slice(&self, off: u64, len: usize) -> Option<&[u8]> {
        let o = usize::try_from(off).ok()?;
        self.get(o..o.checked_add(len)?)
    }
}

/// Whether `p` is an nzip archive (of any version), whatever its name.
pub fn is_archive(p: &std::path::Path) -> bool {
    let mut m = [0; 4];
    p.is_file() && std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut m)).is_ok() && m == *MAGIC
}

/// Reads the archive header; returns it and the offset of the first block.
pub fn open(input: &dyn At) -> io::Result<(Header, u64)> {
    let mut b = vec![0u8; input.size().min(64) as usize];
    input.read_at(0, &mut b)?;
    let mut r = &b[..];
    let h = read_header(&mut r)?;
    let len = b.len() - r.len();
    let mut end = [0; 8];
    if input.size() >= len as u64 + 8 {
        input.read_at(input.size() - 8, &mut end)?;
        if end[4..] == *TRAILER && end[..4] != crate::codec::crc32(&b[..len]).to_le_bytes() {
            return Err(bad("corrupt archive header"));
        }
    }
    Ok((h, len as u64))
}

/// A block: its header, where its payload is in the archive (`off`) and its bytes in the
/// stream (`p`).
#[derive(Clone, Copy)]
pub struct Blk {
    kind: u8,
    pub raw_len: usize,
    pub comp_len: usize,
    crc: u32,
    off: u64,
    pub p: u64,
}

/// The block at `at` of the archive (None: it ends there), whose bytes are at `sp` of the
/// stream; both move on to the next one.
pub fn next_block(input: &dyn At, at: &mut u64, sp: &mut u64, h: &Header) -> io::Result<Option<Blk>> {
    // kind, two varints and the CRC fit in 25 bytes
    let mut hb = [0u8; 25];
    let size = input.size();
    let n = size.saturating_sub(*at).min(25) as usize;
    input.read_at(*at, &mut hb[..n])?;
    let mut r = &hb[..n];
    let kind = read_u8(&mut r)?;
    if kind == KIND_END {
        return Ok(None);
    }
    let raw_len = read_varint(&mut r)? as usize;
    let comp_len = read_varint(&mut r)? as usize;
    let max = if kind == KIND_SIDE { MAX_SIDE } else { (h.block_size as usize).max(1) };
    if raw_len > max || comp_len > raw_len + (1 << 16) || (raw_len == 0 && kind != KIND_SIDE) {
        return Err(bad("corrupt block header"));
    }
    let mut c = [0u8; 4];
    r.read_exact(&mut c)?;
    let off = *at + (n - r.len()) as u64;
    let b = Blk { kind, raw_len, comp_len, crc: u32::from_le_bytes(c), off, p: *sp };
    *at = off + comp_len as u64;
    if *at > size {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    if kind != KIND_SIDE {
        *sp += raw_len as u64;
    }
    Ok(Some(b))
}

impl Blk {
    /// A side record (not stream bytes).
    pub fn side(&self) -> bool {
        self.kind == KIND_SIDE
    }

    /// The side record's bytes.
    pub fn read_side(&self, input: &dyn At) -> io::Result<Vec<u8>> {
        let mut data = vec![0; self.comp_len];
        input.read_at(self.off, &mut data)?;
        unpack_side(&Raw { kind: self.kind, raw_len: self.raw_len, crc: self.crc, data: &data })
    }

    /// The stream bytes the block copies from, if it is a reference block.
    pub fn refers_to(&self, input: &dyn At, h: &Header) -> io::Result<Option<(u64, u64)>> {
        if self.kind != KIND_REF {
            return Ok(None);
        }
        let mut b = [0u8; 20];
        let n = self.comp_len.min(20);
        input.read_at(self.off, &mut b[..n])?;
        stretch(&mut &b[..n], self.p, h.window).map(Some)
    }
}

/// Reads the stretch of the stream a reference block at `p` copies from: within the window,
/// wholly before the block.
fn stretch(r: &mut &[u8], p: u64, window: u64) -> io::Result<(u64, u64)> {
    let back = read_varint(r)?;
    let len = read_varint(r)?;
    if back > p || back > window || len > back || len > crate::refs::REF {
        return Err(bad("corrupt block"));
    }
    Ok((p - back, p - back + len))
}

struct Raw<'a> {
    kind: u8,
    raw_len: usize,
    crc: u32,
    data: &'a [u8],
}

fn unpack_payload(kind: u8, data: &[u8], raw_len: usize) -> Result<Vec<u8>, String> {
    match kind {
        KIND_STORED => {
            let mut v = crate::pool::take(data.len());
            v.extend_from_slice(data);
            Ok(v)
        }
        KIND_LZ => crate::lz::decompress(data, raw_len),
        KIND_OODLE => crate::oodle::decompress(data, raw_len),
        _ => Err("unknown block kind".into()),
    }
}

fn unpack_side(b: &Raw<'_>) -> io::Result<Vec<u8>> {
    let (&inner, data) = b.data.split_first().ok_or_else(|| bad("corrupt manifest"))?;
    let out = match inner {
        KIND_STORED => data.to_vec(),
        KIND_LZ => crate::lz::decompress(data, b.raw_len).map_err(|e| bad(&e))?,
        _ => return Err(bad("corrupt manifest")),
    };
    if out.len() != b.raw_len || crate::codec::crc32(&out) != b.crc {
        return Err(bad("CRC mismatch: archive is corrupt"));
    }
    Ok(out)
}

fn unpack_block(b: &Raw<'_>, p: u64, ring: Option<&crate::refs::DecRing>, threads: usize) -> io::Result<Vec<u8>> {
    let out = if b.kind == KIND_REF {
        let mut r = b.data;
        let ring = ring.ok_or_else(|| bad("corrupt block"))?;
        let (s, e) = stretch(&mut r, p, ring.window)?;
        let hist = ring.get(s, e, true);
        crate::lz::decompress_with(r, &hist, b.raw_len)
    } else {
        unpack_payload(b.kind, b.data, b.raw_len)
    }
    .map_err(|e| bad(&e))?;
    if out.len() != b.raw_len || crate::codec::crc32_par(&out, threads) != b.crc {
        return Err(bad("CRC mismatch: archive is corrupt"));
    }
    Ok(out)
}

/// Decompress the blocks from offset `at` of `input` into `out`. Returns bytes written.
/// The calling thread only walks the block headers; workers read and decode the payloads.
pub fn decompress(input: &dyn At, at: u64, h: &Header, out: &mut dyn Sink, threads: usize) -> io::Result<u64> {
    decompress_blocks(input, None, at, h, out, threads)
}

/// `decompress`, or only the blocks `pick` (in order, with every block they refer to).
pub fn decompress_blocks(input: &dyn At, pick: Option<&[Blk]>, mut at: u64, h: &Header, out: &mut dyn Sink, threads: usize) -> io::Result<u64> {
    let bs = h.block_size as usize;
    let threads = threads.max(1);
    // Single-block fast path for small non-directory archives: skips spawning the worker pool.
    if pick.is_none() && h.window == 0 && (h.flags & FLAG_DIR) == 0 && h.total <= h.block_size {
        let mut written = 0u64;
        let mut sp = 0u64;
        while let Some(Blk { kind, raw_len, crc, off, comp_len, p }) = next_block(input, &mut at, &mut sp, h)? {
            let d = if kind == KIND_STORED && comp_len == raw_len {
                let mut v = crate::pool::take_len(raw_len);
                input.read_at(off, &mut v)?;
                if crate::codec::crc32(&v) != crc {
                    return Err(bad("CRC mismatch: archive is corrupt"));
                }
                crate::pool::Buf::new(v)
            } else if let Some(data) = input.slice(off, comp_len) {
                let v = unpack_block(&Raw { kind, raw_len, crc, data }, p, None, 1)?;
                crate::pool::Buf::new(v)
            } else {
                let mut buf = crate::pool::take_len(comp_len);
                input.read_at(off, &mut buf)?;
                let v = unpack_block(&Raw { kind, raw_len, crc, data: &buf }, p, None, 1);
                crate::pool::give(buf);
                crate::pool::Buf::new(v?)
            };
            crate::progress::block(raw_len as u64, comp_len as u64);
            written += d.len() as u64;
            out.block(d)?;
        }
        out.flush()?;
        return Ok(written);
    }
    // one block per thread, as the memory left beside the sink allows
    let left = crate::sys::mem_budget().saturating_sub(out.holds());
    let mut workers = threads.min((left / block_mem(bs)) as usize).max(1);
    if pick.is_none() && (h.flags & FLAG_DIR) == 0 && h.total > 0 {
        workers = workers.min(h.total.div_ceil(h.block_size.max(1)) as usize).max(1);
    }
    let mut written = 0u64;
    let mut done = false;
    // stream offset of the next block, and the newest stream bytes for reference blocks
    let mut sp = 0u64;
    // When decoding an archive with cross-block references, spawn spare worker threads (still
    // strictly capped to `workers` active CPU tokens!) so if a thread waits in `DecRing::get`
    // and drops its token, another thread immediately decodes the next independent block.
    let pool_workers = if h.window > 0 {
        let want_extra = workers + (workers / 2).max(1);
        want_extra.min((left / block_mem(bs)) as usize).max(workers)
    } else {
        workers
    };
    let ring = (h.window > 0).then(|| crate::refs::DecRing::new(h.window, (pool_workers * 3 + 2) as u64 * bs as u64));
    if let (Some(g), Some(v)) = (&ring, pick) {
        g.skip(v.iter().map(|b| (b.p, b.p + b.raw_len as u64)));
    }
    let ring = &ring;
    let mut nth = 0;
    par::pipeline(
        pool_workers,
        pool_workers * 2,
        true,
        || {
            if done {
                return Ok(None);
            }
            if let Some(v) = pick {
                nth += 1;
                return Ok(v.get(nth - 1).copied());
            }
            let b = next_block(input, &mut at, &mut sp, h)?;
            done = b.is_none();
            Ok(b)
        },
        |Blk { kind, raw_len, crc, off, comp_len, p }: Blk| {
            // Fast zero-copy path for stored blocks: read directly into a pooled output buffer,
            // eliminating the 4 MiB intermediate `IN -> out` memcpy!
            if kind == KIND_STORED && comp_len == raw_len {
                let mut v = crate::pool::take_len(raw_len);
                let r = input.read_at(off, &mut v).and_then(|_| {
                    if crate::codec::crc32_par(&v, threads) != crc {
                        return Err(bad("CRC mismatch: archive is corrupt"));
                    }
                    Ok(v)
                });
                let r = r.map(crate::pool::Buf::new);
                if let Some(g) = ring {
                    match &r {
                        Ok(d) => g.put(p, d.clone()),
                        Err(_) => g.put(p, crate::pool::Buf::new(vec![0; raw_len])),
                    }
                }
                crate::progress::block(raw_len as u64, comp_len as u64);
                return r.map(|d| (false, d));
            }
            // Zero-copy when input already resides in memory (`Vec<u8>`)
            if let Some(data) = input.slice(off, comp_len) {
                if kind == KIND_SIDE {
                    return unpack_side(&Raw { kind, raw_len, crc, data }).map(|d| (true, crate::pool::Buf::new(d)));
                }
                let r = unpack_block(&Raw { kind, raw_len, crc, data }, p, ring.as_ref(), threads).map(crate::pool::Buf::new);
                if let Some(g) = ring {
                    match &r {
                        Ok(d) => g.put(p, d.clone()),
                        Err(_) => g.put(p, crate::pool::Buf::new(vec![0; raw_len])),
                    }
                }
                crate::progress::block(raw_len as u64, comp_len as u64);
                return r.map(|d| (false, d));
            }
            // each worker reads payloads into the same buffer: fresh memory for every
            // block made the kernel fault in new pages while copying
            thread_local! {
                static IN: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            IN.with_borrow_mut(|buf| {
                if buf.len() < comp_len {
                    buf.resize(comp_len, 0);
                }
                let data = &mut buf[..comp_len];
                if kind == KIND_SIDE {
                    input.read_at(off, data)?;
                    return unpack_side(&Raw { kind, raw_len, crc, data }).map(|d| (true, crate::pool::Buf::new(d)));
                }
                let r = input.read_at(off, data).and_then(|_| unpack_block(&Raw { kind, raw_len, crc, data }, p, ring.as_ref(), threads));
                let r = r.map(crate::pool::Buf::new);
                // the ring takes every block (zero-copy Arc clone), a failed one as zeros: none waits on it forever
                if let Some(g) = ring {
                    match &r {
                        Ok(d) => g.put(p, d.clone()),
                        Err(_) => g.put(p, crate::pool::Buf::new(vec![0; raw_len])),
                    }
                }
                crate::progress::block(raw_len as u64, comp_len as u64);
                r.map(|d| (false, d))
            })
        },
        |r: io::Result<(bool, std::sync::Arc<crate::pool::Buf>)>| {
            let (side, d) = r?;
            if side {
                out.side(&d)?;
            } else {
                written += d.len() as u64;
                out.block(d)?;
            }
            Ok(())
        },
    )?;
    out.flush()?;
    Ok(written)
}

pub(crate) mod refs {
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

        /// Marks stream range `[at, end)` complete in the ring without allocating or copying
        /// bytes (used for skipped Oodle blocks that `Finder` also excludes from references).
        pub fn skip(&self, at: u64, end: u64) {
            let mut st = self.st.lock().unwrap();
            st.1.push((at, end));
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
            if an.is_empty() {
                let mut st = self.st.lock().unwrap();
                let i = (k - st.base) as usize;
                if st.blocks.len() <= i {
                    st.blocks.resize(i + 1, None);
                }
                st.blocks[i] = Some(Blk { at, end, voted: true, state: 2, an: Arc::new(Vec::new()) });
                while matches!(st.blocks.front(), Some(Some(b)) if b.state == 2) {
                    st.blocks.pop_front();
                    st.base += 1;
                }
                self.cv.notify_all();
                drop(self.insert_ready(st));
                return None;
            }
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
                let lv = 1 + st.levels.iter().filter(|x| x.2 < u64::MAX && x.0 < e && x.1 > s).map(|x| x.2).max().unwrap_or(0);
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
}
