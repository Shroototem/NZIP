//! Archive format and the parallel block pipeline.
//!
//! ```text
//! header : "NZIP" ver:u8 flags:u8 total_len:u64le block_size:varint
//!          (total_len is written last: a folder's stream length is known only at the end)
//! block  : kind:u8 raw_len:varint comp_len:varint crc32:u32le payload[comp_len]
//! end    : kind = 0
//! LZ payload   : lz stream (lz.rs)
//! side record  : kind 10, payload = inner kind (stored / LZ) + data: a folder round's
//!                file list, for the unpacker (not stream bytes)
//! ```
//! Blocks are read, compressed on every core and written in order, so memory stays bounded
//! for any input size. Blocks are independent: the decoder picks its own thread count from
//! its free RAM and always gets identical bytes.

use crate::codec::entropy_milli;
use crate::par;
use std::io::{self, Read, Seek, Write};

pub const MAGIC: &[u8; 4] = b"NZIP";
pub const VERSION: u8 = 19;
pub const FLAG_DIR: u8 = 1;

const KIND_END: u8 = 0;
const KIND_STORED: u8 = 1;
const KIND_LZ: u8 = 5;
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
}

fn stored(data: &[u8], crc: u32, note: &'static str) -> Packed {
    Packed { kind: KIND_STORED, raw_len: data.len(), crc, data: data.to_vec(), note }
}

/// CPU use (percent of the threads) under which blocks get the strong match finder.
const LOAD_PCT: u64 = 15;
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

const WINDOW_US: u64 = 100_000;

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
fn pack_block(data: &[u8], threads: usize, strong: bool) -> Packed {
    let crc = crate::codec::crc32_par(data, threads);
    if data.is_empty() {
        return stored(data, crc, "");
    }
    // Already-compressed data (JPEG, MP4, zip, ...) looks random: only long repeats in it
    // pay (the same zip entry twice), else it is stored at memcpy speed.
    let sample = &data[..data.len().min(1 << 20)];
    if entropy_milli(sample) > 7990 && entropy_milli(data) > 7990 {
        if let Some(z) = crate::lz::compress_sparse(data).filter(|z| z.len() < data.len()) {
            return Packed { kind: KIND_LZ, raw_len: data.len(), crc, data: z, note: "repeats" };
        }
        return stored(data, crc, "incompressible");
    }
    let out = if strong { crate::lz::compress_strong(data) } else { crate::lz::compress(data) };
    if out.len() >= data.len() {
        return stored(data, crc, "expanded");
    }
    Packed { kind: KIND_LZ, raw_len: data.len(), crc, data: out, note: if strong { "lz strong" } else { "lz" } }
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
    /// A decoded block (owned, so a sink can keep it without copying).
    fn block(&mut self, d: Vec<u8>) -> io::Result<()> {
        let r = self.write_all(&d);
        crate::pool::give(d);
        r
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
    fn block(&mut self, d: Vec<u8>) -> io::Result<()> {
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
pub fn compress<W: Write + Seek + Send>(input: &dyn Source, flags: u8, mut out: W, o: &Options) -> io::Result<Stats> {
    let bs = BLOCK_SIZE;
    let threads = o.threads.max(1);
    // blocks in flight: limited by free RAM
    let workers = fit_threads(threads, block_mem(bs));
    let mut hdr = Vec::new();
    hdr.extend_from_slice(MAGIC);
    hdr.push(VERSION);
    hdr.push(flags);
    let total_at = hdr.len() as u64;
    hdr.extend_from_slice(&[0; 8]); // the stream length, written at the end
    write_varint(&mut hdr, bs as u64);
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
                    let p = Packed { kind: KIND_SIDE, raw_len: m.len(), crc: crate::codec::crc32(&m), data, note: "manifest" };
                    stm.out_bytes += put(out, &p)?;
                    next_side += 1;
                }
                Ok(())
            };
            for (at, p) in rx {
                sides(&mut out, Some(at + p.raw_len as u64), stm)?;
                stm.out_bytes += put(&mut out, &p)?;
                stm.in_bytes += p.raw_len as u64;
                stm.blocks += 1;
                stm.largest = stm.largest.max(p.raw_len as u64);
                if verbose {
                    eprintln!("  block {:>4}: {:>11} -> {:>11} {}", stm.blocks, p.raw_len, p.data.len(), p.note);
                }
                drop(p);
            }
            sides(&mut out, None, stm)?;
            out.write_all(&[KIND_END])?;
            stm.out_bytes += 1;
            // the stream length into the header
            out.seek(io::SeekFrom::Start(total_at))?;
            out.write_all(&stm.in_bytes.to_le_bytes())?;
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
            true,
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
                Ok(Some((at, want, tail)))
            },
            |(at, want, tail): (u64, usize, bool)| -> io::Result<(u64, Packed)> {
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
                // one read buffer per thread, reused: a fresh one is faulted in page by page
                thread_local!(static BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) });
                if let Some(b) = input.slice(at, want) {
                    let p = pack_block(&b, threads, strong);
                    crate::progress::block(want as u64, p.data.len() as u64);
                    return Ok((at, p));
                }
                BUF.with(|buf| {
                    let mut b = buf.borrow_mut();
                    b.resize(want, 0);
                    input.read_at(at, &mut b)?;
                    let p = pack_block(&b, threads, strong);
                    crate::progress::block(want as u64, p.data.len() as u64);
                    // big blocks (-b): give the memory back between blocks
                    if b.capacity() > 64 << 20 {
                        *b = Vec::new();
                    }
                    Ok((at, p))
                })
            },
            |p: io::Result<(u64, Packed)>| tx.send(p?).map_err(|_| io::Error::other("writer stopped")),
        );
        drop(tx);
        let w = writer.join().unwrap_or_else(|_| Err(io::Error::other("writer panicked")));
        // a writer error explains a "writer stopped" from the pipeline
        w.and(r)
    })?;
    Ok(st)
}

pub struct Header {
    pub flags: u8,
    pub total: u64,
    pub block_size: u64,
}

pub fn read_header<R: Read>(r: &mut R) -> io::Result<Header> {
    let mut m = [0u8; 4];
    r.read_exact(&mut m)?;
    if &m != MAGIC {
        return Err(bad("not an nzip archive"));
    }
    let ver = read_u8(r)?;
    if ver != VERSION {
        return Err(bad(&format!("archive version {ver} is not supported (this build reads {VERSION})")));
    }
    let flags = read_u8(r)?;
    let mut t = [0u8; 8];
    r.read_exact(&mut t)?;
    let total = u64::from_le_bytes(t);
    let block_size = read_varint(r)?;
    Ok(Header { flags, total, block_size })
}

/// Archive bytes readable at any offset, so every worker reads its own blocks.
pub trait At: Sync {
    fn size(&self) -> u64;
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()>;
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
}

/// Reads the archive header; returns it and the offset of the first block.
pub fn open(input: &dyn At) -> io::Result<(Header, u64)> {
    let mut b = vec![0u8; input.size().min(64) as usize];
    input.read_at(0, &mut b)?;
    let mut r = &b[..];
    let h = read_header(&mut r)?;
    Ok((h, (b.len() - r.len()) as u64))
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

fn unpack_block(b: &Raw<'_>, threads: usize) -> io::Result<Vec<u8>> {
    let out = unpack_payload(b.kind, b.data, b.raw_len).map_err(|e| bad(&e))?;
    if out.len() != b.raw_len || crate::codec::crc32_par(&out, threads) != b.crc {
        return Err(bad("CRC mismatch: archive is corrupt"));
    }
    Ok(out)
}

/// Decompress the blocks from offset `at` of `input` into `out`. Returns bytes written.
/// The calling thread only walks the block headers; workers read and decode the payloads.
pub fn decompress(input: &dyn At, mut at: u64, h: &Header, out: &mut dyn Sink, threads: usize) -> io::Result<u64> {
    let bs = h.block_size as usize;
    let threads = threads.max(1);
    // one block per thread, as the memory left beside the sink allows
    let left = crate::sys::mem_budget().saturating_sub(out.holds());
    let workers = threads.min((left / block_mem(bs)) as usize).max(1);
    let size = input.size();
    let mut written = 0u64;
    let mut done = false;
    par::pipeline(
        workers,
        workers * 2,
        true,
        || {
            if done {
                return Ok(None);
            }
            // kind, two varints and the CRC fit in 25 bytes
            let mut hb = [0u8; 25];
            let n = (size.saturating_sub(at)).min(25) as usize;
            input.read_at(at, &mut hb[..n])?;
            let mut r = &hb[..n];
            let kind = read_u8(&mut r)?;
            if kind == KIND_END {
                done = true;
                return Ok(None);
            }
            let raw_len = read_varint(&mut r)? as usize;
            let comp_len = read_varint(&mut r)? as usize;
            let max = if kind == KIND_SIDE { MAX_SIDE } else { bs.max(1) };
            if raw_len > max || comp_len > raw_len + (1 << 16) {
                return Err(bad("corrupt block header"));
            }
            let mut c = [0u8; 4];
            r.read_exact(&mut c)?;
            let crc = u32::from_le_bytes(c);
            let off = at + (n - r.len()) as u64;
            at = off + comp_len as u64;
            if at > size {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            Ok(Some((kind, raw_len, crc, off, comp_len)))
        },
        |(kind, raw_len, crc, off, comp_len): (u8, usize, u32, u64, usize)| {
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
                input.read_at(off, data)?;
                let b = Raw { kind, raw_len, crc, data };
                if b.kind == KIND_SIDE {
                    return unpack_side(&b).map(|d| (true, d));
                }
                let r = unpack_block(&b, threads);
                crate::progress::block(b.raw_len as u64, comp_len as u64);
                r.map(|d| (false, d))
            })
        },
        |r: io::Result<(bool, Vec<u8>)>| {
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
