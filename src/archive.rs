//! Folder support: a folder becomes one stream of file contents, so similar files share
//! one model and repeats across files are found by the match model. Files are planned in
//! rounds, so packing starts while later files are still being read; each round's
//! manifest goes into the archive as a side record, just before the block that holds the
//! round's first bytes (container.rs), and never into the stream itself.
//!
//! ```text
//! stream   = contents of every round, in entry order
//! manifest = count:varint { kind:u8 path_len:varint path(utf-8, '/') extra }   one per round
//!   (entry indices count on across rounds)
//!   kind 0 = file, extra = size:varint (its bytes follow in the stream, in entry order)
//!   kind 1 = folder, no extra
//!   kind 2 = duplicate file, extra = index:varint of an earlier kind-0/3 entry with the
//!            same bytes (no stream bytes; unpacking copies the earlier file)
//!   kind 3 = file in pieces (see dedup.rs), extra = size:varint count:varint pieces:
//!            literal = (len << 1):varint, its bytes follow in the stream;
//!            copy    = (len << 1 | 1):varint back:varint off:varint, bytes [off, off + len)
//!                      of entry (this index - back), an earlier kind-0/3 entry or this one
//!            A file too big for one round has pieces adding up to less than its size; it
//!            is then the round's last entry, and each next round starts with a kind 4.
//!   kind 4 = more pieces of the previous round's last file, no path, extra = count:varint
//!            pieces (as kind 3, copies counted back from that file's index); it does not
//!            count as an entry of its own
//!   kind 5 = Unity bundle stored with its LZ4 blocks unpacked (unity.rs), extra =
//!            size:varint stream_len:varint layout (see unity::Map::put) count:varint
//!            pieces (as kind 3, over its stream bytes; no copies from itself). Unpacking
//!            packs the blocks again. Copies from it are of its stream bytes (read back
//!            by unpacking its blocks again); a duplicate of it copies the file.
//!   A folder with nothing in it has no manifest at all.
//!   bit 7 of a kind (not 4): permission bits:varint come after the path; without it they
//!            are 0644 (folder: 0755), if the archive keeps permissions (see the header)
//! ```

use crate::container::{read_varint, write_varint};
use crate::dedup::Seg;
use std::fs::{self, File};
use std::io::{self, Read, Seek, Write};
use std::collections::VecDeque;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::pool::Buf;

pub mod pick;

/// Bit of an entry's kind byte: its permission bits follow the path.
const MODE: u8 = 0x80;

/// The permission bits most files (folders) have: not stored.
fn usual_mode(dir: bool) -> u32 {
    if dir { 0o755 } else { 0o644 }
}

/// An entry's kind, path and permissions.
fn put_head(m: &mut Vec<u8>, kind: u8, e: &Entry) {
    let own = e.mode != usual_mode(e.dir);
    m.push(kind | if own { MODE } else { 0 });
    write_varint(m, e.rel.len() as u64);
    m.extend_from_slice(e.rel.as_bytes());
    if own {
        write_varint(m, e.mode as u64);
    }
}

pub struct Entry {
    pub rel: String,
    pub dir: bool,
    /// permission bits
    pub mode: u32,
    pub size: u64,
    pub path: PathBuf,
}

/// Lists a folder recursively. Files are grouped by extension and name so that similar data
/// sits together in the stream (better models, better matches).
/// `skip` (the archive being written, and the one it replaces) is left out even when it
/// lies inside `root`.
pub fn scan(root: &Path, skip: &[&Path]) -> io::Result<(Vec<Entry>, Left)> {
    let skip: Vec<_> = skip.iter().filter_map(|p| Some((p.file_name()?.to_os_string(), fs::canonicalize(p).ok()?))).collect();
    // folders are listed on several threads: on a cold disk each listing waits for it, and
    // one thread walking a big tree left the disk nearly idle
    struct Walk {
        dirs: Vec<(PathBuf, String)>,
        busy: usize,
        err: Option<io::Error>,
    }
    let q = Mutex::new(Walk { dirs: vec![(root.to_path_buf(), String::new())], busy: 0, err: None });
    let cv = std::sync::Condvar::new();
    let n = crate::sys::cpus().clamp(1, 32);
    let parts: Vec<(Vec<Entry>, Left)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..n)
            .map(|_| {
                crate::par::spawn_in(sc, "nz-scan", || {
                        let mut out = Default::default();
                        loop {
                            let (d, rel_d) = {
                                let mut g = q.lock().unwrap();
                                loop {
                                    if g.err.is_some() {
                                        return out;
                                    }
                                    if let Some(d) = g.dirs.pop() {
                                        g.busy += 1;
                                        break d;
                                    }
                                    if g.busy == 0 {
                                        return out;
                                    }
                                    g = cv.wait(g).unwrap();
                                }
                            };
                            let mut sub = Vec::new();
                            let r = list_dir(&d, &rel_d, &skip, &mut out, &mut sub);
                            let mut g = q.lock().unwrap();
                            g.busy -= 1;
                            let added = sub.len();
                            match r {
                                Ok(()) => g.dirs.extend(sub),
                                Err(e) => {
                                    g.err.get_or_insert(e);
                                }
                            }
                            let done_or_err = g.err.is_some() || (g.busy == 0 && g.dirs.is_empty());
                            drop(g);
                            if done_or_err || added >= 4 {
                                cv.notify_all();
                            } else {
                                for _ in 0..added {
                                    cv.notify_one();
                                }
                            }
                        }
                    })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    if let Some(e) = q.into_inner().unwrap().err {
        return Err(e);
    }
    let (mut out, mut left) = (Vec::new(), Left::default());
    for (v, l) in parts {
        out.extend(v);
        left.special += l.special;
        left.denied.extend(l.denied);
    }
    left.denied.sort_unstable();
    // folders first; files by extension, then by name (copies of one file in different
    // folders sit side by side), then by path (so the order never depends on the
    // threads); files without an extension last (mostly Unity bundles: rebuilding them
    // when unpacking takes cores, which first would hold back the big data files)
    let name = |e: &Entry| e.rel.rsplit_once('/').map_or(e.rel.as_str(), |(_, n)| n).to_string();
    let ext = |e: &Entry| e.rel.rsplit_once('.').map(|(_, x)| x.to_ascii_lowercase()).unwrap_or_default();
    out.sort_by_cached_key(|e| { let x = ext(e); (!e.dir, !e.dir && x.is_empty(), x, name(e), e.rel.clone()) });
    Ok((out, left))
}

/// What `scan` left out.
#[derive(Default)]
pub struct Left {
    /// symbolic links, pipes, sockets and devices
    pub special: usize,
    /// files and folders this user may not read
    pub denied: Vec<String>,
}

impl Left {
    /// Tells the user; true if anything could not be read.
    pub fn warn(&self) -> bool {
        const SHOWN: usize = 10;
        if self.special > 0 {
            eprintln!("nzip: warning: left out {} symbolic link(s) or special file(s)", self.special);
        }
        for p in self.denied.iter().take(SHOWN) {
            eprintln!("nzip: warning: left out, no permission to read it: {p}");
        }
        if self.denied.len() > SHOWN {
            eprintln!("nzip: warning: left out, no permission to read them: {} more", self.denied.len() - SHOWN);
        }
        !self.denied.is_empty()
    }
}

/// One folder's entries into `out`, its subfolders into `sub` (see `scan`).
fn list_dir(d: &Path, rel_d: &str, skip: &[(std::ffi::OsString, PathBuf)], (out, left): &mut (Vec<Entry>, Left), sub: &mut Vec<(PathBuf, String)>) -> io::Result<()> {
    let denied = |e: &io::Error| e.kind() == io::ErrorKind::PermissionDenied;
    let dir = match fs::read_dir(d) {
        Err(e) if denied(&e) && !rel_d.is_empty() => {
            left.denied.push(rel_d.to_string());
            return Ok(());
        }
        r => r?,
    };
    for e in dir {
        let e = e?;
        let p = e.path();
        let ft = e.file_type()?;
        if !ft.is_dir() && !ft.is_file() {
            left.special += 1;
            continue;
        }
        let fname = e.file_name();
        // (changing the name instead could make two files one)
        let Some(fname_s) = fname.to_str() else {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: this name is not valid Unicode text, which an archive cannot hold; rename it and try again", p.display())));
        };
        let mut rel = String::with_capacity(rel_d.len() + 1 + fname_s.len());
        if !rel_d.is_empty() {
            rel.push_str(rel_d);
            rel.push('/');
        }
        rel.push_str(fname_s);
        if skip.iter().any(|(name, canon)| fname == *name && fs::canonicalize(&p).ok().as_ref() == Some(canon)) {
            continue;
        }
        let m = match e.metadata() {
            Err(e) if denied(&e) => {
                left.denied.push(rel);
                continue;
            }
            r => r?,
        };
        if ft.is_dir() {
            sub.push((p.clone(), rel.clone()));
            let mode = crate::sys::mode(&m).unwrap_or(usual_mode(true));
            out.push(Entry { rel, dir: true, mode, size: 0, path: p });
        } else {
            let mode = crate::sys::mode(&m).unwrap_or(usual_mode(false));
            // (what everybody may read need not be tried)
            if mode & 0o444 != 0o444 && File::open(&p).is_err_and(|e| denied(&e)) {
                left.denied.push(rel);
                continue;
            }
            out.push(Entry { rel, dir: false, mode, size: m.len(), path: p });
        }
    }
    Ok(())
}

/// The manifest of entries `a..b` (one round; indices stay global across rounds).
/// `dup` and `segs`: per entry, the earlier entry with the same bytes, and the pieces.
fn manifest(entries: &[Entry], dup: &[Option<usize>], segs: &[Option<Vec<Seg>>], maps: &[Option<Arc<crate::unity::Map>>], a: usize, b: usize) -> Vec<u8> {
    let mut m = Vec::new();
    write_varint(&mut m, (b - a) as u64);
    for (i, e) in entries.iter().enumerate().take(b).skip(a) {
        let kind = if e.dir { 1 } else if dup[i].is_some() { 2 } else if maps[i].is_some() { 5 } else if segs[i].is_some() { 3 } else { 0 };
        put_head(&mut m, kind, e);
        match (e.dir, dup[i]) {
            (true, _) => {}
            (false, Some(k)) => write_varint(&mut m, k as u64),
            (false, None) => {
                write_varint(&mut m, e.size);
                if let Some(map) = &maps[i] {
                    write_varint(&mut m, map.xs);
                    map.put(&mut m);
                    put_pieces(&mut m, i, segs[i].as_deref().unwrap_or(&[Seg::Lit(map.xs)]));
                } else if let Some(segs) = &segs[i] {
                    put_pieces(&mut m, i, segs);
                }
            }
        }
    }
    m
}

/// A file's pieces: count, then each (copies point back from entry `i`).
fn put_pieces(m: &mut Vec<u8>, i: usize, segs: &[Seg]) {
    write_varint(m, segs.len() as u64);
    for g in segs {
        match *g {
            Seg::Lit(l) => write_varint(m, l << 1),
            Seg::Copy { src, off, len } => {
                write_varint(m, len << 1 | 1);
                write_varint(m, (i - src) as u64);
                write_varint(m, off);
            }
        }
    }
}

/// The manifest of a round that holds bytes [off, off + len) of entry `i`, a file too big
/// for one round: its first part is a kind-3 entry whose pieces end early, the next parts
/// are kind-4 entries (more pieces of the file).
fn manifest_part(i: usize, e: &Entry, off: u64, len: u64, segs: &Option<Vec<Seg>>) -> Vec<u8> {
    let mut m = Vec::new();
    write_varint(&mut m, 1);
    if off == 0 {
        put_head(&mut m, 3, e);
        write_varint(&mut m, e.size);
    } else {
        m.push(4);
    }
    let lit = [Seg::Lit(len)];
    put_pieces(&mut m, i, segs.as_deref().unwrap_or(&lit));
    m
}

/// Content hash used only to find candidate duplicates (they are then compared byte by
/// byte, so a collision can never merge different files).
fn file_hash(p: &Path) -> io::Result<u64> {
    let mut f = File::open(p)?;
    let mut buf = vec![0u8; 1 << 20];
    let mut h = Hasher::new();
    loop {
        let n = read_full(&mut f, &mut buf)?;
        if n == 0 {
            break;
        }
        h.add(&buf[..n]);
    }
    Ok(h.end())
}

/// `file_hash` of bytes in memory (the same value for the same bytes).
fn mem_hash(b: &[u8]) -> u64 {
    let mut h = Hasher::new();
    for c in b.chunks(1 << 20) {
        h.add(c);
    }
    h.end()
}

struct Hasher(u64, u64);

impl Hasher {
    fn new() -> Hasher {
        Hasher(0x243F_6A88_85A3_08D3, 0x1319_8A2E_0370_7344)
    }
    /// One read's bytes (up to 1 MB; only the last may be shorter).
    fn add(&mut self, buf: &[u8]) {
        let Hasher(mut a, mut b) = *self;
        {
        let mut c = buf.chunks_exact(16);
        for w in &mut c {
            let x = u64::from_le_bytes(w[..8].try_into().unwrap());
            let y = u64::from_le_bytes(w[8..].try_into().unwrap());
            a = (a ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
            b = (b ^ y).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(31);
        }
        for &v in c.remainder() {
            a = (a ^ v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        }
        *self = Hasher(a, b);
    }
    fn end(&self) -> u64 {
        self.0 ^ self.1.rotate_left(17)
    }
}

/// Whether file `p` holds exactly the bytes `b`.
fn same_as_file(b: &[u8], p: &Path) -> io::Result<bool> {
    let mut f = File::open(p)?;
    let mut x = vec![0u8; (1 << 20).min(b.len() + 1)];
    let mut done = 0;
    loop {
        let n = read_full(&mut f, &mut x)?;
        if n == 0 {
            return Ok(done == b.len());
        }
        if done + n > b.len() || x[..n] != b[done..done + n] {
            return Ok(false);
        }
        done += n;
    }
}

fn same_bytes(p: &Path, q: &Path) -> io::Result<bool> {
    let (mut f, mut g) = (File::open(p)?, File::open(q)?);
    let (mut x, mut y) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    loop {
        let n = read_full(&mut f, &mut x)?;
        let m = read_full(&mut g, &mut y)?;
        if n != m || x[..n] != y[..m] {
            return Ok(false);
        }
        if n == 0 {
            return Ok(true);
        }
    }
}

fn read_full(f: &mut File, buf: &mut [u8]) -> io::Result<usize> {
    let mut k = 0;
    while k < buf.len() {
        let n = f.read(&mut buf[k..])?;
        if n == 0 {
            break;
        }
        k += n;
    }
    Ok(k)
}

/// `stream_ranges` of bytes [off, off + len) of a file, with these pieces.
fn part_ranges(off: u64, len: u64, segs: &Option<Vec<Seg>>) -> Vec<(u64, u64)> {
    match segs {
        None => vec![(off, len)],
        Some(segs) => {
            let mut at = off;
            let mut r = Vec::new();
            for g in segs {
                if let Seg::Lit(l) = *g {
                    r.push((at, l));
                }
                at += g.len();
            }
            r
        }
    }
}

/// Inside a big ELF file (program, library, object), the offsets in its stream bytes
/// where the kind of section changes (code / strings / other data): blocks may end there,
/// so string tables and code get the engine that suits them. `ranges` = the file's
/// stream ranges (offset, length).
fn elf_cuts(p: &Path, ranges: &[(u64, u64)]) -> Vec<u64> {
    let mut f = match File::open(p) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    let mut h = [0u8; 64];
    if read_full(&mut f, &mut h).unwrap_or(0) < 64 || &h[..4] != b"\x7fELF" || h[4] != 2 || h[5] != 1 {
        return Vec::new();
    }
    let u16_at = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as u64;
    let u64_at = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let (shoff, shentsize, shnum) = (u64_at(&h, 0x28), u16_at(&h, 0x3a), u16_at(&h, 0x3c));
    if shentsize < 64 || shnum == 0 || shnum > 1 << 16 {
        return Vec::new();
    }
    let mut t = vec![0u8; (shentsize * shnum) as usize];
    if f.seek(io::SeekFrom::Start(shoff)).is_err() || read_full(&mut f, &mut t).unwrap_or(0) < t.len() {
        return Vec::new();
    }
    // (file offset, kind): 0 code, 1 strings, 2 other
    let secs: Vec<(u64, u8)> = (0..shnum as usize)
        .filter_map(|i| {
            let b = &t[i * shentsize as usize..];
            let typ = u32::from_le_bytes(b[4..8].try_into().unwrap());
            let (flags, off, size) = (u64_at(b, 8), u64_at(b, 24), u64_at(b, 32));
            if typ == 8 || size < 1 << 20 {
                return None; // no bytes in the file, or too small to matter
            }
            Some((off, if flags & 4 != 0 { 0 } else if typ == 3 || flags & 0x20 != 0 { 1 } else { 2 }))
        })
        .collect();
    let mut keyed: Vec<(u128, u64)> = secs.iter().map(|&(off, kind)| (off as u128, kind as u64)).collect();
    crate::sys::sort_keyed(&mut keyed);
    let secs = keyed.iter().map(|&(off, kind)| (off as u64, kind as u8));
    let mut out = Vec::new();
    let mut prev = u8::MAX;
    for (off, kind) in secs {
        if kind != prev && prev != u8::MAX {
            // file offset -> offset in the file's stream bytes (only inside literal ranges)
            let mut at = 0;
            for &(ro, rl) in ranges {
                if off >= ro && off < ro + rl {
                    if off > 0 {
                        out.push(at + off - ro);
                    }
                    break;
                }
                at += rl;
            }
        }
        prev = kind;
    }
    out
}

/// ELF files at least this big get block cuts where their section kind changes.
const ELF_SPLIT: u64 = 64 << 20;

/// Files at least this big and without an extension get blocks of their own.
const BIG_FILE: u64 = 4 << 20;

/// Entries per round (a round's manifest and bytes are final once it is planned). Rounds
/// end by bytes for most folders; this only caps rounds of many small files (512 made
/// tiny rounds whose fixed costs left the disk and most cores idle).
const ROUND_ENTRIES: usize = 16384;
/// File bytes per round: small enough that packing starts soon after reading does, and a
/// round's bytes are still in the page cache when its blocks read them.
const ROUND_BYTES: u64 = 128 << 20;

/// A piece of the packed stream: bytes [off, off + len) of a file, kept in memory at `pos`
/// of round memory `mem` (NO_MEM: read from the file).
struct Piece {
    file: u32,
    off: u64,
    len: u64,
    mem: u32,
    pos: usize,
}

const NO_MEM: u32 = u32::MAX;

#[derive(Default)]
struct PlanState {
    /// (stream offset, piece), in stream order
    pieces: Vec<(u64, Piece)>,
    paths: Vec<PathBuf>,
    cuts: Vec<(u64, u8)>,
    /// each round's manifest and the stream offset where its files' bytes start
    sides: Vec<(u64, std::sync::Arc<Vec<u8>>)>,
    /// rounds' bytes kept for the compressor, and how many of them it has yet to read (a
    /// round's memory goes once all of them are read)
    mems: Vec<Option<Arc<RoundMem>>>,
    left: Vec<u64>,
    /// stream bytes planned so far
    decided: u64,
    done: bool,
    /// every file byte is read (what is left to plan and pack waits on no disk)
    read_all: bool,
    /// file bytes in all, read so far, and when reading began: how long the disk has left
    file_total: u64,
    file_read: u64,
    read_t0: Option<std::time::Instant>,
    stop: bool,
    err: Option<(io::ErrorKind, String)>,
}

/// A round's file bytes, read once: the planner hashes, chunks and checks copies from here,
/// and the compressor reads the round's literal bytes from here too, so each file byte is
/// copied out of the page cache once (it was two or three times).
struct RoundMem {
    buf: Vec<u8>,
    /// counted in HELD (kept for the compressor)
    held: bool,
}

/// Bytes of round memory kept for the compressor.
static HELD: AtomicU64 = AtomicU64::new(0);
/// Spare round buffers: a few, the round being read, the one being planned, the one the
/// compressor reads.
static SPARE: crate::pool::Pool = crate::pool::Pool::new(4, 0);

impl RoundMem {
    fn new(len: usize) -> RoundMem {
        let mut buf = SPARE.take_fit(len).unwrap_or_else(|| {
            // fresh memory from the OS is already zero: no pass to clear it
            let mut v = vec![0u8; len];
            crate::sys::huge_pages(&mut v);
            v
        });
        // every byte is read into before it is used: old bytes need no zeroing
        if buf.len() >= len {
            buf.truncate(len);
        } else {
            buf.resize(len, 0);
        }
        RoundMem { buf, held: false }
    }
    /// Keeps it for the compressor if the RAM budget allows (else its bytes are read from
    /// the files again, as they are in the page cache or on disk). `force`: kept anyway
    /// (it holds bytes no file has: unpacked bundles).
    fn keep(&mut self, force: bool) -> bool {
        let n = self.buf.len() as u64;
        let budget = crate::sys::mem_budget() / 8;
        if HELD.fetch_add(n, Ordering::AcqRel) + n <= budget || force {
            self.held = true;
        } else {
            HELD.fetch_sub(n, Ordering::AcqRel);
        }
        self.held
    }
}

impl Drop for RoundMem {
    fn drop(&mut self) {
        if self.held {
            HELD.fetch_sub(self.buf.len() as u64, Ordering::AcqRel);
        }
        SPARE.give(std::mem::take(&mut self.buf));
    }
}

/// The packed stream of a folder as it is planned: round after round, the files' literal
/// bytes, with each round's manifest as a side record (see the top of this file). The
/// compressor reads planned bytes while later rounds are still being read, so packing
/// starts right away.
#[derive(Default)]
pub struct Plan {
    st: std::sync::Mutex<PlanState>,
    cv: std::sync::Condvar,
    /// dev statistics (NZ_STATS=file): per file, stream bytes and packed bytes credited
    #[cfg(feature = "tune")]
    stats: std::sync::Mutex<Vec<(u64, f64)>>,
}

#[cfg(feature = "tune")]
impl Drop for Plan {
    fn drop(&mut self) {
        let Some(path) = crate::sys::dev_var("NZ_STATS") else { return };
        let st = self.st.lock().unwrap();
        let s = self.stats.lock().unwrap();
        let mut out = String::new();
        for (i, p) in st.paths.iter().enumerate() {
            let (l, k) = s.get(i).copied().unwrap_or((0, 0.0));
            out.push_str(&format!("{l}\t{}\t{}\n", k as u64, p.display()));
        }
        let _ = std::fs::write(path, out);
    }
}

impl Plan {
    /// Asks the planner to stop (packing failed).
    pub fn stop(&self) {
        self.st.lock().unwrap().stop = true;
    }
}

impl crate::container::Source for Plan {
    fn read_at(&self, mut off: u64, buf: &mut [u8]) -> io::Result<()> {
        // where a stretch of the range is: in round memory `mems[i]` at `pos`, or in a file
        enum Get {
            Mem(usize, usize),
            File(u32, u64),
        }
        // the pieces under the range (planned pieces never change), then the copies unlocked;
        // pieces back to back in one round's memory are copied at once, and each round's
        // memory and each file's path are fetched once (blocks of a folder with many
        // repeats are thousands of pieces, and every worker walks them under this lock)
        let mut todo: Vec<(usize, Get)> = Vec::new();
        let mut mems: Vec<(u32, Arc<RoundMem>, u64)> = Vec::new();
        let mut paths: Vec<(u32, PathBuf)> = Vec::new();
        {
            let st = self.st.lock().unwrap();
            if off + buf.len() as u64 > st.decided {
                return Err(io::Error::other("read past the planned stream"));
            }
            let mut k = st.pieces.partition_point(|p| p.0 <= off).saturating_sub(1);
            let mut done = 0usize;
            while done < buf.len() {
                let (at, p) = (st.pieces[k].0, &st.pieces[k].1);
                let inside = off - at;
                let n = ((p.len - inside) as usize).min(buf.len() - done);
                let mem = if p.mem == NO_MEM { None } else { st.mems[p.mem as usize].as_ref() };
                match mem {
                    Some(m) => {
                        let i = match mems.iter().position(|x| x.0 == p.mem) {
                            Some(i) => i,
                            None => {
                                mems.push((p.mem, m.clone(), 0));
                                mems.len() - 1
                            }
                        };
                        mems[i].2 += n as u64;
                        let pos = p.pos + inside as usize;
                        match todo.last_mut() {
                            Some((l, Get::Mem(j, q))) if *j == i && *q + *l == pos => *l += n,
                            _ => todo.push((n, Get::Mem(i, pos))),
                        }
                    }
                    None => {
                        if paths.last().is_none_or(|x| x.0 != p.file) {
                            paths.push((p.file, st.paths[p.file as usize].clone()));
                        }
                        todo.push((n, Get::File(p.file, p.off + inside)));
                    }
                }
                done += n;
                off += n as u64;
                k += 1;
            }
        }
        let mut done = 0usize;
        let mut open: Option<(u32, File)> = None;
        let mut pi = 0usize;
        for (n, g) in todo {
            match g {
                Get::Mem(i, pos) => {
                    buf[done..done + n].copy_from_slice(&mems[i].1.buf[pos..pos + n]);
                }
                Get::File(f, fo) => {
                    while paths[pi].0 != f {
                        pi += 1;
                    }
                    let p = &paths[pi].1;
                    let named = |e: io::Error| {
                        let what = if e.kind() == io::ErrorKind::UnexpectedEof { "the file shrank while being read".to_string() } else { e.to_string() };
                        io::Error::new(e.kind(), format!("{}: {what}", p.display()))
                    };
                    if open.as_ref().is_none_or(|o| o.0 != f) {
                        open = Some((f, File::open(&p).map_err(named)?));
                    }
                    crate::sys::read_at(&open.as_ref().unwrap().1, &mut buf[done..done + n], fo).map_err(named)?;
                }
            }
            done += n;
        }
        if !mems.is_empty() {
            // each stream byte is read once: a round whose bytes are all read lets go of them
            let used: Vec<(u32, u64)> = mems.iter().map(|x| (x.0, x.2)).collect();
            drop(mems);
            let mut st = self.st.lock().unwrap();
            for (slot, n) in used {
                let l = &mut st.left[slot as usize];
                *l = l.saturating_sub(n);
                if *l == 0 {
                    st.mems[slot as usize] = None;
                }
            }
        }
        Ok(())
    }
    fn wait(&self, upto: u64) -> io::Result<Option<u64>> {
        let mut st = self.st.lock().unwrap();
        // strictly past `upto` (or complete): a block's end decision never depends on timing
        while !st.done && st.decided <= upto {
            st = self.cv.wait(st).unwrap();
        }
        if let Some((k, m)) = &st.err {
            return Err(io::Error::new(*k, m.clone()));
        }
        Ok(st.done.then_some(st.decided))
    }
    #[cfg(feature = "tune")]
    fn block_done(&self, at: u64, len: usize, packed: usize) {
        let st = self.st.lock().unwrap();
        let mut s = self.stats.lock().unwrap();
        if s.len() < st.paths.len() {
            s.resize(st.paths.len(), (0, 0.0));
        }
        let mut k = st.pieces.partition_point(|p| p.0 <= at).saturating_sub(1);
        let end = at + len as u64;
        while k < st.pieces.len() && st.pieces[k].0 < end {
            let (o, p) = (st.pieces[k].0, &st.pieces[k].1);
            let n = (o + p.len).min(end) - o.max(at);
            let e = &mut s[p.file as usize];
            e.0 += n;
            e.1 += packed as f64 * n as f64 / len as f64;
            k += 1;
        }
    }
    fn reading_for(&self, us: u64) -> bool {
        let st = self.st.lock().unwrap();
        if st.read_all || st.done || st.file_read == 0 {
            return false;
        }
        let Some(t0) = st.read_t0 else { return false };
        // at the rate so far
        let el = t0.elapsed().as_micros() as u64;
        let left = st.file_total.saturating_sub(st.file_read) as u128 * el as u128 / st.file_read as u128;
        left > us as u128
    }
    fn cuts(&self, from: u64, to: u64) -> Vec<(u64, u8)> {
        let st = self.st.lock().unwrap();
        let a = st.cuts.partition_point(|c| c.0 <= from);
        st.cuts[a..].iter().take_while(|c| c.0 < to).copied().collect()
    }
    fn sides(&self, from: usize) -> Vec<(u64, std::sync::Arc<Vec<u8>>)> {
        self.st.lock().unwrap().sides.get(from..).unwrap_or(&[]).to_vec()
    }
    fn slice(&self, off: u64, len: usize) -> Option<crate::container::Held> {
        let mut st = self.st.lock().unwrap();
        if len == 0 || off + len as u64 > st.decided {
            return None;
        }
        // pieces under the range, all in one round's memory and back to back there
        let mut k = st.pieces.partition_point(|p| p.0 <= off).saturating_sub(1);
        let (at, p) = (st.pieces[k].0, &st.pieces[k].1);
        let (slot, start) = (p.mem, p.pos + (off - at) as usize);
        if slot == NO_MEM {
            return None;
        }
        let mut next = p.pos + p.len as usize;
        let end = off + len as u64;
        while st.pieces[k].0 + st.pieces[k].1.len < end {
            k += 1;
            let q = &st.pieces[k].1;
            if q.mem != slot || q.pos != next {
                return None;
            }
            next = q.pos + q.len as usize;
        }
        let m = st.mems[slot as usize].clone()?;
        let l = &mut st.left[slot as usize];
        *l = l.saturating_sub(len as u64);
        if *l == 0 {
            st.mems[slot as usize] = None;
        }
        Some(Box::new(MemSlice(m, start, start + len)))
    }
}

/// Bytes [a, b) of a round's memory, for the compressor.
struct MemSlice(Arc<RoundMem>, usize, usize);

impl std::ops::Deref for MemSlice {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0.buf[self.1..self.2]
    }
}

/// Plans the packed stream of a folder into `plan`, round by round (run beside the
/// compressor, which packs each round as soon as it is planned). Per round: files equal
/// to an earlier file become duplicates (only files that share a size are read; every
/// match is confirmed byte by byte), repeated pieces become copies (dedup.rs), then the
/// round's manifest and literal bytes are added. Returns the bytes left out of the stream
/// (duplicate files, repeated pieces) and the bytes unpacked bundles added to it; an error
/// ends the plan and reaches the compressor.
pub fn plan_folder(entries: Vec<Entry>, threads: usize, plan: &Plan) -> (u64, u64, u64) {
    let r = plan_rounds(&entries, threads, plan);
    let mut st = plan.st.lock().unwrap();
    st.done = true;
    if let Err(e) = &r {
        st.err = Some((e.kind(), e.to_string()));
    }
    plan.cv.notify_all();
    r.unwrap_or((0, 0, 0))
}

/// File bytes the read-ahead starts out keeping requested past the end of the round being
/// read. It goes deeper while the loader finds bytes not yet in memory although the
/// read-ahead was waiting at its limit (files the file system stores compressed take less
/// disk time per byte, so the same bytes ahead cover less time).
const READ_AHEAD: u64 = 2 * ROUND_BYTES;

/// The read-ahead's limit (file bytes into the folder's files) and whether it waited there.
#[derive(Default)]
struct Ahead {
    limit: AtomicU64,
    capped: AtomicBool,
    quit: AtomicBool,
}

/// Read-ahead: asks the kernel to load `files` (in stream order) into the page cache, up to
/// the limit, until quit. The disk keeps reading while rounds are being planned, and these
/// requests need no CPU token, so packing threads never hold the disk back. Several threads
/// share the work, taking pieces of at most `STEP` bytes in stream order from `at` (file,
/// offset in it, bytes taken so far): with many small files, one thread opening them one
/// by one kept too few reads in flight, and threads each taking a whole big file had the
/// disk spread over several files while packing waited for the first one.
fn read_ahead(files: &[(PathBuf, u64)], at: &Mutex<(usize, u64, u64)>, ra: &Ahead) {
    const STEP: u64 = 8 << 20;
    loop {
        if ra.quit.load(Ordering::Acquire) {
            return;
        }
        let piece = {
            let mut g = at.lock().unwrap();
            let (i, off, taken) = &mut *g;
            if *taken >= ra.limit.load(Ordering::Acquire) {
                None
            } else {
                let Some((p, size)) = files.get(*i) else { return };
                let n = STEP.min(size - *off);
                let piece = (p, *off, n);
                *off += n;
                *taken += n;
                if *off >= *size {
                    (*i, *off) = (*i + 1, 0);
                }
                Some(piece)
            }
        };
        match piece {
            Some((p, off, n)) => {
                if let Ok(f) = File::open(p) {
                    crate::sys::will_need(&f, off, n);
                }
            }
            None => {
                ra.capped.store(true, Ordering::Release);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
}

/// Read-ahead threads (see `read_ahead`).
const READ_AHEAD_THREADS: usize = 8;

/// The loader reads and chunks the next round while the planner looks up and checks this
/// one (the planner used to wait for each round's reads; for files that are mostly copies
/// it is all the work there is).
fn plan_rounds(entries: &[Entry], threads: usize, plan: &Plan) -> io::Result<(u64, u64, u64)> {
    let ra = Ahead::default();
    let files: Vec<(PathBuf, u64)> =
        if cfg!(target_os = "linux") { entries.iter().filter(|e| !e.dir && e.size > 0).map(|e| (e.path.clone(), e.size)).collect() } else { Vec::new() };
    let at = Mutex::new((0, 0, 0));
    std::thread::scope(|sc| {
        if !files.is_empty() {
            for _ in 0..READ_AHEAD_THREADS {
                crate::par::spawn_in(sc, "nz-ahead", || read_ahead(&files, &at, &ra));
            }
        }
        let (tx, rx) = crate::par::channel::<io::Result<Loaded>>(1);
        let (ra, plan_ref) = (&ra, plan);
        // planning paces every block: its helpers get cores first
        crate::par::spawn_in(sc, "nz-load", move || crate::par::urgent(|| load_rounds(entries, threads, plan_ref, ra, tx)));
        let r = crate::par::urgent(|| plan_rounds_in(entries, threads, plan, rx));
        ra.quit.store(true, Ordering::Release);
        r
    })
}

/// Files bigger than this go into the stream in equal parts of at most PART_BYTES, each
/// part a round of its own (manifest kinds 3 and 4), so packing starts long before such a
/// file is read. (Splitting smaller files made more, uneven rounds for little gain.)
const HUGE_FILE: u64 = 2 * ROUND_BYTES;
const PART_BYTES: u64 = ROUND_BYTES;

/// Block cuts for a file whose stream bytes start at `at` (`first`: its first bytes; a
/// later part of a big file only gets the cuts of its ELF sections). `ranges`: the file
/// bytes of this part that go into the stream.
fn file_cuts(e: &Entry, x: String, first: bool, at: u64, ranges: &[(u64, u64)], prev: &mut (Option<String>, bool), cuts: &mut Vec<(u64, u8)>) {
    use crate::container::{CUT_FILE, CUT_TYPE};
    let size: u64 = ranges.iter().map(|q| q.1).sum();
    if size == 0 {
        return;
    }
    if first {
        // big files without an extension can be anything (text, images, programs): they
        // keep blocks of their own, so each gets its own engine
        let big = e.size > HUGE_FILE || size >= BIG_FILE;
        let alone = x.is_empty() && (big || prev.1);
        cuts.push((at, if alone || prev.0.as_ref().is_some_and(|p| *p != x) { CUT_TYPE } else { CUT_FILE }));
        prev.0 = Some(x);
        prev.1 = big;
    }
    // huge programs: blocks follow their sections (smaller files stay whole, so similar
    // files share blocks)
    if e.size >= ELF_SPLIT {
        for c in elf_cuts(&e.path, ranges) {
            cuts.push((at + c, CUT_TYPE));
        }
    }
}

/// A round read and chunked by the loader, for the planner.
struct Loaded {
    /// entries a..b, or (`part`) bytes [off, off + len) of entry a
    a: usize,
    b: usize,
    part: Option<(u64, u64)>,
    mem: RoundMem,
    /// files with bytes in `mem`: (entry, offset in the file, length, position in `mem`)
    at: Vec<(usize, u64, u64, usize)>,
    /// (copy, original): files equal to an earlier file
    dups: Vec<(usize, usize)>,
    /// the files that go to dedup (indices into `at`), and their chunks
    ded: Vec<usize>,
    chunks: Vec<Vec<(u64, u32)>>,
    /// Unity bundles stored unpacked: (entry, layout); `at` and `mem` hold their unpacked
    /// bytes
    packed: Vec<(usize, Arc<crate::unity::Map>)>,
}

/// Reads files' bytes ((entry, offset, length, position) as in `Loaded::at`) into one
/// round's memory; also whether any of them were not in memory yet.
fn load(entries: &[Entry], at: &[(usize, u64, u64, usize)], total: usize) -> io::Result<(RoundMem, bool)> {
    let mut mem = RoundMem::new(total);
    let mut jobs: Vec<(usize, u64)> = Vec::new(); // (entry, offset in the file)
    let mut parts: Vec<&mut [u8]> = Vec::new();
    let mut rest = &mut mem.buf[..];
    for &(i, off, len, _) in at {
        for (s, e) in crate::dedup::slices(len) {
            let (x, y) = rest.split_at_mut((e - s) as usize);
            parts.push(x);
            rest = y;
            jobs.push((i, off + s));
        }
    }
    let missed = AtomicBool::new(false);
    let err: Mutex<Option<io::Error>> = Mutex::new(None);
    // reading waits for the disk, not a core: no CPU tokens (with the tokens all taken by
    // packing, a round was read one piece at a time). For rounds of many small files, use
    // more threads to parallelize open/read syscalls; for big files, cap at READ_AHEAD_THREADS
    // so page-cache copies do not saturate the memory bus.
    let io_threads = if parts.len() > 256 { crate::sys::cpus().min(16) } else { crate::sys::cpus().min(READ_AHEAD_THREADS) };
    crate::par::for_chunks_io(parts, io_threads, |j, sl| {
        let (i, off) = jobs[j];
        let p = &entries[i].path;
        match File::open(p).and_then(|f| crate::sys::read_at_cached(&f, sl, off)) {
            Ok(true) => {}
            Ok(false) => missed.store(true, Ordering::Relaxed),
            Err(x) => {
                let what = if x.kind() == io::ErrorKind::UnexpectedEof { "the file shrank while being read".to_string() } else { x.to_string() };
                err.lock().unwrap().get_or_insert(io::Error::new(x.kind(), format!("{}: {what}", p.display())));
            }
        }
    });
    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
    }
    Ok((mem, missed.into_inner()))
}

/// A file's bytes in a round: (entry, offset in the file, length, position in memory).
type FileAt = (usize, u64, u64, usize);
/// A bundle to unpack: (file in the round, layout, its blocks with their file offsets).
type Bundle = (usize, crate::unity::Map, Vec<(usize, crate::unity::Blk)>);

/// The round's bytes with bundles `cand` unpacked (entry in round, layout, blocks), and
/// where each file now sits; or the bundles whose blocks do not pack back exactly. The
/// blocks unpack in parallel straight into place, and the other files are copied there.
fn unpack_round(buf: &[u8], at: &[FileAt], cand: &[Bundle], threads: usize) -> Result<(RoundMem, Vec<FileAt>), Vec<usize>> {
    let grow: usize = cand.iter().map(|(k, m, _)| (m.xs - at[*k].2) as usize).sum();
    let mut m2 = RoundMem::new(at.iter().map(|x| x.2 as usize).sum::<usize>() + grow);
    let mut at2 = Vec::with_capacity(at.len());
    // jobs: (entry in round, source bytes, packed block?, output length)
    let mut jobs: Vec<(usize, &[u8], Option<bool>, usize)> = Vec::new();
    let mut q = cand.iter().peekable();
    let mut pos = 0usize;
    for (k, &(i, _, len, p)) in at.iter().enumerate() {
        let file = &buf[p..p + len as usize];
        match q.peek() {
            Some((j, m, blocks)) if *j == k => {
                q.next();
                let st = m.start as usize;
                jobs.push((k, &file[..st], None, st));
                let mut end = st;
                for &(off, b) in blocks {
                    jobs.push((k, &file[off..off + b.c as usize], Some(b.lz), b.u as usize));
                    end = off + b.c as usize;
                }
                jobs.push((k, &file[end..], None, file.len() - end));
                at2.push((i, 0, m.xs, pos));
                pos += m.xs as usize;
            }
            _ => {
                // in steps, so big files copy on several threads
                for c in file.chunks(4 << 20) {
                    jobs.push((k, c, None, c.len()));
                }
                at2.push((i, 0, len, pos));
                pos += len as usize;
            }
        }
    }
    let mut rest = &mut m2.buf[..];
    let mut work = Vec::with_capacity(jobs.len());
    for &(k, src, lz, n) in &jobs {
        let (a, b) = rest.split_at_mut(n);
        rest = b;
        work.push((k, src, lz, std::sync::Mutex::new(a)));
    }
    let ok = crate::par::map(&work, threads, |(_, src, lz, dst)| {
        let mut dst = dst.lock().unwrap();
        match lz {
            Some(lz) => crate::unity::unpack_block(src, *lz, &mut dst),
            None => {
                dst.copy_from_slice(src);
                true
            }
        }
    });
    let mut bad: Vec<usize> = work.iter().zip(ok).filter(|(_, ok)| !ok).map(|(w, _)| w.0).collect();
    if bad.is_empty() {
        Ok((m2, at2))
    } else {
        bad.dedup();
        Err(bad)
    }
}

/// The loader: cuts the folder into rounds, reads each into memory, finds the files equal
/// to an earlier file (only files that share a size are compared; every match is confirmed
/// byte by byte) and chunks the rest for dedup, one round ahead of the planner.
fn load_rounds(entries: &[Entry], threads: usize, plan: &Plan, ra: &Ahead, tx: crate::par::Tx<io::Result<Loaded>>) {
    use std::collections::HashMap;
    use std::collections::hash_map::Entry as Slot;
    let mut by_size: HashMap<u64, u32> = HashMap::new();
    for e in entries.iter().filter(|e| !e.dir && e.size > 0) {
        *by_size.entry(e.size).or_default() += 1;
    }
    // first file (in stream order) per (size, content hash): the original of later copies
    let mut first: HashMap<(u64, u64), usize> = HashMap::new();
    let huge = |e: &Entry| !e.dir && e.size > HUGE_FILE;
    // a huge file's parts: equal, at most PART_BYTES each
    let part_len = |size: u64| size.div_ceil(size.div_ceil(PART_BYTES));
    let mut a = 0;
    let mut read = 0u64; // file bytes of the rounds before this one
    // a huge file going into the stream part by part: (entry, offset of its next part)
    let mut part: Option<(usize, u64)> = None;
    // the read-ahead's depth (see READ_AHEAD), at most an eighth of the RAM budget
    let mut depth = READ_AHEAD;
    let max_depth = (crate::sys::mem_budget() / 8).max(READ_AHEAD);
    {
        let mut st = plan.st.lock().unwrap();
        st.file_total = entries.iter().filter(|e| !e.dir).map(|e| e.size).sum();
        st.read_t0 = Some(std::time::Instant::now());
    }
    let mut run = || -> io::Result<()> {
        loop {
            if plan.st.lock().unwrap().stop {
                return Ok(());
            }
            // whether the read-ahead waited at its limit while the last round was chunked
            // and planned (the disk could have read further then)
            let waited = ra.capped.swap(false, Ordering::AcqRel);
            // while this round is read, the read-ahead stays within it: requests for later
            // files would go to the disk ahead of this round's reads, and packing waits for
            // this round
            let ahead = |e: u64| ra.limit.store(e, Ordering::Release);
            // this round is in memory: read ahead past it while it is chunked and planned,
            // deeper when the read-ahead waited at its limit yet bytes were not in memory
            let mut past = |end: u64, missed: bool| {
                if waited && missed {
                    depth = (depth * 2).min(max_depth);
                    if crate::sys::dev_flag("NZ_RA") {
                        eprintln!("read-ahead depth {} MB", depth >> 20);
                    }
                }
                ra.capped.store(false, Ordering::Release);
                ra.limit.store(end + depth, Ordering::Release);
            };
            let ld = if let Some((i, off)) = part {
                // the next part of a huge file: a round of its own
                let e = &entries[i];
                let len = part_len(e.size).min(e.size - off);
                ahead(read + len);
                let at = vec![(i, off, len, 0)];
                let (mem, missed) = load(entries, &at, len as usize)?;
                {
                    let mut st = plan.st.lock().unwrap();
                    st.file_read = read + len;
                    crate::progress::read(len);
                    st.read_all |= off + len >= e.size && i + 1 >= entries.len();
                }
                past(read + len, missed);
                let chunks = crate::dedup::chunk(&[&mem.buf[..]], threads);
                read += len;
                part = if off + len < e.size { Some((i, off + len)) } else {
                    a = i + 1;
                    None
                };
                Loaded { a: i, b: i + 1, part: Some((off, len)), mem, at, dups: Vec::new(), ded: vec![0], chunks, packed: Vec::new() }
            } else {
                if a >= entries.len() {
                    return Ok(());
                }
                let mut b = a;
                let mut bytes = 0;
                // a huge file starts a round of its own (it goes on in parts unless it is a
                // duplicate)
                while b < entries.len() && b - a < ROUND_ENTRIES && (b == a || (bytes < ROUND_BYTES && !huge(&entries[b]))) {
                    bytes += entries[b].size;
                    b += 1;
                }
                if b == a + 1 && huge(&entries[a]) {
                    // too big to hold whole: compared from the file
                    let e = &entries[a];
                    ahead(read + part_len(e.size));
                    past(read + part_len(e.size), false);
                    let mut dups = Vec::new();
                    if by_size[&e.size] > 1 {
                        match first.entry((e.size, file_hash(&e.path)?)) {
                            Slot::Occupied(o) => {
                                if same_bytes(&entries[*o.get()].path, &e.path)? {
                                    dups.push((a, *o.get()));
                                }
                            }
                            Slot::Vacant(v) => {
                                v.insert(a);
                            }
                        }
                    }
                    if dups.is_empty() {
                        part = Some((a, 0));
                        continue;
                    }
                    read += bytes;
                    let ld = Loaded { a, b, part: None, mem: RoundMem::new(0), at: Vec::new(), dups, ded: Vec::new(), chunks: Vec::new(), packed: Vec::new() };
                    a = b;
                    ld
                } else {
                    ahead(read + bytes);
                    let mut at = Vec::new();
                    let mut pos = 0usize;
                    for i in (a..b).filter(|&i| !entries[i].dir && entries[i].size > 0) {
                        at.push((i, 0, entries[i].size, pos));
                        pos += entries[i].size as usize;
                    }
                    let (mem, missed) = load(entries, &at, pos)?;
                    {
                        let mut st = plan.st.lock().unwrap();
                        st.file_read = read + bytes;
                        crate::progress::read(bytes);
                        st.read_all |= b >= entries.len();
                    }
                    past(read + bytes, missed);
                    let data = |k: usize| &mem.buf[at[k].3..at[k].3 + at[k].2 as usize];
                    let k_of = |i: usize| at.binary_search_by_key(&i, |x| x.0).ok();
                    // files equal to an earlier file
                    let cand: Vec<usize> = (0..at.len()).filter(|&k| by_size[&at[k].2] > 1).collect();
                    let hashes = crate::par::map(&cand, threads, |&k| mem_hash(data(k)));
                    let mut pairs: Vec<(usize, usize)> = Vec::new();
                    for (&k, h) in cand.iter().zip(hashes) {
                        let i = at[k].0;
                        match first.entry((entries[i].size, h)) {
                            Slot::Occupied(o) => pairs.push((*o.get(), i)),
                            Slot::Vacant(v) => {
                                v.insert(i);
                            }
                        }
                    }
                    let same = crate::par::map(&pairs, threads, |&(i, j)| {
                        let d = data(k_of(j).unwrap());
                        match k_of(i) {
                            Some(k) => Ok(data(k) == d),
                            None => same_as_file(d, &entries[i].path),
                        }
                    });
                    let mut dups = Vec::new();
                    for (&(i, j), ok) in pairs.iter().zip(same) {
                        if ok? {
                            dups.push((j, i));
                        }
                    }
                    let mut keyed: Vec<(u128, u64)> = dups.iter().map(|&(j, i)| (j as u128, i as u64)).collect();
                    crate::sys::sort_keyed(&mut keyed);
                    let dups: Vec<(usize, usize)> = keyed.iter().map(|&(j, i)| (j as usize, i as usize)).collect();
                    let is_dup = |i: usize| dups.binary_search_by_key(&i, |d| d.0).is_ok();
                    // the files that go to dedup (unpacked bundles by their stream bytes), and
                    // their chunks
                    let chunked = |mem: &RoundMem, at: &[(usize, u64, u64, usize)]| {
                        let ded: Vec<usize> = (0..at.len()).filter(|&k| at[k].2 >= crate::dedup::MIN_FILE && !is_dup(at[k].0)).collect();
                        let slices: Vec<&[u8]> = ded.iter().map(|&k| &mem.buf[at[k].3..at[k].3 + at[k].2 as usize]).collect();
                        let chunks = crate::dedup::chunk(&slices, threads);
                        (ded, chunks)
                    };
                    // Unity bundles whose blocks pack back exactly: stored unpacked
                    let mut cand: Vec<Bundle> = (0..at.len())
                        .filter(|&k| !is_dup(at[k].0) && crate::unity::looks(data(k)))
                        .filter_map(|k| crate::unity::plan(data(k)).map(|(m, b)| (k, m, b)))
                        .collect();
                    read += bytes;
                    if cand.is_empty() {
                        let (ded, chunks) = chunked(&mem, &at);
                        let ld = Loaded { a, b, part: None, mem, at, dups, ded, chunks, packed: Vec::new() };
                        a = b;
                        ld
                    } else {
                        // unpacked, the round may be several times its size: it goes on in
                        // rounds of about ROUND_BYTES of stream bytes, each unpacked when it is
                        // next, so planning and packing start as soon as without bundles
                        let mut groups: Vec<usize> = vec![0]; // first file (in `at`) of each
                        let mut acc = 0u64;
                        let mut q = cand.iter().peekable();
                        for k in 0..at.len() {
                            let len = match q.peek() {
                                Some(c) if c.0 == k => q.next().unwrap().1.xs,
                                _ => at[k].2,
                            };
                            if acc > 0 && acc + len > ROUND_BYTES {
                                groups.push(k);
                                acc = 0;
                            }
                            acc += len;
                        }
                        groups.push(at.len());
                        let mut cand = cand.drain(..).peekable();
                        let mut last = None;
                        for g in 0..groups.len() - 1 {
                            let (k0, k1) = (groups[g], groups[g + 1]);
                            let (ga, gb) = (if g == 0 { a } else { at[k0].0 }, if k1 == at.len() { b } else { at[k1].0 });
                            let sub = &at[k0..k1];
                            let mut gc = Vec::new();
                            while let Some(c) = cand.next_if(|c| c.0 < k1) {
                                gc.push((c.0 - k0, c.1, c.2));
                            }
                            let (m2, at2) = loop {
                                match unpack_round(&mem.buf, sub, &gc, threads) {
                                    Ok(r) => break r,
                                    // a bundle that does not pack back exactly stays as it is
                                    Err(bad) => gc.retain(|c| !bad.contains(&c.0)),
                                }
                            };
                            let packed = gc.into_iter().map(|(k, m, _)| (sub[k].0, Arc::new(m))).collect();
                            let (ded, chunks) = chunked(&m2, &at2);
                            let gd: Vec<(usize, usize)> = dups.iter().copied().filter(|d| (ga..gb).contains(&d.0)).collect();
                            let ld = Loaded { a: ga, b: gb, part: None, mem: m2, at: at2, dups: gd, ded, chunks, packed };
                            if g + 2 < groups.len() {
                                if tx.send(Ok(ld)).is_err() {
                                    return Ok(()); // the planner stopped
                                }
                            } else {
                                last = Some(ld);
                            }
                        }
                        a = b;
                        last.unwrap()
                    }
                }
            };
            if tx.send(Ok(ld)).is_err() {
                return Ok(()); // the planner stopped
            }

        }
    };
    if let Err(e) = run() {
        let _ = tx.send(Err(e));
    }
}

/// The planner: per round from the loader, repeated pieces become copies (dedup.rs), then
/// the round's manifest and literal bytes go into the plan. Returns the bytes left out of
/// the stream (duplicate files, repeated pieces); an error ends the plan and reaches the
/// compressor.
fn plan_rounds_in(entries: &[Entry], threads: usize, plan: &Plan, rx: crate::par::Rx<io::Result<Loaded>>) -> io::Result<(u64, u64, u64)> {
    let est = entries.iter().filter(|e| !e.dir && e.size >= crate::dedup::MIN_FILE).map(|e| e.size).sum();
    let mut dedup = crate::dedup::Dedup::new(est);
    let mut dup: Vec<Option<usize>> = vec![None; entries.len()];
    let mut segs: Vec<Option<Vec<Seg>>> = vec![None; entries.len()];
    // layout of each unpacked bundle
    let mut maps: Vec<Option<Arc<crate::unity::Map>>> = vec![None; entries.len()];
    let (mut dup_bytes, mut rep_bytes, mut grown) = (0u64, 0u64, 0u64);
    let ext = |e: &Entry| e.rel.rsplit_once('.').map(|(_, x)| x.to_ascii_lowercase()).unwrap_or_default();
    let mut prev: (Option<String>, bool) = (None, false);
    let copied = |s: &Option<Vec<Seg>>| -> u64 { s.iter().flatten().map(|g| if matches!(g, Seg::Copy { .. }) { g.len() } else { 0 }).sum() };
    for ld in rx {
        let mut ld = ld?;
        if plan.st.lock().unwrap().stop {
            break;
        }
        let mut skipped = 0u64;
        for (i, m) in &ld.packed {
            grown += m.xs - entries[*i].size;
            maps[*i] = Some(m.clone());
        }
        for &(j, i) in &ld.dups {
            dup[j] = Some(i);
            dup_bytes += entries[j].size;
            skipped += entries[j].size;
        }
        // repeated pieces
        let found = if ld.ded.is_empty() {
            Vec::new()
        } else {
            let files: Vec<(usize, &Path, u64, u64)> = ld.ded.iter().map(|&k| (ld.at[k].0, entries[ld.at[k].0].path.as_path(), ld.at[k].1, ld.at[k].2)).collect();
            let data: Vec<&[u8]> = ld.ded.iter().map(|&k| &ld.mem.buf[ld.at[k].3..ld.at[k].3 + ld.at[k].2 as usize]).collect();
            let fmaps: Vec<Option<Arc<crate::unity::Map>>> = ld.ded.iter().map(|&k| maps[ld.at[k].0].clone()).collect();
            dedup.round(&files, &data, &fmaps, std::mem::take(&mut ld.chunks), threads)?
        };
        let (at0, base) = {
            let st = plan.st.lock().unwrap();
            (st.decided, st.paths.len())
        };
        // the round's literal pieces: (file in round, offset, length, position in memory)
        let mut lits: Vec<(usize, u64, u64, usize)> = Vec::new();
        let mut cuts = Vec::new();
        let mut paths = Vec::new();
        let m = if let Some((off, len)) = ld.part {
            let i = ld.a;
            let e = &entries[i];
            let s = found.into_iter().next().flatten();
            let c = copied(&s);
            rep_bytes += c;
            skipped += c;
            let ranges = part_ranges(off, len, &s);
            file_cuts(e, ext(e), off == 0, at0, &ranges, &mut prev, &mut cuts);
            for &(o, l) in ranges.iter().filter(|q| q.1 > 0) {
                lits.push((0, o, l, (o - off) as usize));
            }
            paths.push(e.path.clone());
            manifest_part(i, e, off, len, &s)
        } else {
            for (&k, s) in ld.ded.iter().zip(found) {
                let c = copied(&s);
                rep_bytes += c;
                skipped += c;
                segs[ld.at[k].0] = s;
            }
            let mut at = at0;
            let mut ki = 0;
            for i in (ld.a..ld.b).filter(|&i| !entries[i].dir && dup[i].is_none()) {
                let e = &entries[i];
                let r = part_ranges(0, maps[i].as_ref().map_or(e.size, |m| m.xs), &segs[i]);
                file_cuts(e, ext(e), true, at, &r, &mut prev, &mut cuts);
                while ki < ld.at.len() && ld.at[ki].0 < i {
                    ki += 1;
                }
                let pos = ld.at.get(ki).filter(|x| x.0 == i).map_or(0, |x| x.3);
                for &(o, l) in r.iter().filter(|q| q.1 > 0) {
                    lits.push((paths.len(), o, l, pos + o as usize));
                    at += l;
                }
                paths.push(e.path.clone());
            }
            manifest(entries, &dup, &segs, &maps, ld.a, ld.b)
        };
        let lit_bytes: u64 = lits.iter().map(|x| x.2).sum();
        crate::progress::block(skipped, 0);
        let mut st = plan.st.lock().unwrap();
        let slot = if lit_bytes > 0 && ld.mem.keep(!ld.packed.is_empty()) {
            st.mems.push(Some(Arc::new(std::mem::replace(&mut ld.mem, RoundMem::new(0)))));
            st.left.push(lit_bytes);
            (st.mems.len() - 1) as u32
        } else {
            NO_MEM
        };
        let mut p = at0;
        for (f, o, l, pos) in lits {
            st.pieces.push((p, Piece { file: (base + f) as u32, off: o, len: l, mem: slot, pos }));
            p += l;
        }
        st.decided = p;
        st.paths.extend(paths);
        st.cuts.extend(cuts);
        st.sides.push((at0, Arc::new(m)));
        plan.cv.notify_all();

    }
    Ok((dup_bytes, rep_bytes, grown))
}

fn safe_join(root: &Path, rel: &str) -> io::Result<PathBuf> {
    let p = Path::new(rel);
    if rel.is_empty() || p.components().any(|c| !matches!(c, Component::Normal(_))) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsafe path in archive: {rel}")));
    }
    Ok(root.join(p))
}

/// Whether Windows would write a file of this path under another name: `a:b` goes into a
/// hidden part of `a`, `a\\b` into a folder `a`, and a last dot or space is dropped.
fn changed_on_windows(rel: &str) -> bool {
    rel.contains([':', '\\']) || rel.split('/').any(|n| n.ends_with(['.', ' ']))
}

/// `safe_join` for a file or folder about to be written.
fn out_path(root: &Path, rel: &str) -> io::Result<PathBuf> {
    if cfg!(windows) && changed_on_windows(rel) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("Windows cannot hold a file of this name: {rel} (nzip x -i PATH extracts others)")));
    }
    safe_join(root, rel)
}

/// How a file is rebuilt, in order.
enum Part {
    /// the next bytes of the stream
    Stream(u64),
    /// bytes [off, off + len) of entry `src`: an earlier file, or this one (the stream
    /// bytes of an unpacked bundle)
    Copy(usize, u64, u64),
    /// the whole file of entry `src`, an unpacked bundle, of `len` bytes
    Raw(usize, u64),
}


/// An output file other writes may copy from.
struct Src {
    path: PathBuf,
    /// writes of this file still queued for the writer threads
    pending: Arc<Pend>,
}

/// A file's writes still queued, and how far it is written: its writes go in order on one
/// writer, so every byte below `done` is in the file.
#[derive(Default)]
struct Pend {
    n: AtomicUsize,
    done: AtomicU64,
}

/// An entry read from a manifest.
struct Seen {
    src: Arc<Src>,
    kind: u8,
    /// permission bits, if the archive keeps them
    mode: Option<u32>,
    size: u64,
    /// layout of an unpacked bundle (kind 5)
    map: Option<Arc<crate::unity::Map>>,
    /// output position of the file's first byte (u64::MAX until the file is opened)
    start: u64,
}

/// Output bytes [pos, pos + len) held in memory: `data[off..off + len]` of decoded block `id`.
struct Run {
    pos: u64,
    data: Arc<Buf>,
    id: u64,
    off: usize,
    len: usize,
}

/// Part of a write.
enum WPiece {
    /// bytes [off, off + len) of a decoded block
    Mem(Arc<Buf>, usize, usize),
    /// bytes [off, off + len) of an earlier output file (or an earlier write of this one),
    /// read back by the writer once that file's writes are done
    File(Arc<Src>, u64, usize),
    /// stream bytes [off, off + len) of an earlier unpacked bundle, read back by the writer
    /// from the packed file once that is written (unity::Map::read)
    Unp(Arc<Src>, Arc<crate::unity::Map>, u64, usize),
    /// an unpacked bundle block, made of these pieces (`u` bytes), which the writer packs
    /// again into the `c` bytes it came from
    Pack(Vec<WPiece>, u32, u32),
}

impl WPiece {
    /// Bytes it writes.
    fn len(&self) -> usize {
        match self {
            WPiece::Mem(_, _, l) | WPiece::File(_, _, l) | WPiece::Unp(_, _, _, l) => *l,
            WPiece::Pack(_, _, c) => *c as usize,
        }
    }

    /// Its first `k` bytes and the rest, if any (not for `Pack`).
    fn split(self, k: usize) -> (WPiece, Option<WPiece>) {
        let l = self.len();
        if k >= l {
            return (self, None);
        }
        match self {
            WPiece::Mem(d, o, _) => (WPiece::Mem(d.clone(), o, k), Some(WPiece::Mem(d, o + k, l - k))),
            WPiece::File(s, o, _) => (WPiece::File(s.clone(), o, k), Some(WPiece::File(s, o + k as u64, l - k))),
            WPiece::Unp(s, m, o, _) => (WPiece::Unp(s.clone(), m.clone(), o, k), Some(WPiece::Unp(s, m, o + k as u64, l - k))),
            WPiece::Pack(..) => unreachable!("a packed block is never split"),
        }
    }

    /// Appends `p` to `list`, merged with the last piece when they are adjacent.
    fn push(list: &mut Vec<WPiece>, p: WPiece) {
        match (list.last_mut(), p) {
            (Some(WPiece::Mem(d, o, l)), WPiece::Mem(e, po, pl)) if Arc::ptr_eq(d, &e) && *o + *l == po => *l += pl,
            (Some(WPiece::File(s, o, l)), WPiece::File(t, po, pl)) if Arc::ptr_eq(s, &t) && *o + *l as u64 == po => *l += pl,
            (Some(WPiece::Unp(s, _, o, l)), WPiece::Unp(t, _, po, pl)) if Arc::ptr_eq(s, &t) && *o + *l as u64 == po => *l += pl,
            (_, p) => list.push(p),
        }
    }
}

/// Rebuilds an unpacked bundle (unity.rs) from the pieces of its stream bytes as they come:
/// the header, stored blocks and tail as they are, each LZ4 block gathered into a `Pack`
/// for a writer to pack again.
struct Rebuild {
    map: Arc<crate::unity::Map>,
    /// stream bytes taken so far, the block being gathered and its pieces so far
    x: u64,
    blk: usize,
    part: Vec<WPiece>,
}

impl Rebuild {
    fn new(map: Arc<crate::unity::Map>) -> Rebuild {
        Rebuild { map, x: 0, blk: 0, part: Vec::new() }
    }

    /// Takes the next piece of stream bytes, adding what to write to `out`.
    fn feed(&mut self, p: WPiece, out: &mut Vec<WPiece>) -> io::Result<()> {
        let mut p = Some(p);
        while let Some(q) = p.take() {
            // the region `x` is in: header, a block, or the tail
            let (end, blk) = if self.x < self.map.start {
                (self.map.start, None)
            } else if let Some(b) = self.map.blocks.get(self.blk) {
                (b.x + b.u as u64, Some(*b))
            } else {
                (self.map.xs, None)
            };
            let k = ((end - self.x) as usize).min(q.len());
            if k == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad bundle in archive"));
            }
            let (a, rest) = q.split(k);
            self.x += k as u64;
            match blk {
                Some(b) if b.lz => {
                    WPiece::push(&mut self.part, a);
                    if self.x == end {
                        out.push(WPiece::Pack(std::mem::take(&mut self.part), b.u, b.c));
                    }
                }
                _ => WPiece::push(out, a),
            }
            if blk.is_some() && self.x == end {
                self.blk += 1;
            }
            p = rest;
        }
        Ok(())
    }

    /// Whether every stream byte and block came.
    fn done(&self) -> bool {
        self.x == self.map.xs && self.blk == self.map.blocks.len()
    }
}

/// The file being written.
struct Cur {
    me: usize,
    f: Arc<Target>,
    /// its writer thread
    w: usize,
    parts: VecDeque<Part>,
    /// file offset of `list`: everything before it is queued for the writers
    at: u64,
    /// pieces gathered into the next write, and their total length
    list: Vec<WPiece>,
    len: usize,
    /// an unpacked bundle being rebuilt
    pack: Option<Rebuild>,
}

/// Bytes per write.
const CHUNK: usize = 1 << 20;
/// What creating a file or folder costs, counted as bytes of writing.
const MAKE_COST: u64 = 4096;

/// One positioned write into `t` (with an empty list: just create `t`).
struct Job {
    t: Arc<Target>,
    /// the file's count of queued writes
    pending: Arc<Pend>,
    off: u64,
    list: Vec<WPiece>,
}

impl Job {
    /// The writing it takes: picks the least busy writer.
    fn cost(&self) -> u64 {
        // a bundle block is gathered and packed again: its unpacked bytes are the work
        self.list.iter().map(|p| if let WPiece::Pack(_, u, _) = p { *u as u64 } else { p.len() as u64 }).sum::<u64>() + MAKE_COST
    }

    /// What it counts against the queue cap: decoded bytes it holds in memory. Bytes copied
    /// from files already written hold no memory and count a sixteenth: counted in full, one
    /// big file made of copies filled the queue for its writer while the other writers had
    /// nothing to do.
    fn held(&self) -> u64 {
        fn one(p: &WPiece) -> u64 {
            match p {
                WPiece::Mem(_, _, l) => *l as u64,
                WPiece::Pack(list, ..) => list.iter().map(one).sum(),
                WPiece::File(_, _, l) | WPiece::Unp(_, _, _, l) => *l as u64 / 16,
            }
        }
        self.list.iter().map(one).sum::<u64>() + MAKE_COST
    }
}

/// A file or folder to create. Writer threads create it with its first write (so creating
/// many small files runs in parallel too); folders above it are made when missing.
struct Target {
    path: PathBuf,
    dir: bool,
    mode: Option<u32>,
    /// written in parts and maybe opened more than once: what is there stays
    part: bool,
    file: std::sync::OnceLock<File>,
    making: Mutex<()>,
}

impl Target {
    fn new(path: PathBuf, dir: bool, mode: Option<u32>) -> Arc<Target> {
        Arc::new(Target { path, dir, mode, part: false, file: std::sync::OnceLock::new(), making: Mutex::new(()) })
    }

    fn part(path: PathBuf, mode: Option<u32>) -> Arc<Target> {
        Arc::new(Target { path, dir: false, mode, part: true, file: std::sync::OnceLock::new(), making: Mutex::new(()) })
    }

    fn open(f: File) -> Arc<Target> {
        Arc::new(Target { path: PathBuf::new(), dir: false, mode: None, part: false, file: std::sync::OnceLock::from(f), making: Mutex::new(()) })
    }

    /// The open file, created on first use (a folder: created, None).
    fn get(&self) -> io::Result<Option<&File>> {
        if let Some(f) = self.file.get() {
            return Ok(Some(f));
        }
        let _g = self.making.lock().unwrap();
        if self.dir {
            fs::create_dir_all(&self.path)?;
            return Ok(None);
        }
        if let Some(f) = self.file.get() {
            return Ok(Some(f));
        }
        let create = || crate::sys::open_mode(File::options().write(true).create(true).truncate(!self.part), &self.path, self.mode);
        let f = match create() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Some(d) = self.path.parent() {
                    fs::create_dir_all(d)?;
                }
                create()?
            }
            r => r?,
        };
        Ok(Some(self.file.get_or_init(|| f)))
    }
}

// a bundle block being gathered to be packed again (on any thread)
thread_local!(static PACK_RAW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) });

/// A writer thread's own buffers and the files it has open for reading back.
struct Worker {
    back: Vec<u8>,
    /// bundle blocks gathered and packed again, and the last block read back from a bundle
    cache: crate::unity::SharedView,
    /// threads to pack bundle blocks again on
    threads: usize,
    gather: Vec<u8>,
    readers: Vec<(Arc<Src>, File)>,
    /// writes on their way to the disk (bounded, see disk.rs)
    behind: crate::disk::Behind,
}

impl crate::disk::Handle for Target {
    fn file(&self) -> &File {
        // only files that were written to get here
        self.file.get().expect("written file is open")
    }
}

impl Worker {
    /// `s` opened for reading (the most recent few stay open).
    fn reader(&mut self, s: &Arc<Src>) -> io::Result<&File> {
        if let Some(i) = self.readers.iter().position(|(r, _)| Arc::ptr_eq(r, s)) {
            let e = self.readers.remove(i);
            self.readers.push(e);
        } else {
            if self.readers.len() >= 8 {
                self.readers.remove(0);
            }
            self.readers.push((s.clone(), File::open(&s.path)?));
        }
        Ok(&self.readers.last().unwrap().1)
    }

    /// Reads piece `p` (bytes copied from a file already written) into `buf`; `own`: the
    /// job's file's count of queued writes (its earlier writes went first on this writer).
    fn read_back(&mut self, p: &WPiece, own: &Arc<Pend>, buf: &mut [u8]) -> io::Result<()> {
        let short = || io::Error::new(io::ErrorKind::InvalidData, "copy source is too short");
        match p {
            WPiece::File(s, off, _) => {
                if !Arc::ptr_eq(&s.pending, own) {
                    wait_written(&s.pending, *off + buf.len() as u64);
                }
                crate::sys::read_at(self.reader(s)?, buf, *off).map_err(|_| short())
            }
            WPiece::Unp(s, m, off, _) => {
                if !Arc::ptr_eq(&s.pending, own) {
                    wait_written(&s.pending, m.file_end(*off + buf.len() as u64));
                }
                let blank = crate::unity::SharedView { shared: self.cache.shared.clone(), packed: Vec::new() };
                let mut cache = std::mem::replace(&mut self.cache, blank);
                let r = self.reader(s).and_then(|f| m.read(f, *off, buf, &mut cache));
                self.cache = cache;
                r
            }
            _ => Ok(()),
        }
    }

    /// Runs one write job.
    fn run(&mut self, job: &Job) -> io::Result<()> {
        let Some(f) = job.t.get()? else { return Ok(()) };
        // bytes copied from files already written: read them back first
        let back: usize = job.list.iter().map(|p| if let WPiece::File(..) | WPiece::Unp(..) = p { p.len() } else { 0 }).sum();
        let mut buf = std::mem::take(&mut self.back);
        buf.clear();
        buf.resize(back, 0);
        let mut at = 0;
        for p in &job.list {
            if let WPiece::File(..) | WPiece::Unp(..) = p {
                let l = p.len();
                self.read_back(p, &job.pending, &mut buf[at..at + l])?;
                at += l;
            }
        }
        // bundle blocks: each gathered and packed again (on all threads) into exactly the
        // bytes it came from
        let blocks: Vec<(&Vec<WPiece>, u32, u32)> = job.list.iter().filter_map(|p| if let WPiece::Pack(l, u, c) = p { Some((l, *u, *c)) } else { None }).collect();
        let shared = &self.cache.shared;
        let own = &job.pending;
        let packs: Vec<io::Result<Vec<u8>>> = crate::par::map_free(&blocks, self.threads, |&(list, u, c)| {
            let bad = || io::Error::new(io::ErrorKind::InvalidData, "bundle block does not pack back to its size");
            let short = || io::Error::new(io::ErrorKind::InvalidData, "copy source is too short");
            PACK_RAW.with(|r| {
                let mut raw = r.borrow_mut();
                raw.clear();
                raw.resize(u as usize, 0);
                let mut view = crate::unity::SharedView { shared: shared.clone(), packed: Vec::new() };
                let mut open: Option<(*const Src, File)> = None;
                let mut o = 0;
                for q in list {
                    let l = q.len();
                    if o + l > raw.len() {
                        return Err(bad());
                    }
                    let dst = &mut raw[o..o + l];
                    match q {
                        WPiece::Mem(d, at, _) => dst.copy_from_slice(&d[*at..*at + l]),
                        WPiece::File(s, off, _) | WPiece::Unp(s, _, off, _) => {
                            let need = match q {
                                WPiece::Unp(_, m, ..) => m.file_end(off + l as u64),
                                _ => off + l as u64,
                            };
                            if !Arc::ptr_eq(&s.pending, own) {
                                wait_written(&s.pending, need);
                            }
                            if open.as_ref().is_none_or(|x| x.0 != Arc::as_ptr(s)) {
                                open = Some((Arc::as_ptr(s), File::open(&s.path)?));
                            }
                            let f = &open.as_ref().unwrap().1;
                            match q {
                                WPiece::Unp(_, m, ..) => m.read(f, *off, dst, &mut view)?,
                                _ => crate::sys::read_at(f, dst, *off).map_err(|_| short())?,
                            }
                        }
                        WPiece::Pack(..) => return Err(bad()),
                    }
                    o += l;
                }
                if o != u as usize {
                    return Err(bad());
                }
                let mut b = Vec::with_capacity(c as usize + 16);
                crate::unity::lz4_encode(&raw, &mut b);
                if b.len() != c as usize {
                    return Err(bad());
                }
                Ok(b)
            })
        });
        let packs = packs.into_iter().collect::<io::Result<Vec<Vec<u8>>>>()?;
        self.back = buf;
        let mut parts: Vec<&[u8]> = Vec::with_capacity(job.list.len());
        let (mut at, mut pk) = (0, 0);
        for p in &job.list {
            match p {
                WPiece::Mem(d, o, l) => parts.push(&d[*o..*o + *l]),
                WPiece::File(..) | WPiece::Unp(..) => {
                    let l = p.len();
                    parts.push(&self.back[at..at + l]);
                    at += l;
                }
                WPiece::Pack(..) => {
                    parts.push(&packs[pk]);
                    pk += 1;
                }
            }
        }
        if parts.is_empty() {
            return Ok(());
        }
        crate::disk::admit();
        crate::sys::write_vec_at(f, &parts, job.off, &mut self.gather)?;
        let len: usize = parts.iter().map(|p| p.len()).sum();
        job.pending.done.store(job.off + len as u64, Ordering::Release);
        self.behind.wrote(job.t.clone() as crate::disk::Written, job.off, len as u64);
        Ok(())
    }
}

/// State the writer threads share with the sender.
struct Shared {
    /// cost of the writes queued on each writer
    load: Vec<std::sync::atomic::AtomicU64>,
    /// what all queued writes hold (`Job::held`); the sender waits while it is over the cap
    flight: Mutex<u64>,
    room: std::sync::Condvar,
    err: Mutex<Option<io::Error>>,
}

/// Writer threads. Each file goes to one writer (the least busy one when the file starts):
/// writes into one file take turns in the kernel anyway, so this keeps every writer on its
/// own file, and several files are written at once while the next blocks decode.
struct Writers {
    tx: Vec<crate::par::Tx<Job>>,
    sh: Arc<Shared>,
    /// most held by queued writes before `send` waits
    cap: u64,
    /// where the search for an idle writer starts (spreads small files)
    next: std::cell::Cell<usize>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Writers {
    /// `n` threads; at most about `cap` bytes queued; bundle blocks pack on up to `threads`.
    fn new(n: usize, cap: u64, threads: usize) -> Writers {
        let blocks = Arc::new(crate::unity::Shared::new(crate::unity::SHARED_CAP()));
        let n = n.max(1);
        let sh = Arc::new(Shared {
            load: (0..n).map(|_| Default::default()).collect(),
            flight: Mutex::new(0),
            room: std::sync::Condvar::new(),
            err: Mutex::new(None),
        });
        let mut tx = Vec::with_capacity(n);
        let threads = (0..n)
            .map(|i| {
                let (t, rx) = crate::par::channel::<Job>(usize::MAX);
                tx.push(t);
                let sh = sh.clone();
                let cache = crate::unity::SharedView { shared: blocks.clone(), packed: Vec::new() };
                crate::par::spawn("nz-unpack", move || {
                    let mut me = Worker { back: Vec::new(), cache, threads, gather: Vec::new(), readers: Vec::new(), behind: crate::disk::Behind::new(crate::disk::IN_FLIGHT / n as u64) };
                    while let Ok(job) = rx.recv() {
                        let (cost, held) = (job.cost(), job.held());
                        if sh.err.lock().unwrap().is_none()
                            && let Err(e) = me.run(&job)
                        {
                            sh.err.lock().unwrap().get_or_insert(e);
                        }
                        let pending = job.pending.clone();
                        drop(job);
                        pending.n.fetch_sub(1, Ordering::Release);
                        sh.load[i].fetch_sub(cost, Ordering::Relaxed);
                        *sh.flight.lock().unwrap() -= held;
                        sh.room.notify_one();
                    }
                })
            })
            .map(crate::par::started)
            .collect();
        Writers { tx, sh, cap: cap.max(1), next: std::cell::Cell::new(0), threads }
    }

    fn check(&self) -> io::Result<()> {
        match &*self.sh.err.lock().unwrap() {
            Some(e) => Err(io::Error::new(e.kind(), e.to_string())),
            None => Ok(()),
        }
    }

    /// The writer for a new file: the one with the least queued.
    fn pick(&self) -> usize {
        let n = self.tx.len();
        let s = self.next.get();
        self.next.set((s + 1) % n);
        (0..n).map(|k| (s + k) % n).min_by_key(|&w| self.sh.load[w].load(Ordering::Relaxed)).unwrap_or(0)
    }

    /// Queues `job` on writer `w`, first waiting while too much is queued.
    fn send(&self, w: usize, job: Job) -> io::Result<()> {
        let (cost, held) = (job.cost(), job.held());
        let mut f = self.sh.flight.lock().unwrap();
        while *f > 0 && *f + held > self.cap {
            f = self.sh.room.wait(f).unwrap();
        }
        *f += held;
        drop(f);
        self.sh.load[w].fetch_add(cost, Ordering::Relaxed);
        job.pending.n.fetch_add(1, Ordering::Relaxed);
        self.tx[w].send(job).map_err(|_| io::Error::other("writer stopped"))
    }

    fn stop(&mut self) {
        self.tx.clear();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Drop for Writers {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Writer threads for unpacking with `threads` threads.
fn writer_threads(threads: usize) -> usize {
    crate::sys::dev_num("NZ_WR", (threads / 4).clamp(1, 8))
}

/// Bytes of a single file queued for writing.
const FILE_QUEUE: u64 = 8 * crate::container::BLOCK_SIZE as u64;

/// Output of a single-file archive: blocks go to a writer thread as positioned writes.
pub struct FileSink {
    t: Arc<Target>,
    pending: Arc<Pend>,
    at: u64,
    w: Writers,
}

impl FileSink {
    pub fn new(f: File) -> FileSink {
        // one file: its writes take turns in the kernel, so one writer
        FileSink { t: Target::open(f), pending: Arc::new(Pend::default()), at: 0, w: Writers::new(1, FILE_QUEUE, 1) }
    }

    /// Waits for every write; the file is closed when this returns.
    pub fn finish(mut self) -> io::Result<()> {
        self.w.stop();
        self.w.check()
    }
}

impl crate::container::Sink for FileSink {
    fn holds(&self) -> u64 {
        FILE_QUEUE + crate::container::BLOCK_SIZE as u64
    }

    fn block(&mut self, d: Arc<Buf>) -> io::Result<()> {
        self.w.check()?;
        let len = d.len();
        let job = Job { t: self.t.clone(), pending: self.pending.clone(), off: self.at, list: vec![WPiece::Mem(d, 0, len)] };
        self.w.send(0, job)?;
        self.at += len as u64;
        Ok(())
    }
}

impl Write for FileSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        crate::container::Sink::block(self, Buf::new(buf.to_vec()))?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Waits until the file's first `need` bytes are written (or nothing is queued for it).
fn wait_written(p: &Pend, need: u64) {
    let mut spins = 0u32;
    // (once nothing is queued, a failed write is what left it short: the read finds out)
    while p.done.load(Ordering::Acquire) < need && p.n.load(Ordering::Acquire) > 0 {
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
    }
}

/// A size from a dev variable in MB, else `def`.
fn dev_mb(name: &str, def: u64) -> u64 {
    match crate::sys::dev_var(name).and_then(|v| v.parse::<u64>().ok()) {
        Some(mb) => (mb << 20).max(1 << 20),
        None => def,
    }
}

/// Writer that rebuilds the folder from the decompressed stream.
pub struct Unpacker {
    root: PathBuf,
    /// Files in stream order: entry index and its parts.
    files: VecDeque<(usize, VecDeque<Part>)>,
    cur: Option<Cur>,
    /// Bytes written by copying (duplicate files and repeated pieces; not in the stream).
    copied: u64,
    /// Bytes unpacked bundles have more in the stream than in their files.
    grown: u64,
    /// every entry so far (duplicates and copies point back at these)
    seen: Vec<Seen>,
    /// whether the archive keeps permissions, and those that can only be set at the very end
    modes: bool,
    late: Vec<(PathBuf, u32)>,
    /// rounds read so far
    rounds: usize,
    /// a file whose pieces go on in the next round: (entry, its bytes covered so far)
    more: Option<(usize, u64)>,
    /// the latest decoded output still in memory (in output order; copied pieces read back
    /// from files leave gaps): copies inside it point at these blocks. The window is kept
    /// small so its blocks go back to the pool and decoding reuses warm memory.
    runs: VecDeque<Run>,
    /// blocks the runs point into: id -> (runs, bytes); `kept` = their total bytes, at
    /// most about `win`
    held: std::collections::HashMap<u64, (usize, usize)>,
    kept: usize,
    win: usize,
    /// writes queued at most (bytes)
    cap: u64,
    /// next block id
    ids: u64,
    /// bytes output so far
    pos: u64,
    w: Writers,
}

impl Unpacker {
    /// `modes`: the archive keeps permissions.
    pub fn new(root: &Path, threads: usize, modes: bool) -> Unpacker {
        let budget = crate::sys::mem_budget();
        let win = dev_mb("NZ_WIN", (budget / 16).clamp(16 << 20, 256 << 20)) as usize;
        let cap = dev_mb("NZ_CAP", (budget / 16).clamp(16 << 20, 256 << 20));
        Unpacker {
            root: root.to_path_buf(),
            files: Default::default(),
            cur: None,
            copied: 0,
            grown: 0,
            seen: Vec::new(),
            modes,
            late: Vec::new(),
            rounds: 0,
            more: None,
            runs: VecDeque::new(),
            held: Default::default(),
            kept: 0,
            win,
            cap,
            ids: 0,
            pos: 0,
            w: Writers::new(writer_threads(threads), cap, threads),
        }
    }

    fn parse_manifest(&mut self, m: &[u8]) -> io::Result<()> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if self.rounds == 0 {
            fs::create_dir_all(&self.root)?;
        }
        let mut r = io::Cursor::new(m);
        let n = read_varint(&mut r)?;
        self.rounds += 1;
        for j in 0..n {
            let mut k = [0u8];
            r.read_exact(&mut k)?;
            let own_mode = k[0] & MODE != 0;
            k[0] &= !MODE;
            if own_mode && k[0] == 4 {
                return Err(bad("bad entry kind"));
            }
            if self.more.is_some() != (j == 0 && k[0] == 4) {
                return Err(bad("a file's pieces do not go on where they should"));
            }
            if k[0] == 4 {
                // more pieces of the previous round's last file
                let (me, mut at) = self.more.take().unwrap();
                let size = self.seen[me].size;
                let mut parts = VecDeque::new();
                self.pieces(&mut r, me, true, &mut at, &mut parts)?;
                if at > size || (at < size && j + 1 != n) {
                    return Err(bad("pieces do not add up to the file size"));
                }
                if at < size {
                    self.more = Some((me, at));
                }
                parts.retain(|q| !matches!(q, Part::Stream(0) | Part::Copy(_, _, 0)));
                match &mut self.cur {
                    Some(c) if c.me == me => c.parts.extend(parts),
                    _ => match self.files.back_mut() {
                        Some((i, p)) if *i == me => p.extend(parts),
                        _ => return Err(bad("a file's pieces do not go on where they should")),
                    },
                }
                continue;
            }
            let mut name = vec![0u8; (read_varint(&mut r)? as usize).min(m.len())];
            r.read_exact(&mut name)?;
            let rel = String::from_utf8(name).map_err(|_| bad("bad path"))?;
            let p = out_path(&self.root, &rel)?;
            let dir = k[0] == 1;
            let m = if own_mode { read_varint(&mut r)? } else { usual_mode(dir) as u64 };
            if m > 0o7777 {
                return Err(bad("bad permissions in archive"));
            }
            let mode = self.modes.then_some(m as u32);
            if let Some(m) = mode.filter(|&m| dir || crate::sys::late_mode(m)) {
                self.late.push((PathBuf::from(&rel), m));
            }
            let me = self.seen.len();
            let seen = &self.seen;
            let more = self.more;
            let src = |i: usize| match seen.get(i) {
                Some(s) if (s.kind == 0 || s.kind == 3 || s.kind == 5) && more.is_none_or(|m| m.0 != i) => Ok(s.size),
                _ => Err(bad("bad copy source")),
            };
            let mut parts = VecDeque::new();
            let mut map = None;
            let size = match k[0] {
                1 => {
                    let job = Job { t: Target::new(p.clone(), true, None), pending: Arc::new(Pend::default()), off: 0, list: Vec::new() };
                    self.w.send(self.w.pick(), job)?;
                    0
                }
                0 => {
                    let size = read_varint(&mut r)?;
                    parts.push_back(Part::Stream(size));
                    size
                }
                2 => {
                    // a duplicate: the whole earlier file (of a bundle: its file, not its
                    // stream bytes)
                    let i = read_varint(&mut r)? as usize;
                    let size = src(i)?;
                    parts.push_back(if seen[i].kind == 5 { Part::Raw(i, size) } else { Part::Copy(i, 0, size) });
                    size
                }
                3 => {
                    let size = read_varint(&mut r)?;
                    let mut at = 0u64;
                    self.pieces(&mut r, me, true, &mut at, &mut parts)?;
                    // a file too big for one round goes on in the next one (it ends the round)
                    if at > size || (at < size && j + 1 != n) {
                        return Err(bad("pieces do not add up to the file size"));
                    }
                    if at < size {
                        self.more = Some((me, at));
                    }
                    size
                }
                5 => {
                    let size = read_varint(&mut r)?;
                    let xs = read_varint(&mut r)?;
                    if xs < size || xs > crate::unity::MAX_UNPACKED as u64 {
                        return Err(bad("bad bundle in archive"));
                    }
                    map = Some(Arc::new(crate::unity::Map::get(&mut r, xs, size)?));
                    let mut at = 0u64;
                    self.pieces(&mut r, me, false, &mut at, &mut parts)?;
                    if at != xs {
                        return Err(bad("pieces do not add up to the file size"));
                    }
                    self.grown += xs - size;
                    size
                }
                _ => return Err(bad("bad entry kind")),
            };
            if k[0] != 1 {
                parts.retain(|q| !matches!(q, Part::Stream(0) | Part::Copy(_, _, 0) | Part::Raw(_, 0)));
                self.files.push_back((me, parts));
            }
            let src = Arc::new(Src { path: p, pending: Arc::new(Pend::default()) });
            self.seen.push(Seen { src, kind: k[0], mode, size, map, start: u64::MAX });
        }
        Ok(())
    }

    /// Reads a count and that many pieces of entry `me`, which has `at` bytes so far
    /// (`own`: may copy from itself).
    fn pieces(&self, r: &mut io::Cursor<&[u8]>, me: usize, own: bool, at: &mut u64, parts: &mut VecDeque<Part>) -> io::Result<()> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        let count = read_varint(r)?;
        for _ in 0..count {
            let v = read_varint(r)?;
            let l = v >> 1;
            if v & 1 == 0 {
                parts.push_back(Part::Stream(l));
            } else {
                let back = read_varint(r)? as usize;
                let off = read_varint(r)?;
                let (from, have) = if back == 0 && own {
                    // an earlier part of this same file
                    (me, *at)
                } else {
                    let i = me.checked_sub(back).filter(|_| back > 0).ok_or_else(|| bad("bad copy source"))?;
                    match self.seen.get(i) {
                        Some(s) if (s.kind == 0 || s.kind == 3) && self.more.is_none_or(|m| m.0 != i) => (i, s.size),
                        // an unpacked bundle: its stream bytes
                        Some(Seen { kind: 5, map: Some(m), .. }) => (i, m.xs),
                        _ => return Err(bad("bad copy source")),
                    }
                };
                if off.checked_add(l).is_none_or(|e| e > have) {
                    return Err(bad("bad copy source"));
                }
                parts.push_back(Part::Copy(from, off, l));
            }
            *at = at.checked_add(l).ok_or_else(|| bad("bad piece"))?;
        }
        Ok(())
    }

    /// Drops the oldest runs while the blocks they hold exceed the window.
    fn trim(&mut self) {
        while self.kept > self.win && self.runs.len() > 1 {
            let r = self.runs.pop_front().unwrap();
            let h = self.held.get_mut(&r.id).unwrap();
            h.0 -= 1;
            if h.0 == 0 {
                self.kept -= h.1;
                self.held.remove(&r.id);
            }
        }
    }

    /// Hands the gathered pieces of the current file to its writer.
    fn seal(&mut self) -> io::Result<()> {
        let Some(c) = self.cur.as_mut() else { return Ok(()) };
        if c.list.is_empty() {
            return Ok(());
        }
        let list = std::mem::take(&mut c.list);
        self.w.send(c.w, Job { t: c.f.clone(), pending: self.seen[c.me].src.pending.clone(), off: c.at, list })?;
        c.at += c.len as u64;
        c.len = 0;
        Ok(())
    }

    /// Adds a piece of the current file's (stream) bytes to its next write (through the
    /// rebuild for an unpacked bundle); seals a full write.
    fn emit(&mut self, p: WPiece) -> io::Result<()> {
        let c = self.cur.as_mut().expect("a file is open");
        match c.pack.as_mut() {
            None => {
                c.len += p.len();
                WPiece::push(&mut c.list, p);
            }
            Some(rb) => {
                let mut out = Vec::new();
                rb.feed(p, &mut out)?;
                for q in out {
                    c.len += q.len();
                    WPiece::push(&mut c.list, q);
                }
            }
        }
        if c.len >= CHUNK {
            self.seal()?;
        }
        Ok(())
    }

    /// Appends `data[off..off + len]` (block `id`) to the current file.
    fn put(&mut self, data: &Arc<Buf>, id: u64, off: usize, len: usize) -> io::Result<()> {
        // remember where these output bytes are
        match self.runs.back_mut() {
            Some(r) if r.id == id && r.off + r.len == off && r.pos + r.len as u64 == self.pos => r.len += len,
            _ => {
                self.runs.push_back(Run { pos: self.pos, data: data.clone(), id, off, len });
                let h = self.held.entry(id).or_insert((0, data.len()));
                if h.0 == 0 {
                    self.kept += h.1;
                }
                h.0 += 1;
            }
        }
        self.pos += len as u64;
        self.emit(WPiece::Mem(data.clone(), off, len))
    }

    /// The first run of output bytes [g, end) when they are all in memory.
    fn in_window(&self, g: u64, end: u64) -> Option<usize> {
        let j = self.runs.partition_point(|r| r.pos + r.len as u64 <= g);
        let (mut q, mut k) = (g, j);
        while q < end {
            let r = self.runs.get(k)?;
            if r.pos > q {
                return None;
            }
            q = r.pos + r.len as u64;
            k += 1;
        }
        Some(j)
    }

    /// Appends bytes [off, off + len) of entry `src` to the current file (of an unpacked
    /// bundle: its stream bytes).
    fn copy(&mut self, src: usize, off: u64, len: u64) -> io::Result<()> {
        let bad = || io::Error::new(io::ErrorKind::InvalidData, "bad copy source");
        let g = self.seen[src].start.checked_add(off).ok_or_else(bad)?;
        let end = g.checked_add(len).ok_or_else(bad)?;
        if end > self.pos {
            return Err(bad());
        }
        if let Some(mut j) = self.in_window(g, end) {
            // in memory: point at the same blocks (new runs only go after `end`)
            let mut q = g;
            while q < end {
                let r = &self.runs[j];
                let o = (q - r.pos) as usize;
                let k = ((end - q) as usize).min(r.len - o);
                let (data, id, at) = (r.data.clone(), r.id, r.off + o);
                self.put(&data, id, at, k)?;
                q += k as u64;
                j += 1;
            }
            self.trim();
            return Ok(());
        }
        // older: the writer reads it back from the file once that is written. From this
        // same file, the bytes must be in an earlier write (which goes first on its writer).
        if self.cur.as_ref().is_some_and(|c| c.me == src && (c.pack.is_some() || off + len > c.at)) {
            if self.cur.as_ref().unwrap().pack.is_some() {
                return Err(bad());
            }
            self.seal()?;
        }
        let s = self.seen[src].src.clone();
        let map = self.seen[src].map.clone();
        let mut done = 0u64;
        while done < len {
            // in write-sized steps, so a writer's read-back buffer stays small
            let k = (len - done).min(CHUNK as u64) as usize;
            let o = off + done;
            self.pos += k as u64;
            self.emit(match &map {
                Some(m) => WPiece::Unp(s.clone(), m.clone(), o, k),
                None => WPiece::File(s.clone(), o, k),
            })?;
            done += k as u64;
        }
        Ok(())
    }

    /// Appends the whole file of entry `src`, an unpacked bundle (`len` bytes), read back
    /// from its file as it is.
    fn copy_file(&mut self, src: usize, len: u64) -> io::Result<()> {
        let s = self.seen[src].src.clone();
        let mut done = 0u64;
        while done < len {
            let k = (len - done).min(CHUNK as u64) as usize;
            self.emit(WPiece::File(s.clone(), done, k))?;
            done += k as u64;
        }
        Ok(())
    }

    /// Runs the copies at the front of the current file; closes it once it is complete.
    fn run_copies(&mut self) -> io::Result<()> {
        loop {
            let Some(c) = &mut self.cur else { return Ok(()) };
            match c.parts.front() {
                Some(&Part::Copy(src, off, len)) => {
                    c.parts.pop_front();
                    self.copy(src, off, len)?;
                    self.copied += len;
                }
                Some(&Part::Raw(src, len)) => {
                    c.parts.pop_front();
                    self.copy_file(src, len)?;
                    self.copied += len;
                }
                Some(Part::Stream(_)) => return Ok(()),
                // its next pieces come with the next round
                None if self.more.is_some_and(|m| m.0 == c.me) => return Ok(()),
                None => {
                    if c.pack.as_ref().is_some_and(|rb| !rb.done()) {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad bundle in archive"));
                    }
                    self.seal()?;
                    self.cur = None;
                    return Ok(());
                }
            }
        }
    }

    fn open_next(&mut self) -> io::Result<()> {
        while self.cur.is_none() {
            let Some((i, parts)) = self.files.pop_front() else { return Ok(()) };
            let f = Target::new(self.seen[i].src.path.clone(), false, self.seen[i].mode);
            self.seen[i].start = self.pos;
            let w = self.w.pick();
            if parts.is_empty() {
                // an empty file: just create it
                self.w.send(w, Job { t: f, pending: self.seen[i].src.pending.clone(), off: 0, list: Vec::new() })?;
            } else {
                let pack = self.seen[i].map.clone().map(Rebuild::new);
                self.cur = Some(Cur { me: i, f, w, parts, at: 0, list: Vec::new(), len: 0, pack });
                self.run_copies()?;
            }
        }
        Ok(())
    }

    /// Ends unpacking; returns the bytes written by copying (not decoded from the stream)
    /// and the bytes unpacked bundles had more in the stream than in their files, and the
    /// permissions for `set_modes` once the folder is in its place.
    pub fn finish(mut self) -> io::Result<(u64, u64, Vec<(PathBuf, u32)>)> {
        if self.rounds == 0 {
            fs::create_dir_all(&self.root)?; // an empty folder has no manifest
        }
        self.open_next()?; // creates any remaining empty or copied files
        if self.cur.is_some() || self.more.is_some() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "archive ended before all files were written"));
        }
        self.runs.clear();
        self.held.clear();
        self.w.stop();
        self.w.check()?;
        Ok((self.copied, self.grown, self.late))
    }
}

/// Sets the permissions `finish` left (of folders: files still had to go into them) under
/// `root`, and its own; what lies inside a folder before the folder.
pub fn set_modes(root: &Path, late: Vec<(PathBuf, u32)>, own: Option<u32>) {
    let mut by: Vec<(u128, u64)> = late.iter().enumerate().map(|(i, l)| (l.0.components().count() as u128, i as u64)).collect();
    crate::sys::sort_keyed(&mut by);
    for (p, m) in by.iter().rev().map(|k| &late[k.1 as usize]) {
        crate::sys::set_mode(&root.join(p), *m);
    }
    if let Some(m) = own {
        crate::sys::set_mode(root, m);
    }
}

/// A round's manifest arrives before the round's bytes.
impl crate::container::Sink for Unpacker {
    fn side(&mut self, m: &[u8]) -> io::Result<()> {
        self.parse_manifest(m)
    }

    fn holds(&self) -> u64 {
        // the window and the queued writes (each may keep a block alive)
        self.win as u64 + self.cap + 2 * crate::container::BLOCK_SIZE as u64
    }

    fn block(&mut self, d: Arc<Buf>) -> io::Result<()> {
        self.w.check()?;
        let id = self.ids;
        self.ids += 1;
        let mut i = 0;
        while i < d.len() {
            self.open_next()?;
            let Some(c) = &mut self.cur else {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "extra data after last file"));
            };
            let Some(Part::Stream(left)) = c.parts.front_mut() else {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "stream bytes where a file expects none"));
            };
            let k = (*left).min((d.len() - i) as u64) as usize;
            *left -= k as u64;
            let last = *left == 0;
            if last {
                c.parts.pop_front();
            }
            self.put(&d, id, i, k)?;
            i += k;
            if last {
                self.run_copies()?;
            }
        }
        self.trim();
        Ok(())
    }
}

impl Write for Unpacker {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        crate::container::Sink::block(self, Buf::new(buf.to_vec()))?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// Every permission bit comes back, for every way a file is stored: plain, empty, a
    /// duplicate whose bits differ from the original's, in pieces, too big for a round; and
    /// for folders nobody may write into.
    #[test]
    fn permissions_survive() {
        let root = std::env::temp_dir().join(format!("nzip-modes-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (src, dst) = (root.join("in"), root.join("out"));
        fs::create_dir_all(src.join("sub/locked/deep")).unwrap();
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
        let base = rnd(3 << 20);
        let mut near = base.clone();
        near[1 << 20] ^= 1;
        let files: Vec<(&str, Vec<u8>, u32)> = vec![
            ("a.sh", b"#!/bin/sh\necho hi\n".to_vec(), 0o755),
            ("b.txt", b"plain".to_vec(), 0o644),
            ("all.txt", b"open to all".to_vec(), 0o777),
            ("group.txt", b"group writes".to_vec(), 0o664),
            ("suid", b"set-user".to_vec(), 0o4755),
            ("empty", Vec::new(), 0o711),
            ("empty.no", Vec::new(), 0o600),
            ("dup1.bin", base.clone(), 0o444),
            ("dup2.bin", base.clone(), 0o2750),
            ("sub/locked/dup3.bin", base, 0o640),
            ("sub/locked/deep/near.bin", near, 0o500),
            ("sub/big.zz", vec![7; 300 << 20], 0o606),
        ];
        let dirs = [("sub/locked/deep", 0o500), ("sub/locked", 0o555), ("sub", 0o1777), ("", 0o750)];
        let chmod = |p: &Path, m: u32| fs::set_permissions(p, fs::Permissions::from_mode(m)).unwrap();
        for (n, d, m) in &files {
            fs::write(src.join(n), d).unwrap();
            chmod(&src.join(n), *m);
        }
        for (n, m) in dirs {
            chmod(&src.join(n), m);
        }
        let plan = Plan::default();
        let mut z = Vec::new();
        let o = crate::container::Options { threads: 4, verbose: false };
        let own = crate::sys::mode(&fs::metadata(&src).unwrap());
        std::thread::scope(|sc| {
            sc.spawn(|| plan_folder(scan(&src, &[]).unwrap().0, 4, &plan));
            crate::container::compress(&plan, crate::container::FLAG_DIR, own, io::Cursor::new(&mut z), &o).unwrap();
        });
        let (h, at) = crate::container::open(&z).unwrap();
        let mut u = Unpacker::new(&dst, 4, h.mode.is_some());
        crate::container::decompress(&z, at, &h, &mut u, 4).unwrap();
        let (.., late) = u.finish().unwrap();
        set_modes(&dst, late, h.mode);
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o7777;
        for (n, d, m) in &files {
            assert!(fs::read(dst.join(n)).unwrap() == *d, "{n}: bytes");
            assert_eq!(mode(&dst.join(n)), *m, "{n}");
        }
        for (n, m) in dirs {
            assert_eq!(mode(&dst.join(n)), m, "folder {n:?}");
        }
        for r in [&src, &dst] {
            for (n, _) in dirs.iter().rev() {
                chmod(&r.join(n), 0o755);
            }
        }
        fs::remove_dir_all(&root).unwrap();
    }

    /// A folder with nothing to keep (empty, or only a symbolic link) comes back empty.
    #[test]
    fn empty_folder() {
        let root = std::env::temp_dir().join(format!("nzip-empty-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (src, dst) = (root.join("in"), root.join("out"));
        fs::create_dir_all(&src).unwrap();
        std::os::unix::fs::symlink("nowhere", src.join("link")).unwrap();
        let plan = Plan::default();
        let mut z = Vec::new();
        let (entries, left) = scan(&src, &[]).unwrap();
        assert_eq!((entries.len(), left.special), (0, 1));
        plan_folder(entries, 2, &plan);
        let o = crate::container::Options { threads: 2, verbose: false };
        crate::container::compress(&plan, crate::container::FLAG_DIR, Some(0o755), io::Cursor::new(&mut z), &o).unwrap();
        let (h, at) = crate::container::open(&z).unwrap();
        // a changed bit anywhere before the trailer's magic is noticed, and an archive without
        // a trailer (older builds) is fine
        for bit in 0..(z.len() - 4) * 8 {
            let mut bad = z.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            assert!(crate::container::open(&bad).and_then(|(h, at)| crate::container::decompress(&bad, at, &h, &mut io::sink(), 1)).is_err(), "bit {bit}");
        }
        assert!(crate::container::open(&z[..z.len() - 8].to_vec()).is_ok());
        let mut u = Unpacker::new(&dst, 2, true);
        crate::container::decompress(&z, at, &h, &mut u, 2).unwrap();
        u.finish().unwrap();
        assert_eq!(fs::read_dir(&dst).unwrap().count(), 0);
        let ix = pick::Index::read(&z, at, &h).unwrap();
        assert_eq!(ix.list(&[String::new()], &mut Vec::new()).unwrap(), (0, 0, 0));
        fs::remove_dir_all(&root).unwrap();
    }

    /// Names an archive cannot hold are an error: changed, two of them could become one.
    #[cfg(target_os = "linux")]
    #[test]
    fn odd_names_are_refused() {
        use std::os::unix::ffi::OsStrExt;
        let root = std::env::temp_dir().join(format!("nzip-odd-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("sub/\u{e9}t\u{e9} \u{1f4c1}"), b"fine").unwrap();
        assert_eq!(scan(&root, &[]).unwrap().0.len(), 2);
        assert!(changed_on_windows("a/b:c") && changed_on_windows("a./b") && !changed_on_windows(".a/b.c d"));
        let odd = root.join("sub").join(std::ffi::OsStr::from_bytes(b"caf\xe9"));
        fs::write(&odd, b"one").unwrap();
        assert!(scan(&root, &[]).is_err());
        fs::remove_file(&odd).unwrap();
        fs::create_dir(&odd).unwrap();
        assert!(scan(&root, &[]).is_err());
        fs::remove_dir_all(&root).unwrap();
    }
}
