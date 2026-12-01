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
//! ```

use crate::container::{read_varint, write_varint};
use crate::dedup::Seg;
use std::fs::{self, File};
use std::io::{self, Read, Seek, Write};
use std::collections::VecDeque;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use crate::pool::Buf;

pub struct Entry {
    pub rel: String,
    pub dir: bool,
    pub size: u64,
    pub path: PathBuf,
    /// Index of an earlier entry with identical bytes (set by `plan_folder`).
    pub dup: Option<usize>,
    /// The file's pieces when parts of it repeat earlier content (set by `plan_folder`).
    pub segs: Option<Vec<Seg>>,
}

/// Lists a folder recursively. Files are grouped by extension and name so that similar data
/// sits together in the stream (better models, better matches).
/// `skip` (the archive being written) is left out even when it lies inside `root`.
pub fn scan(root: &Path, skip: Option<&Path>) -> io::Result<Vec<Entry>> {
    let skip = skip.and_then(|p| Some((p.file_name()?.to_os_string(), fs::canonicalize(p).ok()?)));
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let mut items: Vec<_> = fs::read_dir(&d)?.collect::<Result<_, _>>()?;
        items.sort_by_key(|e| e.file_name());
        for e in items {
            let p = e.path();
            let ft = e.file_type()?;
            let rel = p.strip_prefix(root).unwrap().components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            if ft.is_dir() {
                out.push(Entry { rel, dir: true, size: 0, path: p.clone(), dup: None, segs: None });
                stack.push(p);
            } else if ft.is_file() {
                if let Some((name, canon)) = &skip {
                    if e.file_name() == *name && fs::canonicalize(&p).ok().as_ref() == Some(canon) {
                        continue;
                    }
                }
                let size = e.metadata()?.len();
                out.push(Entry { rel, dir: false, size, path: p, dup: None, segs: None });
            }
            // symlinks and special files are skipped
        }
    }
    // folders first; files by extension, then by name (copies of one file in different
    // folders sit side by side), then by path
    let name = |e: &Entry| e.rel.rsplit_once('/').map_or(e.rel.as_str(), |(_, n)| n).to_string();
    let ext = |e: &Entry| e.rel.rsplit_once('.').map(|(_, x)| x.to_ascii_lowercase()).unwrap_or_default();
    out.sort_by_cached_key(|e| (!e.dir, ext(e), name(e), e.rel.clone()));
    Ok(out)
}

/// The manifest of entries `a..b` (one round; indices stay global across rounds).
pub fn manifest(entries: &[Entry], a: usize, b: usize) -> Vec<u8> {
    let mut m = Vec::new();
    write_varint(&mut m, (b - a) as u64);
    for (i, e) in entries.iter().enumerate().take(b).skip(a) {
        m.push(if e.dir { 1 } else if e.dup.is_some() { 2 } else if e.segs.is_some() { 3 } else { 0 });
        write_varint(&mut m, e.rel.len() as u64);
        m.extend_from_slice(e.rel.as_bytes());
        match (e.dir, e.dup) {
            (true, _) => {}
            (false, Some(k)) => write_varint(&mut m, k as u64),
            (false, None) => {
                write_varint(&mut m, e.size);
                if let Some(segs) = &e.segs {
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
        m.push(3);
        write_varint(&mut m, e.rel.len() as u64);
        m.extend_from_slice(e.rel.as_bytes());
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
    let (mut a, mut b) = (0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344u64);
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let mut c = buf[..n].chunks_exact(16);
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
    Ok(a ^ b.rotate_left(17))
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

/// Bytes of a file that go into the stream: (offset, length) ranges.
fn stream_ranges(e: &Entry) -> Vec<(u64, u64)> {
    part_ranges(0, e.size, &e.segs)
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
    let mut secs: Vec<(u64, u8)> = (0..shnum as usize)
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
    secs.sort_unstable();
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

/// Entries per round (a round's manifest and bytes are final once it is planned).
const ROUND_ENTRIES: usize = 512;
/// File bytes per round: small enough that packing starts soon after reading does, and a
/// round's bytes are still in the page cache when its blocks read them.
const ROUND_BYTES: u64 = 128 << 20;

/// A piece of the packed stream: bytes [off, off + len) of a file.
struct Piece {
    file: u32,
    off: u64,
    len: u64,
}

#[derive(Default)]
struct PlanState {
    /// (stream offset, piece), in stream order
    pieces: Vec<(u64, Piece)>,
    paths: Vec<PathBuf>,
    cuts: Vec<(u64, u8)>,
    /// each round's manifest and the stream offset where its files' bytes start
    sides: Vec<(u64, std::sync::Arc<Vec<u8>>)>,
    /// stream bytes planned so far
    decided: u64,
    done: bool,
    stop: bool,
    err: Option<(io::ErrorKind, String)>,
}

/// The packed stream of a folder as it is planned: round after round, the files' literal
/// bytes, with each round's manifest as a side record (see the top of this file). The
/// compressor reads planned bytes while later rounds are still being read, so packing
/// starts right away.
#[derive(Default)]
pub struct Plan {
    st: std::sync::Mutex<PlanState>,
    cv: std::sync::Condvar,
}

impl Plan {
    /// Asks the planner to stop (packing failed).
    pub fn stop(&self) {
        self.st.lock().unwrap().stop = true;
    }
}

impl crate::container::Source for Plan {
    fn read_at(&self, mut off: u64, buf: &mut [u8]) -> io::Result<()> {
        // the pieces under the range (planned pieces never change), then the reads unlocked
        let mut todo: Vec<(usize, u32, PathBuf, u64)> = Vec::new();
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
                todo.push((n, p.file, st.paths[p.file as usize].clone(), p.off + inside));
                done += n;
                off += n as u64;
                k += 1;
            }
        }
        let mut done = 0usize;
        let mut open: Option<(u32, File)> = None;
        for (n, f, p, fo) in todo {
            let named = |e: io::Error| {
                let what = if e.kind() == io::ErrorKind::UnexpectedEof { "the file shrank while being read".to_string() } else { e.to_string() };
                io::Error::new(e.kind(), format!("{}: {what}", p.display()))
            };
            if open.as_ref().is_none_or(|o| o.0 != f) {
                open = Some((f, File::open(&p).map_err(named)?));
            }
            crate::sys::read_at(&open.as_ref().unwrap().1, &mut buf[done..done + n], fo).map_err(named)?;
            done += n;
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
    fn cuts(&self, from: u64, to: u64) -> Vec<(u64, u8)> {
        let st = self.st.lock().unwrap();
        let a = st.cuts.partition_point(|c| c.0 <= from);
        st.cuts[a..].iter().take_while(|c| c.0 < to).copied().collect()
    }
    fn sides(&self, from: usize) -> Vec<(u64, std::sync::Arc<Vec<u8>>)> {
        self.st.lock().unwrap().sides.get(from..).unwrap_or(&[]).to_vec()
    }
}

/// Plans the packed stream of a folder into `plan`, round by round (run beside the
/// compressor, which packs each round as soon as it is planned). Per round: files equal
/// to an earlier file become duplicates (only files that share a size are read; every
/// match is confirmed byte by byte), repeated pieces become copies (dedup.rs), then the
/// round's manifest and literal bytes are added. Returns the bytes left out of the stream
/// (duplicate files, repeated pieces); an error ends the plan and reaches the compressor.
pub fn plan_folder(mut entries: Vec<Entry>, threads: usize, plan: &Plan) -> (u64, u64) {
    let r = plan_rounds(&mut entries, threads, plan);
    let mut st = plan.st.lock().unwrap();
    st.done = true;
    if let Err(e) = &r {
        st.err = Some((e.kind(), e.to_string()));
    }
    plan.cv.notify_all();
    r.unwrap_or((0, 0))
}

/// File bytes the read-ahead keeps requested past the end of the round being planned.
const READ_AHEAD: u64 = 2 * ROUND_BYTES;

/// Read-ahead: asks the kernel to load `files` (in stream order) into the page cache, up to
/// `limit` bytes into them, until `quit`. The disk keeps reading while a round is being
/// planned (it used to sit idle until the next round's reads began), and these requests
/// need no CPU token, so packing threads never hold the disk back.
fn read_ahead(files: &[(PathBuf, u64)], limit: &AtomicU64, quit: &AtomicBool) {
    const STEP: u64 = 8 << 20;
    let mut issued = 0u64;
    for (p, size) in files {
        let f = File::open(p).ok();
        let mut off = 0;
        while off < *size {
            while issued >= limit.load(Ordering::Acquire) {
                if quit.load(Ordering::Acquire) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if quit.load(Ordering::Acquire) {
                return;
            }
            let n = STEP.min(size - off);
            if let Some(f) = &f {
                crate::sys::will_need(f, off, n);
            }
            off += n;
            issued += n;
        }
    }
}

fn plan_rounds(entries: &mut [Entry], threads: usize, plan: &Plan) -> io::Result<(u64, u64)> {
    let limit = AtomicU64::new(0);
    let quit = AtomicBool::new(false);
    let files: Vec<(PathBuf, u64)> =
        if cfg!(target_os = "linux") { entries.iter().filter(|e| !e.dir && e.size > 0).map(|e| (e.path.clone(), e.size)).collect() } else { Vec::new() };
    std::thread::scope(|sc| {
        if !files.is_empty() {
            sc.spawn(|| read_ahead(&files, &limit, &quit));
        }
        let r = plan_rounds_in(entries, threads, plan, &limit);
        quit.store(true, Ordering::Release);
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

fn plan_rounds_in(entries: &mut [Entry], threads: usize, plan: &Plan, ahead: &AtomicU64) -> io::Result<(u64, u64)> {
    use std::collections::HashMap;
    use std::collections::hash_map::Entry as Slot;
    let mut by_size: HashMap<u64, u32> = HashMap::new();
    for e in entries.iter().filter(|e| !e.dir && e.size > 0) {
        *by_size.entry(e.size).or_default() += 1;
    }
    let est = entries.iter().filter(|e| !e.dir && e.size >= crate::dedup::MIN_FILE).map(|e| e.size).sum();
    let mut dedup = crate::dedup::Dedup::new(est);
    // first file (in stream order) per (size, content hash): the original of later copies
    let mut first: HashMap<(u64, u64), usize> = HashMap::new();
    let (mut dup_bytes, mut rep_bytes) = (0u64, 0u64);
    let ext = |e: &Entry| e.rel.rsplit_once('.').map(|(_, x)| x.to_ascii_lowercase()).unwrap_or_default();
    let mut prev: (Option<String>, bool) = (None, false);
    let huge = |e: &Entry| !e.dir && e.size > HUGE_FILE;
    // a huge file's parts: equal, at most PART_BYTES each
    let part_len = |size: u64| size.div_ceil(size.div_ceil(PART_BYTES));
    let mut a = 0;
    let mut read = 0u64; // file bytes of the rounds before this one
    // a huge file going into the stream part by part: (entry, offset of its next part)
    let mut part: Option<(usize, u64)> = None;
    loop {
        if plan.st.lock().unwrap().stop {
            break;
        }
        let (side, pieces, cuts, paths, skipped) = if let Some((i, off)) = part {
            // the next part of a huge file: a round of its own
            let e = &entries[i];
            let len = part_len(e.size).min(e.size - off);
            ahead.store(read + len + READ_AHEAD, Ordering::Release);
            let segs = dedup.round(&[(i, e.path.as_path(), off, len)], threads)?.pop().flatten();
            let copied: u64 = segs.iter().flatten().map(|g| if matches!(g, Seg::Copy { .. }) { g.len() } else { 0 }).sum();
            rep_bytes += copied;
            let m = std::sync::Arc::new(manifest_part(i, e, off, len, &segs));
            let (at, base) = {
                let st = plan.st.lock().unwrap();
                (st.decided, st.paths.len())
            };
            let ranges = part_ranges(off, len, &segs);
            let mut cuts = Vec::new();
            file_cuts(e, ext(e), off == 0, at, &ranges, &mut prev, &mut cuts);
            let mut pieces = Vec::new();
            let mut p = at;
            for &(o, l) in ranges.iter().filter(|q| q.1 > 0) {
                pieces.push((p, Piece { file: base as u32, off: o, len: l }));
                p += l;
            }
            read += len;
            part = if off + len < e.size { Some((i, off + len)) } else {
                a = i + 1;
                None
            };
            ((at, m), pieces, cuts, vec![e.path.clone()], copied)
        } else {
            if a >= entries.len() {
                break;
            }
            let mut b = a;
            let mut bytes = 0;
            // a huge file starts a round of its own (it goes on in parts unless it is a
            // duplicate)
            while b < entries.len() && b - a < ROUND_ENTRIES && (b == a || (bytes < ROUND_BYTES && !huge(&entries[b]))) {
                bytes += entries[b].size;
                b += 1;
            }
            let whole_huge = b == a + 1 && huge(&entries[a]);
            ahead.store(read + if whole_huge { part_len(entries[a].size) } else { bytes } + READ_AHEAD, Ordering::Release);
            // files equal to an earlier file
            let cand: Vec<usize> = (a..b).filter(|&i| !entries[i].dir && entries[i].size > 0 && by_size[&entries[i].size] > 1).collect();
            let hashes = crate::par::map(&cand, threads, |&i| file_hash(&entries[i].path));
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            for (&i, h) in cand.iter().zip(hashes) {
                match first.entry((entries[i].size, h?)) {
                    Slot::Occupied(o) => pairs.push((*o.get(), i)),
                    Slot::Vacant(v) => {
                        v.insert(i);
                    }
                }
            }
            let same = crate::par::map(&pairs, threads, |&(i, j)| same_bytes(&entries[i].path, &entries[j].path));
            let mut skipped = 0u64;
            for (&(i, j), ok) in pairs.iter().zip(same) {
                if ok? {
                    entries[j].dup = Some(i);
                    dup_bytes += entries[j].size;
                    skipped += entries[j].size;
                }
            }
            if whole_huge && entries[a].dup.is_none() {
                part = Some((a, 0));
                continue;
            }
            read += bytes;
            // repeated pieces
            let files: Vec<(usize, &Path, u64, u64)> = (a..b)
                .filter(|&i| !entries[i].dir && entries[i].dup.is_none() && entries[i].size >= crate::dedup::MIN_FILE)
                .map(|i| (i, entries[i].path.as_path(), 0, entries[i].size))
                .collect();
            if !files.is_empty() {
                let found = dedup.round(&files, threads)?;
                let idx: Vec<usize> = files.iter().map(|f| f.0).collect();
                for (i, segs) in idx.into_iter().zip(found) {
                    if let Some(s) = &segs {
                        let c: u64 = s.iter().map(|g| if matches!(g, Seg::Copy { .. }) { g.len() } else { 0 }).sum();
                        rep_bytes += c;
                        skipped += c;
                    }
                    entries[i].segs = segs;
                }
            }
            // the round's manifest (a side record), then its files' literal bytes
            let m = std::sync::Arc::new(manifest(entries, a, b));
            let (mut at, base) = {
                let st = plan.st.lock().unwrap();
                (st.decided, st.paths.len())
            };
            let side = (at, m);
            let mut pieces: Vec<(u64, Piece)> = Vec::new();
            let mut cuts = Vec::new();
            let mut paths = Vec::new();
            for e in entries[a..b].iter().filter(|e| !e.dir && e.dup.is_none()) {
                let r = stream_ranges(e);
                file_cuts(e, ext(e), true, at, &r, &mut prev, &mut cuts);
                let fi = (base + paths.len()) as u32;
                for &(o, l) in r.iter().filter(|q| q.1 > 0) {
                    pieces.push((at, Piece { file: fi, off: o, len: l }));
                    at += l;
                }
                paths.push(e.path.clone());
            }
            a = b;
            (side, pieces, cuts, paths, skipped)
        };
        crate::progress::block(skipped);
        let mut st = plan.st.lock().unwrap();
        st.decided = pieces.last().map_or(side.0, |(p, q)| p + q.len);
        st.pieces.extend(pieces);
        st.paths.extend(paths);
        st.cuts.extend(cuts);
        st.sides.push(side);
        plan.cv.notify_all();
    }
    Ok((dup_bytes, rep_bytes))
}

fn safe_join(root: &Path, rel: &str) -> io::Result<PathBuf> {
    let p = Path::new(rel);
    if rel.is_empty() || p.components().any(|c| !matches!(c, Component::Normal(_))) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsafe path in archive: {rel}")));
    }
    Ok(root.join(p))
}

/// How a file is rebuilt, in order.
enum Part {
    /// the next bytes of the stream
    Stream(u64),
    /// bytes [off, off + len) of entry `src`: an earlier file, or this one
    Copy(usize, u64, u64),
}


/// An output file other writes may copy from.
struct Src {
    path: PathBuf,
    /// writes of this file still queued for the writer threads
    pending: Arc<AtomicUsize>,
}

/// An entry read from a manifest.
struct Seen {
    src: Arc<Src>,
    kind: u8,
    size: u64,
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
}

impl WPiece {
    fn len(&self) -> usize {
        match self {
            WPiece::Mem(_, _, l) | WPiece::File(_, _, l) => *l,
        }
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
}

/// Bytes per write.
const CHUNK: usize = 1 << 20;
/// What creating a file or folder costs, counted as bytes of writing.
const MAKE_COST: u64 = 4096;

/// One positioned write into `t` (with an empty list: just create `t`).
struct Job {
    t: Arc<Target>,
    /// the file's count of queued writes
    pending: Arc<AtomicUsize>,
    off: u64,
    list: Vec<WPiece>,
}

impl Job {
    fn cost(&self) -> u64 {
        self.list.iter().map(|p| p.len() as u64).sum::<u64>() + MAKE_COST
    }
}

/// A file or folder to create. Writer threads create it with its first write (so creating
/// many small files runs in parallel too); folders above it are made when missing.
struct Target {
    path: PathBuf,
    dir: bool,
    file: std::sync::OnceLock<File>,
    making: Mutex<()>,
}

impl Target {
    fn new(path: PathBuf, dir: bool) -> Arc<Target> {
        Arc::new(Target { path, dir, file: std::sync::OnceLock::new(), making: Mutex::new(()) })
    }

    fn open(f: File) -> Arc<Target> {
        Arc::new(Target { path: PathBuf::new(), dir: false, file: std::sync::OnceLock::from(f), making: Mutex::new(()) })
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
        let f = match File::create(&self.path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Some(d) = self.path.parent() {
                    fs::create_dir_all(d)?;
                }
                File::create(&self.path)?
            }
            r => r?,
        };
        Ok(Some(self.file.get_or_init(|| f)))
    }
}

/// A writer thread's own buffers and the files it has open for reading back.
struct Worker {
    back: Vec<u8>,
    gather: Vec<u8>,
    readers: Vec<(Arc<Src>, File)>,
    /// writes on their way to the disk (bounded, see disk.rs)
    behind: crate::disk::Behind<Arc<Target>>,
}

impl crate::disk::Handle for Arc<Target> {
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

    /// Runs one write job.
    fn run(&mut self, job: &Job) -> io::Result<()> {
        let Some(f) = job.t.get()? else { return Ok(()) };
        // bytes copied from files already written: read them back first
        let back: usize = job.list.iter().map(|p| if let WPiece::File(_, _, l) = p { *l } else { 0 }).sum();
        if back > 0 {
            let mut buf = std::mem::take(&mut self.back);
            buf.clear();
            buf.resize(back, 0);
            let mut at = 0;
            for p in &job.list {
                if let WPiece::File(s, off, l) = p {
                    // an earlier write of this same file went before this job on this writer
                    if !Arc::ptr_eq(&s.pending, &job.pending) {
                        wait_written(&s.pending);
                    }
                    crate::sys::read_at(self.reader(s)?, &mut buf[at..at + l], *off)
                        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "copy source is too short"))?;
                    at += l;
                }
            }
            self.back = buf;
        }
        let mut parts: Vec<&[u8]> = Vec::with_capacity(job.list.len());
        let mut at = 0;
        for p in &job.list {
            match p {
                WPiece::Mem(d, o, l) => parts.push(&d[*o..*o + *l]),
                WPiece::File(_, _, l) => {
                    parts.push(&self.back[at..at + l]);
                    at += l;
                }
            }
        }
        if parts.is_empty() {
            return Ok(());
        }
        crate::disk::admit();
        crate::sys::write_vec_at(f, &parts, job.off, &mut self.gather)?;
        let len: usize = parts.iter().map(|p| p.len()).sum();
        self.behind.wrote(job.t.clone(), job.off, len as u64);
        Ok(())
    }
}

/// State the writer threads share with the sender.
struct Shared {
    /// cost of the writes queued on each writer
    load: Vec<std::sync::atomic::AtomicU64>,
    /// cost of all queued writes; the sender waits while it is over the cap
    flight: Mutex<u64>,
    room: std::sync::Condvar,
    err: Mutex<Option<io::Error>>,
}

/// Writer threads. Each file goes to one writer (the least busy one when the file starts):
/// writes into one file take turns in the kernel anyway, so this keeps every writer on its
/// own file, and several files are written at once while the next blocks decode.
struct Writers {
    tx: Vec<mpsc::Sender<Job>>,
    sh: Arc<Shared>,
    /// most queued cost before `send` waits
    cap: u64,
    /// where the search for an idle writer starts (spreads small files)
    next: std::cell::Cell<usize>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Writers {
    /// `n` threads; at most about `cap` bytes queued.
    fn new(n: usize, cap: u64) -> Writers {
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
                let (t, rx) = mpsc::channel::<Job>();
                tx.push(t);
                let sh = sh.clone();
                std::thread::spawn(move || {
                    let mut me = Worker { back: Vec::new(), gather: Vec::new(), readers: Vec::new(), behind: crate::disk::Behind::new(crate::disk::IN_FLIGHT / n as u64) };
                    while let Ok(job) = rx.recv() {
                        let cost = job.cost();
                        if sh.err.lock().unwrap().is_none()
                            && let Err(e) = me.run(&job)
                        {
                            sh.err.lock().unwrap().get_or_insert(e);
                        }
                        let pending = job.pending.clone();
                        drop(job);
                        pending.fetch_sub(1, Ordering::Release);
                        sh.load[i].fetch_sub(cost, Ordering::Relaxed);
                        *sh.flight.lock().unwrap() -= cost;
                        sh.room.notify_one();
                    }
                })
            })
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
        let cost = job.cost();
        let mut f = self.sh.flight.lock().unwrap();
        while *f > 0 && *f + cost > self.cap {
            f = self.sh.room.wait(f).unwrap();
        }
        *f += cost;
        drop(f);
        self.sh.load[w].fetch_add(cost, Ordering::Relaxed);
        job.pending.fetch_add(1, Ordering::Relaxed);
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
    crate::sys::dev_var("NZ_WR").and_then(|v| v.parse().ok()).unwrap_or((threads / 4).clamp(1, 8))
}

/// Bytes of a single file queued for writing.
const FILE_QUEUE: u64 = 8 * crate::container::BLOCK_SIZE as u64;

/// Output of a single-file archive: blocks go to a writer thread as positioned writes.
pub struct FileSink {
    t: Arc<Target>,
    pending: Arc<AtomicUsize>,
    at: u64,
    w: Writers,
}

impl FileSink {
    pub fn new(f: File) -> FileSink {
        // one file: its writes take turns in the kernel, so one writer
        FileSink { t: Target::open(f), pending: Arc::new(AtomicUsize::new(0)), at: 0, w: Writers::new(1, FILE_QUEUE) }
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

    fn block(&mut self, d: Vec<u8>) -> io::Result<()> {
        self.w.check()?;
        let len = d.len();
        let job = Job { t: self.t.clone(), pending: self.pending.clone(), off: self.at, list: vec![WPiece::Mem(Buf::new(d), 0, len)] };
        self.w.send(0, job)?;
        self.at += len as u64;
        Ok(())
    }
}

impl Write for FileSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        crate::container::Sink::block(self, buf.to_vec())?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Waits until every queued write of a file is done.
fn wait_written(p: &AtomicUsize) {
    let mut spins = 0u32;
    while p.load(Ordering::Acquire) > 0 {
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
    /// every entry so far (duplicates and copies point back at these)
    seen: Vec<Seen>,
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
    pub fn new(root: &Path, threads: usize) -> Unpacker {
        let budget = crate::sys::mem_budget();
        let win = dev_mb("NZ_WIN", (budget / 16).clamp(16 << 20, 256 << 20)) as usize;
        let cap = dev_mb("NZ_CAP", (budget / 16).clamp(16 << 20, 256 << 20));
        Unpacker {
            root: root.to_path_buf(),
            files: Default::default(),
            cur: None,
            copied: 0,
            seen: Vec::new(),
            rounds: 0,
            more: None,
            runs: VecDeque::new(),
            held: Default::default(),
            kept: 0,
            win,
            cap,
            ids: 0,
            pos: 0,
            w: Writers::new(writer_threads(threads), cap),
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
            if self.more.is_some() != (j == 0 && k[0] == 4) {
                return Err(bad("a file's pieces do not go on where they should"));
            }
            if k[0] == 4 {
                // more pieces of the previous round's last file
                let (me, mut at) = self.more.take().unwrap();
                let size = self.seen[me].size;
                let mut parts = VecDeque::new();
                self.pieces(&mut r, me, &mut at, &mut parts)?;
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
            let len = read_varint(&mut r)? as usize;
            let mut name = vec![0u8; len];
            r.read_exact(&mut name)?;
            let rel = String::from_utf8(name).map_err(|_| bad("bad path"))?;
            let p = safe_join(&self.root, &rel)?;
            let me = self.seen.len();
            let seen = &self.seen;
            let more = self.more;
            let src = |i: usize| match seen.get(i) {
                Some(s) if (s.kind == 0 || s.kind == 3) && more.is_none_or(|m| m.0 != i) => Ok(s.size),
                _ => Err(bad("bad copy source")),
            };
            let mut parts = VecDeque::new();
            let size = match k[0] {
                1 => {
                    let job = Job { t: Target::new(p.clone(), true), pending: Arc::new(AtomicUsize::new(0)), off: 0, list: Vec::new() };
                    self.w.send(self.w.pick(), job)?;
                    0
                }
                0 => {
                    let size = read_varint(&mut r)?;
                    parts.push_back(Part::Stream(size));
                    size
                }
                2 => {
                    // a duplicate: the whole earlier file
                    let i = read_varint(&mut r)? as usize;
                    let size = src(i)?;
                    parts.push_back(Part::Copy(i, 0, size));
                    size
                }
                3 => {
                    let size = read_varint(&mut r)?;
                    let mut at = 0u64;
                    self.pieces(&mut r, me, &mut at, &mut parts)?;
                    // a file too big for one round goes on in the next one (it ends the round)
                    if at > size || (at < size && j + 1 != n) {
                        return Err(bad("pieces do not add up to the file size"));
                    }
                    if at < size {
                        self.more = Some((me, at));
                    }
                    size
                }
                _ => return Err(bad("bad entry kind")),
            };
            if k[0] != 1 {
                parts.retain(|q| !matches!(q, Part::Stream(0) | Part::Copy(_, _, 0)));
                self.files.push_back((me, parts));
            }
            let src = Arc::new(Src { path: p, pending: Arc::new(AtomicUsize::new(0)) });
            self.seen.push(Seen { src, kind: k[0], size, start: u64::MAX });
        }
        Ok(())
    }

    /// Reads a count and that many pieces of entry `me`, which has `at` bytes so far.
    fn pieces(&self, r: &mut io::Cursor<&[u8]>, me: usize, at: &mut u64, parts: &mut VecDeque<Part>) -> io::Result<()> {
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
                let (from, have) = if back == 0 {
                    // an earlier part of this same file
                    (me, *at)
                } else {
                    let i = me.checked_sub(back).ok_or_else(|| bad("bad copy source"))?;
                    match self.seen.get(i) {
                        Some(s) if (s.kind == 0 || s.kind == 3) && self.more.is_none_or(|m| m.0 != i) => (i, s.size),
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

    /// Counts `len` more bytes in the current file; seals a full write.
    fn grow(&mut self, len: usize) -> io::Result<()> {
        self.pos += len as u64;
        let c = self.cur.as_mut().expect("a file is open");
        c.len += len;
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
        let c = self.cur.as_mut().expect("a file is open");
        match c.list.last_mut() {
            Some(WPiece::Mem(d, o, l)) if Arc::ptr_eq(d, data) && *o + *l == off => *l += len,
            _ => c.list.push(WPiece::Mem(data.clone(), off, len)),
        }
        self.grow(len)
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

    /// Appends bytes [off, off + len) of entry `src` to the current file.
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
        if self.cur.as_ref().is_some_and(|c| c.me == src && off + len > c.at) {
            self.seal()?;
        }
        let s = self.seen[src].src.clone();
        let mut done = 0u64;
        while done < len {
            // in write-sized steps, so a writer's read-back buffer stays small
            let k = (len - done).min(CHUNK as u64) as usize;
            let o = off + done;
            let c = self.cur.as_mut().expect("a file is open");
            match c.list.last_mut() {
                Some(WPiece::File(p, po, pl)) if Arc::ptr_eq(p, &s) && *po + *pl as u64 == o => *pl += k,
                _ => c.list.push(WPiece::File(s.clone(), o, k)),
            }
            self.grow(k)?;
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
                Some(Part::Stream(_)) => return Ok(()),
                // its next pieces come with the next round
                None if self.more.is_some_and(|m| m.0 == c.me) => return Ok(()),
                None => {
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
            let f = Target::new(self.seen[i].src.path.clone(), false);
            self.seen[i].start = self.pos;
            let w = self.w.pick();
            if parts.is_empty() {
                // an empty file: just create it
                self.w.send(w, Job { t: f, pending: self.seen[i].src.pending.clone(), off: 0, list: Vec::new() })?;
            } else {
                self.cur = Some(Cur { me: i, f, w, parts, at: 0, list: Vec::new(), len: 0 });
                self.run_copies()?;
            }
        }
        Ok(())
    }

    /// Ends unpacking; returns the bytes written by copying (not decoded from the stream).
    pub fn finish(mut self) -> io::Result<u64> {
        if self.rounds == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "missing folder manifest"));
        }
        self.open_next()?; // creates any remaining empty or copied files
        if self.cur.is_some() || self.more.is_some() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "archive ended before all files were written"));
        }
        self.runs.clear();
        self.held.clear();
        self.w.stop();
        self.w.check()?;
        Ok(self.copied)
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

    fn block(&mut self, d: Vec<u8>) -> io::Result<()> {
        self.w.check()?;
        let d = Buf::new(d);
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
        crate::container::Sink::block(self, buf.to_vec())?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
