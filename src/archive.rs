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
//! ```

use crate::container::{read_varint, write_varint};
use crate::dedup::Seg;
use std::fs::{self, File};
use std::io::{self, Read, Seek, Write};
use std::path::{Component, Path, PathBuf};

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
                    write_varint(&mut m, segs.len() as u64);
                    for g in segs {
                        match *g {
                            Seg::Lit(l) => write_varint(&mut m, l << 1),
                            Seg::Copy { src, off, len } => {
                                write_varint(&mut m, len << 1 | 1);
                                write_varint(&mut m, (i - src) as u64);
                                write_varint(&mut m, off);
                            }
                        }
                    }
                }
            }
        }
    }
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
    match &e.segs {
        None => vec![(0, e.size)],
        Some(segs) => {
            let mut at = 0;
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

fn plan_rounds(entries: &mut [Entry], threads: usize, plan: &Plan) -> io::Result<(u64, u64)> {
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
    let (mut prev_ext, mut prev_big): (Option<String>, bool) = (None, false);
    let mut a = 0;
    while a < entries.len() {
        if plan.st.lock().unwrap().stop {
            break;
        }
        let mut b = a;
        let mut bytes = 0;
        while b < entries.len() && b - a < ROUND_ENTRIES && (b == a || bytes < ROUND_BYTES) {
            bytes += entries[b].size;
            b += 1;
        }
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
        // repeated pieces
        let files: Vec<(usize, &Path, u64)> = (a..b)
            .filter(|&i| !entries[i].dir && entries[i].dup.is_none() && entries[i].size >= crate::dedup::MIN_FILE)
            .map(|i| (i, entries[i].path.as_path(), entries[i].size))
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
        use crate::container::{CUT_FILE, CUT_TYPE};
        let mut pieces: Vec<(u64, Piece)> = Vec::new();
        let mut cuts = Vec::new();
        let mut paths = Vec::new();
        for e in entries[a..b].iter().filter(|e| !e.dir && e.dup.is_none()) {
            let x = ext(e);
            let r = stream_ranges(e);
            let size: u64 = r.iter().map(|q| q.1).sum();
            if size > 0 {
                // big files without an extension can be anything (text, images, programs):
                // they keep blocks of their own, so each gets its own engine
                let big = size >= BIG_FILE;
                let alone = x.is_empty() && (big || prev_big);
                cuts.push((at, if alone || prev_ext.as_ref().is_some_and(|p| *p != x) { CUT_TYPE } else { CUT_FILE }));
                // huge programs: blocks follow their sections (smaller files stay whole, so
                // similar files share blocks)
                if size >= ELF_SPLIT {
                    for c in elf_cuts(&e.path, &r) {
                        cuts.push((at + c, CUT_TYPE));
                    }
                }
                prev_ext = Some(x);
                prev_big = big;
            }
            let fi = (base + paths.len()) as u32;
            for &(o, l) in r.iter().filter(|q| q.1 > 0) {
                pieces.push((at, Piece { file: fi, off: o, len: l }));
                at += l;
            }
            paths.push(e.path.clone());
        }
        crate::progress::block(skipped);
        let mut st = plan.st.lock().unwrap();
        st.pieces.extend(pieces);
        st.paths.extend(paths);
        st.cuts.extend(cuts);
        st.sides.push(side);
        st.decided = at;
        plan.cv.notify_all();
        drop(st);
        a = b;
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
    /// bytes [off, off + len) of an earlier file (or of this one)
    Copy(PathBuf, u64, u64),
}

/// Writer that rebuilds the folder from the decompressed stream.
pub struct Unpacker {
    root: PathBuf,
    /// Files in stream order: path, and either its parts or the earlier file it duplicates.
    files: std::collections::VecDeque<(PathBuf, Result<std::collections::VecDeque<Part>, PathBuf>)>,
    cur: Option<(File, std::collections::VecDeque<Part>)>,
    /// Bytes written by copying (duplicate files and repeated pieces; not in the stream).
    copied: u64,
    /// path and kind of every entry so far (duplicates and copies point back at these)
    seen: Vec<(PathBuf, u8)>,
    /// rounds read so far
    rounds: usize,
}

impl Unpacker {
    pub fn new(root: &Path) -> Unpacker {
        Unpacker { root: root.to_path_buf(), files: Default::default(), cur: None, copied: 0, seen: Vec::new(), rounds: 0 }
    }

    fn parse_manifest(&mut self, m: &[u8]) -> io::Result<()> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        fs::create_dir_all(&self.root)?;
        let mut r = io::Cursor::new(m);
        let n = read_varint(&mut r)?;
        self.rounds += 1;
        let seen = &mut self.seen;
        for _ in 0..n {
            let mut k = [0u8];
            r.read_exact(&mut k)?;
            let len = read_varint(&mut r)? as usize;
            let mut name = vec![0u8; len];
            r.read_exact(&mut name)?;
            let rel = String::from_utf8(name).map_err(|_| bad("bad path"))?;
            let p = safe_join(&self.root, &rel)?;
            let src = |seen: &Vec<(PathBuf, u8)>, i: usize| match seen.get(i) {
                Some((q, 0 | 3)) => Ok(q.clone()),
                _ => Err(bad("bad copy source")),
            };
            match k[0] {
                1 => fs::create_dir_all(&p)?,
                0 => {
                    let size = read_varint(&mut r)?;
                    self.files.push_back((p.clone(), Ok([Part::Stream(size)].into_iter().filter(|q| !matches!(q, Part::Stream(0))).collect())));
                }
                2 => {
                    let i = read_varint(&mut r)? as usize;
                    self.files.push_back((p.clone(), Err(src(seen, i)?)));
                }
                3 => {
                    let size = read_varint(&mut r)?;
                    let count = read_varint(&mut r)?;
                    let mut parts = std::collections::VecDeque::new();
                    let mut at = 0u64;
                    let me = seen.len();
                    for _ in 0..count {
                        let v = read_varint(&mut r)?;
                        let l = v >> 1;
                        if v & 1 == 0 {
                            parts.push_back(Part::Stream(l));
                        } else {
                            let back = read_varint(&mut r)? as usize;
                            let off = read_varint(&mut r)?;
                            let from = if back == 0 {
                                // an earlier part of this same file
                                if off.checked_add(l).is_none_or(|e| e > at) {
                                    return Err(bad("bad copy source"));
                                }
                                p.clone()
                            } else {
                                src(seen, me.checked_sub(back).ok_or_else(|| bad("bad copy source"))?)?
                            };
                            parts.push_back(Part::Copy(from, off, l));
                        }
                        at = at.checked_add(l).ok_or_else(|| bad("bad piece"))?;
                    }
                    if at != size {
                        return Err(bad("pieces do not add up to the file size"));
                    }
                    self.files.push_back((p.clone(), Ok(parts)));
                }
                _ => return Err(bad("bad entry kind")),
            }
            seen.push((p, k[0]));
        }
        Ok(())
    }

    /// Runs the copies at the front of the current file; closes it once it is complete.
    fn run_copies(&mut self) -> io::Result<()> {
        let Some((f, parts)) = &mut self.cur else { return Ok(()) };
        while let Some(Part::Copy(src, off, len)) = parts.front() {
            let mut g = File::open(src)?;
            g.seek(io::SeekFrom::Start(*off))?;
            let n = io::copy(&mut g.take(*len), f)?;
            if n != *len {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "copy source is too short"));
            }
            self.copied += n;
            parts.pop_front();
        }
        if parts.is_empty() {
            self.cur = None;
        }
        Ok(())
    }

    fn open_next(&mut self) -> io::Result<()> {
        while self.cur.is_none() {
            match self.files.pop_front() {
                Some((p, how)) => {
                    if let Some(d) = p.parent() {
                        fs::create_dir_all(d)?;
                    }
                    match how {
                        // the original came earlier in the stream, so it is complete
                        Err(src) => self.copied += fs::copy(&src, &p)?,
                        Ok(parts) => {
                            let f = File::create(&p)?;
                            if !parts.is_empty() {
                                self.cur = Some((f, parts));
                                self.run_copies()?;
                            }
                        }
                    }
                }
                None => return Ok(()),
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
        if self.cur.is_some() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "archive ended before all files were written"));
        }
        Ok(self.copied)
    }
}

/// A round's manifest arrives before the round's bytes.
impl crate::container::Sink for Unpacker {
    fn side(&mut self, m: &[u8]) -> io::Result<()> {
        self.parse_manifest(m)
    }
}

impl Write for Unpacker {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let total = buf.len();
        while !buf.is_empty() {
            self.open_next()?;
            let Some((f, parts)) = &mut self.cur else {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "extra data after last file"));
            };
            let Some(Part::Stream(left)) = parts.front_mut() else { unreachable!() };
            let k = (*left).min(buf.len() as u64) as usize;
            f.write_all(&buf[..k])?;
            *left -= k as u64;
            buf = &buf[k..];
            if *left == 0 {
                parts.pop_front();
                self.run_copies()?;
            }
        }
        Ok(total)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
