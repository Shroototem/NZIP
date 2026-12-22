//! Listing an archived folder, and unpacking only some of its files and folders. The block
//! headers say where the manifests are, so a listing reads those alone; the manifests say
//! which stream bytes a file is made of, so only the blocks holding them are decoded (and
//! those they refer back to).

use super::*;
use crate::container::{At, Blk, Header};

/// An entry of the folder.
struct Item {
    rel: String,
    kind: u8,
    mode: u32,
    size: u64,
    /// the earlier entry a duplicate (kind 2) repeats
    dup: usize,
    /// a file's pieces: (manifest, offset of their count in it, stream offset of their
    /// first literal); without pieces (kind 0) only the last counts
    parts: Vec<(usize, usize, u64)>,
    map: Option<Arc<crate::unity::Map>>,
}

impl Item {
    /// Length of what its pieces make up (a bundle: its stream bytes).
    fn content(&self) -> u64 {
        self.map.as_ref().map_or(self.size, |m| m.xs)
    }
}

/// What an archive holds and where.
pub struct Index {
    items: Vec<Item>,
    blocks: Vec<Blk>,
    manifests: Vec<Vec<u8>>,
}

fn bad(m: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.to_string())
}

/// Reads a count and that many pieces: `f(length, copied from (entries back, offset))`.
fn each_piece(r: &mut io::Cursor<&[u8]>, mut f: impl FnMut(u64, Option<(usize, u64)>) -> io::Result<()>) -> io::Result<()> {
    for _ in 0..read_varint(r)? {
        let v = read_varint(r)?;
        let from = if v & 1 == 0 { None } else { Some((read_varint(r)? as usize, read_varint(r)?)) };
        f(v >> 1, from)?;
    }
    Ok(())
}

impl Index {
    /// Reads the index of the folder archive `input`, whose first block is at `at`.
    pub fn read(input: &dyn At, mut at: u64, h: &Header) -> io::Result<Index> {
        let mut ix = Index { items: Vec::new(), blocks: Vec::new(), manifests: Vec::new() };
        // stream bytes of the blocks and of the entries so far, and whether the last file's
        // pieces go on in the next manifest
        let (mut sp, mut pos, mut more) = (0, 0, None);
        while let Some(b) = crate::container::next_block(input, &mut at, &mut sp, h)? {
            if b.side() {
                let m = b.read_side(input)?;
                ix.manifest(&m, &mut pos, &mut more)?;
                ix.manifests.push(m);
            } else {
                ix.blocks.push(b);
            }
        }
        // (an empty folder has no manifest)
        if more.is_some() || pos != sp || sp != h.total {
            return Err(bad("the archive's file list does not match its data"));
        }
        Ok(ix)
    }

    /// Adds the entries of manifest `m`. `pos`: the stream offset of its first byte; `more`:
    /// the bytes the last file has so far, if it goes on.
    fn manifest(&mut self, m: &[u8], pos: &mut u64, more: &mut Option<u64>) -> io::Result<()> {
        let mut r = io::Cursor::new(m);
        let n = read_varint(&mut r)?;
        for j in 0..n {
            let mut k = [0u8];
            r.read_exact(&mut k)?;
            let kind = k[0] & !MODE;
            if more.is_some() != (kind == 4) || (kind == 4 && (j > 0 || k[0] != 4)) {
                return Err(bad("a file's pieces do not go on where they should"));
            }
            if kind != 4 {
                let mut name = vec![0u8; (read_varint(&mut r)? as usize).min(m.len())];
                r.read_exact(&mut name)?;
                let rel = String::from_utf8(name).map_err(|_| bad("bad path"))?;
                safe_join(Path::new(""), &rel)?;
                let mode = if k[0] & MODE != 0 { read_varint(&mut r)? } else { usual_mode(kind == 1) as u64 };
                if mode > 0o7777 {
                    return Err(bad("bad permissions in archive"));
                }
                self.items.push(Item { rel, kind, mode: mode as u32, size: 0, dup: 0, parts: Vec::new(), map: None });
            }
            let e = self.items.len() - 1;
            match kind {
                1 => continue,
                2 => {
                    let d = read_varint(&mut r)? as usize;
                    let s = self.items[..e].get(d).filter(|s| matches!(s.kind, 0 | 3 | 5)).ok_or_else(|| bad("bad copy source"))?;
                    (self.items[e].size, self.items[e].dup) = (s.size, d);
                    continue;
                }
                0 | 3 | 5 => self.items[e].size = read_varint(&mut r)?,
                4 => {}
                _ => return Err(bad("bad entry kind")),
            }
            if kind == 5 {
                let xs = read_varint(&mut r)?;
                if xs > crate::unity::MAX_UNPACKED as u64 {
                    return Err(bad("bad bundle in archive"));
                }
                self.items[e].map = Some(Arc::new(crate::unity::Map::get(&mut r, xs, self.items[e].size)?));
            }
            self.items[e].parts.push((self.manifests.len(), r.position() as usize, *pos));
            let size = self.items[e].content();
            let mut have = more.take().unwrap_or(0);
            let mut add = |l: u64, from: Option<_>| {
                have = have.checked_add(l).filter(|&n| n <= size).ok_or_else(|| bad("pieces do not add up to the file size"))?;
                if from.is_none() {
                    *pos = pos.checked_add(l).ok_or_else(|| bad("bad piece"))?;
                }
                Ok(())
            };
            if kind == 0 {
                add(size, None)?;
            } else {
                each_piece(&mut r, add)?;
            }
            // only a file too big for one round goes on in the next one (it ends the round)
            if have < size {
                if kind == 5 || j + 1 != n {
                    return Err(bad("pieces do not add up to the file size"));
                }
                *more = Some(have);
            }
        }
        Ok(())
    }

    /// The entries that `picks` (paths in the archive; none: everything) name or hold.
    fn chosen(&self, picks: &[String]) -> io::Result<Vec<usize>> {
        // (the whole folder is there even if it is empty)
        let mut hit: Vec<bool> = picks.iter().map(|p| p.is_empty()).collect();
        let v = (0..self.items.len())
            .filter(|&i| {
                let rel = &self.items[i].rel;
                let mut any = picks.is_empty();
                for (p, hit) in picks.iter().zip(&mut hit) {
                    if p.is_empty() || rel.strip_prefix(p.as_str()).is_some_and(|r| r.is_empty() || r.starts_with('/')) {
                        (any, *hit) = (true, true);
                    }
                }
                any
            })
            .collect();
        match hit.iter().position(|h| !h) {
            Some(k) => Err(io::Error::new(io::ErrorKind::NotFound, format!("not in the archive: {} (nzip l lists what is)", picks[k]))),
            None => Ok(v),
        }
    }

    /// `v`'s entries sorted by path, with \0 for /: what a folder holds comes right after it
    /// (the type `scan` sorts, too).
    fn sorted(&self, v: impl Iterator<Item = usize>) -> Vec<((bool, bool, String, String, String), usize)> {
        let mut v: Vec<_> = v.map(|i| ((false, false, self.items[i].rel.replace('/', "\0"), String::new(), String::new()), i)).collect();
        v.sort_unstable();
        v
    }

    /// All entries in that order: path with \0 for /, whether it is a folder, size.
    pub fn entries(self) -> Vec<(String, bool, u64)> {
        self.sorted(0..self.items.len()).into_iter().map(|(k, i)| (k.2, self.items[i].kind == 1, self.items[i].size)).collect()
    }

    /// Writes the chosen entries, one per line, sorted by path; returns the numbers of files
    /// and folders and the files' bytes.
    pub fn list(&self, picks: &[String], out: &mut dyn Write) -> io::Result<(usize, usize, u64)> {
        let v = self.sorted(self.chosen(picks)?.into_iter());
        let (mut dirs, mut bytes) = (0, 0u64);
        for (_, i) in &v {
            let e = &self.items[*i];
            // a name must not send control codes to the terminal
            let name = if e.rel.chars().any(char::is_control) { e.rel.replace(char::is_control, "?") } else { e.rel.clone() };
            if e.kind == 1 {
                dirs += 1;
                writeln!(out, "{:>15}  {name}/", "-")?;
            } else {
                bytes = bytes.saturating_add(e.size);
                writeln!(out, "{:>15}  {name}", e.size)?;
            }
        }
        Ok((v.len() - dirs, dirs, bytes))
    }
}

/// A path in the archive as the user may write it: `./docs/` is `docs`.
pub fn clean(p: &str) -> String {
    let p = if cfg!(windows) { p.replace('\\', "/") } else { p.to_string() };
    p.split('/').filter(|c| !c.is_empty() && *c != ".").collect::<Vec<_>>().join("/")
}

/// Stream bytes [at, at + len) go to offset `off` of file `file`: (at << 64 | off,
/// file << 32 | len), so that `sys::sort_keyed` sorts them by `at`.
type Seg = (u128, u64);

/// Bytes of a file in one `Seg`, at most.
const SEG: u64 = 1 << 30;

fn seg(at: u64, off: u64, file: usize, len: u64) -> Seg {
    ((at as u128) << 64 | off as u128, (file as u64) << 32 | len)
}

/// (at, off, file, len)
fn parts(s: Seg) -> (u64, u64, usize, u64) {
    ((s.0 >> 64) as u64, s.0 as u64, (s.1 >> 32) as usize, s.1 & u32::MAX as u64)
}

/// A piece of an entry: `len` bytes from its offset `c` on are bytes `at` on of entry `src`
/// (None: of the stream).
struct Piece {
    c: u64,
    len: u64,
    src: Option<usize>,
    at: u64,
}

/// More pieces than any real archive has: a damaged one must not fill the memory.
const MAX_SEGS: usize = 1 << 28;

/// Finds the stream bytes entries are made of, through all copies.
struct Tracer<'a> {
    ix: &'a Index,
    /// of each entry, once read
    pieces: Vec<Option<Vec<Piece>>>,
    segs: Vec<Seg>,
}

impl Tracer<'_> {
    /// The pieces of entry `e`, in order.
    fn read(ix: &Index, e: usize) -> io::Result<Vec<Piece>> {
        let (mut v, mut c) = (Vec::new(), 0);
        for &(m, o, mut sp) in &ix.items[e].parts {
            if ix.items[e].kind == 0 {
                v.push(Piece { c, len: ix.items[e].size, src: None, at: sp });
                break;
            }
            let mut r = io::Cursor::new(&ix.manifests[m][..]);
            r.set_position(o as u64);
            each_piece(&mut r, |len, from| {
                let p = match from {
                    None => {
                        sp += len;
                        Piece { c, len, src: None, at: sp - len }
                    }
                    Some((back, at)) => {
                        // from an earlier entry, or earlier bytes of this one: tracing ends
                        let s = e.checked_sub(back).ok_or_else(|| bad("bad copy source"))?;
                        let have = if back == 0 { c } else { ix.items[s].content() };
                        if !matches!(ix.items[s].kind, 0 | 3 | 5) || at.checked_add(len).is_none_or(|x| x > have) {
                            return Err(bad("bad copy source"));
                        }
                        Piece { c, len, src: Some(s), at }
                    }
                };
                c += len;
                if len > 0 {
                    v.push(p);
                }
                Ok(())
            })?;
        }
        Ok(v)
    }

    /// Adds what entry `e` is made of, as file `file`.
    fn file(&mut self, e: usize, file: usize) -> io::Result<()> {
        let mut todo = vec![(e, 0, self.ix.items[e].content(), 0)];
        while let Some((e, mut from, len, mut off)) = todo.pop() {
            if self.pieces[e].is_none() {
                self.pieces[e] = Some(Self::read(self.ix, e)?);
            }
            let v = self.pieces[e].as_ref().unwrap();
            let end = from + len;
            for p in &v[v.partition_point(|p| p.c + p.len <= from)..] {
                if from >= end {
                    break;
                }
                let k = (p.c + p.len).min(end) - from;
                let at = p.at + (from - p.c);
                match p.src {
                    Some(s) => todo.push((s, at, k, off)),
                    None => (0..k).step_by(SEG as usize).for_each(|i| self.segs.push(seg(at + i, off + i, file, (k - i).min(SEG)))),
                }
                from += k;
                off += k;
            }
            if todo.len() + self.segs.len() > MAX_SEGS {
                return Err(bad("too many pieces"));
            }
        }
        Ok(())
    }
}

/// A file being written.
struct Out {
    path: PathBuf,
    mode: Option<u32>,
    /// open from its first write to its last (`left` bytes to go), or until too many are
    t: Option<Arc<Target>>,
    left: u64,
}

/// Most files kept open while more of their bytes are to come.
const MAX_OPEN: usize = 512;

/// Takes the chosen blocks and writes the pieces of files in them.
struct Picker {
    /// sorted; those from `next` on start in later blocks
    segs: Vec<Seg>,
    next: usize,
    /// the rest of pieces that go on past the last block
    over: Vec<Seg>,
    /// stream offsets of the blocks to come
    starts: std::vec::IntoIter<u64>,
    files: Vec<Out>,
    open: VecDeque<usize>,
    w: Writers,
    cap: u64,
}

impl Picker {
    /// Queues a write of `list` (empty: only create it) at `off` of file `i`.
    fn write(&mut self, i: usize, off: u64, list: Vec<WPiece>) -> io::Result<()> {
        let f = &mut self.files[i];
        let t = f.t.get_or_insert_with(|| {
            self.open.push_back(i);
            Target::part(f.path.clone(), f.mode)
        });
        let t = t.clone();
        f.left = f.left.checked_sub(list.iter().map(|p| p.len() as u64).sum()).ok_or_else(|| bad("pieces do not add up to the file size"))?;
        if f.left == 0 {
            f.t = None;
        }
        if self.open.len() > MAX_OPEN {
            self.open.retain(|&i| self.files[i].t.is_some());
            if self.open.len() > MAX_OPEN {
                // (writes queued for it keep it open until they are done)
                self.files[self.open.pop_front().unwrap()].t = None;
            }
        }
        self.w.send(self.w.pick(), Job { t, pending: Default::default(), off, list })
    }
}

impl crate::container::Sink for Picker {
    fn holds(&self) -> u64 {
        self.cap + crate::container::BLOCK_SIZE as u64
    }

    fn block(&mut self, d: Arc<Buf>) -> io::Result<()> {
        self.w.check()?;
        let at = self.starts.next().ok_or_else(|| bad("more blocks than chosen"))?;
        let end = at + d.len() as u64;
        let mut v = std::mem::take(&mut self.over);
        let new = self.segs[self.next..].partition_point(|&s| parts(s).0 < end);
        v.extend_from_slice(&self.segs[self.next..self.next + new]);
        self.next += new;
        for s in &mut v {
            let (from, off, file, len) = parts(*s);
            let k = len.min(end - from);
            if k < len {
                self.over.push(seg(end, off + k, file, len - k));
            }
            // now by file and offset there; with the offset in the block
            *s = ((file as u128) << 64 | off as u128, (from - at) << 32 | k);
        }
        crate::sys::sort_keyed(&mut v);
        // bytes side by side in a file go in one write
        for g in v.chunk_by(|a, b| a.0 + (a.1 & u32::MAX as u64) as u128 == b.0) {
            let mut list = Vec::with_capacity(g.len());
            for &(_, s) in g {
                WPiece::push(&mut list, WPiece::Mem(d.clone(), (s >> 32) as usize, s as u32 as usize));
            }
            self.write((g[0].0 >> 64) as usize, g[0].0 as u64, list)?;
        }
        Ok(())
    }
}

impl Write for Picker {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::ErrorKind::Unsupported.into())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// An unpacked bundle: its stream bytes are gathered in a temporary file, then packed again
/// into its place.
struct Bundle {
    raw: crate::outfile::OutFile,
    path: PathBuf,
    mode: Option<u32>,
    map: Arc<crate::unity::Map>,
}

impl Bundle {
    fn pack(&self, w: &Writers) -> io::Result<()> {
        let src = Arc::new(Src { path: self.raw.temp_path().to_path_buf(), pending: Default::default() });
        let (t, pending) = (Target::new(self.path.clone(), false, self.mode), Arc::new(Pend::default()));
        let (mut rb, mut x, mut off) = (Rebuild::new(self.map.clone()), 0, 0);
        while x < self.map.xs {
            let k = (self.map.xs - x).min(CHUNK as u64);
            let mut list = Vec::new();
            rb.feed(WPiece::File(src.clone(), x, k as usize), &mut list)?;
            x += k;
            let len: u64 = list.iter().map(|p| p.len() as u64).sum();
            w.send(w.pick(), Job { t: t.clone(), pending: pending.clone(), off, list })?;
            off += len;
        }
        if rb.done() { Ok(()) } else { Err(bad("bad bundle in archive")) }
    }
}

/// Unpacks `picks` from the folder archive `input` (named `archive`) to `out`: one file or
/// folder becomes `out` itself (default: its own name, beside the archive); several go into
/// the folder `out` (default: named like the archive) at their paths in the archive, or
/// below the folder `base` of it that holds them all (empty: none); with `into`, `out` is a
/// folder of the user's that they are added to. Returns
/// where they are and the bytes written.
#[allow(clippy::too_many_arguments)]
pub fn extract(input: &dyn At, archive: &Path, h: &Header, ix: &Index, picks: &[String], base: &str, into: bool, out: Option<PathBuf>, force: bool, threads: usize, bar: bool) -> io::Result<(PathBuf, u64)> {
    let mut v = ix.chosen(picks)?;
    let find = |p: &str| ix.items.iter().position(|e| e.rel == p);
    let one = match picks {
        [p] => find(p),
        _ => find(base),
    };
    let out = out.unwrap_or_else(|| match one {
        Some(i) => archive.with_file_name(ix.items[i].rel.rsplit('/').next().unwrap_or_default()),
        None => crate::outfile::unpack_name(archive),
    });
    crate::outfile::not_same(archive, &out)?;
    // the path under `out`: from the one folder's own on, else the whole
    let cut = one.map_or(0, |i| ix.items[i].rel.len() + 1);
    let own = one.map_or(h.mode, |i| h.mode.map(|_| ix.items[i].mode));
    let single = one.is_some_and(|i| ix.items[i].kind != 1);
    // the folders above picks get their permissions too
    if one.is_none() {
        v.extend((0..ix.items.len()).filter(|&i| ix.items[i].kind == 1 && picks.iter().any(|p| p.strip_prefix(ix.items[i].rel.as_str()).is_some_and(|r| r.starts_with('/')))));
        v.sort_unstable();
        v.dedup();
    }

    enum Guard {
        File(crate::outfile::OutFile),
        Dir(crate::outfile::OutDir),
    }
    let guard = if single {
        Guard::File(crate::outfile::OutFile::create_as(&out, force, h.mode.map(|_| 0o600))?.0)
    } else {
        Guard::Dir(crate::outfile::OutDir::create(&out, force, into)?)
    };
    let root = match &guard {
        Guard::File(g) => g.temp_path().to_path_buf(),
        Guard::Dir(g) => g.temp_path().to_path_buf(),
    };
    crate::disk::watch(&root);
    if !single && h.mode.is_some() {
        // nobody else sees the files before their permissions are set
        crate::sys::set_mode(&root, 0o700);
    }

    let cap = (crate::sys::mem_budget() / 16).clamp(16 << 20, 256 << 20);
    let mut t = Tracer { ix, pieces: (0..ix.items.len()).map(|_| None).collect(), segs: Vec::new() };
    let mut k = Picker { segs: Vec::new(), next: 0, over: Vec::new(), starts: Vec::new().into_iter(), files: Vec::new(), open: VecDeque::new(), w: Writers::new(writer_threads(threads), cap, threads), cap };
    let (mut late, mut bundles, mut empty, mut bytes) = (Vec::new(), Vec::new(), Vec::new(), 0u64);
    for i in v {
        let e = &ix.items[i];
        let rel = e.rel.get(cut..).unwrap_or("");
        out_path(&root, &e.rel)?; // (only to check it)
        if e.kind == 1 {
            if !rel.is_empty() {
                if h.mode.is_some() {
                    late.push((PathBuf::from(rel), e.mode));
                }
                k.w.send(k.w.pick(), Job { t: Target::new(root.join(rel), true, None), pending: Default::default(), off: 0, list: Vec::new() })?;
            }
            continue;
        }
        let path = if single { root.clone() } else { root.join(rel) };
        // it may be closed and opened again for writing before it is complete
        let open_mode = e.mode | 0o600;
        if h.mode.is_some() && !single && (open_mode != e.mode || crate::sys::late_mode(e.mode)) {
            late.push((PathBuf::from(rel), e.mode));
        }
        let src = if e.kind == 2 { e.dup } else { i };
        let n = k.files.len();
        t.file(src, n)?;
        let mode = h.mode.map(|_| open_mode);
        let mut to = path.clone();
        if let Some(m) = &ix.items[src].map {
            fs::create_dir_all(path.parent().unwrap_or(&root))?;
            let raw = crate::outfile::OutFile::create_as(&path, true, mode)?.0;
            to = raw.temp_path().to_path_buf();
            bundles.push(Bundle { raw, path, mode, map: m.clone() });
        }
        let left = ix.items[src].content();
        k.files.push(Out { path: to, mode, t: None, left });
        if left == 0 {
            empty.push(n);
        }
        bytes = bytes.saturating_add(e.size);
    }
    let mut segs = t.segs;
    crate::sys::sort_keyed(&mut segs);
    let blocks = needed(input, h, &ix.blocks, &segs)?;
    k.segs = segs;
    k.starts = blocks.iter().map(|b| b.p).collect::<Vec<_>>().into_iter();
    for n in empty {
        k.write(n, 0, Vec::new())?;
    }

    let (raw, packed) = blocks.iter().fold((0, 0), |a, b| (a.0 + b.raw_len as u64, a.1 + b.comp_len as u64));
    let bar = crate::progress::start("extracting", raw, crate::progress::Job::Unpack(packed), bar);
    crate::container::decompress_blocks(input, Some(&blocks), 0, h, &mut k, threads)?;
    k.w.stop();
    k.w.check()?;
    if k.files.iter().any(|f| f.left > 0) {
        return Err(bad("archive ended before all files were written"));
    }
    drop(k);
    if !bundles.is_empty() {
        let mut w = Writers::new(writer_threads(threads), cap, threads);
        bundles.iter().try_for_each(|b| b.pack(&w))?;
        w.stop();
        w.check()?;
        drop(bundles);
    }
    drop(bar);
    match guard {
        Guard::File(g) => g.commit(false)?,
        Guard::Dir(g) => g.commit()?,
    }
    set_modes(&out, late, own.filter(|_| !into));
    Ok((out, bytes))
}

/// The blocks that hold any of `segs` (sorted), and those they refer back to, in order.
fn needed(input: &dyn At, h: &Header, blocks: &[Blk], segs: &[Seg]) -> io::Result<Vec<Blk>> {
    let (mut j, mut reach) = (0, 0);
    let mut need: Vec<bool> = blocks
        .iter()
        .map(|b| {
            while let Some((at, _, _, len)) = segs.get(j).map(|&s| parts(s)).filter(|s| s.0 < b.p + b.raw_len as u64) {
                reach = reach.max(at + len);
                j += 1;
            }
            reach > b.p
        })
        .collect();
    // references only go back
    for i in (0..blocks.len()).rev() {
        if need[i]
            && let Some((s, e)) = blocks[i].refers_to(input, h)?
        {
            let first = blocks.partition_point(|b| b.p + b.raw_len as u64 <= s);
            need[first..i].iter_mut().zip(&blocks[first..i]).take_while(|(_, b)| b.p < e).for_each(|(n, _)| *n = true);
        }
    }
    Ok(blocks.iter().zip(need).filter(|x| x.1).map(|x| *x.0).collect())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// A Unity bundle of `parts` in 100 kB blocks, LZ4 or stored, and a tail.
    fn bundle(data: &[u8]) -> Vec<u8> {
        let (mut info, mut body) = (vec![0u8; 16], Vec::new());
        info.extend((data.chunks(100_000).count() as u32).to_be_bytes());
        for (i, c) in data.chunks(100_000).enumerate() {
            let mut z = Vec::new();
            if i % 5 == 3 { z.extend(c) } else { crate::unity::lz4_encode(c, &mut z) }
            info.extend((c.len() as u32).to_be_bytes());
            info.extend((z.len() as u32).to_be_bytes());
            info.extend((if i % 5 == 3 { 0u16 } else { 2 }).to_be_bytes());
            body.extend(z);
        }
        let mut f = b"UnityFS\0\0\0\0\x065.x\x002019\0".to_vec();
        f.extend([0; 8]);
        f.extend((info.len() as u32).to_be_bytes());
        f.extend((info.len() as u32).to_be_bytes());
        f.extend([0; 4]);
        f.extend(info);
        f.extend(body);
        f.extend(b"the tail");
        f
    }

    /// Every file comes out alone, in its folder and among others just as it went in,
    /// however it is stored; and the list names them all.
    #[test]
    fn picks_match_the_files() {
        let root = std::env::temp_dir().join(format!("nzip-picks-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let src = root.join("in");
        fs::create_dir_all(src.join("sub/deep/none")).unwrap();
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
        let base = rnd(9 << 20);
        let near: Vec<u8> = [&base[5 << 20..], b"new", &base[..6 << 20]].concat();
        // of runs and noise, so that its blocks pack
        let asset: Vec<u8> = rnd(40_000).iter().flat_map(|&b| vec![b; b as usize % 60]).collect();
        let more: Vec<u8> = [&asset[300_000..], &rnd(5000)[..], &asset[..700_000]].concat();
        // far enough from `base` for reference blocks, and its records broken up
        let far: Vec<u8> = base.chunks(200).enumerate().flat_map(|(i, c)| [&(i as u32).to_le_bytes(), c].concat()).collect();
        let files: Vec<(&str, Vec<u8>, u32)> = vec![
            ("a.txt", b"plain".to_vec(), 0o644),
            ("a.txt.more", b"not a.txt".to_vec(), 0o600),
            ("empty", Vec::new(), 0o711),
            ("sub/b.bin", base.clone(), 0o444),
            ("sub/c.bin", base, 0o4755),
            ("sub/d.bin", near, 0o640),
            ("sub/fill.dd", rnd(20 << 20), 0o644),
            ("sub/far.ee", far, 0o644),
            ("sub/deep/a.bundle", bundle(&asset), 0o644),
            ("sub/deep/b.bundle", bundle(&asset), 0o400),
            ("sub/deep/c.bundle", bundle(&more), 0o644),
            ("sub/deep/raw", more, 0o604),
            ("sub/big.zz", (0..300u32 << 18).flat_map(|i| (i >> 9).to_le_bytes()).collect(), 0o606),
        ];
        let chmod = |p: &Path, m: u32| fs::set_permissions(p, fs::Permissions::from_mode(m)).unwrap();
        for (n, d, m) in &files {
            fs::write(src.join(n), d).unwrap();
            chmod(&src.join(n), *m);
        }
        chmod(&src.join("sub/deep"), 0o750);
        let plan = Plan::default();
        let mut z = Vec::new();
        let o = crate::container::Options { threads: 4, verbose: false };
        std::thread::scope(|sc| {
            sc.spawn(|| plan_folder(scan(&src, &[]).unwrap().0, 4, &plan));
            crate::container::compress(&plan, crate::container::FLAG_DIR, Some(0o755), io::Cursor::new(&mut z), &o).unwrap();
        });
        let (h, at) = crate::container::open(&z).unwrap();
        let ix = Index::read(&z, at, &h).unwrap();
        for k in [0, 2, 3, 5] {
            assert!(ix.items.iter().any(|e| e.kind == k), "no entry of kind {k}");
        }
        assert!(ix.items.iter().any(|e| e.parts.len() > 1), "no file in several rounds");
        assert!(ix.blocks.iter().any(|b| b.refers_to(&z, &h).unwrap().is_some()), "no reference block");

        let mut text = Vec::new();
        let sum = ix.list(&[], &mut text).unwrap();
        assert_eq!(sum, (files.len(), 3, files.iter().map(|f| f.1.len() as u64).sum()));
        let text = String::from_utf8(text).unwrap();
        assert!(files.iter().all(|f| text.lines().any(|l| l.trim_start() == format!("{}  {}", f.1.len(), f.0))));

        let archive = root.join("in.nz");
        let get = |picks: &[&str], out: Option<&str>, threads| {
            let picks: Vec<String> = picks.iter().map(|p| clean(p)).collect();
            extract(&z, &archive, &h, &ix, &picks, "", false, out.map(|o| root.join(o)), false, threads, false)
        };
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o7777;
        let same = |p: &Path, f: &(&str, Vec<u8>, u32)| {
            assert_eq!(mode(p), f.2, "{}", f.0);
            chmod(p, 0o600);
            assert!(fs::read(p).unwrap() == f.1, "{}: bytes", f.0);
        };
        for f in &files {
            for threads in [1, 4] {
                let (out, n) = get(&[f.0], None, threads).unwrap();
                assert_eq!((out.file_name(), n), (Path::new(f.0).file_name(), f.1.len() as u64));
                same(&out, f);
                fs::remove_file(out).unwrap();
            }
        }
        // a folder becomes the output; several picks keep their paths
        let (out, _) = get(&["./sub/deep/"], None, 4).unwrap();
        assert_eq!((out.clone(), mode(&out)), (root.join("deep"), 0o750));
        assert!(out.join("none").is_dir());
        assert_eq!(fs::read_dir(&out).unwrap().count(), 5);
        files.iter().filter_map(|f| Some((f.0.strip_prefix("sub/deep/")?, f))).for_each(|(n, f)| same(&out.join(n), f));
        let (out, _) = get(&["a.txt", "sub/deep", "sub/deep/raw"], Some("some"), 4).unwrap();
        assert_eq!(mode(&out.join("sub/deep")), 0o750);
        assert!(!out.join("a.txt.more").exists() && !out.join("sub/b.bin").exists());
        files.iter().filter(|f| f.0 == "a.txt" || f.0.starts_with("sub/deep")).for_each(|f| same(&out.join(f.0), f));
        let (out, _) = get(&["."], Some("all"), 4).unwrap();
        files.iter().for_each(|f| same(&out.join(f.0), f));
        // several of a folder, without its path
        let picks = ["sub/deep/raw", "sub/deep/none"].map(String::from);
        let (out, _) = extract(&z, &archive, &h, &ix, &picks, "sub/deep", false, Some(root.join("few")), false, 4, false).unwrap();
        assert_eq!((fs::read_dir(&out).unwrap().count(), mode(&out)), (2, 0o750));
        assert!(out.join("raw").is_file() && out.join("none").is_dir());
        // the same into a folder that has things, which keeps its own mode
        fs::write(out.join("mine"), b"kept").unwrap();
        fs::write(out.join("raw"), b"old").unwrap();
        chmod(&out, 0o700);
        extract(&z, &archive, &h, &ix, &picks, "sub/deep", true, Some(out.clone()), true, 4, false).unwrap();
        assert_eq!((fs::read_dir(&out).unwrap().count(), mode(&out)), (3, 0o700));
        same(&out.join("raw"), files.iter().find(|f| f.0 == "sub/deep/raw").unwrap());
        // no such path, and an output that exists; nothing is left behind
        assert!(get(&["a.tx"], Some("no"), 4).is_err() && get(&["a.txt"], Some("all"), 4).is_err());
        let left: Vec<_> = fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name()).filter(|n| n.to_string_lossy().starts_with('.')).collect();
        assert!(left.is_empty(), "{left:?}");
        fs::remove_dir_all(&root).unwrap();
    }
}
