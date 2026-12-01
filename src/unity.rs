//! Unity asset bundles (UnityFS) whose blocks are LZ4: such a file goes into the stream
//! with its blocks unpacked, so the compressor sees the assets themselves (LZ4 leaves most
//! of their redundancy in place; unpacked, a game's bundles came out 37% smaller). On
//! unpacking, each block is packed again with the same LZ4 coder, which gives back the
//! file's exact bytes.
//!
//! A file is only stored unpacked when every block was checked to pack back to its exact
//! bytes (`expand`): any other LZ4 coder, setting or version leaves the file as it is.
//!
//! ```text
//! file     = header [blocks info] [padding] block* tail      (blocks info not at the end)
//! stream   = header [blocks info] [padding] unpacked_block* tail
//! ```
//! The block layout goes into the folder manifest (`Map`): unpacking needs no header,
//! and a bundle's unpacked bytes can be read back from the packed file once written.

/// Most bytes a file may grow to when unpacked (its round is held in memory).
pub const MAX_UNPACKED: usize = 1 << 30;
/// Largest block (Unity writes 128 KB).
const MAX_BLOCK: u32 = 1 << 22;

#[derive(Clone, Copy)]
pub struct Blk {
    /// unpacked and packed size
    pub u: u32,
    pub c: u32,
    /// LZ4 (else stored)
    pub lz: bool,
}

pub struct Layout {
    /// where the first block starts (same offset in the file and in the stream)
    pub start: usize,
    pub blocks: Vec<Blk>,
}

pub enum Parse {
    /// the layout needs bytes past the end of those given (all of them are header)
    More,
    Bad,
    Ok(Layout),
}

/// Whether `b` starts like a UnityFS bundle.
pub fn looks(b: &[u8]) -> bool {
    b.len() >= 64 && b.starts_with(b"UnityFS\0")
}

/// The block layout from the start of a bundle (or of its stream bytes).
pub fn layout(b: &[u8]) -> Parse {
    struct R<'a>(&'a [u8], usize);
    enum E {
        More,
        Bad,
    }
    impl R<'_> {
        fn take(&mut self, n: usize) -> Result<&[u8], E> {
            let s = self.0.get(self.1..self.1.checked_add(n).ok_or(E::Bad)?).ok_or(E::More)?;
            self.1 += n;
            Ok(s)
        }
        fn u32(&mut self) -> Result<u32, E> {
            Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
        }
        fn cstr(&mut self) -> Result<(), E> {
            let rest = &self.0[self.1.min(self.0.len())..];
            match rest.iter().take(256).position(|&c| c == 0) {
                Some(k) => {
                    self.1 += k + 1;
                    Ok(())
                }
                None if rest.len() < 256 => Err(E::More),
                None => Err(E::Bad),
            }
        }
        fn align16(&mut self) {
            self.1 = (self.1 + 15) & !15;
        }
    }
    let run = || -> Result<Layout, E> {
        let mut r = R(b, 0);
        if r.take(8)? != b"UnityFS\0" {
            return Err(E::Bad);
        }
        let ver = r.u32()?;
        if !(6..=8).contains(&ver) {
            return Err(E::Bad);
        }
        r.cstr()?;
        r.cstr()?;
        r.take(8)?; // total size
        let (csz, usz, flags) = (r.u32()? as usize, r.u32()? as usize, r.u32()?);
        // blocks info at the end of the file: not known until the end (left as it is)
        if flags & 0x80 != 0 || usz > 1 << 26 || csz > 1 << 26 {
            return Err(E::Bad);
        }
        if ver >= 7 {
            r.align16();
        }
        let packed = r.take(csz)?;
        let mut info = vec![0; usz];
        match flags & 0x3f {
            0 if csz == usz => info.copy_from_slice(packed),
            2 | 3 if lz4_decode(packed, &mut info) => {}
            _ => return Err(E::Bad),
        }
        // 16-byte hash, block count, blocks (then the files' directory)
        let n = info.get(16..20).map(|c| i32::from_be_bytes(c.try_into().unwrap())).ok_or(E::Bad)?;
        if !(0..=1 << 20).contains(&n) || 20 + 10 * n as usize > info.len() {
            return Err(E::Bad);
        }
        let blocks = info[20..20 + 10 * n as usize]
            .chunks_exact(10)
            .map(|q| {
                let u = u32::from_be_bytes(q[..4].try_into().unwrap());
                let c = u32::from_be_bytes(q[4..8].try_into().unwrap());
                let lz = match u16::from_be_bytes([q[8], q[9]]) & 0x3f {
                    0 if u == c => false,
                    2 | 3 if c <= u + u / 255 + 16 => true,
                    _ => return Err(E::Bad),
                };
                if u == 0 || u > MAX_BLOCK {
                    return Err(E::Bad);
                }
                Ok(Blk { u, c, lz })
            })
            .collect::<Result<Vec<_>, E>>()?;
        if flags & 0x200 != 0 {
            r.align16();
        }
        Ok(Layout { start: r.1, blocks })
    };
    match run() {
        Ok(l) => Parse::Ok(l),
        Err(E::More) => Parse::More,
        Err(E::Bad) => Parse::Bad,
    }
}

/// A block's place in the stream bytes (`x`) and in the file (`f`).
#[derive(Clone, Copy)]
pub struct MBlk {
    pub x: u64,
    pub f: u64,
    pub u: u32,
    pub c: u32,
    pub lz: bool,
}

/// Where an unpacked bundle's blocks sit in its stream bytes and in its file: the header
/// before `start` and the tail after the blocks are the same bytes in both.
pub struct Map {
    pub start: u64,
    pub blocks: Vec<MBlk>,
    /// stream length, file size
    pub xs: u64,
    pub size: u64,
}

/// Where `Map::read` gets unpacked lz blocks from.
pub trait Blocks {
    /// Copies bytes [o, o + out.len()) of lz block `k` of `map` (packed in `f`) to `out`.
    fn copy(&mut self, map: &Map, f: &std::fs::File, k: usize, o: usize, out: &mut [u8]) -> std::io::Result<()>;
}

/// Unpacked blocks shared by threads, up to a number of bytes (the oldest go first): for
/// copies from bundles of earlier rounds, which many files take the same blocks from.
pub struct Shared {
    map: std::sync::Mutex<(std::collections::HashMap<(usize, usize), std::sync::Arc<Vec<u8>>>, std::collections::VecDeque<(usize, usize)>, usize)>,
    cap: usize,
}

/// The usual cap of a `Shared` cache: a sixteenth of the RAM budget, at most 256 MB.
#[allow(non_snake_case)]
pub fn SHARED_CAP() -> usize {
    (crate::sys::mem_budget() / 16).min(256 << 20) as usize
}

impl Shared {
    pub fn new(cap: usize) -> Shared {
        Shared { map: Default::default(), cap }
    }
}

/// A thread's view of a `Shared` cache.
pub struct SharedView {
    pub shared: std::sync::Arc<Shared>,
    pub packed: Vec<u8>,
}

impl Blocks for SharedView {
    fn copy(&mut self, map: &Map, f: &std::fs::File, k: usize, o: usize, out: &mut [u8]) -> std::io::Result<()> {
        let key = (map as *const Map as usize, k);
        let hit = self.shared.map.lock().unwrap().0.get(&key).cloned();
        let raw = match hit {
            Some(r) => r,
            None => {
                let mut raw = Vec::new();
                map.unpack(f, k, &mut self.packed, &mut raw)?;
                let raw = std::sync::Arc::new(raw);
                let mut g = self.shared.map.lock().unwrap();
                let (m, order, bytes) = &mut *g;
                if m.insert(key, raw.clone()).is_none() {
                    order.push_back(key);
                    *bytes += raw.len();
                    while *bytes > self.shared.cap {
                        let Some(old) = order.pop_front() else { break };
                        if let Some(r) = m.remove(&old) {
                            *bytes -= r.len();
                        }
                    }
                }
                raw
            }
        };
        out.copy_from_slice(&raw[o..o + out.len()]);
        Ok(())
    }
}

impl Map {
    fn new(start: u64, blocks: &[Blk], xs: u64, size: u64) -> Option<Map> {
        let (mut x, mut f) = (start, start);
        let mut v = Vec::with_capacity(blocks.len());
        for b in blocks {
            if b.u == 0 || b.u > MAX_BLOCK || (!b.lz && b.u != b.c) {
                return None;
            }
            v.push(MBlk { x, f, u: b.u, c: b.c, lz: b.lz });
            x += b.u as u64;
            f += b.c as u64;
        }
        // the same tail after the blocks in both
        (x <= xs && f <= size && xs - x == size - f).then_some(Map { start, blocks: v, xs, size })
    }

    /// How far into the packed file stream bytes below `end` lie.
    pub fn file_end(&self, end: u64) -> u64 {
        if end <= self.start {
            return end;
        }
        let k = self.blocks.partition_point(|b| b.x + (b.u as u64) < end);
        match self.blocks.get(k) {
            Some(b) if b.x < end => {
                if b.lz {
                    b.f + b.c as u64
                } else {
                    b.f + (end - b.x)
                }
            }
            _ => end + self.size - self.xs,
        }
    }

    /// The layout in a manifest: start, count, then per block u and (c << 1 | lz).
    pub fn put(&self, m: &mut Vec<u8>) {
        use crate::container::write_varint;
        write_varint(m, self.start);
        write_varint(m, self.blocks.len() as u64);
        for b in &self.blocks {
            write_varint(m, b.u as u64);
            write_varint(m, (b.c as u64) << 1 | b.lz as u64);
        }
    }

    /// Reads `put`'s layout of a bundle with this stream length and size.
    pub fn get(r: &mut impl std::io::Read, xs: u64, size: u64) -> std::io::Result<Map> {
        use crate::container::read_varint;
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "bad bundle in archive");
        let start = read_varint(r)?;
        let n = read_varint(r)?;
        if n > 1 << 20 {
            return Err(bad());
        }
        let mut blocks = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let u = read_varint(r)?;
            let c = read_varint(r)?;
            if u > MAX_BLOCK as u64 || c >> 1 > MAX_BLOCK as u64 * 2 {
                return Err(bad());
            }
            blocks.push(Blk { u: u as u32, c: (c >> 1) as u32, lz: c & 1 == 1 });
        }
        Map::new(start, &blocks, xs, size).ok_or_else(bad)
    }

    /// Unpacks lz block `k` from the packed file `f`.
    pub fn unpack(&self, f: &std::fs::File, k: usize, packed: &mut Vec<u8>, raw: &mut Vec<u8>) -> std::io::Result<()> {
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "copy source is too short");
        let b = &self.blocks[k];
        packed.resize(b.c as usize, 0);
        crate::sys::read_at(f, packed, b.f).map_err(|_| bad())?;
        raw.resize(b.u as usize, 0);
        if !lz4_decode(packed, raw) {
            return Err(bad());
        }
        Ok(())
    }

    /// Reads stream bytes [off, off + buf.len()) of the bundle from its packed file `f`
    /// (its lz blocks unpacked through `cache`).
    pub fn read(&self, f: &std::fs::File, mut off: u64, buf: &mut [u8], cache: &mut impl Blocks) -> std::io::Result<()> {
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "copy source is too short");
        if off + buf.len() as u64 > self.xs {
            return Err(bad());
        }
        let mut done = 0;
        while done < buf.len() {
            let want = buf.len() - done;
            // the block holding `off`, if any
            let k = self.blocks.partition_point(|b| b.x + b.u as u64 <= off);
            let n = match self.blocks.get(k).filter(|b| b.x <= off) {
                Some(b) if b.lz => {
                    let o = (off - b.x) as usize;
                    let n = want.min(b.u as usize - o);
                    cache.copy(self, f, k, o, &mut buf[done..done + n])?;
                    n
                }
                Some(b) => {
                    let n = want.min((b.x + b.u as u64 - off) as usize);
                    crate::sys::read_at(f, &mut buf[done..done + n], b.f + off - b.x).map_err(|_| bad())?;
                    n
                }
                None => {
                    // header (before the first block) or tail (after the last)
                    let (fo, lim) = if off < self.start {
                        (off, self.start)
                    } else {
                        (off + self.size - self.xs, self.xs)
                    };
                    let n = want.min((lim - off) as usize);
                    crate::sys::read_at(f, &mut buf[done..done + n], fo).map_err(|_| bad())?;
                    n
                }
            };
            done += n;
            off += n as u64;
        }
        Ok(())
    }
}

/// How bundle `file` unpacks, if it is a bundle that unpacking makes bigger: its layout and
/// its unpacked (stream) length. Whether its blocks pack back exactly is only known from
/// `unpack_block`.
pub fn plan(file: &[u8]) -> Option<(Map, Vec<(usize, Blk)>)> {
    let Parse::Ok(l) = layout(file) else { return None };
    let packed: u64 = l.blocks.iter().map(|b| b.c as u64).sum();
    let unpacked: u64 = l.blocks.iter().map(|b| b.u as u64).sum();
    let end = l.start as u64 + packed;
    if end > file.len() as u64 || !l.blocks.iter().any(|b| b.lz) || unpacked <= packed {
        return None;
    }
    let xs = file.len() as u64 - packed + unpacked;
    if xs > MAX_UNPACKED as u64 {
        return None;
    }
    let map = Map::new(l.start as u64, &l.blocks, xs, file.len() as u64)?;
    let mut at = l.start;
    let blocks = l
        .blocks
        .into_iter()
        .map(|b| {
            let j = (at, b);
            at += b.c as usize;
            j
        })
        .collect();
    Some((map, blocks))
}

/// Unpacks one block (`src`, its packed bytes) into `out` (its unpacked length): false
/// unless it packs back to exactly `src`.
pub fn unpack_block(src: &[u8], lz: bool, out: &mut [u8]) -> bool {
    if !lz {
        out.copy_from_slice(src);
        return true;
    }
    lz4_decode(src, out) && lz4_packs_back(out, src)
}

/// Whether `lz4_encode(data)` gives exactly `src`, where `data` is what `src` decodes to.
/// The coder's search runs as in `encode`, and each sequence it would write is checked
/// against the next one in `src`: the bytes of a match are equal by construction (the
/// decoder copied them), so only where it ends is checked, and nothing is written. (The
/// same answer as packing again and comparing, at a fraction of the work on data with long
/// matches.)
pub fn lz4_packs_back(data: &[u8], src: &[u8]) -> bool {
    if data.len() < 65536 + 11 { packs_back::<true>(data, src) } else { packs_back::<false>(data, src) }
}

/// A sequence of an LZ4 block: (literals, match distance and length less 4), or the last
/// one (literals, the token's low bits).
enum Seq {
    Match(usize, usize, usize),
    Last(usize, u8),
}

fn packs_back<const SMALL: bool>(data: &[u8], src: &[u8]) -> bool {
    let n = data.len();
    let hl: u32 = if SMALL { 13 } else { 12 };
    let hash = |p: usize| -> usize {
        if SMALL {
            (rd32(data, p).wrapping_mul(2_654_435_761) >> (32 - hl)) as usize & 8191
        } else {
            ((rd64(data, p) << 24).wrapping_mul(889_523_592_379) >> (64 - hl)) as usize & 8191
        }
    };
    let mut i = 0usize;
    // the next sequence of `src` (its literals skipped: they are `data`'s bytes)
    let mut next = || -> Option<Seq> {
        let len = |i: &mut usize, mut v: usize| -> Option<usize> {
            if v == 15 {
                loop {
                    let b = *src.get(*i)?;
                    *i += 1;
                    v += b as usize;
                    if b != 255 {
                        break;
                    }
                }
            }
            Some(v)
        };
        let t = *src.get(i)?;
        i += 1;
        let ll = len(&mut i, (t >> 4) as usize)?;
        i = i.checked_add(ll).filter(|&e| e <= src.len())?;
        if i == src.len() {
            return Some(Seq::Last(ll, t & 15));
        }
        let off = *src.get(i)? as usize | (*src.get(i + 1)? as usize) << 8;
        i += 2;
        Some(Seq::Match(ll, off, len(&mut i, (t & 15) as usize)?))
    };
    let mut anchor = 0;
    if n >= 13 {
        let ok = TABLE.with(|x| {
            let t = &mut *x.borrow_mut();
            t[..1 << hl].fill(0);
            let (mflimit, mlimit) = (n - 12, n - 5);
            t[hash(0)] = 0;
            let mut ip = 1;
            let mut fh = hash(ip);
            'outer: loop {
                let mut fip = ip;
                let mut step = 1;
                let mut misses = 1usize << 6;
                let mut m;
                loop {
                    let h = fh;
                    ip = fip;
                    fip += step;
                    step = misses >> 6;
                    misses += 1;
                    if fip > mflimit + 1 {
                        break 'outer;
                    }
                    m = t[h] as usize;
                    fh = hash(fip);
                    t[h] = ip as u32;
                    if m + 65535 >= ip && rd32(data, m) == rd32(data, ip) {
                        break;
                    }
                }
                while ip > anchor && m > 0 && data[ip - 1] == data[m - 1] {
                    ip -= 1;
                    m -= 1;
                }
                let mut want_ll = ip - anchor;
                loop {
                    let Some(Seq::Match(ll, off, ml)) = next() else { return false };
                    if ll != want_ll || off != ip - m {
                        return false;
                    }
                    // the coder counts equal bytes from ip + 4 while below mlimit; those up
                    // to ip + 4 + ml are equal, so it stops there exactly when that is the
                    // limit or the next byte differs
                    let e = ip + 4 + ml;
                    if e > mlimit || (e < mlimit && data[e] == data[e - off]) {
                        return false;
                    }
                    ip = e;
                    anchor = ip;
                    if ip > mflimit {
                        break 'outer;
                    }
                    t[hash(ip - 2)] = (ip - 2) as u32;
                    let h = hash(ip);
                    m = t[h] as usize;
                    t[h] = ip as u32;
                    if m + 65535 >= ip && rd32(data, m) == rd32(data, ip) {
                        want_ll = 0;
                        continue;
                    }
                    break;
                }
                ip += 1;
                fh = hash(ip);
            }
            true
        });
        if !ok {
            return false;
        }
    }
    matches!(next(), Some(Seq::Last(ll, 0)) if ll == n - anchor) && i == src.len()
}

/// Decodes one LZ4 block into exactly `out` (all of it); false if `src` is not such a
/// block.
pub fn lz4_decode(src: &[u8], out: &mut [u8]) -> bool {
    let n = out.len();
    let (mut i, mut o) = (0usize, 0usize);
    let len = |i: &mut usize, mut v: usize| -> Option<usize> {
        if v == 15 {
            loop {
                let b = *src.get(*i)?;
                *i += 1;
                v += b as usize;
                if b != 255 {
                    break;
                }
            }
        }
        Some(v)
    };
    loop {
        let Some(&t) = src.get(i) else { return false };
        i += 1;
        let ll = (t >> 4) as usize;
        // the common case: few literals and a short, not overlapping match, with room to
        // copy whole 16 / 18 byte groups (the extra bytes are written over later)
        if ll < 15 && i + 16 <= src.len() && o + 32 <= n {
            out[o..o + 16].copy_from_slice(&src[i..i + 16]);
            o += ll;
            i += ll;
            // the last sequence has only literals; it cannot end here (16 bytes were left)
            let off = src[i] as usize | (src[i + 1] as usize) << 8;
            i += 2;
            let ml = (t & 15) as usize;
            if ml < 15 && off >= 18 && off <= o {
                let (a, b) = out.split_at_mut(o);
                b[..18].copy_from_slice(&a[o - off..o - off + 18]);
                o += ml + 4;
                continue;
            }
            let Some(ml) = len(&mut i, ml) else { return false };
            if !lz4_match(out, &mut o, off, ml + 4) {
                return false;
            }
            continue;
        }
        let Some(ll) = len(&mut i, ll) else { return false };
        if ll > src.len() - i || ll > n - o {
            return false;
        }
        out[o..o + ll].copy_from_slice(&src[i..i + ll]);
        o += ll;
        i += ll;
        if i == src.len() {
            return o == n;
        }
        if i + 2 > src.len() {
            return false;
        }
        let off = src[i] as usize | (src[i + 1] as usize) << 8;
        i += 2;
        let Some(ml) = len(&mut i, (t & 15) as usize) else { return false };
        if !lz4_match(out, &mut o, off, ml + 4) {
            return false;
        }
    }
}

/// Copies `ml` bytes from `off` back to `out[*o..]`; false if they are not all there.
#[inline(always)]
fn lz4_match(out: &mut [u8], o: &mut usize, off: usize, ml: usize) -> bool {
    if off == 0 || off > *o || ml > out.len() - *o {
        return false;
    }
    let st = *o - off;
    if off >= ml {
        let (a, b) = out.split_at_mut(*o);
        b[..ml].copy_from_slice(&a[st..st + ml]);
    } else {
        // overlapping: repeats the last `off` bytes, in growing steps
        let mut done = 0;
        while done < ml {
            let k = (ml - done).min(*o + done - st);
            out.copy_within(st..st + k, *o + done);
            done += k;
        }
    }
    *o += ml;
    true
}

/// Reads for the coder's hot loop, where the caller keeps the bytes inside `s`.
#[inline(always)]
fn rd32(s: &[u8], i: usize) -> u32 {
    debug_assert!(i + 4 <= s.len());
    // safety: the caller keeps i + 4 <= s.len()
    unsafe { (s.as_ptr().add(i) as *const u32).read_unaligned() }.to_le()
}

#[inline(always)]
fn rd64(s: &[u8], i: usize) -> u64 {
    debug_assert!(i + 8 <= s.len());
    // safety: the caller keeps i + 8 <= s.len()
    unsafe { (s.as_ptr().add(i) as *const u64).read_unaligned() }.to_le()
}

/// Equal bytes at `a` and `b` (b < a), counting while `a` stays below `lim`.
#[inline(always)]
fn count(s: &[u8], mut a: usize, mut b: usize, lim: usize) -> usize {
    let a0 = a;
    while a + 8 <= lim {
        let x = rd64(s, a) ^ rd64(s, b);
        if x != 0 {
            return a - a0 + (x.trailing_zeros() / 8) as usize;
        }
        a += 8;
        b += 8;
    }
    while a < lim && s[a] == s[b] {
        a += 1;
        b += 1;
    }
    a - a0
}

thread_local!(static TABLE: std::cell::RefCell<Box<[u32; 1 << 13]>> = std::cell::RefCell::new(Box::new([0; 1 << 13])));

/// Packs `src` as one LZ4 block, appending it to `out`, exactly as LZ4 1.9's default coder
/// (LZ4_compress_default) does: 4096-entry table hashed from 5 bytes (inputs under 64 KB +
/// 11: 8192 entries hashed from 4 bytes), skip steps that grow every 64 misses, matches up
/// to 65535 back. Unity packs bundles with it; any change here changes the bytes it makes.
pub fn lz4_encode(src: &[u8], out: &mut Vec<u8>) {
    if src.len() < 65536 + 11 { encode::<true>(src, out) } else { encode::<false>(src, out) }
}

fn encode<const SMALL: bool>(src: &[u8], out: &mut Vec<u8>) {
    let n = src.len();
    let hl: u32 = if SMALL { 13 } else { 12 };
    // (masked: the table always has 8192 entries)
    let hash = |p: usize| -> usize {
        if SMALL {
            (rd32(src, p).wrapping_mul(2_654_435_761) >> (32 - hl)) as usize & 8191
        } else {
            ((rd64(src, p) << 24).wrapping_mul(889_523_592_379) >> (64 - hl)) as usize & 8191
        }
    };
    // the output goes into reserved room: at most n + n / 255 + 16 bytes
    out.reserve(n + n / 255 + 16);
    let base = out.len();
    let o0 = out.spare_capacity_mut().as_mut_ptr() as *mut u8;
    let mut o = 0usize;
    // safety (all writes below): `o` stays within the reserved room, which an LZ4 block
    // of n bytes never outgrows
    let put = |o: &mut usize, b: u8| unsafe {
        *o0.add(*o) = b;
        *o += 1;
    };
    let lits = |o: &mut usize, tok: usize, from: usize, to: usize| {
        let ll = to - from;
        if ll >= 15 {
            unsafe { *o0.add(tok) = 15 << 4 };
            let mut l = ll - 15;
            while l >= 255 {
                put(o, 255);
                l -= 255;
            }
            put(o, l as u8);
        } else {
            unsafe { *o0.add(tok) = (ll as u8) << 4 };
        }
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(from), o0.add(*o), ll) };
        *o += ll;
    };
    let mut anchor = 0;
    if n >= 13 {
        TABLE.with(|x| {
        let t = &mut *x.borrow_mut();
        t[..1 << hl].fill(0);
        let (mflimit, mlimit) = (n - 12, n - 5);
        t[hash(0)] = 0;
        let mut ip = 1;
        let mut fh = hash(ip);
        'outer: loop {
            // find a match, stepping faster through data without any
            let mut fip = ip;
            let mut step = 1;
            let mut misses = 1usize << 6;
            let mut m;
            loop {
                let h = fh;
                ip = fip;
                fip += step;
                step = misses >> 6;
                misses += 1;
                if fip > mflimit + 1 {
                    break 'outer;
                }
                m = t[h] as usize;
                fh = hash(fip);
                t[h] = ip as u32;
                if m + 65535 >= ip && rd32(src, m) == rd32(src, ip) {
                    break;
                }
            }
            // extend backwards (m < ip < n)
            while ip > anchor && m > 0 && unsafe { src.get_unchecked(ip - 1) == src.get_unchecked(m - 1) } {
                ip -= 1;
                m -= 1;
            }
            let mut tok = o;
            put(&mut o, 0);
            lits(&mut o, tok, anchor, ip);
            loop {
                let d = ip - m;
                put(&mut o, d as u8);
                put(&mut o, (d >> 8) as u8);
                let mut ml = count(src, ip + 4, m + 4, mlimit);
                ip += 4 + ml;
                if ml >= 15 {
                    unsafe { *o0.add(tok) += 15 };
                    ml -= 15;
                    while ml >= 255 {
                        put(&mut o, 255);
                        ml -= 255;
                    }
                    put(&mut o, ml as u8);
                } else {
                    unsafe { *o0.add(tok) += ml as u8 };
                }
                anchor = ip;
                if ip > mflimit {
                    break 'outer;
                }
                t[hash(ip - 2)] = (ip - 2) as u32;
                let h = hash(ip);
                m = t[h] as usize;
                t[h] = ip as u32;
                // a match right away: no literals
                if m + 65535 >= ip && rd32(src, m) == rd32(src, ip) {
                    tok = o;
                    put(&mut o, 0);
                    continue;
                }
                break;
            }
            ip += 1;
            fh = hash(ip);
        }
        });
    }
    let tok = o;
    put(&mut o, 0);
    lits(&mut o, tok, anchor, n);
    // safety: the first `o` bytes of the room are written
    unsafe { out.set_len(base + o) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz4_round_trip() {
        let mut s = 7u64;
        let mut data = Vec::new();
        for i in 0..300_000usize {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // text-like with repeats and runs
            let b = match i % 1000 {
                0..=399 => b"the quick brown fox "[i % 20],
                400..=499 => 0,
                _ => (s >> 59) as u8 + b'a',
            };
            data.push(b);
        }
        for n in [0, 1, 12, 13, 100, 65546, 65547, 131072, 300_000] {
            let src = &data[..n];
            let mut c = Vec::new();
            lz4_encode(src, &mut c);
            let mut d = vec![0; n];
            assert!(lz4_decode(&c, &mut d), "n = {n}");
            assert_eq!(d, src);
            // corrupt input is refused, never trusted
            if c.len() > 4 {
                let mut bad = c.clone();
                bad.truncate(c.len() / 2);
                let mut d = vec![0; n];
                assert!(!lz4_decode(&bad, &mut d) || d == src);
            }
        }
    }
}

#[cfg(test)]
mod packs_back_tests {
    use super::*;

    /// (literals, distance, match length) of each sequence, the last one with distance 0
    fn parse(c: &[u8]) -> Vec<(Vec<u8>, usize, usize)> {
        let mut i = 0;
        let mut v = Vec::new();
        let len = |i: &mut usize, mut x: usize| {
            if x == 15 {
                loop {
                    let b = c[*i];
                    *i += 1;
                    x += b as usize;
                    if b != 255 {
                        break;
                    }
                }
            }
            x
        };
        loop {
            let t = c[i];
            i += 1;
            let ll = len(&mut i, (t >> 4) as usize);
            let lits = c[i..i + ll].to_vec();
            i += ll;
            if i == c.len() {
                v.push((lits, 0, 0));
                return v;
            }
            let off = c[i] as usize | (c[i + 1] as usize) << 8;
            i += 2;
            let ml = len(&mut i, (t & 15) as usize) + 4;
            v.push((lits, off, ml));
        }
    }

    fn write(seqs: &[(Vec<u8>, usize, usize)]) -> Vec<u8> {
        let mut c = Vec::new();
        let ext = |c: &mut Vec<u8>, mut x: usize| {
            while x >= 255 {
                c.push(255);
                x -= 255;
            }
            c.push(x as u8);
        };
        for (lits, off, ml) in seqs {
            let ll = lits.len();
            let m = if *off == 0 { 0 } else { ml - 4 };
            c.push(((ll.min(15) as u8) << 4) | m.min(15) as u8);
            if ll >= 15 {
                ext(&mut c, ll - 15);
            }
            c.extend_from_slice(lits);
            if *off == 0 {
                break;
            }
            c.push(*off as u8);
            c.push((*off >> 8) as u8);
            if m >= 15 {
                ext(&mut c, m - 15);
            }
        }
        c
    }

    fn data(n: usize, seed: u64, kind: usize) -> Vec<u8> {
        let mut s = seed;
        let mut d = Vec::with_capacity(n);
        while d.len() < n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (s >> 33) as usize;
            match kind {
                0 => d.push((r % 7) as u8),
                1 => d.extend_from_slice(&b"abcdefgh the quick brown fox 0123456789"[..1 + r % 30]),
                2 => d.push((r >> 3) as u8),
                _ => {
                    if r % 5 == 0 && d.len() > 100 {
                        let st = d.len() - 1 - r % 90;
                        for k in 0..(4 + r % 40) {
                            d.push(d[st + k]);
                        }
                    } else {
                        d.push(r as u8);
                    }
                }
            }
        }
        d.truncate(n);
        d
    }

    #[test]
    fn same_as_packing_again() {
        let mut checked = 0;
        for &n in &[0usize, 5, 12, 13, 14, 20, 100, 1000, 65546, 65547, 70000, 131072] {
            for kind in 0..4 {
                for seed in 0..3u64 {
                    let d = data(n, seed + 1, kind);
                    let mut c = Vec::new();
                    lz4_encode(&d, &mut c);
                    assert!(lz4_packs_back(&d, &c), "n {n} kind {kind}");
                    if n < 13 {
                        continue;
                    }
                    // other streams that decode to the same bytes
                    let seqs = parse(&c);
                    let mut alts: Vec<Vec<(Vec<u8>, usize, usize)>> = Vec::new();
                    for k in (0..seqs.len().saturating_sub(1)).step_by((seqs.len() / 8).max(1)) {
                        // a match one byte shorter, the byte as a literal of the next sequence
                        if seqs[k].2 > 4 {
                            let mut a = seqs.clone();
                            let pos: usize = a[..=k].iter().map(|q| q.0.len() + q.2).sum::<usize>() - 1;
                            a[k].2 -= 1;
                            a[k + 1].0.insert(0, d[pos]);
                            alts.push(a);
                        }
                        // the match as literals, merged into the next sequence
                        let mut a = seqs.clone();
                        let st: usize = a[..k].iter().map(|q| q.0.len() + q.2).sum::<usize>() + a[k].0.len();
                        let mut lits = a[k].0.clone();
                        lits.extend_from_slice(&d[st..st + a[k].2]);
                        lits.extend_from_slice(&a[k + 1].0);
                        a[k + 1].0 = lits;
                        a.remove(k);
                        alts.push(a);
                    }
                    for a in alts {
                        let c2 = write(&a);
                        let mut back = vec![0u8; n];
                        assert!(lz4_decode(&c2, &mut back) && back == d, "bad alternative");
                        assert_eq!(lz4_packs_back(&d, &c2), c2 == c);
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100);
    }
}
