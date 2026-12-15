//! Adaptive coding of LZ sequences: each sequence (literal run, repeat index or new
//! distance, match length, distance) is coded bit by bit with a binary range coder and
//! probabilities that follow the block as it goes (LZMA's coder and its length and
//! distance models). Literals are coded elsewhere.
//!
//! Contexts: the run by the previous sequence's distance kind and whether its run was 0;
//! the kind by the same plus whether this run is 0; lengths by the run (0, 1, 2, more);
//! distances by the length (4, 5, 6, more).
//!
//! Bits that would cost exactly one bit each anyway (a distance's middle bits, the escape
//! of a very long length) are not range coded: they go to a plain bit stream after the
//! range coded bytes, so neither side spends a serial coder step on them.
//!
//! The range coded bits go to two coders (see S_RUN, S_LEN).
//!
//! stream: len0:varint len1:varint range0_bytes range1_bytes raw_bits (LSB first)

/// Recent distances a match can repeat (kinds 0..REPS-1; REPS = a new distance).
pub const REPS: usize = 3;
/// Shortest match.
pub const MIN_MATCH: usize = 4;

const ONE: u32 = 1 << 11;
const HALF: u16 = 1 << 10;
/// Values a length coder takes directly (0..LEN_DIRECT-1); bigger ones escape.
const LEN_DIRECT: usize = 16 + 255;

#[derive(Clone)]
struct Len {
    choice: [u16; 2],
    low: [[u16; 8]; 16],
    mid: [[u16; 8]; 16],
    high: [u16; 256],
}

impl Len {
    const fn new() -> Len {
        Len { choice: [HALF; 2], low: [[HALF; 8]; 16], mid: [[HALF; 8]; 16], high: [HALF; 256] }
    }
}

struct Model {
    run: [Len; REPS + 1],
    kind: [[u16; 4]; 64],
    mlen: Len,
    rlen: [Len; REPS],
    slot: [[u16; 64]; 4],
    /// index 0 unused: the reverse tree of slot s starts at base - s
    spec: [u16; 115],
    align: [u16; 16],
}

impl Model {
    fn new() -> Box<Model> {
        Box::new(Model {
            run: [Len::new(), Len::new(), Len::new(), Len::new()],
            kind: [[HALF; 4]; 64],
            mlen: Len::new(),
            rlen: [Len::new(), Len::new(), Len::new()],
            slot: [[HALF; 64]; 4],
            spec: [HALF; 115],
            align: [HALF; 16],
        })
    }
}

#[inline]
fn kind_ctx(prev: usize, prev0: bool, run0: bool) -> usize {
    prev * 4 + run0 as usize + 2 * prev0 as usize
}

#[inline]
fn slot_of(d: u32) -> u32 {
    if d < 4 {
        d
    } else {
        let n = 31 - d.leading_zeros();
        2 * n + ((d >> (n - 1)) & 1)
    }
}

// ---------------------------------------------------------------- encoder

/// Stream of each part: the run, kind and distance slot go to range coder 0, the
/// length and the distance's low bits to coder 1. Two coders whose steps do not wait on
/// each other: the encoder codes both side by side (the serial range update is the
/// cost), and the decoder's chains overlap too.
const S_RUN: usize = 0;
const S_LEN: usize = 1;

/// One binary range coder's output side.
struct Rc {
    low: u64,
    range: u32,
    cache: u8,
    csize: u64,
    out: Vec<u8>,
}

impl Rc {
    fn new(cap: usize) -> Rc {
        Rc { low: 0, range: u32::MAX, cache: 0, csize: 1, out: Vec::with_capacity(cap) }
    }

    #[inline(always)]
    fn shift(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut t = self.cache;
            loop {
                self.out.push(t.wrapping_add(carry));
                t = 0xFF;
                self.csize -= 1;
                if self.csize == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.csize += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    /// A decision recorded by the model pass: probability of 0 in the low 15 bits, the
    /// bit on top.
    #[inline(always)]
    fn code(&mut self, x: u16) {
        // without branches (the bit is data, so a branch on it is often mispredicted):
        // b = 0 keeps the bottom `bound` of the range, b = 1 the rest
        let pv = (x & 0x7FFF) as u32;
        let mask = 0u32.wrapping_sub((x >> 15) as u32);
        let bound = (self.range >> 11) * pv;
        self.low += (bound & mask) as u64;
        self.range = (bound & !mask) | (self.range.wrapping_sub(bound) & mask);
        if self.range < 1 << 24 {
            self.range <<= 8;
            self.shift();
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift();
        }
        self.out
    }
}

pub struct Enc {
    m: Box<Model>,
    prev: usize,
    prev0: bool,
    prun: usize,
    /// the decisions per range coder, coded at the end: buffers with room for every
    /// sequence's (Q_MAX), and the count in each
    q: [Vec<u16>; 2],
    qn: [usize; 2],
    /// sequences since the decisions were last coded
    batch: usize,
    rc: [Rc; 2],
    /// the plain bits: done bytes, and up to 31 pending in `acc`
    raw: Vec<u8>,
    acc: u64,
    nacc: u32,
}

impl Enc {
    /// A coder for any number of sequences (`n`: about how many).
    pub fn new(n: usize) -> Enc {
        // the decision buffers are the thread's from its last segment (fresh ones would be
        // faulted in page by page)
        let mut q = QBUF.with(|x| std::mem::take(&mut *x.borrow_mut()));
        for (v, &k) in q.iter_mut().zip(&Q_MAX) {
            v.clear();
            v.reserve(BATCH * k + 64);
        }
        Enc { m: Model::new(), prev: REPS, prev0: false, prun: 0, q, qn: [0; 2], batch: 0, rc: [Rc::new(n * 2 + 16), Rc::new(n * 2 + 16)], raw: Vec::with_capacity(n + 64), acc: 0, nacc: 0 }
    }

    /// Records bit `b` with probability `p` for coder `s`, and adapts `p`.
    #[inline(always)]
    fn bit(&mut self, s: usize, p: &mut u16, b: u32) {
        let pv = *p as u32;
        // safety: `new` made room for Q_MAX decisions per sequence of a batch on each
        // coder, and `seq` codes them once a batch is full
        unsafe {
            let k = *self.qn.get_unchecked(s);
            *self.q.get_unchecked_mut(s).as_mut_ptr().add(k) = pv as u16 | (b as u16) << 15;
            *self.qn.get_unchecked_mut(s) = k + 1;
        }
        // b = 0 moves p up by (ONE - p) >> 5, b = 1 down by p >> 5 (the same steps as
        // p - ((p - t) >> 5) with an arithmetic shift, t = ONE - 31 or 0)
        let t = (ONE - 31) & (b.wrapping_sub(1));
        *p = (pv as i32 - ((pv as i32 - t as i32) >> 5)) as u16;
    }

    /// The low `n` (<= 32) bits of `v` to the plain bit stream.
    #[inline(always)]
    fn direct(&mut self, v: u32, n: u32) {
        let v = v as u64 & ((1u64 << n) - 1);
        self.acc |= v << self.nacc;
        self.nacc += n;
        if self.nacc >= 32 {
            self.raw.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.nacc -= 32;
        }
    }

    #[inline]
    fn tree(&mut self, s: usize, p: *mut u16, bits: u32, v: u32) {
        let mut m = 1usize;
        for i in (0..bits).rev() {
            let b = (v >> i) & 1;
            // safety: callers pass trees of 2^bits probabilities
            self.bit(s, unsafe { &mut *p.add(m) }, b);
            m = m << 1 | b as usize;
        }
    }

    #[inline]
    fn rtree(&mut self, s: usize, p: *mut u16, bits: u32, mut v: u32) {
        let mut m = 1usize;
        for _ in 0..bits {
            let b = v & 1;
            v >>= 1;
            // safety: as in `tree`
            self.bit(s, unsafe { &mut *p.add(m) }, b);
            m = m << 1 | b as usize;
        }
    }

    /// v >= 0 with length coder `l` (picked by the caller's context `c`) on coder `s`.
    #[inline]
    fn len(&mut self, s: usize, l: *mut Len, v: usize, c: usize) {
        // safety: l points into self.m, which the coder methods do not move
        let l = unsafe { &mut *l };
        let x = v.min(LEN_DIRECT) as u32;
        if x < 8 {
            self.bit(s, &mut l.choice[0], 0);
            self.tree(s, l.low[c].as_mut_ptr(), 3, x);
        } else if x < 16 {
            self.bit(s, &mut l.choice[0], 1);
            self.bit(s, &mut l.choice[1], 0);
            self.tree(s, l.mid[c].as_mut_ptr(), 3, x - 8);
        } else {
            self.bit(s, &mut l.choice[0], 1);
            self.bit(s, &mut l.choice[1], 1);
            self.tree(s, l.high.as_mut_ptr(), 8, x - 16);
        }
        if v >= LEN_DIRECT {
            // y = v - LEN_DIRECT + 1 as its bit count (5 bits) and the bits below its top one
            let y = (v - LEN_DIRECT + 1) as u32;
            let n = 32 - y.leading_zeros();
            self.direct(n, 5);
            self.direct(y, n - 1);
        }
    }

    /// One sequence: `run` literals, then a match of `len` >= MIN_MATCH bytes, repeat
    /// distance `kind` (< REPS) or a new distance `dist` (kind == REPS).
    #[inline]
    pub fn seq(&mut self, pos: usize, run: usize, len: usize, kind: usize, dist: usize) {
        let m: *mut Model = &mut *self.m;
        // safety: m stays valid while self lives; the bit coder does not touch self.m
        let m = unsafe { &mut *m };
        self.len(S_RUN, &mut m.run[self.prev], run, self.prun);
        let kc = kind_ctx(self.prev, self.prev0, run == 0) + 16 * ((pos + run) & 3);
        self.tree(S_RUN, m.kind[kc].as_mut_ptr(), 2, kind as u32);
        let c = (pos + run) & (8 - 1);
        let v = len - MIN_MATCH;
        if kind < REPS {
            self.len(S_LEN, &mut m.rlen[kind], v, c);
        } else {
            self.len(S_LEN, &mut m.mlen, v, c);
            let d = (dist - 1) as u32;
            let ls = v.min(3);
            let slot = slot_of(d);
            self.tree(S_RUN, m.slot[ls].as_mut_ptr(), 6, slot);
            if slot >= 4 {
                let fb = (slot >> 1) - 1;
                let base = (2 | (slot & 1)) << fb;
                let r = d - base;
                if slot < 14 {
                    self.rtree(S_LEN, m.spec[(base - slot) as usize..].as_mut_ptr(), fb, r);
                } else {
                    self.direct(r >> 4, fb - 4);
                    self.rtree(S_LEN, m.align.as_mut_ptr(), 4, r & 15);
                }
            }
        }
        self.prev = kind;
        self.prev0 = run == 0;
        self.prun = run.min(3);
        self.batch += 1;
        if self.batch == BATCH {
            self.drain();
        }
    }

    /// Range codes the recorded decisions (a batch at a time, so they stay in cache).
    fn drain(&mut self) {
        let (a, b) = (&self.q[0][..], &self.q[1][..]);
        // safety: the first qn[s] entries were written by `bit`, within capacity
        let (a, b) = unsafe { (std::slice::from_raw_parts(a.as_ptr(), self.qn[0]), std::slice::from_raw_parts(b.as_ptr(), self.qn[1])) };
        let [ra, rb] = &mut self.rc;
        // both coders a step at a time: two independent serial chains
        let k = a.len().min(b.len());
        for (&x, &y) in a[..k].iter().zip(&b[..k]) {
            ra.code(x);
            rb.code(y);
        }
        for &x in &a[k..] {
            ra.code(x);
        }
        for &y in &b[k..] {
            rb.code(y);
        }
        self.qn = [0; 2];
        self.batch = 0;
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.drain();
        let [ra, rb] = std::mem::replace(&mut self.rc, [Rc::new(0), Rc::new(0)]);
        let (oa, ob) = (ra.finish(), rb.finish());
        let mut out = Vec::with_capacity(oa.len() + ob.len() + self.raw.len() + 24);
        crate::container::write_varint(&mut out, oa.len() as u64);
        crate::container::write_varint(&mut out, ob.len() as u64);
        out.extend_from_slice(&oa);
        out.extend_from_slice(&ob);
        out.extend_from_slice(&self.raw);
        let tail = self.nacc.div_ceil(8) as usize;
        out.extend_from_slice(&self.acc.to_le_bytes()[..tail]);
        QBUF.with(|x| *x.borrow_mut() = std::mem::take(&mut self.q));
        out
    }
}

/// Most decisions one sequence makes per coder: run (2 choices + 8) + kind 2 + slot 6;
/// length 2 + 8 + distance bits 5 (or 4 align bits).
const Q_MAX: [usize; 2] = [18, 15];
/// Sequences per batch of decisions.
const BATCH: usize = 1024;

thread_local! {
    static QBUF: std::cell::RefCell<[Vec<u16>; 2]> = const { std::cell::RefCell::new([Vec::new(), Vec::new()]) };
}

// ---------------------------------------------------------------- decoder

/// One binary range coder's input side.
struct Rd<'a> {
    s: &'a [u8],
    i: usize,
    range: u32,
    code: u32,
}

impl<'a> Rd<'a> {
    fn new(s: &'a [u8]) -> Rd<'a> {
        let mut d = Rd { s, i: 1, range: u32::MAX, code: 0 };
        for _ in 0..4 {
            d.code = d.code << 8 | d.byte();
        }
        d
    }

    #[inline(always)]
    fn byte(&mut self) -> u32 {
        let b = self.s.get(self.i).copied().unwrap_or(0);
        self.i += 1;
        b as u32
    }

    #[inline(always)]
    fn bit(&mut self, p: &mut u16) -> u32 {
        let bound = (self.range >> 11) * *p as u32;
        let b = if self.code < bound {
            self.range = bound;
            *p += ((ONE - *p as u32) >> 5) as u16;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            *p -= *p >> 5;
            1
        };
        if self.range < 1 << 24 {
            self.range <<= 8;
            self.code = self.code << 8 | self.byte();
        }
        b
    }

    #[inline]
    fn tree(&mut self, p: *mut u16, bits: u32) -> u32 {
        let mut m = 1usize;
        for _ in 0..bits {
            // safety: callers pass trees of 2^bits probabilities
            m = m << 1 | self.bit(unsafe { &mut *p.add(m) }) as usize;
        }
        m as u32 - (1 << bits)
    }

    #[inline]
    fn rtree(&mut self, p: *mut u16, bits: u32) -> u32 {
        let mut m = 1usize;
        let mut v = 0;
        for i in 0..bits {
            // safety: as in `tree`
            let b = self.bit(unsafe { &mut *p.add(m) });
            m = m << 1 | b as usize;
            v |= b << i;
        }
        v
    }

    /// A length coder's value below LEN_DIRECT (LEN_DIRECT: escaped).
    #[inline]
    fn len(&mut self, l: *mut Len, c: usize) -> usize {
        // safety: l points into the decoder's model
        let l = unsafe { &mut *l };
        (if self.bit(&mut l.choice[0]) == 0 {
            self.tree(l.low[c].as_mut_ptr(), 3)
        } else if self.bit(&mut l.choice[1]) == 0 {
            8 + self.tree(l.mid[c].as_mut_ptr(), 3)
        } else {
            16 + self.tree(l.high.as_mut_ptr(), 8)
        }) as usize
    }
}

pub struct Dec<'a> {
    a: Rd<'a>,
    b: Rd<'a>,
    /// the plain bit stream and the bit position in it
    raw: &'a [u8],
    rpos: usize,
    m: Box<Model>,
    prev: usize,
    prev0: bool,
    prun: usize,
}

impl<'a> Dec<'a> {
    pub fn new(s: &'a [u8]) -> Dec<'a> {
        let mut r = s;
        let na = crate::container::read_varint(&mut r).unwrap_or(0) as usize;
        let nb = crate::container::read_varint(&mut r).unwrap_or(0) as usize;
        let na = na.min(r.len());
        let (sa, r) = r.split_at(na);
        let (sb, raw) = r.split_at(nb.min(r.len()));
        Dec { a: Rd::new(sa), b: Rd::new(sb), raw, rpos: 0, m: Model::new(), prev: REPS, prev0: false, prun: 0 }
    }

    /// Whether the decoder read past its input (corrupt data).
    pub fn overrun(&self) -> bool {
        self.a.i > self.a.s.len() + 4 || self.b.i > self.b.s.len() + 4 || self.rpos > self.raw.len() * 8
    }

    /// `n` (<= 32) bits of the plain bit stream (zeros past its end).
    #[inline(always)]
    fn direct(&mut self, n: u32) -> u32 {
        let k = self.rpos >> 3;
        let w = match self.raw.get(k..k + 8) {
            Some(b) => u64::from_le_bytes(b.try_into().unwrap()),
            None => {
                let mut t = [0u8; 8];
                if k < self.raw.len() {
                    let r = &self.raw[k..];
                    t[..r.len()].copy_from_slice(r);
                }
                u64::from_le_bytes(t)
            }
        };
        self.rpos += n as usize;
        ((w >> (self.rpos - n as usize & 7)) & ((1u64 << n) - 1)) as u32
    }

    /// A length from coder `s`'s value: None if corrupt (too big to be real).
    #[inline]
    fn esc(&mut self, x: usize) -> Option<usize> {
        if x < LEN_DIRECT {
            return Some(x);
        }
        let n = self.direct(5);
        if n == 0 {
            return None;
        }
        let y = (1 << (n - 1)) | self.direct(n - 1) as usize;
        Some(LEN_DIRECT + y - 1)
    }

    /// The next sequence: (run, len, kind, dist); dist is 0 for a repeat. None: corrupt.
    #[inline]
    pub fn seq(&mut self, pos: usize) -> Option<(usize, usize, usize, usize)> {
        let m: *mut Model = &mut *self.m;
        // safety: as in Enc::seq
        let m = unsafe { &mut *m };
        let x = self.a.len(&mut m.run[self.prev], self.prun);
        let run = self.esc(x)?;
        let kc = kind_ctx(self.prev, self.prev0, run == 0) + 16 * ((pos + run) & 3);
        let kind = self.a.tree(m.kind[kc].as_mut_ptr(), 2) as usize;
        let c = (pos + run) & (8 - 1);
        let (v, dist) = if kind < REPS {
            let x = self.b.len(&mut m.rlen[kind], c);
            (self.esc(x)?, 0)
        } else {
            let x = self.b.len(&mut m.mlen, c);
            let v = self.esc(x)?;
            let ls = v.min(3);
            let slot = self.a.tree(m.slot[ls].as_mut_ptr(), 6);
            let d = if slot < 4 {
                slot
            } else {
                let fb = (slot >> 1) - 1;
                let base = (2 | (slot & 1)) << fb;
                if slot < 14 {
                    base + self.b.rtree(m.spec[(base - slot) as usize..].as_mut_ptr(), fb)
                } else {
                    base + (self.direct(fb - 4) << 4) + self.b.rtree(m.align.as_mut_ptr(), 4)
                }
            };
            (v, d as usize + 1)
        };
        self.prev = kind;
        self.prev0 = run == 0;
        self.prun = run.min(3);
        Some((run, v + MIN_MATCH, kind, dist))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let mut x = 7u64;
        let mut seqs = vec![];
        for i in 0..100_000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let run = if i % 7 == 0 { (x >> 20) as usize % 5000 } else { (x >> 40) as usize % 6 };
            let len = MIN_MATCH + if i % 11 == 0 { (x >> 8) as usize % 100_000 } else { (x >> 50) as usize % 20 };
            let kind = (x >> 30) as usize % (REPS + 1);
            let dist = if kind == REPS { 1 + (x >> 33) as usize % (1 << 26) } else { 0 };
            seqs.push((run, len, kind, dist));
        }
        let mut e = Enc::new(1 << 20);
        let mut pos = 0;
        for &(r, l, k, d) in &seqs {
            e.seq(pos, r, l, k, d);
            pos += r + l;
        }
        let c = e.finish();
        let mut d = Dec::new(&c);
        let mut pos = 0;
        for &q in &seqs {
            assert_eq!(d.seq(pos), Some(q));
            pos += q.0 + q.1;
        }
        assert!(!d.overrun());
    }
}
