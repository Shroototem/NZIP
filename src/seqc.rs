//! Adaptive coding of LZ sequences: each sequence (literal run, repeat index or new
//! distance, match length, distance) is coded bit by bit with a binary range coder and
//! probabilities that follow the block as it goes (LZMA's coder and its length and
//! distance models). Literals are coded elsewhere.
//!
//! Contexts: the run by the previous sequence's distance kind and whether its run was 0;
//! the kind by the same plus whether this run is 0; lengths by the run (0, 1, 2, more);
//! distances by the length (4, 5, 6, more).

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

pub struct Enc {
    low: u64,
    range: u32,
    cache: u8,
    csize: u64,
    out: Vec<u8>,
    m: Box<Model>,
    prev: usize,
    prev0: bool,
    prun: usize,
}

impl Enc {
    pub fn new(cap: usize) -> Enc {
        Enc { low: 0, range: u32::MAX, cache: 0, csize: 1, out: Vec::with_capacity(cap), m: Model::new(), prev: REPS, prev0: false, prun: 0 }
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

    #[inline(always)]
    fn bit(&mut self, p: &mut u16, b: u32) {
        // without branches (the bit is data, so a branch on it is often mispredicted):
        // b = 0 keeps the bottom `bound` of the range and moves p up by (ONE - p) >> 5,
        // b = 1 the rest and moves p down by p >> 5 (the same steps as p - ((p - t) >> 5)
        // with an arithmetic shift, t = ONE - 31 or 0)
        let pv = *p as u32;
        let bound = (self.range >> 11) * pv;
        let mask = 0u32.wrapping_sub(b);
        self.low += (bound & mask) as u64;
        self.range = (bound & !mask) | (self.range.wrapping_sub(bound) & mask);
        let t = (ONE - 31) & !mask;
        *p = (pv as i32 - ((pv as i32 - t as i32) >> 5)) as u16;
        if self.range < 1 << 24 {
            self.range <<= 8;
            self.shift();
        }
    }

    #[inline]
    fn direct(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            self.range >>= 1;
            self.low += (self.range & 0u32.wrapping_sub((v >> i) & 1)) as u64;
            if self.range < 1 << 24 {
                self.range <<= 8;
                self.shift();
            }
        }
    }

    #[inline]
    fn tree(&mut self, p: *mut u16, bits: u32, v: u32) {
        let mut m = 1usize;
        for i in (0..bits).rev() {
            let b = (v >> i) & 1;
            // safety: callers pass trees of 2^bits probabilities
            self.bit(unsafe { &mut *p.add(m) }, b);
            m = m << 1 | b as usize;
        }
    }

    #[inline]
    fn rtree(&mut self, p: *mut u16, bits: u32, mut v: u32) {
        let mut m = 1usize;
        for _ in 0..bits {
            let b = v & 1;
            v >>= 1;
            // safety: as in `tree`
            self.bit(unsafe { &mut *p.add(m) }, b);
            m = m << 1 | b as usize;
        }
    }

    /// v >= 0 with length coder `l` (picked by the caller's context `c`).
    #[inline]
    fn len(&mut self, l: *mut Len, v: usize, c: usize) {
        // safety: l points into self.m, which the coder methods do not move
        let l = unsafe { &mut *l };
        let x = v.min(LEN_DIRECT) as u32;
        if x < 8 {
            self.bit(&mut l.choice[0], 0);
            self.tree(l.low[c].as_mut_ptr(), 3, x);
        } else if x < 16 {
            self.bit(&mut l.choice[0], 1);
            self.bit(&mut l.choice[1], 0);
            self.tree(l.mid[c].as_mut_ptr(), 3, x - 8);
        } else {
            self.bit(&mut l.choice[0], 1);
            self.bit(&mut l.choice[1], 1);
            self.tree(l.high.as_mut_ptr(), 8, x - 16);
        }
        if v >= LEN_DIRECT {
            // Elias gamma of v - LEN_DIRECT + 1
            let y = (v - LEN_DIRECT + 1) as u32;
            let n = 32 - y.leading_zeros();
            self.direct(0, n - 1);
            self.direct(y, n);
        }
    }

    /// One sequence: `run` literals, then a match of `len` >= MIN_MATCH bytes, repeat
    /// distance `kind` (< REPS) or a new distance `dist` (kind == REPS).
    #[inline]
    pub fn seq(&mut self, pos: usize, run: usize, len: usize, kind: usize, dist: usize) {
        let m: *mut Model = &mut *self.m;
        // safety: m stays valid while self lives; the bit coder does not touch self.m
        let m = unsafe { &mut *m };
        self.len(&mut m.run[self.prev], run, self.prun);
        let kc = kind_ctx(self.prev, self.prev0, run == 0) + 16 * ((pos + run) & 3);
        self.tree(m.kind[kc].as_mut_ptr(), 2, kind as u32);
        let c = (pos + run) & (8 - 1);
        let v = len - MIN_MATCH;
        if kind < REPS {
            self.len(&mut m.rlen[kind], v, c);
        } else {
            self.len(&mut m.mlen, v, c);
            let d = (dist - 1) as u32;
            let ls = v.min(3);
            let slot = slot_of(d);
            self.tree(m.slot[ls].as_mut_ptr(), 6, slot);
            if slot >= 4 {
                let fb = (slot >> 1) - 1;
                let base = (2 | (slot & 1)) << fb;
                let r = d - base;
                if slot < 14 {
                    self.rtree(m.spec[(base - slot) as usize..].as_mut_ptr(), fb, r);
                } else {
                    self.direct(r >> 4, fb - 4);
                    self.rtree(m.align.as_mut_ptr(), 4, r & 15);
                }
            }
        }
        self.prev = kind;
        self.prev0 = run == 0;
        self.prun = run.min(3);
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift();
        }
        self.out
    }
}

// ---------------------------------------------------------------- decoder

pub struct Dec<'a> {
    s: &'a [u8],
    i: usize,
    range: u32,
    code: u32,
    m: Box<Model>,
    prev: usize,
    prev0: bool,
    prun: usize,
}

impl<'a> Dec<'a> {
    pub fn new(s: &'a [u8]) -> Dec<'a> {
        let mut d = Dec { s, i: 1, range: u32::MAX, code: 0, m: Model::new(), prev: REPS, prev0: false, prun: 0 };
        for _ in 0..4 {
            d.code = d.code << 8 | d.byte();
        }
        d
    }

    /// Whether the decoder read past its input (corrupt data).
    pub fn overrun(&self) -> bool {
        self.i > self.s.len() + 4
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
    fn direct(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            self.range >>= 1;
            let b = (self.code >= self.range) as u32;
            self.code -= self.range & 0u32.wrapping_sub(b);
            v = v << 1 | b;
            if self.range < 1 << 24 {
                self.range <<= 8;
                self.code = self.code << 8 | self.byte();
            }
        }
        v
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

    /// None: corrupt (a value too big to be real).
    #[inline]
    fn len(&mut self, l: *mut Len, c: usize) -> Option<usize> {
        // safety: l points into self.m
        let l = unsafe { &mut *l };
        let x = if self.bit(&mut l.choice[0]) == 0 {
            self.tree(l.low[c].as_mut_ptr(), 3)
        } else if self.bit(&mut l.choice[1]) == 0 {
            8 + self.tree(l.mid[c].as_mut_ptr(), 3)
        } else {
            16 + self.tree(l.high.as_mut_ptr(), 8)
        } as usize;
        if x < LEN_DIRECT {
            return Some(x);
        }
        let mut n = 1;
        while self.direct(1) == 0 {
            n += 1;
            if n > 31 {
                return None;
            }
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
        let run = self.len(&mut m.run[self.prev], self.prun)?;
        let kc = kind_ctx(self.prev, self.prev0, run == 0) + 16 * ((pos + run) & 3);
        let kind = self.tree(m.kind[kc].as_mut_ptr(), 2) as usize;
        let c = (pos + run) & (8 - 1);
        let (v, dist) = if kind < REPS {
            (self.len(&mut m.rlen[kind], c)?, 0)
        } else {
            let v = self.len(&mut m.mlen, c)?;
            let ls = v.min(3);
            let slot = self.tree(m.slot[ls].as_mut_ptr(), 6);
            let d = if slot < 4 {
                slot
            } else {
                let fb = (slot >> 1) - 1;
                let base = (2 | (slot & 1)) << fb;
                if slot < 14 {
                    base + self.rtree(m.spec[(base - slot) as usize..].as_mut_ptr(), fb)
                } else {
                    base + (self.direct(fb - 4) << 4) + self.rtree(m.align.as_mut_ptr(), 4)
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
