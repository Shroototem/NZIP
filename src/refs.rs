//! Reference blocks: a block may copy from one earlier stretch of the stream (up to REF
//! bytes, from within the archive's window before it), found from the content alone.
//! Builds of the same code, sessions of a tool's cache, versions of a file: their bytes
//! repeat far apart, often broken every few dozen bytes by a counter or an index, so
//! neither whole-chunk dedup nor a block's own history finds them.
//!
//! Finding the stretch: sampled anchors (positions picked by their bytes) keyed by the 16
//! bytes there, in a table of the newest earlier position of each key; a block's anchors
//! vote for the 1 MB pieces their keys were last seen in, and the best run of REF bytes
//! wins. The stream is cut into epochs of GAP bytes; a block sees exactly the anchors of
//! the epochs two and more before its own (see `Finder`), so the archive never depends on
//! timing, and the blocks of an epoch vote and go into the table side by side.
//!
//! Both sides keep the newest stream bytes in a ring (window + the blocks in flight), so a
//! reference is a memory copy.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};

/// Most bytes a block copies from.
pub const REF: u64 = 4 << 20;
/// The epoch: a reference ends at least this far before its block (blocks in flight
/// together rarely wait on each other).
const GAP: u64 = 32 << 20;
/// Largest window, and the share of the RAM budget it may take.
const MAX_WINDOW: u64 = 2 << 30;
const WINDOW_SHARE: u64 = 16;
/// About one position in 2^ANCHOR_BITS is an anchor.
const ANCHOR_BITS: u32 = 8;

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

fn anchor_bits() -> u32 {
    crate::sys::dev_num("NZ_ABITS", ANCHOR_BITS)
}
/// Fewest votes a stretch needs (and at least one anchor in 64 of the block's).
const MIN_VOTES: u32 = 32;

/// The window for a new archive: as the RAM budget allows (0: no references).
pub fn window() -> u64 {
    let w = (crate::sys::mem_budget() / WINDOW_SHARE).min(MAX_WINDOW) & !((1 << 20) - 1);
    crate::sys::dev_num("NZ_WINDOW", w >> 20) << 20
}

/// The newest stream bytes: position p sits at p % size.
pub struct Ring {
    buf: Box<[u8]>,
    pub window: u64,
    /// stream bytes complete in the ring below `done`, and finished blocks past it
    st: Mutex<(u64, Vec<(u64, u64)>)>,
    cv: Condvar,
}

impl Ring {
    /// `span`: stream bytes of the blocks in flight at once.
    pub fn new(window: u64, span: u64) -> Ring {
        let mut v = vec![0u8; (window + span + REF) as usize];
        crate::sys::huge_pages(&mut v);
        Ring { buf: v.into_boxed_slice(), window, st: Mutex::new((0, Vec::new())), cv: Condvar::new() }
    }

    /// Block bytes `b` at stream offset `at` (blocks in any order; each once).
    pub fn put(&self, at: u64, b: &[u8]) {
        let n = self.buf.len() as u64;
        let mut i = 0usize;
        while i < b.len() {
            let p = ((at + i as u64) % n) as usize;
            let k = (b.len() - i).min(self.buf.len() - p);
            // safety: each ring byte is written by the one block whose bytes go there now;
            // readers only read bytes below `done` that no block in flight writes over
            // (the ring holds the window plus every block in flight)
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().add(i), self.buf.as_ptr().add(p) as *mut u8, k) };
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

    /// Stream bytes [s, e), once every byte below `e` is in (`holding`: the caller holds
    /// a CPU token, given up while it waits).
    pub fn get(&self, s: u64, e: u64, holding: bool) -> Vec<u8> {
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
        let n = self.buf.len() as u64;
        let mut out = Vec::with_capacity((e - s) as usize);
        let mut p = s;
        while p < e {
            let o = (p % n) as usize;
            let k = ((e - p) as usize).min(self.buf.len() - o);
            out.extend_from_slice(&self.buf[o..o + k]);
            p += k as u64;
        }
        out
    }
}

/// The anchor table, and which blocks have voted and been put in.
///
/// The stream is cut into epochs of `gap` bytes. A block of epoch E votes with the blocks
/// of epochs up to E-2 (so a reference ends at least `gap` before it), once they are all
/// in; the blocks of an epoch go in once every block of the next epoch has voted. So a
/// vote sees exactly the epochs up to E-2, whatever the timing, and the blocks of one
/// epoch vote side by side, and go in side by side: an entry keeps the newest position
/// of its key (an atomic max), in whatever order blocks go in.
pub struct Finder {
    t: Box<[AtomicU64]>,
    bits: u32,
    window: u64,
    gap: u64,
    st: Mutex<Sched>,
    cv: Condvar,
}

#[derive(Default)]
struct Sched {
    /// blocks from number `base` on, None until it comes; `base` is the first not in
    blocks: std::collections::VecDeque<Option<Blk>>,
    base: u64,
}

#[derive(Clone)]
struct Blk {
    at: u64,
    voted: bool,
    /// 0: not in, 1: going in, 2: in
    state: u8,
    an: std::sync::Arc<Vec<(u32, u64)>>,
}

/// The anchors of `b`: (offset, key of the 16 bytes there). A cheap test on 4 bytes picks
/// them; none within 8 bytes of the last (runs of one byte would make every position one).
pub fn anchors(b: &[u8]) -> Vec<(u32, u64)> {
    let bits = anchor_bits();
    let mut v = Vec::with_capacity(b.len() >> bits);
    if b.len() < 16 {
        return v;
    }
    // h < lim: the top `bits` bits of h are 0
    let lim = 1u32 << (32 - bits);
    let hit = |x: u64| (x as u32).wrapping_mul(0x9E37_79B1) < lim;
    let mut next = 0usize;
    let mut take = |i: usize, v: &mut Vec<(u32, u64)>| {
        if i >= next && hit(crate::codec::rd32(b, i) as u64) {
            let x = crate::codec::rd64(b, i).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ crate::codec::rd64(b, i + 8).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            v.push((i as u32, x ^ (x >> 29)));
            next = i + 8;
        }
    };
    let n = b.len() - 16;
    let mut i = 0;
    // eight positions per step from two loads, without a branch unless one is an anchor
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

impl Finder {
    pub fn new(window: u64) -> Finder {
        // one entry per two anchors the window holds; zeroed memory is mapped as it is used
        let bits = (63 - ((window >> (anchor_bits() + 1)).max(1 << 16)).leading_zeros()).min(28);
        let mut t: Box<[u64]> = vec![0u64; 1 << bits].into_boxed_slice();
        // safety: the u64s as bytes
        crate::sys::huge_pages(unsafe { std::slice::from_raw_parts_mut(t.as_mut_ptr() as *mut u8, t.len() * 8) });
        // safety: AtomicU64 has the layout of u64
        let t = unsafe { Box::from_raw(Box::into_raw(t) as *mut [AtomicU64]) };
        Finder { t, bits, window, gap: gap(), st: Mutex::new(Sched::default()), cv: Condvar::new() }
    }

    /// Block `k` (blocks counted in stream order) at stream offset `at` with anchors `an`:
    /// the stretch [s, e) it copies from, if any. Every block calls this once.
    pub fn pick(&self, k: u64, at: u64, an: Vec<(u32, u64)>) -> Option<(u64, u64, u32)> {
        let an = std::sync::Arc::new(an);
        {
            let mut st = self.st.lock().unwrap();
            let i = (k - st.base) as usize;
            if st.blocks.len() <= i {
                st.blocks.resize(i + 1, None);
            }
            st.blocks[i] = Some(Blk { at, voted: false, state: 0, an: an.clone() });
            // a block waiting for this one to come may go on
            self.cv.notify_all();
            st = self.insert_ready(st);
            // every block of epochs up to E-2 must be in
            if !self.ready(&st, k, at) {
                drop(st);
                #[cfg(feature = "tune")]
                let t0 = std::time::Instant::now();
                crate::par::waiting(false, || {
                    // meanwhile, put in blocks that may go in (that is what this one waits on)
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
            }
        }
        #[cfg(feature = "tune")]
        let t0 = std::time::Instant::now();
        let r = self.vote(at, &an);
        #[cfg(feature = "tune")]
        tick(2, t0);
        let mut st = self.st.lock().unwrap();
        let i = (k - st.base) as usize;
        if let Some(b) = st.blocks[i].as_mut() {
            b.voted = true;
        }
        drop(self.insert_ready(st));
        r
    }

    /// Whether every block of the epochs up to two before that of `at` is in.
    fn ready(&self, st: &Sched, k: u64, at: u64) -> bool {
        let e = at / self.gap;
        e < 2 || st.base >= k || matches!(st.blocks.front(), Some(Some(b)) if b.at / self.gap + 1 >= e)
    }

    /// The last epoch whose blocks may go in now: every block of the next epoch has voted
    /// (and a block past it has come, so no more will). None: not even the first.
    fn last_open(&self, st: &Sched) -> Option<u64> {
        let mut last = None;
        for b in st.blocks.iter() {
            match b {
                Some(b) if b.voted => last = Some(b.at / self.gap),
                Some(b) => return (b.at / self.gap).checked_sub(2),
                None => break,
            }
        }
        last.and_then(|e: u64| e.checked_sub(2))
    }

    /// Puts in the blocks that may go in: every block less than `gap` after it has voted
    /// (and one past that has come). Any thread, several at once.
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
            let mut moved = false;
            while matches!(st.blocks.front(), Some(Some(b)) if b.state == 2) {
                st.blocks.pop_front();
                st.base += 1;
                moved = true;
            }
            if moved {
                self.cv.notify_all();
            }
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

    fn vote(&self, at: u64, an: &[(u32, u64)]) -> Option<(u64, u64, u32)> {
        let (lo, hi) = (at.saturating_sub(self.window), (at / self.gap).saturating_sub(1) * self.gap);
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
                votes.push(src >> 20);
            }
        }
        votes.sort_unstable();
        // the run of REF bytes (from a 1 MB piece) with the most votes; ties: the newest
        let w = REF >> 20;
        let (mut best, mut best_n) = (0u64, 0u32);
        let mut j = 0;
        for i in 0..votes.len() {
            if i > 0 && votes[i] == votes[i - 1] {
                continue;
            }
            while votes[j] < votes[i] {
                j += 1;
            }
            let end = votes[j..].partition_point(|&v| v < votes[i] + w);
            let n = end as u32;
            if n >= best_n {
                (best, best_n) = (votes[i], n);
            }
        }
        if best_n < MIN_VOTES.max(an.len() as u32 / 64)  {
            return None;
        }
        let s = (best << 20).max(lo);
        let e = (s + REF).min(hi);
        (e > s + (64 << 10)).then_some((s, e, best_n))
    }

    fn insert(&self, at: u64, an: &[(u32, u64)]) {
        for (j, &(i, k)) in an.iter().enumerate() {
            if let Some(&(_, n)) = an.get(j + 16) {
                self.prefetch(n);
            }
            let (e, tag) = self.slot(k);
            // (position, tag): the newest position wins, whatever the order blocks go in
            e.fetch_max(((at + i as u64) & ((1 << 40) - 1)) << 24 | tag, Relaxed);
        }
    }
}
