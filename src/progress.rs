//! Optional progress bar on stderr (the -p option).
//!
//! Counts finished blocks: their raw bytes and their packed bytes, so the line shows the
//! compression ratio so far.
//!
//! The time left comes from the work left, not the bytes left: a byte that packs badly
//! takes several times as long as one that packs well (to compress, and to read or write
//! where the file system compresses too). When extracting, both the bytes left to decode
//! and the packed bytes left to read are known. When archiving, a few hundred small
//! samples of the files still to come tell how well they pack (see `Job::samples`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

static ON: AtomicBool = AtomicBool::new(false);
static TOTAL: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
static PACKED: AtomicU64 = AtomicU64::new(0);
/// File bytes read so far (archiving a folder).
static READ: AtomicU64 = AtomicU64::new(0);

/// A block of `raw` bytes is finished; it takes `packed` bytes in the archive.
pub fn block(raw: u64, packed: u64) {
    if ON.load(Ordering::Relaxed) {
        DONE.fetch_add(raw, Ordering::Relaxed);
        PACKED.fetch_add(packed, Ordering::Relaxed);
    }
}

/// `n` more file bytes are read (they are packed later).
pub fn read(n: u64) {
    READ.fetch_add(n, Ordering::Relaxed);
}

/// What the work consists of, for the time left.
pub enum Job {
    /// extracting or testing an archive of this many bytes
    Unpack(u64),
    /// archiving: the samples to take, in this order
    Pack(Vec<Sample>),
}

/// A piece of a file to try packing.
pub struct Sample {
    /// which of the evenly spaced pieces of the input this one stands for
    k: usize,
    path: PathBuf,
    off: u64,
    /// an earlier file has the same size: likely a copy, which is read but not packed
    copy: bool,
}

/// Most samples, input bytes each stands for at least, and a sample's length.
const SAMPLES: u64 = 256;
const PER_SAMPLE: u64 = 16 << 20;
const SAMPLE: usize = 32 << 10;
/// When sampling starts (short runs do without), and when a time left is first shown.
const SAMPLE_AFTER: Duration = Duration::from_millis(500);
const SHOW_AFTER: Duration = Duration::from_millis(1000);
/// Sampling ends if the first few samples take this long on average: a disk that seeks
/// slowly has better things to do.
const SLOW: Duration = Duration::from_millis(6);

/// Work of a raw byte in percent of that of a packed byte: archiving, extracting.
const RAW_PACK: u64 = 15;
const RAW_UNPACK: u64 = 30;
/// Of a likely copy's packed size, the percentage that counts.
const COPY: u64 = 30;

impl Job {
    /// Archiving `files` (path, size; none: without a bar), in the order they are packed. Coarse samples over the
    /// whole input come first, then those between them.
    pub fn samples(files: &[(&Path, u64)], total: u64) -> Job {
        let n = if files.is_empty() { 0 } else { (total / PER_SAMPLE).min(SAMPLES) };
        if n == 0 {
            return Job::Pack(Vec::new());
        }
        let mut v: Vec<Sample> = Vec::new();
        // each sampled file's size and number; then the first file of each such size
        let mut at: Vec<(u64, usize)> = Vec::new();
        // the middle of the k-th piece
        let mid = |k: usize| ((2 * k as u64 + 1) as u128 * total as u128 / (2 * n) as u128) as u64;
        let mut pos = 0u64;
        for (i, &(p, size)) in files.iter().enumerate() {
            while v.len() < n as usize && mid(v.len()) < pos + size {
                v.push(Sample { k: v.len(), path: p.to_path_buf(), off: mid(v.len()) - pos, copy: false });
                at.push((size, i));
            }
            pos += size;
        }
        let mut first = at.clone();
        first.sort_unstable();
        first.dedup_by_key(|x| x.0);
        for (i, (_, size)) in files.iter().enumerate() {
            if let Ok(j) = first.binary_search_by_key(size, |x| x.0) {
                first[j].1 = i.min(first[j].1);
            }
        }
        for (s, (size, i)) in v.iter_mut().zip(at) {
            s.copy = first.binary_search_by_key(&size, |x| x.0).is_ok_and(|j| first[j].1 < i);
        }
        let mut order: Vec<(u64, usize)> = v.iter().map(|s| (31 - (s.k as u32 + 1).trailing_zeros() as u64, s.k)).collect();
        order.sort_unstable();
        let mut v: Vec<Option<Sample>> = v.into_iter().map(Some).collect();
        Job::Pack(order.iter().filter_map(|o| v[o.1].take()).collect())
    }
}

/// The work of the whole job and the part of it that is done.
struct Work {
    job: Job,
    /// archiving: packed size in 1/1000 of each piece of the input sampled so far
    milli: Vec<Option<u32>>,
    next: usize,
    spent: Duration,
    /// decayed sums of work and time (us): the speed, mostly of the last two thirds
    speed: (f64, f64),
    /// bytes read and done, and the time, at each look while samples still come in (then
    /// only the last): a new sample changes what the bytes so far were worth
    seen: Vec<(u64, u64, f64)>,
}

impl Work {
    fn new(job: Job) -> Work {
        let n = if let Job::Pack(v) = &job { v.len() } else { 0 };
        Work { job, milli: vec![None; n], next: 0, spent: Duration::ZERO, speed: (0.0, 0.0), seen: vec![(0, 0, 0.0)] }
    }

    /// Takes samples for up to `max` time.
    fn sample(&mut self, max: Duration) {
        let Job::Pack(v) = &mut self.job else { return };
        let t0 = Instant::now();
        let mut buf = [0u8; SAMPLE];
        while self.next < v.len() && t0.elapsed() < max {
            let s = &v[self.next];
            let t = Instant::now();
            let got = std::fs::File::open(&s.path).and_then(|mut f| {
                use std::io::{Read, Seek};
                f.seek(std::io::SeekFrom::Start(s.off))?;
                f.read(&mut buf)
            });
            self.spent += t.elapsed();
            self.next += 1;
            if let Ok(n @ 1..) = got {
                let z = crate::lz::compress(&buf[..n]).len().min(n);
                let m = z as u64 * 1000 / n as u64;
                self.milli[s.k] = Some(if s.copy { m * COPY / 100 } else { m } as u32);
            }
            if self.next >= 4 && self.spent > SLOW * self.next as u32 {
                self.next = v.len();
            }
        }
    }

    /// The work in the first `read` bytes read and `done` bytes packed (extracting: in
    /// `read` packed bytes read and `done` bytes decoded).
    fn of(&self, read: u64, done: u64, total: u64) -> f64 {
        match self.job {
            Job::Unpack(_) => done as f64 * RAW_UNPACK as f64 / 100.0 + read as f64,
            // bytes read and not packed yet are done for the most part: the disk is what
            // archiving waits for, or the two go at one pace
            Job::Pack(_) => (self.upto(read, total) * 3.0 + self.upto(done, total)) / 4.0,
        }
    }

    /// Archiving: the work of the input's first `q` bytes. A piece without a sample counts
    /// as the nearest one before it that has one (else the first one with one).
    fn upto(&self, q: u64, total: u64) -> f64 {
        let n = self.milli.len().max(1) as f64;
        let at = q as f64 * n / total.max(1) as f64;
        let mut last = self.milli.iter().flatten().next().copied().unwrap_or(0);
        let mut sum = 0.0;
        for k in 0..self.milli.len() {
            last = self.milli[k].unwrap_or(last);
            sum += last as f64 / 1000.0 * (at - k as f64).clamp(0.0, 1.0);
        }
        (sum + at * RAW_PACK as f64 / 100.0) * total as f64 / n
    }

    /// Microseconds left, `us` after the start.
    fn left(&mut self, us: u64) -> Option<u64> {
        let total = TOTAL.load(Ordering::Relaxed);
        let done = DONE.load(Ordering::Relaxed).min(total);
        let (read, all) = match self.job {
            Job::Unpack(size) => (PACKED.load(Ordering::Relaxed).min(size), size),
            Job::Pack(_) => (READ.load(Ordering::Relaxed).clamp(done, total), total),
        };
        self.seen.push((read, done, us as f64));
        for w in self.seen.windows(2) {
            let dt = w[1].2 - w[0].2;
            let keep = 1.0 / (1.0 + dt / (2.0 * w[1].2).max(1e6));
            let dw = self.of(w[1].0, w[1].1, total) - self.of(w[0].0, w[0].1, total);
            self.speed = (self.speed.0 * keep + dw, self.speed.1 * keep + dt);
        }
        let (work, time) = self.speed;
        if matches!(&self.job, Job::Pack(v) if self.next < v.len()) {
            self.speed = (0.0, 0.0);
        } else {
            self.seen.drain(..self.seen.len() - 1);
        }
        let left = self.of(all, total, total) - self.of(read, done, total);
        (work > 0.0 && us >= SHOW_AFTER.as_micros() as u64).then(|| (left.max(0.0) * time / work) as u64)
    }
}

pub struct Bar {
    stop: std::sync::Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Starts drawing a bar for `total` bytes, labelled `what`; it is erased when dropped.
pub fn start(what: &str, total: u64, job: Job, enabled: bool) -> Bar {
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    if !enabled {
        return Bar { stop, thread: None };
    }
    TOTAL.store(total.max(1), Ordering::Relaxed);
    DONE.store(0, Ordering::Relaxed);
    PACKED.store(0, Ordering::Relaxed);
    READ.store(0, Ordering::Relaxed);
    ON.store(true, Ordering::Relaxed);
    let what = what.to_string();
    let s2 = stop.clone();
    let thread = crate::par::spawn("nz-progress", move || {
        let t0 = Instant::now();
        let mut shown = 0;
        let mut work = Work::new(job);
        while !s2.load(Ordering::Relaxed) {
            shown = draw(&what, t0, &mut work, shown);
            if t0.elapsed() >= SAMPLE_AFTER {
                work.sample(Duration::from_millis(100));
            }
            for _ in 0..5 {
                if s2.load(Ordering::Relaxed) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        eprint!("\r{:shown$}\r", "");
        let _ = std::io::stderr().flush();
    })
    .ok();
    Bar { stop, thread }
}

/// Draws the line over the previous one (`shown` characters long); returns its length.
fn draw(what: &str, t0: Instant, work: &mut Work, shown: usize) -> usize {
    let total = TOTAL.load(Ordering::Relaxed);
    let done = DONE.load(Ordering::Relaxed).min(total);
    let packed = PACKED.load(Ordering::Relaxed);
    let fixed = crate::sys::fixed;
    let (done_, total_) = (done as u128, total.max(1) as u128);
    let us = t0.elapsed().as_micros().max(1000);
    let eta = match work.left(us as u64) {
        Some(left) => {
            let s = left.div_ceil(1_000_000);
            format!("ETA {}:{:02}", s / 60, s % 60)
        }
        None => "ETA --:--".into(),
    };
    // packed size as a share of the raw size, like 7-Zip's "compression ratio"
    let ratio = if done > 0 { format!("{}%", fixed(packed as u128 * 100, done_, 1)) } else { "--".into() };
    let pct = format!("{:>5}%", fixed(done_ * 100, total_, 1));
    let mb = format!("{}/{} MB", fixed(done_, 1_000_000, 0), fixed(total_, 1_000_000, 0));
    let ratio = format!("ratio {ratio}");
    let speed = format!("{} MB/s", fixed(done_, us, 0));
    // a wrapped line would scroll, so on a narrow terminal the bar goes first, then the
    // speed, then the sizes; the percentage, ratio and ETA stay
    let width = crate::sys::term_width().unwrap_or(80).saturating_sub(1);
    let fits = [vec![&pct, &mb, &ratio, &speed, &eta], vec![&pct, &mb, &ratio, &eta], vec![&pct, &ratio, &eta]];
    let tail = fits.iter().map(|f| format!(" {}", f.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("  "))).find(|t| what.len() + t.len() <= width).unwrap_or_else(|| format!(" {pct}  {ratio}"));
    // the bar takes what is left of the line, up to 30 columns
    let room = width.saturating_sub(what.len() + 3 + tail.len()).min(30);
    let mut line = if room >= 8 {
        let fill = ((done_ * room as u128 / total_) as usize).min(room);
        format!("{what} [{}{}]{tail}", "#".repeat(fill), ".".repeat(room - fill))
    } else {
        format!("{what}{tail}")
    };
    line.truncate(width);
    let pad = shown.saturating_sub(line.len());
    eprint!("\r{line}{:pad$}", "");
    let _ = std::io::stderr().flush();
    line.len()
}

impl Drop for Bar {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        ON.store(false, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_spread_and_copies() {
        let m = 1u64 << 20;
        let files: Vec<(PathBuf, u64)> = [(300, "a"), (100, "b"), (0, "c"), (100, "d"), (524, "e")].iter().map(|&(s, n)| (PathBuf::from(n), s * m)).collect();
        let total = 1024 * m;
        let Job::Pack(mut v) = Job::samples(&files.iter().map(|(p, s)| (p.as_path(), *s)).collect::<Vec<_>>(), total) else { panic!() };
        assert_eq!(v.len(), 64);
        assert_eq!(v[0].k, 63);
        assert_eq!(v[1].k, 31);
        v.sort_by_key(|s| s.k);
        for (k, s) in v.iter().enumerate() {
            let size = files.iter().find(|f| f.0 == s.path).unwrap().1;
            assert!(s.k == k && s.off < size);
            assert_eq!(s.copy, s.path == Path::new("d"));
        }
        // off without the bar (no files given), and for small inputs
        assert!(matches!(Job::samples(&[], total), Job::Pack(v) if v.is_empty()));
        assert!(matches!(Job::samples(&[(Path::new("a"), 8 * m)], 8 * m), Job::Pack(v) if v.is_empty()));
    }

    /// Work counts by how well it packs, with gaps between samples filled from before.
    #[test]
    fn work_follows_samples() {
        let mut w = Work::new(Job::Pack((0..4).map(|k| Sample { k, path: PathBuf::new(), off: 0, copy: false }).collect()));
        assert!((w.upto(50, 100) * 2.0 - w.upto(100, 100)).abs() < 1e-9);
        w.milli = vec![Some(850), None, Some(50), None];
        assert!((w.upto(50, 100) - 50.0).abs() < 1e-9);
        assert!((w.upto(100, 100) - 60.0).abs() < 1e-9);
    }
}
