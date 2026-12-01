//! Keeping the disk usable for other programs while nzip writes (the --disk option).
//!
//! Two parts:
//! - Bounded writeback (Linux): every write is handed to the disk right away
//!   (`sync_file_range`), and a writer waits once more than its share of `IN_FLIGHT`
//!   bytes are still on their way. Without it the kernel lets gigabytes of written data
//!   pile up in RAM and then flushes them in one long burst, and every other program's
//!   disk access waits behind that queue (the desktop stutters).
//! - Disk share: a sampler thread reads how busy the output's disk is (the kernel's
//!   per-disk busy time). While it is busier than the share allows over the last
//!   `WINDOW` of samples, writers pause for a tick, so other programs' requests get
//!   through. Pauses come out of a budget of (100 - share)% of the run time: the busy
//!   time also counts nzip's own reads (compressing a folder from the same disk keeps it
//!   busy all the time), so without the budget writers could wait on a disk that never
//!   goes quiet. With it, --disk 99 costs at most 1% of the time.
//!
//! Both are dynamic (nothing measured ahead or stored). Elsewhere than Linux both do nothing.

use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

/// Written bytes allowed on their way to the disk at once, over all writers.
pub const IN_FLIGHT: u64 = 128 << 20;

/// Share of the disk's time nzip may keep it busy, in percent (100 = no limit).
static SHARE: AtomicU32 = AtomicU32::new(99);
/// Set by the sampler for a tick while writers should pause.
static PAUSE: AtomicBool = AtomicBool::new(false);
/// Set once the output is known to be on a real disk (bounded writeback is pointless
/// on a RAM disk and costs a call per write).
static REAL: AtomicBool = AtomicBool::new(false);

/// Sets the --disk share (1-100).
pub fn set_share(pct: u32) {
    SHARE.store(pct.clamp(1, 100), Ordering::Relaxed);
}

/// Waits while the sampler has writers pause (a tick at a time, within the budget; at
/// most about a tick per call, in case the sampler is late to lift the pause).
pub fn admit() {
    let mut n = 0;
    while PAUSE.load(Ordering::Relaxed) && n < 25 {
        std::thread::sleep(Duration::from_millis(1));
        n += 1;
    }
}

/// Starts writing bytes [off, off + len) of `f` to the disk (returns at once).
pub fn start(f: &File, off: u64, len: u64) {
    sync_range(f, off, len, false);
}

/// Waits until bytes [off, off + len) of `f` are on the disk.
pub fn wait(f: &File, off: u64, len: u64) {
    sync_range(f, off, len, true);
}

#[cfg(target_os = "linux")]
fn sync_range(f: &File, off: u64, len: u64, wait: bool) {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn sync_file_range(fd: i32, off: i64, len: i64, flags: u32) -> i32;
    }
    // SYNC_FILE_RANGE_WAIT_BEFORE = 1, WRITE = 2, WAIT_AFTER = 4. Errors are ignored: this
    // only paces the writes, a real write error still shows up where the write is made.
    let flags = if wait { 1 | 2 | 4 } else { 2 };
    unsafe { sync_file_range(f.as_raw_fd(), off as i64, len as i64, flags) };
}

#[cfg(not(target_os = "linux"))]
fn sync_range(_: &File, _: u64, _: u64, _: bool) {}

/// Something that holds an open file a write was made to.
pub trait Handle {
    fn file(&self) -> &File;
}

impl Handle for std::sync::Arc<File> {
    fn file(&self) -> &File {
        self
    }
}

/// Most writes a writer keeps track of (each holds its file open).
const MAX_ENTRIES: usize = 64;

/// Bytes a writer has written and not yet seen on the disk (or let go of), and a signal
/// for the writer when that drops.
type Count = std::sync::Arc<(std::sync::Mutex<u64>, std::sync::Condvar)>;

/// A writer's writes on their way to the disk, at most `cap` bytes. The calls that hand
/// them to the disk are made by a helper thread: on some file systems (btrfs with
/// compression) starting writeback takes as long as the write itself, and the writer
/// should not wait for it. The helper starts when the first write needs it.
pub struct Behind<T: Handle + Send + 'static> {
    cap: u64,
    count: Count,
    tx: Option<std::sync::mpsc::Sender<(T, u64, u64)>>,
    helper: Option<std::thread::JoinHandle<()>>,
}

impl<T: Handle + Send + 'static> Behind<T> {
    /// `cap`: this writer's share of `IN_FLIGHT`.
    pub fn new(cap: u64) -> Behind<T> {
        Behind { cap: cap.max(8 << 20), count: Default::default(), tx: None, helper: None }
    }

    /// Records a write of [off, off + len) to `f` (already made): has it started on its
    /// way, then waits while more than the cap is on its way.
    pub fn wrote(&mut self, f: T, off: u64, len: u64) {
        if len == 0 || !REAL.load(Ordering::Relaxed) {
            return;
        }
        if self.tx.is_none() {
            let (tx, rx) = std::sync::mpsc::channel();
            let (count, cap) = (self.count.clone(), self.cap);
            let h = std::thread::Builder::new().name("nz-flush".into()).spawn(move || flush(rx, cap, count));
            match h {
                Ok(h) => (self.tx, self.helper) = (Some(tx), Some(h)),
                // no thread: start it here
                Err(_) => return start(f.file(), off, len),
            }
        }
        let (m, cv) = &*self.count;
        *m.lock().unwrap() += len;
        if self.tx.as_ref().is_some_and(|tx| tx.send((f, off, len)).is_err()) {
            *m.lock().unwrap() -= len;
            return;
        }
        let mut n = m.lock().unwrap();
        while *n > self.cap {
            n = cv.wait(n).unwrap();
        }
    }

    /// Lets the helper start what is left and end (it lets go of every file).
    pub fn finish(&mut self) {
        self.tx = None;
        if let Some(h) = self.helper.take() {
            let _ = h.join();
        }
    }
}

impl<T: Handle + Send + 'static> Drop for Behind<T> {
    fn drop(&mut self) {
        self.finish();
    }
}

/// The helper: starts each write on its way, and waits for the oldest while more than
/// `cap` bytes are on their way.
fn flush<T: Handle>(rx: std::sync::mpsc::Receiver<(T, u64, u64)>, cap: u64, count: Count) {
    let mut q: std::collections::VecDeque<(T, u64, u64)> = Default::default();
    let mut bytes = 0;
    let done = |l: u64| {
        let (m, cv) = &*count;
        *m.lock().unwrap() -= l;
        cv.notify_one();
    };
    while let Ok((f, off, len)) = rx.recv() {
        start(f.file(), off, len);
        // a write right after the previous one of the same file extends its entry
        match q.back_mut() {
            Some((g, o, l)) if std::ptr::eq(g.file(), f.file()) && *o + *l == off => *l += len,
            _ => q.push_back((f, off, len)),
        }
        bytes += len;
        // many small files: let go of the oldest (already on their way) so their files
        // close; waiting matters only for the bytes
        while q.len() > MAX_ENTRIES {
            let Some((_, _, l)) = q.pop_front() else { break };
            bytes -= l;
            done(l);
        }
        while bytes > cap {
            let Some((g, o, l)) = q.pop_front() else { break };
            wait(g.file(), o, l);
            bytes -= l;
            done(l);
        }
    }
}

/// Looks up the disk that holds `path`: turns on bounded writeback when it is a real
/// disk, and watches it to keep nzip within its --disk share (no sampler for a share of
/// 100). Nothing happens when the disk cannot be found (a RAM disk, or not Linux).
pub fn watch(path: &Path) {
    let Some(stat) = stat_file(path) else { return };
    REAL.store(true, Ordering::Relaxed);
    let pct = SHARE.load(Ordering::Relaxed);
    if pct >= 100 {
        return;
    }
    let _ = std::thread::Builder::new().name("nzip-disk".into()).spawn(move || sample(&stat, pct));
}

/// Samples per decision window, and the time between samples (= one pause).
const WINDOW: usize = 10;
const TICK: Duration = Duration::from_millis(20);
/// Most pause time saved up while the disk was quiet, in ticks (so a busy spell after a
/// quiet one never stops the writers for long).
const BANK: f64 = 2.0;

fn sample(stat: &Path, pct: u32) {
    let mut ring: std::collections::VecDeque<(std::time::Instant, u64)> = Default::default();
    // pause budget in ticks: grows by (100 - pct)% of each tick
    let mut budget = 0.0f64;
    loop {
        let Some(busy) = busy_ms(stat) else {
            PAUSE.store(false, Ordering::Relaxed);
            return;
        };
        let now = std::time::Instant::now();
        ring.push_back((now, busy));
        if ring.len() > WINDOW + 1 {
            ring.pop_front();
        }
        if let (Some(&(t0, b0)), true) = (ring.front(), ring.len() > 1) {
            let span = now.duration_since(t0).as_secs_f64() * 1000.0;
            let used = busy.saturating_sub(b0) as f64;
            budget = (budget + (100 - pct) as f64 / 100.0).min(BANK);
            let over = used * 100.0 > span * pct as f64;
            let pause = over && budget >= 1.0;
            if pause {
                budget -= 1.0;
            }
            PAUSE.store(pause, Ordering::Relaxed);
        }
        std::thread::sleep(TICK);
    }
}

/// Milliseconds the disk has spent busy (field 10 of its stat file).
fn busy_ms(stat: &Path) -> Option<u64> {
    std::fs::read_to_string(stat).ok()?.split_whitespace().nth(9)?.parse().ok()
}

/// The kernel's stat file of the block device that holds `path` (Linux).
#[cfg(target_os = "linux")]
fn stat_file(path: &Path) -> Option<std::path::PathBuf> {
    let path = std::fs::canonicalize(path).ok()?;
    let info = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    // the deepest mount point above `path`; its source device (after " - " fstype source)
    let mut best: Option<(usize, String)> = None;
    for line in info.lines() {
        let (left, right) = line.split_once(" - ")?;
        let mnt = unescape(left.split(' ').nth(4)?);
        let src = right.split(' ').nth(1)?;
        if path.starts_with(&mnt) && best.as_ref().is_none_or(|b| mnt.len() >= b.0) {
            best = Some((mnt.len(), src.to_string()));
        }
    }
    let src = best?.1;
    if !src.starts_with("/dev/") {
        return None;
    }
    // /dev/mapper/x and the like are links to the real node (/dev/dm-0)
    let dev = std::fs::canonicalize(&src).ok()?;
    let p = Path::new("/sys/class/block").join(dev.file_name()?).join("stat");
    busy_ms(&p).map(|_| p)
}

#[cfg(not(target_os = "linux"))]
fn stat_file(_: &Path) -> Option<std::path::PathBuf> {
    None
}

/// Mount points in mountinfo escape spaces and the like as \ooo.
#[cfg(target_os = "linux")]
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 3 < b.len() && b[i + 1..i + 4].iter().all(|c| (b'0'..=b'7').contains(c)) {
            out.push((b[i + 1] - b'0') * 64 + (b[i + 2] - b'0') * 8 + (b[i + 3] - b'0'));
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A sequential writer (the archive) that keeps its writes within bounded writeback and
/// the disk share.
pub struct Paced {
    f: std::sync::Arc<File>,
    pos: u64,
    behind: Behind<std::sync::Arc<File>>,
}

impl Paced {
    pub fn new(f: File) -> Paced {
        Paced { f: std::sync::Arc::new(f), pos: 0, behind: Behind::new(IN_FLIGHT) }
    }

    /// The file back (the caller syncs it).
    pub fn into_inner(mut self) -> File {
        self.behind.finish();
        std::sync::Arc::try_unwrap(self.f).expect("no other holders of the archive file")
    }
}

impl std::io::Write for Paced {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        admit();
        let n = (&*self.f).write(buf)?;
        self.behind.wrote(self.f.clone(), self.pos, n as u64);
        self.pos += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl std::io::Seek for Paced {
    fn seek(&mut self, p: std::io::SeekFrom) -> std::io::Result<u64> {
        self.pos = (&*self.f).seek(p)?;
        Ok(self.pos)
    }
}
