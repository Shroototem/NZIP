//! Optional progress bar on stderr (the -p option).
//!
//! Counts finished blocks: their raw bytes and their packed bytes, so the line shows the
//! compression ratio so far.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

static ON: AtomicBool = AtomicBool::new(false);
static TOTAL: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
static PACKED: AtomicU64 = AtomicU64::new(0);

/// A block of `raw` bytes is finished; it takes `packed` bytes in the archive.
pub fn block(raw: u64, packed: u64) {
    if ON.load(Ordering::Relaxed) {
        DONE.fetch_add(raw, Ordering::Relaxed);
        PACKED.fetch_add(packed, Ordering::Relaxed);
    }
}

pub struct Bar {
    stop: std::sync::Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Starts drawing a bar for `total` bytes, labelled `what`; it is erased when dropped.
pub fn start(what: &str, total: u64, enabled: bool) -> Bar {
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    if !enabled {
        return Bar { stop, thread: None };
    }
    TOTAL.store(total.max(1), Ordering::Relaxed);
    DONE.store(0, Ordering::Relaxed);
    PACKED.store(0, Ordering::Relaxed);
    ON.store(true, Ordering::Relaxed);
    let what = what.to_string();
    let s2 = stop.clone();
    let thread = crate::par::spawn("nz-progress", move || {
        let t0 = Instant::now();
        let mut shown = 0;
        while !s2.load(Ordering::Relaxed) {
            shown = draw(&what, t0, shown);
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
fn draw(what: &str, t0: Instant, shown: usize) -> usize {
    let total = TOTAL.load(Ordering::Relaxed);
    let done = DONE.load(Ordering::Relaxed).min(total);
    let packed = PACKED.load(Ordering::Relaxed);
    let fixed = crate::sys::fixed;
    let (done_, total_) = (done as u128, total.max(1) as u128);
    let us = t0.elapsed().as_micros().max(1000);
    let eta = if done > 0 {
        let s = (fixed((total_ - done_) * us, done_ * 1_000_000, 0)).parse::<u64>().unwrap_or(0);
        format!("ETA {}:{:02}", s / 60, s % 60)
    } else {
        "ETA --:--".into()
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
