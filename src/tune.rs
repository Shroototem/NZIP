//! Fast-mode speed settings measured on this computer. The first fast compression times
//! a few thread counts on generated data (about two seconds), keeps the fastest and saves
//! it in `nzip.cfg` next to the nzip program; `--calibrate` measures again. Only speed is
//! chosen this way: fast-mode archives are the same whatever the thread count.
//! (Some CPUs run fastest with fewer threads than they have, e.g. when cores share
//! caches or the memory bus saturates.)

use crate::container::{self, Mode, Options};
use std::path::PathBuf;
use std::time::Instant;

const FILE: &str = "nzip.cfg";

/// The settings file: next to the program.
fn path() -> Option<PathBuf> {
    Some(std::env::current_exe().ok()?.parent()?.join(FILE))
}

/// Saved fast-mode thread count, if the file is there and was measured with this many
/// logical CPUs (a copy of the program moved to another computer measures again).
fn load(cpus: usize) -> Option<usize> {
    let text = std::fs::read_to_string(path()?).ok()?;
    let get = |k: &str| {
        text.lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .find_map(|l| l.split_once('=').filter(|(a, _)| a.trim() == k).and_then(|(_, v)| v.trim().parse::<usize>().ok()))
    };
    (get("cpus")? == cpus).then_some(())?;
    get("fast_threads").filter(|&t| t >= 1)
}

fn save(cpus: usize, threads: usize) -> std::io::Result<PathBuf> {
    let p = path().ok_or_else(|| std::io::Error::other("cannot find the program's folder"))?;
    let text = format!(
        "# nzip speed settings for this computer, measured by `nzip --calibrate`\n\
         # (delete this file or run `nzip --calibrate` to measure again)\n\
         cpus = {cpus}\n\
         fast_threads = {threads}\n"
    );
    std::fs::write(&p, text)?;
    Ok(p)
}

/// Test data: text-like, record-like and random stretches with repeats near and far, so
/// the coder does the kind of work real files give it.
fn sample(len: usize) -> Vec<u8> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let words: Vec<Vec<u8>> = (0..4096)
        .map(|_| {
            let n = 2 + (rnd() % 9) as usize;
            (0..n).map(|_| b'a' + (rnd() % 26) as u8).collect()
        })
        .collect();
    let mut v = Vec::with_capacity(len + 4096);
    while v.len() < len {
        match rnd() % 8 {
            0..=3 => {
                for _ in 0..200 {
                    // skewed word choice: a few words are common
                    let r = rnd();
                    let w = &words[((r % 4096) * ((r >> 20) % 4096) / 4096) as usize];
                    v.extend_from_slice(w);
                    v.push(if rnd() % 12 == 0 { b'\n' } else { b' ' });
                }
            }
            4..=5 => {
                let base = rnd() as u32;
                for k in 0..256u32 {
                    v.extend_from_slice(&(base.wrapping_add(k * 16)).to_le_bytes());
                    v.extend_from_slice(&((rnd() % 64) as u16).to_le_bytes());
                    v.extend_from_slice(&[1, 0, 0, 0, (k & 7) as u8, 0]);
                }
            }
            6 => {
                // a copy of something earlier
                if v.len() > 1 << 16 {
                    let n = 512 + (rnd() % 8192) as usize;
                    let at = (rnd() as usize) % (v.len() - n);
                    v.extend_from_within(at..at + n);
                }
            }
            _ => v.extend((0..1024).map(|_| rnd() as u8)),
        }
    }
    v.truncate(len);
    v
}

/// Seconds for a fast compression of `data` on `t` threads.
fn time_fast(data: &Vec<u8>, t: usize) -> f64 {
    crate::par::set_threads(t);
    let o = Options { mode: Mode::Fast, threads: t, block_size: None, verbose: false };
    let start = Instant::now();
    let mut sink = Vec::with_capacity(data.len() / 2);
    let _ = container::compress(data, data.len() as u64, 0, &mut sink, &o, &[]);
    start.elapsed().as_secs_f64()
}

/// Times thread counts up to `most` and returns the fastest (a smaller count must be at
/// least 2% faster to win: it then leaves cores to other programs for free).
fn measure(most: usize, report: bool) -> usize {
    let mut cands: Vec<usize> = vec![most, most * 3 / 4, most / 2];
    cands.retain(|&t| t >= 1);
    cands.dedup();
    // two blocks per thread at the most, within a share of free RAM
    let len = (most * 2 * (4 << 20)).min((crate::sys::mem_budget() / 8) as usize).max(16 << 20);
    let data = sample(len);
    time_fast(&data, most); // warm up: page in the code and the buffers
    let mut best = vec![f64::MAX; cands.len()];
    for _ in 0..2 {
        for (k, &t) in cands.iter().enumerate() {
            best[k] = best[k].min(time_fast(&data, t));
        }
    }
    let mut pick = 0;
    for k in 1..cands.len() {
        if best[k] < best[pick] * 0.98 {
            pick = k;
        }
    }
    if report {
        for (k, &t) in cands.iter().enumerate() {
            eprintln!(
                "  {t:>3} threads: {:>6.0} MB/s{}",
                len as f64 / best[k] / 1e6,
                if k == pick { "  <- fastest" } else { "" }
            );
        }
    }
    cands[pick]
}

/// Thread count for a fast compression when the user gave none: the saved one, or (first
/// run) measured now and saved. `most` is the default cap (the --cpu share). Without a
/// writable program folder nothing is measured (it would cost every run).
pub fn fast_threads(most: usize, cpus: usize) -> usize {
    if let Some(t) = load(cpus) {
        return t.min(most);
    }
    let Some(p) = path() else { return most };
    // can the file be written? (checked before spending the time)
    let writable = std::fs::OpenOptions::new().append(true).create(true).open(&p).is_ok();
    if !writable {
        return most;
    }
    eprintln!("nzip: first fast run on this computer: timing thread counts (once, a few seconds)");
    let t = measure(most, false);
    match save(cpus, t) {
        Ok(p) => eprintln!("nzip: fastest: {t} threads, saved in {}", p.display()),
        Err(e) => eprintln!("nzip: fastest: {t} threads (not saved: {e})"),
    }
    crate::par::set_threads(most);
    t
}

/// `--calibrate`: measure again, report, save.
pub fn calibrate(most: usize, cpus: usize) -> std::io::Result<()> {
    eprintln!("nzip: timing fast compression on {cpus} logical CPUs (up to {most} threads)...");
    let t = measure(most, true);
    crate::par::set_threads(most);
    let p = save(cpus, t).map_err(|e| {
        let at = path().map_or_else(|| FILE.into(), |p| p.display().to_string());
        std::io::Error::new(e.kind(), format!("fastest: {t} threads, but {at} cannot be written: {e}"))
    })?;
    eprintln!("nzip: saved fast_threads = {t} in {}", p.display());
    Ok(())
}
