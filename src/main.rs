//! nzip: universal lossless compressor.

mod archive;
mod codec;
mod container;
mod dedup;
mod disk;
// GPU kernels: not used by the compressor yet, built in dev (tune) builds only
#[cfg(feature = "tune")]
mod gpu;
mod lz;
mod outfile;
mod par;
mod pool;
#[cfg(feature = "tune")]
mod prof;
mod progress;
#[cfg(feature = "tune")]
mod sais;
mod sys;
#[cfg(feature = "tune")]
mod zlib;

use container::{FLAG_DIR, Options};
use std::fs::File;
use std::io::{self, BufWriter};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "\
nzip 1.0 - fast lossless compressor

USAGE:
  nzip -c [options] <file|folder> [-o out.nz]   compress (default output: <input>.nz)
  nzip -d [options] <archive.nz>  [-o out]       decompress
  nzip -t [options] <archive.nz>                 test archive integrity
  nzip --info                                    show detected hardware

OPTIONS:
  --cpu PCT     share of logical CPUs to use, 1-100 (default 99, so the desktop
                keeps a core)
  -T N          exact number of threads (overrides --cpu)
  -p            show a progress bar
  -b SIZE       block size, e.g. 8M (default 4M)
  --priority P  low (default), idle or normal: how much nzip yields the CPU and
                disk to other programs; low keeps the desktop responsive and costs
                nothing on an idle machine
  --ram PCT     share of free RAM to use, 1-100 (default 99); fewer blocks run at once
                when it is low
  -m SIZE       exact memory budget, e.g. 4G (overrides --ram)
  --disk PCT    share of the output disk's time to use, 1-100 (default 99); nzip
                pauses its writes while the disk is busier, so other programs'
                disk access gets through, for at most (100 - PCT)% of the time
  -f            overwrite existing output
  -v            verbose
";

struct Args {
    cmd: String,
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    threads: usize,
    progress: bool,
    block: Option<usize>,
    force: bool,
    verbose: bool,
    priority: sys::Priority,
}

fn parse_size(s: &str) -> Option<usize> {
    let (num, mul) = match s.chars().last()? {
        'k' | 'K' => (&s[..s.len() - 1], 1usize << 10),
        'm' | 'M' => (&s[..s.len() - 1], 1 << 20),
        'g' | 'G' => (&s[..s.len() - 1], 1 << 30),
        _ => (s, 1),
    };
    num.parse::<usize>().ok().map(|n| n * mul)
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        cmd: String::new(),
        input: None,
        output: None,
        threads: 0,
        progress: false,
        block: None,
        force: false,
        verbose: false,
        priority: sys::Priority::Low,
    };
    let mut cpu_pct = 99usize;
    let set_cmd = |a: &mut Args, c: &str| -> Result<(), String> {
        if !a.cmd.is_empty() && a.cmd != c {
            return Err(format!("choose one of -c, -d, -t, --info\n\n{USAGE}"));
        }
        a.cmd = c.to_string();
        Ok(())
    };
    while let Some(x) = it.next() {
        match x.as_str() {
            "-c" | "--compress" => set_cmd(&mut a, "c")?,
            "-d" | "--decompress" => set_cmd(&mut a, "d")?,
            "-t" | "--test" => set_cmd(&mut a, "t")?,
            #[cfg(feature = "tune")]
            "--bench" => set_cmd(&mut a, "bench")?,
            "--info" => set_cmd(&mut a, "info")?,
            "-h" | "--help" => return Err(USAGE.to_string()),
            "-o" => a.output = Some(it.next().ok_or("-o needs a path")?.into()),
            "--cpu" => {
                let p: usize = it.next().and_then(|v| v.trim_end_matches('%').parse().ok()).filter(|p| (1..=100).contains(p)).ok_or("--cpu needs a percentage 1-100")?;
                cpu_pct = p;
            }
            #[cfg(feature = "tune")]
            "--gpu" => {
                let p: u64 = it.next().and_then(|v| v.trim_end_matches('%').parse().ok()).filter(|p| *p <= 100).ok_or("--gpu needs a percentage 0-100")?;
                gpu::set_share(p);
            }
            "--priority" => {
                a.priority = match it.next().as_deref() {
                    Some("low") => sys::Priority::Low,
                    Some("idle") => sys::Priority::Idle,
                    Some("normal") => sys::Priority::Normal,
                    _ => return Err("--priority needs low, idle or normal".into()),
                }
            }
            "--ram" => {
                let p: u64 = it.next().and_then(|v| v.trim_end_matches('%').parse().ok()).filter(|p| (1..=100).contains(p)).ok_or("--ram needs a percentage 1-100")?;
                sys::set_ram_share(p);
            }
            "--disk" => {
                let p: u32 = it.next().and_then(|v| v.trim_end_matches('%').parse().ok()).filter(|p| (1..=100).contains(p)).ok_or("--disk needs a percentage 1-100")?;
                disk::set_share(p);
            }
            "-p" | "--progress" => a.progress = true,
            "-T" => a.threads = it.next().and_then(|v| v.parse().ok()).filter(|&n| n > 0).ok_or("-T needs a number")?,
            "-b" => a.block = Some(it.next().as_deref().and_then(parse_size).filter(|&n| n > 0).ok_or("-b needs a size")?),
            "-m" => {
                let m = it.next().as_deref().and_then(parse_size).filter(|&n| n > 0).ok_or("-m needs a size")?;
                sys::set_mem_limit(m as u64);
            }
            "-f" => a.force = true,
            "-v" => a.verbose = true,
            // the only mode (kept so older command lines still work)
            "--fast" => {}
            s if s.starts_with('-') => return Err(format!("unknown option {s}\n\n{USAGE}")),
            _ => a.input = Some(x.into()),
        }
    }
    if a.cmd.is_empty() {
        return Err(USAGE.to_string());
    }
    if a.threads == 0 {
        a.threads = (sys::cpus() * cpu_pct / 100).max(1);
    }
    Ok(a)
}

fn mb(b: u64) -> f64 {
    b as f64 / 1e6
}

fn check_len(n: u64, total: u64) -> io::Result<()> {
    if n != total {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("size mismatch: {n} != {total}")));
    }
    Ok(())
}

fn run(a: Args) -> io::Result<()> {
    let opts = Options { threads: a.threads, block_size: a.block, verbose: a.verbose };
    let need_input = || a.input.clone().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing input"));
    match a.cmd.as_str() {
        "c" | "compress" => {
            let input = need_input()?;
            let out_path = match a.output.clone() {
                Some(p) => p,
                None => outfile::archive_name(&input)?,
            };
            let t0 = Instant::now();
            let (guard, file) = outfile::OutFile::create(&out_path, a.force)?;
            disk::watch(guard.temp_path());
            let mut out = BufWriter::with_capacity(1 << 20, disk::Paced::new(file));
            let mut dup_bytes = 0u64;
            let st = if input.is_dir() {
                // never pack the archive being written, wherever -o puts it
                let entries = archive::scan(&input, Some(guard.temp_path()))?;
                // the plan grows round by round beside the compressor: packing starts as
                // soon as the first files are read
                let total: u64 = entries.iter().map(|e| e.size).sum();
                let bar = progress::start("compressing", total, a.progress);
                let plan = archive::Plan::default();
                let (st, (dups, rep)) = std::thread::scope(|sc| {
                    let planner = std::thread::Builder::new().name("nz-plan".into()).spawn_scoped(sc, || archive::plan_folder(entries, opts.threads, &plan));
                    let st = container::compress(&plan, FLAG_DIR, &mut out, &opts);
                    if st.is_err() {
                        plan.stop();
                    }
                    (st, planner.expect("spawn").join().unwrap_or((0, 0)))
                });
                let st = st?;
                drop(bar);
                if opts.verbose {
                    eprintln!("  duplicate files: {dups} bytes; repeated pieces: {rep} bytes (copied, not compressed)");
                }
                dup_bytes = dups + rep;
                st
            } else {
                let f = File::open(&input)?;
                let total = f.metadata()?.len();
                let bar = progress::start("compressing", total, a.progress);
                let st = container::compress(&container::FileSource(f, total), 0, &mut out, &opts)?;
                drop(bar);
                st
            };
            out.into_inner().map_err(|e| e.into_error())?.into_inner().sync_all()?;
            guard.commit()?;
            let dt = t0.elapsed().as_secs_f64();
            // real input size: duplicate files count although they are stored once
            let in_bytes = st.in_bytes + dup_bytes;
            eprintln!(
                "{} -> {}: {} -> {} bytes ({:.3}%, {:.4} bpb) in {:.2}s, {:.2} MB/s [{} blocks (largest {} MB), {} threads]",
                input.display(),
                out_path.display(),
                in_bytes,
                st.out_bytes,
                st.out_bytes as f64 * 100.0 / in_bytes.max(1) as f64,
                st.out_bytes as f64 * 8.0 / in_bytes.max(1) as f64,
                dt,
                mb(in_bytes) / dt,
                st.blocks,
                st.largest.div_ceil(1 << 20),
                opts.threads
            );
        }
        "d" | "decompress" | "t" | "test" => {
            let input = need_input()?;
            let test = a.cmd.starts_with('t');
            let t0 = Instant::now();
            let f = File::open(&input)?;
            let len = f.metadata()?.len();
            let r = container::AtFile(f, len);
            let (h, at) = container::open(&r)?;
            let bar = progress::start(if test { "testing" } else { "decompressing" }, h.total, a.progress);
            // extra: bytes of duplicate files, copied rather than decoded
            let (n, extra) = if test {
                (container::decompress(&r, at, &h, io::sink(), a.threads)?, 0)
            } else {
                let out_path = a.output.clone().unwrap_or_else(|| outfile::unpack_name(&input));
                if h.flags & FLAG_DIR != 0 {
                    let guard = outfile::OutDir::create(&out_path, a.force)?;
                    disk::watch(guard.temp_path());
                    let mut u = archive::Unpacker::new(guard.temp_path(), a.threads);
                    let n = container::decompress(&r, at, &h, &mut u, a.threads)?;
                    let extra = u.finish()?;
                    check_len(n, h.total)?;
                    guard.commit()?;
                    (n, extra)
                } else {
                    let (guard, file) = outfile::OutFile::create(&out_path, a.force)?;
                    disk::watch(guard.temp_path());
                    let mut out = archive::FileSink::new(file);
                    let n = container::decompress(&r, at, &h, &mut out, a.threads)?;
                    out.finish()?;
                    check_len(n, h.total)?;
                    guard.commit()?;
                    (n, 0)
                }
            };
            drop(bar);
            if n != h.total {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("size mismatch: {n} != {}", h.total)));
            }
            let dt = t0.elapsed().as_secs_f64();
            let all = n + extra;
            eprintln!("{}: {} bytes OK in {:.2}s, {:.2} MB/s", input.display(), all, dt, mb(all) / dt);
        }
        #[cfg(feature = "tune")]
        "bench" => {
            let input = need_input()?;
            let data = std::fs::read(&input)?;
            let t0 = Instant::now();
            let mut comp = Vec::new();
            let st = container::compress(&data, 0, io::Cursor::new(&mut comp), &opts)?;
            let tc = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let (h, at) = container::open(&comp)?;
            let mut back = Vec::with_capacity(data.len());
            container::decompress(&comp, at, &h, &mut back, a.threads)?;
            let td = t1.elapsed().as_secs_f64();
            let ok = back == data;
            println!(
                "{}: {} -> {} ({:.4} bpb) | c {:.2}s {:.2} MB/s | d {:.2}s {:.2} MB/s | blocks {} threads {} | {}",
                input.display(),
                data.len(),
                comp.len(),
                comp.len() as f64 * 8.0 / data.len().max(1) as f64,
                tc,
                mb(data.len() as u64) / tc,
                td,
                mb(data.len() as u64) / td,
                st.blocks,
                opts.threads,
                if ok { "OK" } else { "MISMATCH" }
            );
            if !ok {
                std::process::exit(2);
            }
        }
        "info" => {
            println!("logical CPUs : {}", sys::cpus());
            println!("RAM          : {:.1} GB total, {:.1} GB free, budget {:.1} GB", sys::total_ram() as f64 / 1e9, sys::free_ram() as f64 / 1e9, sys::mem_budget() as f64 / 1e9);
            println!("CRC-32       : {}", if codec::has_clmul() { "carry-less multiply (fast)" } else { "table (portable)" });
            #[cfg(feature = "tune")]
            println!("GPU          : {}", gpu::describe());
        }
        _ => {
            eprint!("{USAGE}");
            std::process::exit(1);
        }
    }
    Ok(())
}

fn main() {
    outfile::install_handler();
    sys::no_throttle();
    sys::raise_open_files();
    let a = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    sys::set_priority(a.priority);
    let verbose = a.verbose;
    par::set_threads(a.threads);
    #[cfg(feature = "tune")]
    prof::start();
    let r = run(a);
    #[cfg(feature = "tune")]
    prof::dump();
    if let Err(e) = r {
        eprintln!("nzip: {e}");
        std::process::exit(1);
    }
    if verbose {
        if let Some(p) = sys::peak_rss() {
            eprintln!("peak RAM: {} MB", p >> 20);
        }
    }
}
