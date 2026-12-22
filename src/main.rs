//! nzip: universal lossless compressor.

mod archive;
mod codec;
mod container;
mod dedup;
mod disk;
mod filter;
#[cfg(any(target_os = "linux", all(windows, target_pointer_width = "64")))]
mod gui;
mod lz;
mod outfile;
mod par;
mod pool;
#[cfg(feature = "tune")]
mod prof;
mod progress;
mod rans;
mod refs;
mod seqc;
mod sys;
mod unity;

use container::{FLAG_DIR, Options};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "\
nzip 1.0 - fast lossless compressor

USAGE:
  nzip <file|folder> [out.nz]             compress it (default output: <input>.nz)
  nzip <archive.nz>                       open a window to look into it and extract
  nzip <archive.nz> <out>                 extract it
  nzip                                    open the window; what is dropped on it or
                                          opened is compressed, or shown if an archive

  Or say what to do:
  nzip a [flags] <file|folder> [out.nz]   archive (default output: <input>.nz)
  nzip x [flags] <archive.nz> [out]       extract (default output: the archive's name
                                          without .nz)
  nzip x [flags] <archive.nz> [out] -i PATH
                                          extract only this file or folder of the archive
                                          (default output: its own name); with several -i,
                                          they go into the folder [out]
  nzip l [flags] <archive.nz>             list what the archive holds (-i PATH: only that)
  nzip t [flags] <archive.nz>             test archive integrity
  nzip info                               show detected hardware

Flags go anywhere after the command, and single-letter flags combine: -pf is -p -f.
The output path can also be given with -o PATH. Paths after -- are never read as flags.

FLAGS:
  -p, --progress  show a progress bar with the compression ratio so far
  -f, --force     overwrite existing output
  -v, --verbose   per-block sizes, peak RAM
  -o PATH         output path
  -i PATH, --include PATH
                  only this file or folder, as `nzip l` shows it (can be repeated)
  -T N            exact number of threads (overrides --cpu)
  --cpu PCT       share of logical CPUs to use, 1-100 (default 99, so the desktop
                  keeps a core)
  --priority P    low (default), idle or normal: how much nzip yields the CPU and
                  disk to other programs; low keeps the desktop responsive and costs
                  nothing on an idle machine
  --ram PCT       share of free RAM to use, 1-100 (default 99); fewer blocks run at
                  once when it is low
  --disk PCT      share of the output disk's time to use, 1-100 (default 99); nzip
                  pauses its writes while the disk is busier, so other programs' disk
                  access gets through, for at most (100 - PCT)% of the time
";

struct Args {
    cmd: String,
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    /// paths in the archive to list or extract (none: all)
    picks: Vec<String>,
    threads: usize,
    /// the folder in the archive that holds all `picks`, which come out without its path
    base: String,
    /// they go right into the existing folder `output`
    into: bool,
    progress: bool,
    force: bool,
    verbose: bool,
    priority: sys::Priority,
}

fn pct<T: std::str::FromStr + PartialOrd + From<u8>>(v: Option<String>, name: &str) -> Result<T, String> {
    v.and_then(|v| v.trim_end_matches('%').parse().ok()).filter(|p| *p >= T::from(1) && *p <= T::from(100)).ok_or_else(|| format!("{name} needs a percentage 1-100"))
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1).peekable();
    let cmd = match it.peek().map(String::as_str) {
        Some(c @ ("a" | "x" | "l" | "t" | "info")) => c.to_string(),
        #[cfg(feature = "tune")]
        Some("bench") => "bench".to_string(),
        None | Some("-h" | "--help" | "help") => return Err(USAGE.to_string()),
        // no command: the input tells (below)
        Some(_) => String::new(),
    };
    let auto = cmd.is_empty();
    if !auto {
        it.next();
    }
    let mut a = Args { cmd, input: None, output: None, picks: Vec::new(), base: String::new(), into: false, threads: 0, progress: false, force: false, verbose: false, priority: sys::Priority::Low };
    let mut cpu_pct = 99usize;
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut flags = true;
    while let Some(x) = it.next() {
        if !flags || x == "-" || !x.starts_with('-') {
            paths.push(x.into());
        } else if x == "--" {
            flags = false;
        } else if let Some(long) = x.strip_prefix("--") {
            // --name VALUE or --name=VALUE
            let (name, inline) = match long.split_once('=') {
                Some((n, v)) => (n, Some(v.to_string())),
                None => (long, None),
            };
            let mut val = || inline.clone().or_else(|| it.next());
            match name {
                "progress" => a.progress = true,
                "force" => a.force = true,
                "verbose" => a.verbose = true,
                // started by the window: it reads what to extract from its input, and stops
                // when that ends
                "window" if !auto => {
                    a.progress = true;
                    let mut list = io::stdin().lock();
                    let mut next = || {
                        let mut v = Vec::new();
                        io::BufRead::read_until(&mut list, 0, &mut v).ok().filter(|_| v.pop() == Some(0))?;
                        String::from_utf8(v).ok()
                    };
                    a.base = next().ok_or("--window is for nzip's own use")?;
                    while let Some(p) = next().filter(|p| !p.is_empty()) {
                        a.picks.push(p);
                    }
                    drop(list);
                    outfile::stop_with_input();
                }
                "into" if !auto => a.into = true,
                "help" => return Err(USAGE.to_string()),
                "output" => a.output = Some(val().ok_or("--output needs a path")?.into()),
                "include" => a.picks.push(archive::pick::clean(&val().ok_or("--include needs a path in the archive")?)),
                "threads" => a.threads = val().and_then(|v| v.parse().ok()).filter(|&n| n > 0).ok_or("--threads needs a number")?,
                "cpu" => cpu_pct = pct(val(), "--cpu")?,
                "ram" => sys::set_ram_share(pct(val(), "--ram")?),
                "disk" => disk::set_share(pct(val(), "--disk")?),
                "priority" => {
                    a.priority = match val().as_deref() {
                        Some("low") => sys::Priority::Low,
                        Some("idle") => sys::Priority::Idle,
                        Some("normal") => sys::Priority::Normal,
                        _ => return Err("--priority needs low, idle or normal".into()),
                    }
                }
                _ => return Err(format!("unknown option {x}")),
            }
        } else {
            // single-letter flags, combined: -pfv; -o, -i and -T take the rest of the group
            // or, when nothing follows them, the next argument
            let group = &x[1..];
            for (i, c) in group.char_indices() {
                match c {
                    'p' => a.progress = true,
                    'f' => a.force = true,
                    'v' => a.verbose = true,
                    'h' => return Err(USAGE.to_string()),
                    'o' | 'i' | 'T' => {
                        let rest = &group[i + 1..];
                        let v = if rest.is_empty() { it.next() } else { Some(rest.to_string()) };
                        if c == 'o' {
                            a.output = Some(v.ok_or("-o needs a path")?.into());
                        } else if c == 'i' {
                            a.picks.push(archive::pick::clean(&v.ok_or("-i needs a path in the archive")?));
                        } else {
                            a.threads = v.and_then(|v| v.parse().ok()).filter(|&n| n > 0).ok_or("-T needs a number")?;
                        }
                        break;
                    }
                    _ => return Err(format!("unknown flag -{c} in {x}")),
                }
            }
        }
    }
    if auto {
        let Some(p) = paths.first() else { return Err("no file or folder given".into()) };
        if !p.exists() {
            return Err(format!("no such file, folder or command: {}", p.display()));
        }
        a.cmd = if container::is_archive(p) { "x" } else { "a" }.to_string();
        // (it may have been dropped on nzip: something should be seen to happen)
        a.progress |= io::IsTerminal::is_terminal(&io::stderr());
    }
    let max_paths = match a.cmd.as_str() {
        "info" => 0,
        "l" | "t" => 1,
        #[cfg(feature = "tune")]
        "bench" => 1,
        _ if a.output.is_some() => 1,
        _ => 2,
    };
    if paths.len() > max_paths {
        let extra = paths[max_paths..].iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(" ");
        return Err(format!("unexpected argument {extra}"));
    }
    if !a.picks.is_empty() && !matches!(a.cmd.as_str(), "x" | "l") {
        return Err("-i only goes with x and l".into());
    }
    let mut paths = paths.into_iter();
    a.input = paths.next();
    if let Some(o) = paths.next() {
        a.output = Some(o);
    }
    if a.input.is_none() && a.cmd != "info" {
        return Err(match a.cmd.as_str() {
            "a" => "no file or folder to archive given",
            _ => "no archive given",
        }
        .into());
    }
    if a.threads == 0 {
        a.threads = (sys::cpus() * cpu_pct / 100).max(1);
    }
    Ok(a)
}

fn check_len(n: u64, total: u64) -> io::Result<()> {
    if n != total {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("size mismatch: {n} != {total}")));
    }
    Ok(())
}

fn mode_warning() {
    let fails = sys::MODE_FAILS.load(std::sync::atomic::Ordering::Relaxed);
    if fails > 0 {
        eprintln!("nzip: warning: the permissions of {fails} files or folders could not be set");
    }
}

/// For an archive of one file, which has no names inside.
fn no_picks(picks: &[String]) -> io::Result<()> {
    if picks.is_empty() { Ok(()) } else { Err(io::Error::new(io::ErrorKind::InvalidInput, "the archive holds a single file: extract it without -i")) }
}

fn run(a: Args) -> io::Result<()> {
    let opts = Options { threads: a.threads, verbose: a.verbose };
        match a.cmd.as_str() {
        "a" => {
            let input = a.input.clone().unwrap_or_default();
            let out_path = match a.output.clone() {
                Some(p) => p,
                None => outfile::archive_name(&input)?,
            };
            let t0 = Instant::now();
            let (guard, file) = outfile::OutFile::create(&out_path, a.force)?;
            disk::watch(guard.temp_path());
            let mut out = BufWriter::with_capacity(1 << 20, disk::Paced::new(file));
            let mut dup_bytes = 0u64;
            let mut grown = 0u64;
            let st = if input.is_dir() {
                // never pack the archive being written, wherever -o puts it
                let entries = archive::scan(&input, Some(guard.temp_path()))?;
                // the plan grows round by round beside the compressor: packing starts as
                // soon as the first files are read
                let total: u64 = entries.iter().map(|e| e.size).sum();
                let files: Vec<_> = entries.iter().filter(|_| a.progress).map(|e| (e.path.as_path(), e.size)).collect();
                let job = progress::Job::samples(&files, total);
                drop(files);
                let bar = progress::start("archiving", total, job, a.progress);
                let plan = archive::Plan::default();
                let mode = sys::mode(&std::fs::metadata(&input)?);
                let (st, (dups, rep, more)) = std::thread::scope(|sc| {
                    let planner = crate::par::spawn_in(sc, "nz-plan", || archive::plan_folder(entries, opts.threads, &plan));
                    let st = container::compress(&plan, FLAG_DIR, mode, &mut out, &opts);
                    if st.is_err() {
                        plan.stop();
                    }
                    (st, planner.join().unwrap_or((0, 0, 0)))
                });
                let st = st?;
                drop(bar);
                if opts.verbose {
                    eprintln!("  duplicate files: {dups} bytes; repeated pieces: {rep} bytes (copied, not compressed)");
                    if more > 0 {
                        eprintln!("  unpacked bundles: {more} bytes more in the stream");
                    }
                }
                dup_bytes = dups + rep;
                grown = more;
                st
            } else {
                let f = File::open(&input)?;
                let m = f.metadata()?;
                let total = m.len();
                let job = progress::Job::samples(&[(input.as_path(), total)][..a.progress as usize], total);
                let bar = progress::start("archiving", total, job, a.progress);
                let st = container::compress(&container::FileSource(f, total), 0, sys::mode(&m), &mut out, &opts)?;
                drop(bar);
                st
            };
            out.into_inner().map_err(|e| e.into_error())?.into_inner().sync_all()?;
            guard.commit()?;
            let us = t0.elapsed().as_micros();
            // real input size: duplicate files count although they are stored once
            let in_bytes = st.in_bytes + dup_bytes - grown;
            let (i, o) = (in_bytes as u128, st.out_bytes as u128);
            eprintln!(
                "{} -> {}: {} -> {} bytes ({}%, {} bpb) in {}s, {} MB/s [{} blocks (largest {} MB), {} threads]",
                input.display(),
                out_path.display(),
                in_bytes,
                st.out_bytes,
                sys::fixed(o * 100, i, 3),
                sys::fixed(o * 8, i, 4),
                sys::fixed(us, 1_000_000, 2),
                sys::fixed(i, us, 2),
                st.blocks,
                st.largest.div_ceil(1 << 20),
                opts.threads
            );
        }
        "l" => {
            let input = a.input.clone().unwrap_or_default();
            let f = File::open(&input)?;
            let r = container::AtFile(f, std::fs::metadata(&input)?.len());
            let (h, at) = container::open(&r)?;
            let mut out = BufWriter::with_capacity(1 << 16, io::stdout().lock());
            let sum = if h.flags & FLAG_DIR != 0 {
                archive::pick::Index::read(&r, at, &h)?.list(&a.picks, &mut out)
            } else {
                no_picks(&a.picks)?;
                writeln!(out, "{:>15}  {}", h.total, outfile::unpack_name(&input).file_name().unwrap_or_default().to_string_lossy()).map(|_| (1, 0, h.total))
            };
            match sum.and_then(|s| out.flush().map(|_| s)) {
                Ok((files, dirs, bytes)) => eprintln!("{}: {files} files, {dirs} folders, {bytes} bytes (archive: {} bytes)", input.display(), r.1),
                // the reader (`| head`) has seen enough
                Err(e) if e.kind() == io::ErrorKind::BrokenPipe => {}
                Err(e) => return Err(e),
            }
        }
        "x" if !a.picks.is_empty() => {
            let input = a.input.clone().unwrap_or_default();
            let t0 = Instant::now();
            let f = File::open(&input)?;
            let r = container::AtFile(f, std::fs::metadata(&input)?.len());
            let (h, at) = container::open(&r)?;
            if h.flags & FLAG_DIR == 0 {
                no_picks(&a.picks)?;
            }
            let ix = archive::pick::Index::read(&r, at, &h)?;
            let (out, bytes) = archive::pick::extract(&r, &input, &h, &ix, &a.picks, &a.base, a.into, a.output.clone(), a.force, a.threads, a.progress)?;
            mode_warning();
            let us = t0.elapsed().as_micros();
            eprintln!("{} -> {}: {bytes} bytes OK in {}s, {} MB/s", input.display(), out.display(), sys::fixed(us, 1_000_000, 2), sys::fixed(bytes as u128, us, 2));
        }
        "x" | "t" => {
            let input = a.input.clone().unwrap_or_default();
            let test = a.cmd == "t";
            let t0 = Instant::now();
            let f = File::open(&input)?;
            let len = f.metadata()?.len();
            let r = container::AtFile(f, len);
            let (h, at) = container::open(&r)?;
            let bar = progress::start(if test { "testing" } else { "extracting" }, h.total, progress::Job::Unpack(len), a.progress);
            // extra: bytes of duplicate files, copied rather than decoded
            let (n, extra) = if test {
                (container::decompress(&r, at, &h, &mut io::sink(), a.threads)?, 0)
            } else {
                let out_path = a.output.clone().unwrap_or_else(|| outfile::unpack_name(&input));
                if h.flags & FLAG_DIR != 0 {
                    let guard = outfile::OutDir::create(&out_path, a.force, false)?;
                    disk::watch(guard.temp_path());
                    if h.mode.is_some() {
                        // nobody else sees the files before their permissions are set
                        sys::set_mode(guard.temp_path(), 0o700);
                    }
                    let mut u = archive::Unpacker::new(guard.temp_path(), a.threads, h.mode.is_some());
                    let n = container::decompress(&r, at, &h, &mut u, a.threads)?;
                    let (copied, grown, late) = u.finish()?;
                    check_len(n, h.total)?;
                    guard.commit()?;
                    archive::set_modes(&out_path, late, h.mode);
                    // output bytes: copied files and pieces count, bundles count packed
                    (n, copied as i64 - grown as i64)
                } else {
                    let (guard, file) = outfile::OutFile::create_as(&out_path, a.force, h.mode)?;
                    disk::watch(guard.temp_path());
                    let mut out = archive::FileSink::new(file);
                    let n = container::decompress(&r, at, &h, &mut out, a.threads)?;
                    out.finish()?;
                    check_len(n, h.total)?;
                    guard.commit()?;
                    if let Some(m) = h.mode {
                        sys::set_mode(&out_path, m);
                    }
                    (n, 0)
                }
            };
            drop(bar);
            mode_warning();
            if n != h.total {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("size mismatch: {n} != {}", h.total)));
            }
            let us = t0.elapsed().as_micros();
            let all = (n as i64 + extra) as u64;
            eprintln!("{}: {} bytes OK in {}s, {} MB/s", input.display(), all, sys::fixed(us, 1_000_000, 2), sys::fixed(all as u128, us, 2));
        }
        #[cfg(feature = "tune")]
        "bench" => {
            let input = a.input.clone().unwrap_or_default();
            let data = std::fs::read(&input)?;
            let t0 = Instant::now();
            let mut comp = Vec::new();
            let st = container::compress(&data, 0, None, io::Cursor::new(&mut comp), &opts)?;
            let tc = t0.elapsed().as_micros();
            let t1 = Instant::now();
            let (h, at) = container::open(&comp)?;
            let mut back = Vec::with_capacity(data.len());
            container::decompress(&comp, at, &h, &mut back, a.threads)?;
            let td = t1.elapsed().as_micros();
            let ok = back == data;
            println!(
                "{}: {} -> {} ({} bpb) | c {}s {} MB/s | d {}s {} MB/s | blocks {} threads {} | {}",
                input.display(),
                data.len(),
                comp.len(),
                sys::fixed(comp.len() as u128 * 8, data.len() as u128, 4),
                sys::fixed(tc, 1_000_000, 2),
                sys::fixed(data.len() as u128, tc, 2),
                sys::fixed(td, 1_000_000, 2),
                sys::fixed(data.len() as u128, td, 2),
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
            let gb = |b: u64| sys::fixed(b as u128, 1_000_000_000, 1);
            println!("RAM          : {} GB total, {} GB free, budget {} GB", gb(sys::total_ram()), gb(sys::free_ram()), gb(sys::mem_budget()));
            println!("CRC-32       : {}", if codec::has_clmul() { "carry-less multiply (fast)" } else { "table (portable)" });
        }
        _ => {
            eprint!("{USAGE}");
            std::process::exit(1);
        }
    }
    Ok(())
}

/// Archiving with its buffers in huge pages: glibc's malloc only puts its memory in 2 MB
/// pages when asked as the program starts (the glibc.malloc.hugetlb tunable, read from the
/// environment), so archiving starts nzip once more with it set. Far fewer page faults, and
/// the memory goes back in 2 MB pieces at exit (that alone took 15-20 ms). Not for
/// extracting or testing (their reused buffers ran 4% slower in huge pages), and left alone
/// if the tunable is set already.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn huge_malloc() {
    use std::ffi::{CString, c_char};
    use std::os::unix::ffi::OsStringExt;
    const T: &str = "glibc.malloc.hugetlb";
    let mut v = std::env::var_os("GLIBC_TUNABLES").unwrap_or_default();
    if v.to_string_lossy().contains(T) {
        return;
    }
    if !v.is_empty() {
        v.push(":");
    }
    v.push(format!("{T}=1"));
    let Ok(args) = std::env::args_os().map(|a| CString::new(a.into_vec())).collect::<Result<Vec<_>, _>>() else { return };
    let mut argv: Vec<*const c_char> = args.iter().map(|a| a.as_ptr()).collect();
    argv.push(std::ptr::null());
    unsafe extern "C" {
        fn execv(path: *const c_char, argv: *const *const c_char) -> i32;
    }
    // safety: no other thread runs yet; argv is a null-terminated list of C strings that
    // outlive the call, which only returns if it failed (then nzip runs on as it is)
    unsafe {
        std::env::set_var("GLIBC_TUNABLES", v);
        execv(c"/proc/self/exe".as_ptr(), argv.as_ptr());
    }
}

fn main() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if std::env::args_os().nth(1).is_some_and(|c| c == "a") {
        huge_malloc();
    }
    #[cfg(any(target_os = "linux", all(windows, target_pointer_width = "64")))]
    {
        // no argument, or only an archive: the window
        let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
        let command = |p: &PathBuf| ["a", "x", "l", "t", "info", "help", "bench"].iter().any(|c| p.as_os_str() == *c);
        match &args[..] {
            [] if gui::run(None) => return,
            [p] if !command(p) && container::is_archive(p) => {
                if !gui::run(std::path::absolute(p).ok()) {
                    eprintln!("nzip: cannot open a window here (nzip l lists the archive, nzip x extracts it)");
                    std::process::exit(1);
                }
                return;
            }
            _ => {}
        }
    }
    let a = match parse() {
        Ok(a) => a,
        Err(e) if e == USAGE => {
            print!("{USAGE}");
            std::process::exit(if std::env::args().len() > 1 { 0 } else { 1 });
        }
        Err(e) => {
            eprintln!("nzip: {e} (nzip -h for help)");
            std::process::exit(1);
        }
    };
    // (known only now if no command was given)
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if a.cmd == "a" {
        huge_malloc();
    }
    outfile::install_handler();
    sys::no_throttle();
    sys::raise_open_files();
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
