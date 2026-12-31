//! nzip: universal lossless compressor.

// The standard ones stop the program when their output is closed (`nzip info | true`), and
// that would leave a half-written archive behind. (Above the modules, so that they get
// these too.)
macro_rules! print {
    ($($x:tt)*) => { crate::put(false, format_args!($($x)*)) };
}
macro_rules! println {
    ($($x:tt)*) => { crate::put(false, format_args!("{}\n", format_args!($($x)*))) };
}
macro_rules! eprint {
    ($($x:tt)*) => { crate::put(true, format_args!($($x)*)) };
}
macro_rules! eprintln {
    ($($x:tt)*) => { crate::put(true, format_args!("{}\n", format_args!($($x)*))) };
}

mod archive;
mod container;
#[cfg(any(target_os = "linux", all(windows, target_pointer_width = "64")))]
mod gui;
mod lz;
mod oodle;
mod rans;
mod sys;

pub(crate) use archive::{dedup, unity};
pub(crate) use container::refs;
pub(crate) use lz::{filter, seqc};
pub(crate) use sys::{codec, par, pool};
#[cfg(feature = "tune")]
pub(crate) use sys::prof;

use container::{FLAG_DIR, Options};
use std::ffi::OsString;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

/// Prints to stderr or stdout, if anyone still reads it.
#[inline(never)]
fn put(err: bool, x: std::fmt::Arguments) {
    let _ = if err { io::stderr().write_fmt(x) } else { io::stdout().write_fmt(x) };
}

const USAGE: &str = concat!("nzip ", env!("CARGO_PKG_VERSION"), " - fast lossless compressor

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
  nzip --version                          show the version of nzip and of its archives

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
");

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

/// A flag's value that is not a path.
fn text(v: Option<OsString>) -> Option<String> {
    v?.into_string().ok()
}

fn pct<T: std::str::FromStr + PartialOrd + From<u8>>(v: Option<OsString>, name: &str) -> Result<T, String> {
    text(v).and_then(|v| v.trim_end_matches('%').parse().ok()).filter(|p| *p >= T::from(1) && *p <= T::from(100)).ok_or_else(|| format!("{name} needs a percentage 1-100"))
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args_os().skip(1).peekable();
    let cmd = match it.peek().map(|c| c.to_str().unwrap_or_default()) {
        Some(c @ ("a" | "x" | "l" | "t" | "info")) => c.to_string(),
        #[cfg(feature = "tune")]
        Some("bench") => "bench".to_string(),
        None | Some("-h" | "--help" | "help") => return Err(USAGE.to_string()),
        Some("-V" | "--version") => {
            println!("nzip {} (archive version {})", env!("CARGO_PKG_VERSION"), container::VERSION);
            std::process::exit(0);
        }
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
    while let Some(arg) = it.next() {
        let x = arg.to_string_lossy();
        if !flags || x == "-" || !x.starts_with('-') {
            paths.push(arg.into());
        } else if arg.to_str().is_none() {
            return Err(format!("cannot read {x}: put a space between a flag and its path"));
        } else if x == "--" {
            flags = false;
        } else if let Some(long) = x.strip_prefix("--") {
            // --name VALUE or --name=VALUE
            let (name, inline) = match long.split_once('=') {
                Some((n, v)) => (n, Some(OsString::from(v))),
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
                "include" => a.picks.push(archive::pick::clean(&text(val()).ok_or("--include needs a path in the archive")?)),
                "threads" => a.threads = text(val()).and_then(|v| v.parse().ok()).filter(|&n| n > 0).ok_or("--threads needs a number")?,
                "cpu" => cpu_pct = pct(val(), "--cpu")?,
                "ram" => sys::set_ram_share(pct(val(), "--ram")?),
                "disk" => disk::set_share(pct(val(), "--disk")?),
                "priority" => {
                    a.priority = match text(val()).as_deref() {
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
                        let v = if rest.is_empty() { it.next() } else { Some(OsString::from(rest)) };
                        if c == 'o' {
                            a.output = Some(v.ok_or("-o needs a path")?.into());
                        } else if c == 'i' {
                            a.picks.push(archive::pick::clean(&text(v).ok_or("-i needs a path in the archive")?));
                        } else {
                            a.threads = text(v).and_then(|v| v.parse().ok()).filter(|&n| n > 0).ok_or("-T needs a number")?;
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

/// Does what `a` says; true if something was left out of the archive that should be in it.
fn run(a: Args) -> io::Result<bool> {
    let opts = Options { threads: a.threads, verbose: a.verbose };
    let mut left = archive::Left::default();
        match a.cmd.as_str() {
        "a" => {
            let input = a.input.clone().unwrap_or_default();
            let out_path = match a.output.clone() {
                Some(p) => outfile::ensure_nz(p),
                None => outfile::archive_name(&input)?,
            };
            let t0 = Instant::now();
            let single = if input.is_dir() { None } else { Some(outfile::open_input(&input)?) };
            outfile::not_same(&input, &out_path)?;
            let (guard, file) = outfile::OutFile::create(&out_path, a.force)?;
            let is_small_single = single.as_ref().is_some_and(|(_, m)| m.len() <= container::BLOCK_SIZE as u64);
            if !is_small_single {
                disk::watch(guard.temp_path());
            }
            let buf_cap = single.as_ref().map_or(1 << 20, |(_, m)| (m.len() as usize).clamp(4096, 1 << 20));
            let mut out = BufWriter::with_capacity(buf_cap, disk::Paced::new(file));
            let mut dup_bytes = 0u64;
            let mut grown = 0u64;
            let st = if single.is_none() {
                // never pack the archive being written, wherever -o puts it, nor the old one
                // in its place
                let entries;
                (entries, left) = archive::scan(&input, &[guard.temp_path(), &out_path])?;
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
                let (f, m) = single.unwrap();
                let total = m.len();
                let job = progress::Job::samples(&[(input.as_path(), total)][..a.progress as usize], total);
                let bar = progress::start("archiving", total, job, a.progress);
                let st = container::compress(&container::FileSource(f, total), 0, sys::mode(&m), &mut out, &opts)?;
                drop(bar);
                st
            };
            out.into_inner().map_err(|e| e.into_error())?.into_inner().sync_all()?;
            guard.commit(true)?;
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
            let r = archive_file(&input)?;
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
            let r = archive_file(&input)?;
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
            let r = archive_file(&input)?;
            let len = r.1;
            let (h, at) = container::open(&r)?;
            let bar = progress::start(if test { "testing" } else { "extracting" }, h.total, progress::Job::Unpack(len), a.progress);
            // extra: bytes of duplicate files, copied rather than decoded
            let (n, extra) = if test {
                (container::decompress(&r, at, &h, &mut io::sink(), a.threads)?, 0)
            } else {
                let out_path = a.output.clone().unwrap_or_else(|| outfile::unpack_name(&input));
                outfile::not_same(&input, &out_path)?;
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
                    guard.commit(false)?;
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
    Ok(left.warn())
}

fn archive_file(p: &std::path::Path) -> io::Result<container::AtFile> {
    outfile::open_input(p).map(|(f, m)| container::AtFile(f, m.len()))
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

/// True when archiving `input` is large enough (directory or >= 8 MiB file) that `huge_malloc`
/// re-exec pays for itself in reduced page faults and faster process teardown.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn wants_huge_malloc(input: &std::path::Path) -> bool {
    match std::fs::metadata(input) {
        Ok(m) => m.is_dir() || m.len() >= (8 << 20),
        Err(_) => false,
    }
}

fn main() {
    sys::name_process();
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
            std::process::exit(if std::env::args_os().len() > 1 { 0 } else { 1 });
        }
        Err(e) => {
            eprintln!("nzip: {e} (nzip -h for help)");
            std::process::exit(1);
        }
    };
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if a.cmd == "a" && a.input.as_deref().is_some_and(wants_huge_malloc) {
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
    let left_out = r.unwrap_or_else(|e| {
        eprintln!("nzip: {e}");
        std::process::exit(1);
    });
    if verbose {
        if let Some(p) = sys::peak_rss() {
            eprintln!("peak RAM: {} MB", p >> 20);
        }
    }
    if left_out {
        std::process::exit(2);
    }
}

pub(crate) mod disk {
    //! Keeping the disk usable for other programs while nzip writes (the --disk option).
    //!
    //! Two parts:
    //! - Bounded writeback (Linux): every write is handed to the disk right away
    //!   (`sync_file_range`), and once more than `IN_FLIGHT` bytes are still on their way
    //!   over all writers, the writers over their share wait. Without it the kernel lets gigabytes of written data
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
    pub trait Handle: Send + Sync {
        fn file(&self) -> &File;
    }

    impl Handle for File {
        fn file(&self) -> &File {
            self
        }
    }

    /// A file a write was made to, kept open until the write is on the disk.
    pub type Written = std::sync::Arc<dyn Handle>;

    /// Most writes a writer keeps track of (each holds its file open).
    const MAX_ENTRIES: usize = 64;

    /// Written bytes on their way to the disk over all writers, and a signal for waiting
    /// writers when that drops.
    static FLIGHT: std::sync::Mutex<u64> = std::sync::Mutex::new(0);
    static ROOM: std::sync::Condvar = std::sync::Condvar::new();

    /// Bytes one writer has written and not yet seen on the disk (or let go of).
    type Count = std::sync::Arc<std::sync::atomic::AtomicU64>;

    /// The writers' own count and the shared one drop by `len`.
    fn landed(own: &Count, len: u64) {
        own.fetch_sub(len, Ordering::AcqRel);
        *FLIGHT.lock().unwrap() -= len;
        ROOM.notify_all();
    }

    /// Whether a writer with `own` bytes on their way, and a share of `cap`, must wait: only
    /// while it is over its share and all writers together are over `IN_FLIGHT`. A writer
    /// alone (one big file) gets the whole of `IN_FLIGHT`: with only its share, too few
    /// writes were queued to keep the disk busy.
    fn over(own: u64, cap: u64, flight: u64) -> bool {
        own > cap && flight > IN_FLIGHT
    }

    /// A writer's writes on their way to the disk (see `over`). The calls that hand them to
    /// the disk are made by a helper thread: on some file systems (btrfs with compression)
    /// starting writeback takes as long as the write itself, and the writer should not wait
    /// for it. The helper starts when the first write needs it.
    pub struct Behind {
        cap: u64,
        own: Count,
        tx: Option<crate::par::Tx<(Written, u64, u64)>>,
        helper: Option<std::thread::JoinHandle<()>>,
    }

    impl Behind {
        /// `cap`: this writer's share of `IN_FLIGHT`.
        pub fn new(cap: u64) -> Behind {
            Behind { cap: cap.max(8 << 20), own: Default::default(), tx: None, helper: None }
        }

        /// Records a write of [off, off + len) to `f` (already made): has it started on its
        /// way, then waits while this writer must (see `over`).
        pub fn wrote(&mut self, f: Written, off: u64, len: u64) {
            if len == 0 || !REAL.load(Ordering::Relaxed) {
                return;
            }
            if self.tx.is_none() {
                let (tx, rx) = crate::par::channel(usize::MAX);
                let (own, cap) = (self.own.clone(), self.cap);
                let h = crate::par::spawn("nz-flush", move || flush(rx, cap, own));
                match h {
                    Ok(h) => (self.tx, self.helper) = (Some(tx), Some(h)),
                    // no thread: start it here
                    Err(_) => return start(f.file(), off, len),
                }
            }
            self.own.fetch_add(len, Ordering::AcqRel);
            *FLIGHT.lock().unwrap() += len;
            if self.tx.as_ref().is_some_and(|tx| tx.send((f, off, len)).is_err()) {
                landed(&self.own, len);
                return;
            }
            let mut g = FLIGHT.lock().unwrap();
            while over(self.own.load(Ordering::Acquire), self.cap, *g) {
                g = ROOM.wait(g).unwrap();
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

    impl Drop for Behind {
        fn drop(&mut self) {
            self.finish();
        }
    }

    /// The helper: starts each write on its way, and waits for the oldest while its writer
    /// must wait (see `over`).
    fn flush(rx: crate::par::Rx<(Written, u64, u64)>, cap: u64, own: Count) {
        let mut q: std::collections::VecDeque<(Written, u64, u64)> = Default::default();
        let mut bytes = 0;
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
                landed(&own, l);
            }
            while over(bytes, cap, *FLIGHT.lock().unwrap()) {
                let Some((g, o, l)) = q.pop_front() else { break };
                wait(g.file(), o, l);
                bytes -= l;
                landed(&own, l);
            }
        }
        // the rest is on its way; stop counting it
        landed(&own, bytes);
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
        let _ = crate::par::spawn("nzip-disk", move || sample(&stat, pct));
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
        behind: Behind,
    }

    impl Paced {
        pub fn new(f: File) -> Paced {
            Paced { f: std::sync::Arc::new(f), pos: 0, behind: Behind::new(IN_FLIGHT) }
        }

        /// The file back (the caller syncs it).
        pub fn into_inner(mut self) -> File {
            self.behind.finish();
            std::sync::Arc::try_unwrap(self.f).ok().expect("no other holders of the archive file")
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
}

pub(crate) mod outfile {
    //! Safe output: every file or folder nzip writes is first created under a fresh temporary
    //! name next to its destination (created exclusively, so it can never be a file the user
    //! already had), and only renamed into place once it is complete. On an error, Ctrl-C,
    //! SIGTERM or SIGHUP the temporary output is removed, so no partial archive or half
    //! unpacked folder is ever left behind. Cleanup only ever touches paths nzip created.

    use std::ffi::OsString;
    use std::fs::{self, File, OpenOptions};
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    /// Temporary outputs that exist right now (removed on interruption).
    static LIVE: Mutex<Vec<(PathBuf, bool)>> = Mutex::new(Vec::new());

    fn register(p: &Path, dir: bool) {
        LIVE.lock().unwrap_or_else(|e| e.into_inner()).push((p.to_path_buf(), dir));
    }

    fn unregister(p: &Path) {
        LIVE.lock().unwrap_or_else(|e| e.into_inner()).retain(|(q, _)| q != p);
    }

    /// Removes every live temporary output (called on interruption).
    fn cleanup_all() {
        let live = std::mem::take(&mut *LIVE.lock().unwrap_or_else(|e| e.into_inner()));
        for (p, dir) in live {
            let _ = if dir { fs::remove_dir_all(&p) } else { fs::remove_file(&p) };
        }
    }

    /// Temporary sibling name for `dest`: `.<name>.nzpart-<pid>-<k>` in the same folder, so the
    /// final rename never crosses file systems.
    fn temp_name(dest: &Path, k: u32) -> PathBuf {
        let name = dest.file_name().map(|n| n.to_os_string()).unwrap_or_else(|| OsString::from("out"));
        let mut t = OsString::from(".");
        t.push(name);
        t.push(format!(".nzpart-{}-{k}", std::process::id()));
        dest.with_file_name(t)
    }

    fn exists_err(p: &Path) -> io::Error {
        io::Error::new(io::ErrorKind::AlreadyExists, format!("{} exists (use -f to overwrite)", p.display()))
    }

    /// An output file being written. Call `commit` once it is complete; dropping it without
    /// `commit` (error, panic) deletes the temporary file.
    pub struct OutFile {
        tmp: PathBuf,
        dest: PathBuf,
        force: bool,
        done: bool,
    }

    impl OutFile {
        pub fn create(dest: &Path, force: bool) -> io::Result<(OutFile, File)> {
            OutFile::create_as(dest, force, None)
        }

        /// `create` with permission bits `mode` (see `sys::open_mode`).
        pub fn create_as(dest: &Path, force: bool, mode: Option<u32>) -> io::Result<(OutFile, File)> {
            if !force && dest.exists() {
                return Err(exists_err(dest));
            }
            for k in 0..1000 {
                let tmp = temp_name(dest, k);
                match crate::sys::open_mode(OpenOptions::new().write(true).create_new(true), &tmp, mode) {
                    Ok(f) => {
                        register(&tmp, false);
                        return Ok((OutFile { tmp, dest: dest.to_path_buf(), force, done: false }, f));
                    }
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(e),
                }
            }
            Err(io::Error::other("no free temporary name"))
        }

        /// Path being written (the folder scanner skips it).
        pub fn temp_path(&self) -> &Path {
            &self.tmp
        }

        /// Moves the finished file into place (the file must be flushed and closed; `synced`:
        /// it is on the disk already).
        pub fn commit(mut self, synced: bool) -> io::Result<()> {
            if !self.force && self.dest.exists() {
                return Err(exists_err(&self.dest));
            }
            if !synced && self.dest.symlink_metadata().is_ok_and(|m| !m.is_dir()) {
                // remove the old file first: renaming over it makes some file systems (btrfs,
                // ext4) write the new file to disk at once
                fs::remove_file(&self.dest)?;
            }
            fs::rename(&self.tmp, &self.dest)?;
            unregister(&self.tmp);
            self.done = true;
            Ok(())
        }
    }

    impl Drop for OutFile {
        fn drop(&mut self) {
            if !self.done {
                let _ = fs::remove_file(&self.tmp);
                unregister(&self.tmp);
            }
        }
    }

    /// An output folder being unpacked. Everything goes into a fresh temporary folder that is
    /// renamed into place (or, with -f onto an existing folder, merged into it) on `commit`.
    pub struct OutDir {
        tmp: PathBuf,
        dest: PathBuf,
        force: bool,
        done: bool,
    }

    impl OutDir {
        /// With `inside`, what is written goes into the existing folder `dest`, and all of it is
        /// kept in there (the folder above may be another file system, or not writable).
        pub fn create(dest: &Path, force: bool, inside: bool) -> io::Result<OutDir> {
            if !force && dest.exists() {
                return Err(exists_err(dest));
            }
            if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
            }
            let beside = if inside { dest.join("nzip") } else { dest.to_path_buf() };
            for k in 0..1000 {
                let tmp = temp_name(&beside, k);
                match fs::create_dir(&tmp) {
                    Ok(()) => {
                        register(&tmp, true);
                        return Ok(OutDir { tmp, dest: dest.to_path_buf(), force, done: false });
                    }
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(e),
                }
            }
            Err(io::Error::other("no free temporary name"))
        }

        pub fn temp_path(&self) -> &Path {
            &self.tmp
        }

        pub fn commit(mut self) -> io::Result<()> {
            if self.dest.exists() {
                if !self.force {
                    return Err(exists_err(&self.dest));
                }
                if !self.dest.is_dir() {
                    return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} exists and is not a folder", self.dest.display())));
                }
                merge(&self.tmp, &self.dest)?;
                fs::remove_dir_all(&self.tmp)?;
            } else {
                fs::rename(&self.tmp, &self.dest)?;
            }
            unregister(&self.tmp);
            self.done = true;
            Ok(())
        }
    }

    impl Drop for OutDir {
        fn drop(&mut self) {
            if !self.done {
                let _ = fs::remove_dir_all(&self.tmp);
                unregister(&self.tmp);
            }
        }
    }

    /// Moves the contents of `src` into the existing folder `dst` (-f): files replace files,
    /// folders merge; a file never replaces a folder or the other way round.
    fn merge(src: &Path, dst: &Path) -> io::Result<()> {
        for e in fs::read_dir(src)? {
            let e = e?;
            let to = dst.join(e.file_name());
            if e.file_type()?.is_dir() {
                if to.is_dir() {
                    merge(&e.path(), &to)?;
                    continue;
                }
                if to.exists() {
                    return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} exists and is not a folder", to.display())));
                }
            } else if to.is_dir() {
                return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} is a folder", to.display())));
            } else if to.symlink_metadata().is_ok() {
                // remove the old file first: renaming over it makes some file systems (btrfs,
                // ext4) write the new file to disk at once
                fs::remove_file(&to)?;
            }
            fs::rename(e.path(), &to)?;
        }
        Ok(())
    }

    /// Ensures an archive output path ends with `.nz`, appending `.nz` if not already present.
    pub fn ensure_nz(p: PathBuf) -> PathBuf {
        if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("nz")) {
            return p;
        }
        let mut s = p.into_os_string();
        s.push(".nz");
        PathBuf::from(s)
    }

    /// Default archive name for `input`: `<name>.nz` next to it, never inside it, also for
    /// `.`, `..` and paths ending in a separator.
    pub fn archive_name(input: &Path) -> io::Result<PathBuf> {
        // a link's archive goes beside the link, so only `.` and `..` are looked up (on Windows
        // an absolute path has none left)
        let abs = if cfg!(windows) || input.file_name().is_some() { std::path::absolute(input)? } else { fs::canonicalize(input)? };
        let name = abs.file_name().map(|n| n.to_os_string()).unwrap_or_else(|| OsString::from("root"));
        let mut n = name;
        n.push(".nz");
        Ok(match abs.parent() {
            Some(p) => p.join(n),
            None => PathBuf::from(n),
        })
    }

    /// Default output for `archive`: its name without `.nz` (or with `.out` added), in the same
    /// folder; never the archive's own folder.
    pub fn unpack_name(archive: &Path) -> PathBuf {
        let mut name = archive.file_name().unwrap_or_default().to_os_string();
        if archive.extension().is_some_and(|x| x == "nz") {
            return archive.with_extension("");
        }
        name.push(".out");
        archive.with_file_name(name)
    }

    /// The file to pack or unpack, and its length. Devices and pipes have none, and opening a
    /// pipe may wait forever.
    pub fn open_input(p: &Path) -> io::Result<(File, fs::Metadata)> {
        let m = fs::metadata(p)?;
        if !m.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} is not a regular file", p.display())));
        }
        Ok((File::open(p)?, m))
    }

    /// An error if the output would replace the input.
    pub fn not_same(input: &Path, out: &Path) -> io::Result<()> {
        match (fs::canonicalize(input), fs::canonicalize(out)) {
            (Ok(a), Ok(b)) if a == b => Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} is both the input and the output", out.display()))),
            _ => Ok(()),
        }
    }

    // ------------------------------------------------------------------ interruption

    /// Installs the Ctrl-C / termination handler that removes temporary outputs, then exits
    /// with status 130.
    pub fn install_handler() {
        imp::install();
    }

    /// Stops nzip as an interruption does once its input ends: the window that started it is
    /// gone, or wants it to stop.
    pub fn stop_with_input() {
        let _ = crate::par::spawn("nzip-input", || {
            while matches!(io::Read::read(&mut io::stdin(), &mut [0; 64]), Ok(1..)) {}
            cleanup_all();
            std::process::exit(130);
        });
    }

    #[cfg(unix)]
    mod imp {
        use std::sync::atomic::{AtomicI32, Ordering};

        unsafe extern "C" {
            fn signal(sig: i32, handler: usize) -> usize;
            fn pipe(fds: *mut i32) -> i32;
            fn write(fd: i32, buf: *const std::ffi::c_void, n: usize) -> isize;
            fn read(fd: i32, buf: *mut std::ffi::c_void, n: usize) -> isize;
        }

        static WFD: AtomicI32 = AtomicI32::new(-1);

        // Only async-signal-safe work here: wake the cleanup thread.
        extern "C" fn on_signal(_sig: i32) {
            let fd = WFD.load(Ordering::Relaxed);
            if fd >= 0 {
                let b = 1u8;
                unsafe { write(fd, (&b as *const u8).cast(), 1) };
            }
        }

        pub fn install() {
            let mut fds = [0i32; 2];
            if unsafe { pipe(fds.as_mut_ptr()) } != 0 {
                return;
            }
            WFD.store(fds[1], Ordering::Relaxed);
            let rfd = fds[0];
            let spawned = crate::par::spawn("nzip-signal", move || {
                let mut b = 0u8;
                loop {
                    let r = unsafe { read(rfd, (&mut b as *mut u8).cast(), 1) };
                    if r == 1 {
                        break;
                    }
                    if r == 0 {
                        return;
                    }
                }
                super::cleanup_all();
                eprintln!("\nnzip: interrupted, partial output removed");
                std::process::exit(130);
            });
            if spawned.is_ok() {
                // SIGHUP, SIGINT, SIGTERM
                for sig in [1, 2, 15] {
                    unsafe { signal(sig, on_signal as *const () as usize) };
                }
            }
        }
    }

    #[cfg(windows)]
    mod imp {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
        }

        // Runs on its own thread, so ordinary cleanup is fine. Files are opened with
        // FILE_SHARE_DELETE by std, so they can be deleted while still open.
        unsafe extern "system" fn on_ctrl(_kind: u32) -> i32 {
            super::cleanup_all();
            eprintln!("\nnzip: interrupted, partial output removed");
            std::process::exit(130);
        }

        pub fn install() {
            unsafe { SetConsoleCtrlHandler(Some(on_ctrl), 1) };
        }
    }

    #[cfg(not(any(unix, windows)))]
    mod imp {
        pub fn install() {}
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn names() {
            let d = std::env::temp_dir().join(format!("nzip-names-{}", std::process::id()));
            fs::create_dir_all(d.join("sub")).unwrap();
            let a = archive_name(&d.join("sub/")).unwrap();
            assert_eq!(a, d.join("sub.nz"));
            let a = archive_name(&d.join("sub/.")).unwrap();
            assert_eq!(a, d.join("sub.nz"));
            let a = archive_name(&d.join("sub/..")).unwrap();
            assert_eq!(a, fs::canonicalize(&d).unwrap().with_extension("nz"));
            assert!(open_input(&d).is_err() && not_same(&d, &d.join("sub/..")).is_err() && not_same(&d, &d.join("sub")).is_ok());
            assert_eq!(unpack_name(Path::new("x/a.nz")), Path::new("x/a"));
            assert_eq!(unpack_name(Path::new("x/.nz")), Path::new("x/.nz.out"));
            assert_eq!(ensure_nz(PathBuf::from("x/out")), PathBuf::from("x/out.nz"));
            assert_eq!(ensure_nz(PathBuf::from("x/out.tar")), PathBuf::from("x/out.tar.nz"));
            assert_eq!(ensure_nz(PathBuf::from("x/out.nz")), PathBuf::from("x/out.nz"));
            assert_eq!(ensure_nz(PathBuf::from("x/out.NZ")), PathBuf::from("x/out.NZ"));
            assert_eq!(unpack_name(Path::new("x/a.bin")), Path::new("x/a.bin.out"));
            fs::remove_dir_all(&d).unwrap();
        }

        #[test]
        fn temp_never_reuses_existing() {
            let d = std::env::temp_dir().join(format!("nzip-tmp-{}", std::process::id()));
            fs::create_dir_all(&d).unwrap();
            let dest = d.join("a.nz");
            // a user file that happens to have our first temporary name is never touched
            fs::write(temp_name(&dest, 0), b"user").unwrap();
            {
                let (o, f) = OutFile::create(&dest, false).unwrap();
                assert_ne!(o.temp_path(), temp_name(&dest, 0));
                drop(f);
                // dropped without commit: its own temporary file is removed
            }
            assert_eq!(fs::read(temp_name(&dest, 0)).unwrap(), b"user");
            assert!(!dest.exists());
            let (o, f) = OutFile::create(&dest, false).unwrap();
            drop(f);
            o.commit(false).unwrap();
            // replaced in one step
            let (o, f) = OutFile::create(&dest, true).unwrap();
            drop(f);
            o.commit(true).unwrap();
            assert!(dest.exists());
            assert_eq!(fs::read_dir(&d).unwrap().count(), 2);
            fs::remove_dir_all(&d).unwrap();
        }
    }
}

pub(crate) mod progress {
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
}
