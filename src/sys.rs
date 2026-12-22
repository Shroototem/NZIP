//! Hardware detection: logical CPUs and RAM, on Linux and Windows.

use std::sync::atomic::{AtomicU64, Ordering};

/// `num / den` with `dec` decimals, rounded, for display (integer math: printing floats
/// would bring in std's float formatting).
pub fn fixed(num: u128, den: u128, dec: u32) -> String {
    let p = 10u128.pow(dec);
    let den = den.max(1);
    let v = (num * p * 2 + den) / (2 * den);
    if dec == 0 {
        return v.to_string();
    }
    format!("{}.{:0w$}", v / p, v % p, w = dec as usize)
}

/// Sorts (key, value) pairs by key, then value. Every sort in the program goes through
/// this one type: each other element type would compile the whole sort again.
pub fn sort_keyed(v: &mut [(u128, u64)]) {
    v.sort_unstable();
}

/// Developer switch from the environment (tuning, tracing, forcing a code path). Only
/// builds with `--features tune` read them: a release binary behaves the same whatever
/// the environment holds.
pub fn dev_var(name: &str) -> Option<String> {
    #[cfg(feature = "tune")]
    {
        std::env::var(name).ok()
    }
    #[cfg(not(feature = "tune"))]
    {
        let _ = name;
        None
    }
}

pub fn dev_flag(name: &str) -> bool {
    dev_var(name).is_some()
}

/// A numeric developer switch (see `dev_var`), else `def`.
pub fn dev_num<T: std::str::FromStr>(name: &str, def: T) -> T {
    dev_var(name).and_then(|v| v.parse().ok()).unwrap_or(def)
}

pub fn cpus() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// CPU time this process has used, in microseconds (all threads, user and kernel);
/// None where unknown.
pub fn cpu_time_us() -> Option<u64> {
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Timespec {
            sec: i64,
            nsec: i64,
        }
        unsafe extern "C" {
            fn clock_gettime(clock: i32, tp: *mut Timespec) -> i32;
        }
        let mut t = Timespec { sec: 0, nsec: 0 };
        // CLOCK_PROCESS_CPUTIME_ID: 2 on Linux; elsewhere a wrong id fails (None)
        if !cfg!(target_os = "linux") || unsafe { clock_gettime(2, &mut t) } != 0 {
            return None;
        }
        Some(t.sec as u64 * 1_000_000 + t.nsec as u64 / 1000)
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn GetProcessTimes(p: *mut core::ffi::c_void, creation: *mut u64, exit: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        }
        let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
        // FILETIME counts are 100 ns
        if unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } == 0 {
            return None;
        }
        Some((k + u) / 10)
    }
    #[cfg(not(any(unix, windows)))]
    None
}

/// Asks Windows not to power-throttle this process: Windows 11 otherwise may run a
/// console program whose window is not in front on efficiency cores at low clocks (Intel
/// hybrid CPUs). No effect elsewhere (priority is `set_priority`'s job).
pub fn no_throttle() {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Throttle {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn SetProcessInformation(p: *mut core::ffi::c_void, class: i32, info: *const core::ffi::c_void, size: u32) -> i32;
        }
        // ProcessPowerThrottling = 4; EXECUTION_SPEED in the control mask, clear in the
        // state mask = never throttle
        let t = Throttle { version: 1, control_mask: 1, state_mask: 0 };
        unsafe { SetProcessInformation(GetCurrentProcess(), 4, &t as *const Throttle as *const core::ffi::c_void, std::mem::size_of::<Throttle>() as u32) };
    }
}

/// Total physical RAM (or the container's limit, if lower).
pub fn total_ram() -> u64 {
    imp::total_ram().unwrap_or(4 << 30)
}

static RAM_PCT: AtomicU64 = AtomicU64::new(99);

/// Sets the share of free RAM nzip may plan to use (the --ram option).
pub fn set_ram_share(pct: u64) {
    RAM_PCT.store(pct.clamp(1, 100), Ordering::Relaxed);
}

/// RAM free for use right now (other programs' memory stays theirs).
pub fn free_ram() -> u64 {
    imp::free_ram().unwrap_or_else(total_ram).min(total_ram())
}

/// Bytes nzip may plan to use: the --ram share (default 99%) of the RAM free at start. Block sizes and the number of blocks in flight stay inside it, in both
/// directions.
pub fn mem_budget() -> u64 {
    static FREE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    (*FREE.get_or_init(free_ram) / 100 * RAM_PCT.load(Ordering::Relaxed)).max(256 << 20)
}

#[cfg(target_os = "linux")]
mod imp {
    pub fn total_ram() -> Option<u64> {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = s.lines().find(|l| l.starts_with("MemTotal:"))?;
        let kb: u64 = line[9..].trim().trim_end_matches("kB").trim().parse().ok()?;
        let mut total = kb * 1024;
        // cgroup v2 limit (containers), if any
        if let Ok(l) = std::fs::read_to_string("/sys/fs/cgroup/memory.max") {
            if let Ok(lim) = l.trim().parse::<u64>() {
                total = total.min(lim);
            }
        }
        Some(total)
    }

    pub fn free_ram() -> Option<u64> {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
        let kb: u64 = line[13..].trim().trim_end_matches("kB").trim().parse().ok()?;
        Some(kb * 1024)
    }
}

#[cfg(windows)]
mod imp {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }
    pub fn total_ram() -> Option<u64> {
        let mut m = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut m) };
        if ok != 0 { Some(m.total_phys.min(m.total_virtual)) } else { None }
    }

    pub fn free_ram() -> Option<u64> {
        let mut m = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut m) };
        if ok != 0 { Some(m.avail_phys.min(m.avail_virtual)) } else { None }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod imp {
    pub fn total_ram() -> Option<u64> {
        None
    }
    pub fn free_ram() -> Option<u64> {
        None
    }
}

/// Peak resident memory of this process in bytes, if the OS reports it.
pub fn peak_rss() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        let l = s.lines().find(|l| l.starts_with("VmHWM:"))?;
        let kb: u64 = l[6..].trim().trim_end_matches("kB").trim().parse().ok()?;
        Some(kb * 1024)
    }
    #[cfg(not(target_os = "linux"))]
    None
}

/// Process priority (the --priority option): how much nzip yields the CPU (and disk) to
/// other programs. It never changes how fast nzip runs on an idle machine.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Priority {
    /// below normal (Unix nice 10, Windows BELOW_NORMAL): the desktop stays responsive
    Low,
    /// only when nothing else wants the CPU (nice 19, Windows IDLE)
    Idle,
    /// unchanged
    Normal,
}

/// Lowers this process's CPU (and, on Linux, I/O) priority. Call before any thread starts:
/// on Linux the setting is per thread and new threads inherit it.
pub fn set_priority(p: Priority) {
    if p == Priority::Normal {
        return;
    }
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }
        // PRIO_PROCESS = 0, who 0 = this process (this thread on Linux)
        unsafe { setpriority(0, 0, if p == Priority::Idle { 19 } else { 10 }) };
    }
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn syscall(n: i64, ...) -> i64;
        }
        #[cfg(target_arch = "x86_64")]
        const IOPRIO_SET: i64 = 251;
        #[cfg(target_arch = "aarch64")]
        const IOPRIO_SET: i64 = 30;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            // IOPRIO_WHO_PROCESS = 1; best effort class (2) at its lowest level (7), or the idle class (3)
            let prio: i64 = if p == Priority::Idle { 3 << 13 } else { (2 << 13) | 7 };
            unsafe { syscall(IOPRIO_SET, 1i64, 0i64, prio) };
        }
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn SetPriorityClass(p: *mut core::ffi::c_void, class: u32) -> i32;
        }
        // BELOW_NORMAL_PRIORITY_CLASS / IDLE_PRIORITY_CLASS
        unsafe { SetPriorityClass(GetCurrentProcess(), if p == Priority::Idle { 0x40 } else { 0x4000 }) };
    }
}

/// Raises the soft limit on open files to the hard limit (Unix): folders of many files are
/// read on every thread at once.
pub fn raise_open_files() {
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct Rlimit {
            cur: u64,
            max: u64,
        }
        unsafe extern "C" {
            fn getrlimit(res: i32, r: *mut Rlimit) -> i32;
            fn setrlimit(res: i32, r: *const Rlimit) -> i32;
        }
        const RLIMIT_NOFILE: i32 = 7;
        let mut r = Rlimit { cur: 0, max: 0 };
        unsafe {
            if getrlimit(RLIMIT_NOFILE, &mut r) == 0 && r.cur < r.max {
                r.cur = r.max;
                setrlimit(RLIMIT_NOFILE, &r);
            }
        }
    }
}

/// Reads up to `buf.len()` bytes at `off` without moving a shared file position (stops at EOF).
pub fn read_some_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        #[cfg(unix)]
        let r = {
            use std::os::unix::fs::FileExt;
            f.read_at(&mut buf[done..], off + done as u64)
        };
        #[cfg(windows)]
        let r = {
            use std::os::windows::fs::FileExt;
            f.seek_read(&mut buf[done..], off + done as u64)
        };
        match r {
            Ok(0) => break,
            Ok(k) => done += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// Reads `buf.len()` bytes at `off` without moving a shared file position.
pub fn read_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            match f.seek_read(&mut buf[done..], off + done as u64)? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                k => done += k,
            }
        }
        Ok(())
    }
}

/// Page cache copies running at once (see `read_at_cached`).
#[cfg(target_os = "linux")]
struct Copying;

#[cfg(target_os = "linux")]
static COPYING: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
#[cfg(target_os = "linux")]
static COPY_DONE: std::sync::Condvar = std::sync::Condvar::new();

#[cfg(target_os = "linux")]
impl Copying {
    const MAX: usize = 2;
    fn take() -> Copying {
        let mut n = COPYING.lock().unwrap();
        while *n >= Self::MAX {
            n = COPY_DONE.wait(n).unwrap();
        }
        *n += 1;
        Copying
    }
}

#[cfg(target_os = "linux")]
impl Drop for Copying {
    fn drop(&mut self) {
        *COPYING.lock().unwrap() -= 1;
        COPY_DONE.notify_one();
    }
}

/// Reads `buf.len()` bytes at `off` like `read_at`; true if they were all in memory already
/// (Linux: a read that may not wait for the disk first). The planner uses this to tell
/// whether the read-ahead keeps far enough ahead.
pub fn read_at_cached(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<bool> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        #[repr(C)]
        struct IoVec {
            base: *mut u8,
            len: usize,
        }
        unsafe extern "C" {
            fn preadv2(fd: i32, iov: *const IoVec, n: i32, off: i64, flags: i32) -> isize;
        }
        const RWF_NOWAIT: i32 = 8;
        let v = IoVec { base: buf.as_mut_ptr(), len: buf.len() };
        // a read that may not wait for the disk is a memory copy: two at once already fill
        // the memory bus, and more only spin cores waiting on it (four times the CPU time
        // for the same bytes with seven), cores the compressor wants. Small files (< 256 KB)
        // are syscall-bound, not memory-bus bound, so they skip the throttle.
        let _slot = (buf.len() >= 256 << 10).then(Copying::take);
        // safety: one iovec over `buf`, which outlives the call
        let n = unsafe { preadv2(f.as_raw_fd(), &v, 1, off as i64, RWF_NOWAIT) };
        drop(_slot);
        // EAGAIN (or a short read): not all in memory; any other error (no such reads on
        // this file system, for one) says nothing, so the read just happens
        const EAGAIN: i32 = 11;
        let got = if n > 0 { n as usize } else { 0 };
        if got == buf.len() {
            return Ok(true);
        }
        let missed = n > 0 || std::io::Error::last_os_error().raw_os_error() == Some(EAGAIN);
        read_at(f, &mut buf[got..], off + got as u64)?;
        Ok(!missed)
    }
    #[cfg(not(target_os = "linux"))]
    {
        read_at(f, buf, off)?;
        Ok(true)
    }
}

/// Asks for huge pages under a fresh, not yet touched buffer: its first touch then maps
/// 2 MB at a time instead of 4 KB (half a million page faults fewer per 2 GB read).
pub fn huge_pages(buf: &mut [u8]) {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        const HUGE: usize = 2 << 20;
        let a = buf.as_mut_ptr() as usize;
        let s = (a + HUGE - 1) & !(HUGE - 1);
        let e = (a + buf.len()) & !(HUGE - 1);
        if e > s {
            // safety: the range lies inside `buf`; the advice only changes how its pages
            // are mapped, never their contents; the result is only a hint
            unsafe { madvise(s as *mut u8, e - s, MADV_HUGEPAGE) };
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = buf;
}

pub fn will_need(f: &std::fs::File, off: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_WILLNEED: i32 = 3;
        // safety: plain syscall on an open descriptor; the result is only a hint
        unsafe { posix_fadvise(f.as_raw_fd(), off as i64, len as i64, POSIX_FADV_WILLNEED) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (f, off, len);
}

/// Writes the pieces one after another from `off` (no shared file position). On Unix the
/// kernel copies straight from the pieces (pwritev); elsewhere they are joined in `buf` first.
pub fn write_vec_at(f: &std::fs::File, parts: &[&[u8]], off: u64, buf: &mut Vec<u8>) -> std::io::Result<()> {
    if let [p] = parts {
        return write_at(f, p, off);
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        #[repr(C)]
        struct IoVec {
            base: *const u8,
            len: usize,
        }
        unsafe extern "C" {
            fn pwritev(fd: i32, iov: *const IoVec, cnt: i32, off: i64) -> isize;
        }
        let _ = buf;
        // at most IOV_MAX (1024) pieces per call
        let mut iov: Vec<IoVec> = Vec::with_capacity(parts.len().min(1024));
        let (mut i, mut skip, mut at) = (0usize, 0usize, off);
        while i < parts.len() {
            iov.clear();
            for (j, p) in parts[i..].iter().take(1024).enumerate() {
                let s = if j == 0 { skip } else { 0 };
                iov.push(IoVec { base: p[s..].as_ptr(), len: p.len() - s });
            }
            let n = unsafe { pwritev(f.as_raw_fd(), iov.as_ptr(), iov.len() as i32, at as i64) };
            if n < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e);
            }
            if n == 0 {
                return Err(std::io::ErrorKind::WriteZero.into());
            }
            // move past what was written
            let mut n = n as usize;
            at += n as u64;
            while i < parts.len() && n >= parts[i].len() - skip {
                n -= parts[i].len() - skip;
                skip = 0;
                i += 1;
            }
            skip += n;
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        buf.clear();
        for p in parts {
            buf.extend_from_slice(p);
        }
        write_at(f, buf, off)
    }
}

/// Writes all of `buf` at `off` without moving a shared file position.
pub fn write_at(f: &std::fs::File, buf: &[u8], off: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.write_all_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            match f.seek_write(&buf[done..], off + done as u64)? {
                0 => return Err(std::io::ErrorKind::WriteZero.into()),
                k => done += k,
            }
        }
        Ok(())
    }
}

/// Width of the terminal stderr is on, in columns (None when stderr is not a terminal).
pub fn term_width() -> Option<usize> {
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Winsize {
            rows: u16,
            cols: u16,
            xpix: u16,
            ypix: u16,
        }
        unsafe extern "C" {
            fn ioctl(fd: i32, req: u64, ...) -> i32;
        }
        #[cfg(target_os = "linux")]
        const TIOCGWINSZ: u64 = 0x5413;
        #[cfg(not(target_os = "linux"))]
        const TIOCGWINSZ: u64 = 0x4008_7468;
        let mut w = Winsize { rows: 0, cols: 0, xpix: 0, ypix: 0 };
        let ok = unsafe { ioctl(2, TIOCGWINSZ, &mut w as *mut Winsize) } == 0;
        (ok && w.cols > 0).then_some(w.cols as usize)
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Info {
            size: [i16; 2],
            cursor: [i16; 2],
            attr: u16,
            window: [i16; 4], // left, top, right, bottom
            max: [i16; 2],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetStdHandle(n: u32) -> *mut u8;
            fn GetConsoleScreenBufferInfo(h: *mut u8, info: *mut Info) -> i32;
        }
        let mut i = Info { size: [0; 2], cursor: [0; 2], attr: 0, window: [0; 4], max: [0; 2] };
        // STD_ERROR_HANDLE = -12
        let ok = unsafe { GetConsoleScreenBufferInfo(GetStdHandle(-12i32 as u32), &mut i) } != 0;
        let w = i.window[2] as i32 - i.window[0] as i32 + 1;
        (ok && w > 0).then_some(w as usize)
    }
    #[cfg(not(any(unix, windows)))]
    None
}

/// A file's or folder's permission bits, all of them (None where there are none).
pub fn mode(m: &std::fs::Metadata) -> Option<u32> {
    #[cfg(unix)]
    return Some(std::os::unix::fs::PermissionsExt::mode(&m.permissions()) & 0o7777);
    #[cfg(not(unix))]
    {
        let _ = m;
        None
    }
}

/// Whether a file's `mode` can only be set once it is written and closed: writing clears
/// the set-user and set-group bits, and a file its owner may not read cannot be copied from.
pub fn late_mode(mode: u32) -> bool {
    mode & 0o7000 != 0 || mode & 0o400 == 0
}

/// Opens (creates) `p` as `o` says with exactly the permission bits `mode`, whatever the
/// umask (if `late_mode`: for the owner only, until `set_mode`). None: as the umask says.
pub fn open_mode(o: &mut std::fs::OpenOptions, p: &std::path::Path, mode: Option<u32>) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    if let Some(m) = mode {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let m = if late_mode(m) { 0o600 } else { m };
        // before the file is made: reading the umask changes it for a moment, for all threads
        let cut = m & umask() != 0;
        let f = o.mode(m).open(p)?;
        if cut && f.set_permissions(std::fs::Permissions::from_mode(m)).is_err() {
            MODE_FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return Ok(f);
    }
    let _ = mode;
    o.open(p)
}

/// Gives `p` exactly the permission bits `mode` (nothing where there are none).
pub fn set_mode(p: &std::path::Path, mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let same = std::fs::metadata(p).is_ok_and(|m| m.permissions().mode() & 0o7777 == mode);
        if !same && std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).is_err() {
            MODE_FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(unix))]
    let _ = (p, mode);
}

/// Files and folders whose permissions could not be set (file systems without them).
pub static MODE_FAILS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Lists the process as nzip: started again through /proc/self/exe (main.rs, gui.rs), it
/// would show as `exe` in top.
pub fn name_process() {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn prctl(op: i32, ...) -> i32;
        }
        // safety: PR_SET_NAME (15) copies the string
        unsafe { prctl(15, c"nzip".as_ptr()) };
    }
}

/// The process's umask, read once.
#[cfg(unix)]
fn umask() -> u32 {
    unsafe extern "C" {
        fn umask(m: u32) -> u32;
    }
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    // safety: it only sets the umask, which is put back at once (there is no plain read)
    *M.get_or_init(|| unsafe {
        let m = umask(0o077);
        umask(m);
        m & 0o777
    })
}
