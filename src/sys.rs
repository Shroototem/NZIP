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

pub(crate) mod par {
    //! Minimal scoped thread pool helpers (std only).

    use std::sync::Mutex;
    use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

    /// Starts a named thread. The closure is boxed: std's spawn code is then compiled once
    /// per result type, not once per closure.
    pub fn spawn<R: Send + 'static>(name: &str, f: impl FnOnce() -> R + Send + 'static) -> std::io::Result<std::thread::JoinHandle<R>> {
        spawn_boxed(name, Box::new(f))
    }

    fn spawn_boxed<R: Send + 'static>(name: &str, f: Box<dyn FnOnce() -> R + Send>) -> std::io::Result<std::thread::JoinHandle<R>> {
        std::thread::Builder::new().name(name.into()).spawn(f)
    }

    /// A thread that must start (nzip cannot go on without it).
    pub fn started<H>(h: std::io::Result<H>) -> H {
        // (Display, not `expect`: that would compile in io::Error's Debug printing)
        h.unwrap_or_else(|e| panic!("cannot start a thread: {e}"))
    }

    /// `spawn` in a scope; the thread must start.
    pub fn spawn_in<'s, 'e, R: Send + 's>(sc: &'s std::thread::Scope<'s, 'e>, name: &str, f: impl FnOnce() -> R + Send + 's) -> std::thread::ScopedJoinHandle<'s, R> {
        spawn_in_boxed(sc, name, Box::new(f))
    }

    fn spawn_in_boxed<'s, 'e, R: Send + 's>(sc: &'s std::thread::Scope<'s, 'e>, name: &str, f: Box<dyn FnOnce() -> R + Send + 's>) -> std::thread::ScopedJoinHandle<'s, R> {
        started(std::thread::Builder::new().name(name.into()).spawn_scoped(sc, f))
    }

    /// A channel between threads: like std's mpsc, but one small type (std's has three kinds
    /// inside, each compiled again for every message type). Up to `cap` messages wait; a send
    /// beyond that waits for room. Either side's error means the other side is gone.
    pub fn channel<T>(cap: usize) -> (Tx<T>, Rx<T>) {
        let c = std::sync::Arc::new(Chan {
            q: Mutex::new(ChanQ { items: std::collections::VecDeque::new(), senders: 1, open: true }),
            filled: std::sync::Condvar::new(),
            room: std::sync::Condvar::new(),
            cap: cap.max(1),
        });
        (Tx(c.clone()), Rx(c))
    }

    struct Chan<T> {
        q: Mutex<ChanQ<T>>,
        /// receivers wait here for a message, senders for room (each wakes one thread)
        filled: std::sync::Condvar,
        room: std::sync::Condvar,
        cap: usize,
    }

    struct ChanQ<T> {
        items: std::collections::VecDeque<T>,
        senders: usize,
        /// the receiver is still there
        open: bool,
    }

    pub struct Tx<T>(std::sync::Arc<Chan<T>>);
    pub struct Rx<T>(std::sync::Arc<Chan<T>>);

    impl<T> Tx<T> {
        /// Hands `v` over (waiting for room); the message back if the receiver is gone.
        pub fn send(&self, v: T) -> Result<(), T> {
            let mut q = self.0.q.lock().unwrap();
            while q.open && q.items.len() >= self.0.cap {
                q = self.0.room.wait(q).unwrap();
            }
            if !q.open {
                return Err(v);
            }
            q.items.push_back(v);
            drop(q);
            self.0.filled.notify_one();
            Ok(())
        }
    }

    impl<T> Clone for Tx<T> {
        fn clone(&self) -> Tx<T> {
            self.0.q.lock().unwrap().senders += 1;
            Tx(self.0.clone())
        }
    }

    impl<T> Drop for Tx<T> {
        fn drop(&mut self) {
            let last = {
                let mut q = self.0.q.lock().unwrap();
                q.senders -= 1;
                q.senders == 0
            };
            if last {
                // every waiting receiver sees the end
                self.0.filled.notify_all();
            }
        }
    }

    impl<T> Rx<T> {
        /// The next message, waiting for one; Err once it is empty and every sender is gone.
        /// (Several threads may share one receiver.)
        pub fn recv(&self) -> Result<T, ()> {
            let mut q = self.0.q.lock().unwrap();
            loop {
                if let Some(v) = q.items.pop_front() {
                    drop(q);
                    self.0.room.notify_one();
                    return Ok(v);
                }
                if q.senders == 0 {
                    return Err(());
                }
                q = self.0.filled.wait(q).unwrap();
            }
        }
    }

    impl<T> Drop for Rx<T> {
        fn drop(&mut self) {
            let left = {
                let mut q = self.0.q.lock().unwrap();
                q.open = false;
                // what is left goes with the last side
                std::mem::take(&mut q.items)
            };
            drop(left);
            self.0.room.notify_all();
        }
    }

    impl<T> Iterator for Rx<T> {
        type Item = T;
        fn next(&mut self) -> Option<T> {
            self.recv().ok()
        }
    }

    /// CPU tokens: at most `limit` threads do work at once, across all nested `map` calls.
    /// The calling thread of a `map` always works (it already holds a token: the main thread's
    /// own, or the one it took as a helper); helpers take a token per item and give it back
    /// after, so nested maps share the cores and none can deadlock.
    /// Unlimited until `set_threads` (half of isize::MAX, so tokens handed back never overflow).
    static FREE: AtomicIsize = AtomicIsize::new(isize::MAX / 2);

    /// Caps the number of threads working at once (the main thread counts as one).
    pub fn set_threads(n: usize) {
        FREE.store(n.max(1) as isize - 1, Ordering::SeqCst);
    }

    /// Urgent work (planning, which every block waits on) takes freed tokens first: others
    /// leave as many free as urgent threads wait for.
    static URGENT: AtomicUsize = AtomicUsize::new(0);

    thread_local! {
        static URG: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn urgent_if<R>(u: bool, f: impl FnOnce() -> R) -> R {
        if u { urgent(f) } else { f() }
    }

    /// Runs `f` as urgent work: its maps' helpers get tokens before other threads.
    pub fn urgent<R>(f: impl FnOnce() -> R) -> R {
        let was = URG.with(|u| u.replace(true));
        let r = f();
        URG.with(|u| u.set(was));
        r
    }

    fn is_urgent() -> bool {
        URG.with(|u| u.get())
    }

    fn take() -> bool {
        let keep = if is_urgent() { 0 } else { URGENT.load(Ordering::Acquire) as isize };
        let mut f = FREE.load(Ordering::Relaxed);
        while f > keep {
            match FREE.compare_exchange_weak(f, f - 1, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(v) => f = v,
            }
        }
        false
    }

    fn give() {
        FREE.fetch_add(1, Ordering::Release);
        if WAITERS.load(Ordering::Acquire) > 0 {
            let _g = WAIT.lock().unwrap();
            // an urgent waiter may be any of them
            if URGENT.load(Ordering::Acquire) > 0 {
                WAKE.notify_all();
            } else {
                WAKE.notify_one();
            }
        }
    }

    /// Threads waiting for a token sleep here until one is handed back (polling with short
    /// sleeps cost a fifth of the CPU once blocks were split among many helpers).
    static WAITERS: AtomicUsize = AtomicUsize::new(0);
    static WAIT: Mutex<()> = Mutex::new(());
    static WAKE: std::sync::Condvar = std::sync::Condvar::new();

    /// Takes a token, waiting for one, unless `gone()` first says the wait is pointless
    /// (then false).
    fn take_or(gone: impl Fn() -> bool) -> bool {
        for _ in 0..64 {
            if take() {
                return true;
            }
            if gone() {
                return false;
            }
            std::hint::spin_loop();
        }
        let urg = is_urgent();
        loop {
            WAITERS.fetch_add(1, Ordering::AcqRel);
            if urg {
                URGENT.fetch_add(1, Ordering::AcqRel);
            }
            let g = WAIT.lock().unwrap();
            // checked under the lock: a token handed back after this notifies (give locks)
            let got = take();
            if !got && !gone() {
                drop(WAKE.wait_timeout(g, std::time::Duration::from_millis(50)).unwrap());
            } else {
                drop(g);
            }
            WAITERS.fetch_sub(1, Ordering::AcqRel);
            if urg {
                URGENT.fetch_sub(1, Ordering::AcqRel);
            }
            if got || take() {
                return true;
            }
            if gone() {
                // a wake-up meant for a thread that still wants one
                if FREE.load(Ordering::Relaxed) > 0 && WAITERS.load(Ordering::Acquire) > 0 {
                    let _g = WAIT.lock().unwrap();
                    WAKE.notify_one();
                }
                return false;
            }
        }
    }

    /// Wakes every waiting thread, to look again whether its work is gone.
    fn wake_all() {
        if WAITERS.load(Ordering::Acquire) > 0 {
            let _g = WAIT.lock().unwrap();
            WAKE.notify_all();
        }
    }

    thread_local! {
        /// Whether this thread holds a CPU token (threads start holding one, except decode
        /// pipeline workers, which only take one for actual work).
        static HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    }

    fn held() -> bool {
        HELD.with(|h| h.get())
    }

    fn set_held(v: bool) {
        HELD.with(|h| h.set(v));
    }

    /// Waits for a free CPU token and takes it.
    fn wait_token() {
        take_or(|| false);
    }

    /// Runs `f`, which waits on other threads: a CPU token the caller holds (`holding`) is
    /// free meanwhile, and taken back after.
    pub fn waiting<R>(holding: bool, f: impl FnOnce() -> R) -> R {
        if !holding {
            return f();
        }
        give();
        let r = f();
        wait_token();
        r
    }

    /// Runs `f` holding a CPU token, taking one first if this thread has none.
    pub fn with_token<R>(f: impl FnOnce() -> R) -> R {
        if held() {
            return f();
        }
        wait_token();
        set_held(true);
        let r = f();
        set_held(false);
        give();
        r
    }

    /// Runs item indices from `next` until none are left; helpers hold a token per item.
    fn drain(next: &AtomicUsize, n: usize, helper: bool, mut work: impl FnMut(usize)) {
        loop {
            // wait for a free core, unless the work is gone
            if helper && !take_or(|| next.load(Ordering::Relaxed) >= n) {
                return;
            }
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i < n {
                work(i);
            }
            if helper {
                give();
            }
            if i >= n {
                return;
            }
        }
    }

    /// Helper threads that stay: `map` used to spawn their helpers on every
    /// call, hundreds of short-lived threads per GB, each faulting in a fresh stack and buffers
    /// (and unmapping them again) while the other threads waited on the same memory map.
    mod pool {
        use std::collections::VecDeque;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Condvar, Mutex};

        /// A helper's work: `run(true)`, then a count down of `left`, the caller's helpers not
        /// yet finished (the caller waits for zero before its stack frame goes away).
        struct Task {
            run: *const (dyn Fn(bool) + Sync),
            left: *const Left,
        }
        // safety: the pointees are Sync and outlive the task (see `Helpers::join`)
        unsafe impl Send for Task {}

        pub struct Left {
            n: AtomicUsize,
            caller: std::thread::Thread,
        }

        struct Queue {
            tasks: VecDeque<Task>,
            idle: usize,
        }

        static Q: Mutex<Queue> = Mutex::new(Queue { tasks: VecDeque::new(), idle: 0 });
        static CV: Condvar = Condvar::new();

        fn worker() {
            let mut q = Q.lock().unwrap();
            loop {
                if let Some(t) = q.tasks.pop_front() {
                    drop(q);
                    // counts the helper done even if the work panics (tests unwind), so the
                    // caller never waits forever
                    struct Done(*const Left);
                    impl Drop for Done {
                        fn drop(&mut self) {
                            // safety: the caller waits in `join` until `left` reaches zero
                            let left = unsafe { &*self.0 };
                            let caller = left.caller.clone();
                            if left.n.fetch_sub(1, Ordering::AcqRel) == 1 {
                                caller.unpark();
                            }
                        }
                    }
                    let _done = Done(t.left);
                    // safety: as above, the work outlives this call
                    unsafe { (*t.run)(true) };
                    drop(_done);
                    q = Q.lock().unwrap();
                } else {
                    q.idle += 1;
                    q = CV.wait(q).unwrap();
                    q.idle -= 1;
                }
            }
        }

        /// Helpers of one call, joined before the borrowed work goes away.
        pub struct Helpers {
            left: Box<Left>,
        }

        impl Helpers {
            /// Queues `k` helpers running `run(true)` (more threads are started when too few
            /// are idle).
            pub fn start(run: &(dyn Fn(bool) + Sync), k: usize) -> Helpers {
                let left = Box::new(Left { n: AtomicUsize::new(k), caller: std::thread::current() });
                // safety: erasing the lifetime; `join` (also run on drop) outlives every use
                let run: *const (dyn Fn(bool) + Sync) = unsafe { std::mem::transmute::<&(dyn Fn(bool) + Sync), &'static (dyn Fn(bool) + Sync)>(run) };
                let mut q = Q.lock().unwrap();
                for _ in 0..k {
                    q.tasks.push_back(Task { run, left: &*left });
                }
                let spawn = q.tasks.len().saturating_sub(q.idle);
                let idle = q.idle;
                drop(q);
                for _ in 0..spawn {
                    let _ = super::spawn("nz-pool", worker);
                }
                // one idle thread per task (waking them all made them queue on the lock)
                for _ in 0..k.min(idle) {
                    CV.notify_one();
                }
                Helpers { left }
            }

            /// Waits for the helpers; those not started yet are taken back (the caller only
            /// joins once the work is all handed out, so they would find none).
            pub fn join(&mut self) {
                let me: *const Left = &*self.left;
                let mut q = Q.lock().unwrap();
                let before = q.tasks.len();
                q.tasks.retain(|t| !std::ptr::eq(t.left, me));
                let gone = before - q.tasks.len();
                drop(q);
                if gone > 0 {
                    self.left.n.fetch_sub(gone, Ordering::AcqRel);
                }
                // helpers still waiting for a core: their work is all handed out
                if self.left.n.load(Ordering::Acquire) > 0 {
                    super::wake_all();
                }
                while self.left.n.load(Ordering::Acquire) > 0 {
                    std::thread::park();
                }
            }
        }

        impl Drop for Helpers {
            fn drop(&mut self) {
                self.join();
            }
        }
    }

    /// Run `f` over `items` on up to `threads` threads; results in input order.
    pub fn map<T: Sync, U: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> U + Sync) -> Vec<U> {
        with_token(|| map_held(items, threads, f))
    }

    /// `map` without CPU tokens: for short work a writer waits on (packing bundle blocks again
    /// on extraction), which would otherwise queue behind the decoders holding every token
    /// while they wait on that writer.
    pub fn map_free<T: Sync, U: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> U + Sync) -> Vec<U> {
        let n = items.len();
        if threads <= 1 || n <= 1 {
            return items.iter().map(f).collect();
        }
        let next = AtomicUsize::new(0);
        let mut out: Vec<Option<U>> = (0..n).map(|_| None).collect();
        let slots: Vec<Mutex<&mut Option<U>>> = out.iter_mut().map(Mutex::new).collect();
        let run = |_helper: bool| drain(&next, n, false, |i| **slots[i].lock().unwrap() = Some(f(&items[i])));
        {
            let mut h = pool::Helpers::start(&run, threads.min(n) - 1);
            run(false);
            h.join();
        }
        drop(slots);
        out.into_iter().map(|o| o.unwrap()).collect()
    }

    fn map_held<T: Sync, U: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> U + Sync) -> Vec<U> {
        let n = items.len();
        if n == 0 {
            return Vec::new();
        }
        if threads <= 1 || n == 1 {
            return items.iter().map(f).collect();
        }
        let next = AtomicUsize::new(0);
        let fin = AtomicUsize::new(0);
        let mut out: Vec<Option<U>> = (0..n).map(|_| None).collect();
        let slots: Vec<Mutex<&mut Option<U>>> = out.iter_mut().map(Mutex::new).collect();
        let urg = is_urgent();
        let run = |helper: bool| {
            urgent_if(urg, || {
                drain(&next, n, helper, |i| {
                    **slots[i].lock().unwrap() = Some(f(&items[i]));
                    fin.fetch_add(1, Ordering::Release);
                })
            })
        };
        let mut lent = false;
        {
            let mut h = pool::Helpers::start(&run, threads.min(n) - 1);
            run(false);
            // helpers still busy: lend this core while waiting for them
            if fin.load(Ordering::Acquire) < n {
                give();
                set_held(false);
                lent = true;
            }
            h.join();
        }
        if lent {
            wait_token();
            set_held(true);
        }
        drop(slots);
        out.into_iter().map(|o| o.unwrap()).collect()
    }

    /// Runs `f(index, chunk)` over mutable chunks, for work that waits (reads) rather than
    /// computes: up to `threads` at once,
    /// on the parked helper threads, with no CPU tokens (so packing holding every core never
    /// leaves the disk with one read at a time).
    pub fn for_chunks_io<T: Send>(chunks: Vec<&mut [T]>, threads: usize, f: impl Fn(usize, &mut [T]) + Sync) {
        let work: Vec<Mutex<Option<&mut [T]>>> = chunks.into_iter().map(|c| Mutex::new(Some(c))).collect();
        let next = AtomicUsize::new(0);
        let n = work.len();
        let run = |_helper: bool| drain(&next, n, false, |i| f(i, work[i].lock().unwrap().take().unwrap()));
        let mut h = pool::Helpers::start(&run, threads.clamp(1, n.max(1)) - 1);
        run(false);
        h.join();
    }

    /// Ordered pipeline: `next` yields jobs (None = no more); up to `workers` jobs run at
    /// once, each on a worker thread holding a CPU token; `done` gets the results in job
    /// order. A finished job waits for earlier ones only while fewer than `ahead` results are
    /// parked, so one slow job never idles the other workers the way a batch barrier does.
    /// The calling thread only reads and writes, so it lends its token to the workers.
    pub fn pipeline<J: Send, R: Send>(
        workers: usize,
        ahead: usize,
        tokens: bool,
        mut next: impl FnMut() -> std::io::Result<Option<J>>,
        work: impl Fn(J) -> R + Sync,
        mut done: impl FnMut(R) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let workers = workers.max(1);
        let (job_tx, job_rx) = channel::<(usize, J)>(usize::MAX);
        let (res_tx, res_rx) = channel::<(usize, R)>(usize::MAX);
        give();
        let r = std::thread::scope(|s| {
            for _ in 0..workers {
                let res_tx = res_tx.clone();
                let (job_rx, work) = (&job_rx, &work);
                spawn_in(s, "nz-work", move || {
                    loop {
                        let job = job_rx.recv();
                        let Ok((i, j)) = job else { break };
                        // without `tokens`, a job starts at once and takes a token only for
                        // the work inside it (decoding: every block's pieces get queued early)
                        let r = if tokens {
                            wait_token();
                            let r = work(j);
                            give();
                            r
                        } else {
                            set_held(false);
                            work(j)
                        };
                        if res_tx.send((i, r)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(res_tx);
            let mut sent = 0usize;
            let mut out = 0usize;
            // results in order from `out` on (None: not in yet), and how many are in
            let mut parked: std::collections::VecDeque<Option<R>> = std::collections::VecDeque::new();
            let mut in_park = 0usize;
            let mut eof = false;
            let res = (|| -> std::io::Result<()> {
                loop {
                    while !eof && sent - out - in_park < workers && in_park < ahead {
                        match next()? {
                            Some(j) => {
                                job_tx.send((sent, j)).map_err(|_| std::io::Error::other("worker gone"))?;
                                sent += 1;
                            }
                            None => eof = true,
                        }
                    }
                    if out == sent {
                        return Ok(());
                    }
                    let (i, r) = res_rx.recv().map_err(|_| std::io::Error::other("worker gone"))?;
                    if parked.len() <= i - out {
                        parked.resize_with(i - out + 1, || None);
                    }
                    parked[i - out] = Some(r);
                    in_park += 1;
                    while let Some(Some(_)) = parked.front() {
                        let r = parked.pop_front().flatten().unwrap();
                        in_park -= 1;
                        out += 1;
                        done(r)?;
                    }
                }
            })();
            drop(job_tx);
            res
        });
        // take the caller's token back
        while !take() {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        r
    }
}

pub(crate) mod pool {
    //! Reused byte buffers for decoding. Every block used to get fresh memory and give it back
    //! after: the kernel then zeroed and mapped new pages and unmapped old ones while all decode
    //! threads waited on the same memory map, so more threads only meant more waiting.

    use std::sync::{Arc, Mutex};

    /// Spare buffers for reuse: fresh memory is zeroed and mapped page by page by the kernel.
    pub struct Pool {
        free: Mutex<Vec<Vec<u8>>>,
        /// most kept, and the smallest worth keeping
        keep: usize,
        min: usize,
    }

    impl Pool {
        pub const fn new(keep: usize, min: usize) -> Pool {
            Pool { free: Mutex::new(Vec::new()), keep, min }
        }

        /// The smallest kept buffer with room for `cap` bytes (its old bytes still in it).
        pub fn take_fit(&self, cap: usize) -> Option<Vec<u8>> {
            if cap < self.min {
                return None;
            }
            let mut f = self.free.lock().unwrap();
            let best = f.iter().enumerate().filter(|(_, v)| v.capacity() >= cap).min_by_key(|(_, v)| v.capacity()).map(|(i, _)| i);
            best.map(|i| f.swap_remove(i))
        }

        pub fn give(&self, v: Vec<u8>) {
            if v.capacity() >= self.min {
                let mut f = self.free.lock().unwrap();
                if f.len() < self.keep {
                    f.push(v);
                }
            }
        }
    }

    /// Decode and block buffers: up to 256, of 64 KB or more.
    static FREE: Pool = Pool::new(256, 64 << 10);

    /// An empty buffer with room for at least `cap` bytes (the smallest kept one that fits).
    pub fn take(cap: usize) -> Vec<u8> {
        match FREE.take_fit(cap) {
            Some(mut v) => {
                v.clear();
                v
            }
            None => Vec::with_capacity(cap),
        }
    }

    /// A buffer of exact initialized length `len` (reusing already-initialized pooled pages
    /// without re-zeroing when available, avoiding redundant `memset` before `read_at`).
    pub fn take_len(len: usize) -> Vec<u8> {
        match FREE.take_fit(len) {
            Some(mut v) => {
                if v.len() < len {
                    v.resize(len, 0);
                } else {
                    v.truncate(len);
                }
                v
            }
            None => vec![0u8; len],
        }
    }

    /// Hands a buffer back for reuse.
    pub fn give(v: Vec<u8>) {
        FREE.give(v);
    }

    /// A shared decoded buffer that goes back to the pool when its last user drops it.
    pub struct Buf(Vec<u8>);

    impl Buf {
        pub fn new(v: Vec<u8>) -> Arc<Buf> {
            Arc::new(Buf(v))
        }
    }

    impl std::ops::Deref for Buf {
        type Target = [u8];
        fn deref(&self) -> &[u8] {
            &self.0
        }
    }

    impl Drop for Buf {
        fn drop(&mut self) {
            give(std::mem::take(&mut self.0));
        }
    }
}

#[cfg(feature = "tune")]
pub(crate) mod prof {
    //! Dev-only sampling profiler (tune builds, NZ_PROF=<file>): about every 1 ms each running
    //! thread gets SIGPROF, which records the interrupted instruction address; `dump` writes them as offsets into
    //! the binary, one per line, for `addr2line -f -i -C -e <binary>`.

    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    const CAP: usize = 1 << 22;
    static SAMPLES: [AtomicU64; CAP] = [const { AtomicU64::new(0) }; CAP];
    static N: AtomicUsize = AtomicUsize::new(0);

    #[repr(C)]
    struct SigAction {
        handler: usize,
        mask: [u64; 16],
        flags: i32,
        restorer: usize,
    }

    unsafe extern "C" {
        fn sigaction(sig: i32, act: *const SigAction, old: *mut SigAction) -> i32;
    }

    extern "C" fn on_prof(_sig: i32, _info: *mut u8, ctx: *mut u8) {
        // x86_64 Linux ucontext_t: uc_mcontext.gregs starts at byte 40, RIP is gregs[16]
        let rip = unsafe { *(ctx.add(40 + 16 * 8) as *const u64) };
        // and the word at the stack top: the caller's return address inside a leaf function
        // (memcpy, a syscall wrapper), which is where libc time comes from
        let rsp = unsafe { *(ctx.add(40 + 15 * 8) as *const u64) };
        let (lo, hi) = (TEXT.0.load(Ordering::Relaxed), TEXT.1.load(Ordering::Relaxed));
        let mut ret = [0u64; 3];
        let mut j = 0;
        for k in 0..512 {
            let w = unsafe { *((rsp as *const u64).add(k)) };
            if (lo..hi).contains(&w) {
                ret[j] = w;
                j += 1;
                if j == 3 {
                    break;
                }
            }
        }
        let i = N.fetch_add(4, Ordering::Relaxed);
        if i + 3 < CAP {
            SAMPLES[i].store(rip, Ordering::Relaxed);
            for (k, &r) in ret.iter().enumerate() {
                SAMPLES[i + 1 + k].store(r, Ordering::Relaxed);
            }
        }
    }

    /// The binary's code: [start, end) of its executable mapping.
    static TEXT: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

    pub fn start() {
        if crate::sys::dev_var("NZ_PROF").is_none() {
            return;
        }
        let exe = std::fs::read_link("/proc/self/exe").unwrap_or_default();
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        if let Some(l) = maps.lines().find(|l| l.contains(" r-xp ") && l.ends_with(exe.to_str().unwrap_or("?"))) {
            let r = l.split(' ').next().unwrap_or("");
            if let Some((x, y)) = r.split_once('-') {
                TEXT.0.store(u64::from_str_radix(x, 16).unwrap_or(0), Ordering::Relaxed);
                TEXT.1.store(u64::from_str_radix(y, 16).unwrap_or(0), Ordering::Relaxed);
            }
        }
        let a = SigAction { handler: on_prof as *const () as usize, mask: [0; 16], flags: 4 | 0x1000_0000, restorer: 0 };
        unsafe {
            sigaction(27, &a, std::ptr::null_mut());
        }
        // a process-wide timer signal lands on one thread (mostly the waiting main thread): a
        // sampler thread signals every running thread itself, about every millisecond
        std::thread::spawn(|| {
            unsafe extern "C" {
                fn getpid() -> i32;
                fn gettid() -> i32;
                fn syscall(n: i64, ...) -> i64;
            }
            let (pid, me) = unsafe { (getpid(), gettid()) };
            loop {
                if let Ok(rd) = std::fs::read_dir("/proc/self/task") {
                    for e in rd.flatten() {
                        let Some(tid) = e.file_name().to_str().and_then(|t| t.parse::<i32>().ok()) else { continue };
                        if tid == me {
                            continue;
                        }
                        let st = std::fs::read_to_string(format!("/proc/self/task/{tid}/stat")).unwrap_or_default();
                        if st.rsplit_once(") ").is_some_and(|(_, r)| r.starts_with('R')) {
                            unsafe { syscall(234, pid as i64, tid as i64, 27i64) }; // tgkill
                        }
                    }
                }
                std::thread::sleep(std::time::Duration::from_micros(1000));
            }
        });
    }

    pub fn dump() {
        let Some(path) = crate::sys::dev_var("NZ_PROF") else { return };
        // load address of the binary: first mapping of our own executable
        let exe = std::fs::read_link("/proc/self/exe").unwrap_or_default();
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        let base = maps
            .lines()
            .find(|l| l.ends_with(exe.to_str().unwrap_or("?")))
            .and_then(|l| u64::from_str_radix(l.split('-').next()?, 16).ok())
            .unwrap_or(0);
        let n = N.load(Ordering::Relaxed).min(CAP);
        let mut s = String::with_capacity(n * 10);
        s.push_str(&format!("#dump {:x} {:x}\n", dump as *const () as usize, base));
        for v in SAMPLES.iter().take(n) {
            let r = v.load(Ordering::Relaxed);
            s.push_str(&format!("{:x}\n", r.wrapping_sub(base)));
        }
        let _ = std::fs::write(&path, s);
        let _ = std::fs::write(format!("{path}.maps"), &maps);
    }
}

pub(crate) mod codec {
    //! Small shared helpers: entropy estimate, CRC-32.

    /// Accumulates byte counts of `data` into four parallel tables (eliminating store-forwarding
    /// stalls on repeated byte values) using 8-byte unaligned loads.
    #[inline(always)]
    fn hist_add(t: &mut [[u32; 256]; 4], data: &[u8]) {
        let mut p = data.as_ptr();
        let mut rem = data.len();
        // safety: `p` stays within `data` for every 8-byte load and tail byte
        unsafe {
            while rem >= 8 {
                let w = (p as *const u64).read_unaligned().to_le();
                *t[0].get_unchecked_mut((w & 0xff) as usize) += 1;
                *t[1].get_unchecked_mut(((w >> 8) & 0xff) as usize) += 1;
                *t[2].get_unchecked_mut(((w >> 16) & 0xff) as usize) += 1;
                *t[3].get_unchecked_mut(((w >> 24) & 0xff) as usize) += 1;
                *t[0].get_unchecked_mut(((w >> 32) & 0xff) as usize) += 1;
                *t[1].get_unchecked_mut(((w >> 40) & 0xff) as usize) += 1;
                *t[2].get_unchecked_mut(((w >> 48) & 0xff) as usize) += 1;
                *t[3].get_unchecked_mut((w >> 56) as usize) += 1;
                p = p.add(8);
                rem -= 8;
            }
            while rem > 0 {
                *t[0].get_unchecked_mut(*p as usize) += 1;
                p = p.add(1);
                rem -= 1;
            }
        }
    }

    #[inline(always)]
    fn entropy_from_tables(t: &[[u32; 256]; 4], n: usize) -> u32 {
        if n == 0 {
            return 0;
        }
        let n = n as u64;
        let ln = log2_fixed(n);
        let mut bits: u64 = 0;
        for i in 0..256 {
            let c = t[0][i] + t[1][i] + t[2][i] + t[3][i];
            if c > 0 {
                bits += c as u64 * (ln - log2_fixed(c as u64));
            }
        }
        (bits * 1000 / 1024 / n) as u32
    }

    /// Order-0 entropy in bits per byte, scaled by 1000 (8000 = random).
    pub fn entropy_milli(data: &[u8]) -> u32 {
        if data.is_empty() {
            return 0;
        }
        let mut t = [[0u32; 256]; 4];
        hist_add(&mut t, data);
        entropy_from_tables(&t, data.len())
    }

    /// Exact single-pass equivalent of `entropy_milli(&data[..data.len().min(sample)]) > thresh
    /// && entropy_milli(data) > thresh`: reuses the sample's histogram over the remaining tail
    /// so incompressible blocks are never scanned twice.
    pub fn is_high_entropy(data: &[u8], sample: usize, thresh: u32) -> bool {
        if data.is_empty() {
            return false;
        }
        let first = data.len().min(sample);
        let mut t = [[0u32; 256]; 4];
        hist_add(&mut t, &data[..first]);
        if entropy_from_tables(&t, first) <= thresh {
            return false;
        }
        if first == data.len() {
            return true;
        }
        hist_add(&mut t, &data[first..]);
        entropy_from_tables(&t, data.len()) > thresh
    }

    /// log2(x) * 1024, integer.
    fn log2_fixed(x: u64) -> u64 {
        let e = 63 - x.leading_zeros() as u64;
        // linear interpolation of the mantissa is accurate to ~0.09 bits, enough for a heuristic
        let frac = if e >= 10 { (x >> (e - 10)) & 1023 } else { (x << (10 - e)) & 1023 };
        e * 1024 + frac
    }

    /// Little-endian reads for hot loops (LZ parsing, LZ4), where the caller keeps the bytes
    /// inside `s`: positions with 4 (8) bytes after them. Checked only in debug builds.
    #[inline(always)]
    pub fn rd32(s: &[u8], i: usize) -> u32 {
        debug_assert!(i + 4 <= s.len());
        // safety: the caller keeps i + 4 <= s.len()
        unsafe { (s.as_ptr().add(i) as *const u32).read_unaligned() }.to_le()
    }

    #[inline(always)]
    pub fn rd64(s: &[u8], i: usize) -> u64 {
        debug_assert!(i + 8 <= s.len());
        // safety: the caller keeps i + 8 <= s.len()
        unsafe { (s.as_ptr().add(i) as *const u64).read_unaligned() }.to_le()
    }

    // ---------------------------------------------------------------- CRC-32 (slicing by 8)

    static CRC: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();

    fn crc_tables() -> &'static [[u32; 256]; 8] {
        CRC.get_or_init(|| {
            let mut t = [[0u32; 256]; 8];
            for i in 0..256u32 {
                let mut c = i;
                for _ in 0..8 {
                    c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
                }
                t[0][i as usize] = c;
            }
            for i in 0..256 {
                for k in 1..8 {
                    let p = t[k - 1][i];
                    t[k][i] = (p >> 8) ^ t[0][(p & 0xff) as usize];
                }
            }
            t
        })
    }

    pub fn crc32(data: &[u8]) -> u32 {
        !crc_update(!0, data)
    }

    /// Runs the CRC register `c` over `data`: 8-way carry-less multiply folding where the CPU
    /// has it (many times faster), else slicing by 8. Both give the same value.
    fn crc_update(c: u32, data: &[u8]) -> u32 {
        #[cfg(target_arch = "x86_64")]
        if data.len() >= 64 && has_clmul() {
            return unsafe { crc_clmul(c, data) };
        }
        crc_sw(c, data)
    }

    fn crc_sw(mut c: u32, data: &[u8]) -> u32 {
        let t = crc_tables();
        let mut chunks = data.chunks_exact(8);
        for ch in &mut chunks {
            let a = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) ^ c;
            let b = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
            c = t[7][(a & 0xff) as usize]
                ^ t[6][((a >> 8) & 0xff) as usize]
                ^ t[5][((a >> 16) & 0xff) as usize]
                ^ t[4][(a >> 24) as usize]
                ^ t[3][(b & 0xff) as usize]
                ^ t[2][((b >> 8) & 0xff) as usize]
                ^ t[1][((b >> 16) & 0xff) as usize]
                ^ t[0][(b >> 24) as usize];
        }
        for &b in chunks.remainder() {
            c = t[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
        }
        c
    }

    /// Carry-less multiply CRC available (x86-64 with PCLMULQDQ).
    pub fn has_clmul() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            static H: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *H.get_or_init(|| std::arch::is_x86_feature_detected!("pclmulqdq") && std::arch::is_x86_feature_detected!("sse4.1"))
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// CRC-32 by 8-way (128-byte) unrolled carry-less multiply folding (Intel bit-reflected
    /// CRC-32 polynomial), then 4-way -> 1-way -> Barrett reduction; tail (< 16 bytes) via
    /// `crc_sw`. Needs >= 64 bytes.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "pclmulqdq,sse2,sse4.1")]
    unsafe fn crc_clmul(c: u32, mut data: &[u8]) -> u32 {
        use std::arch::x86_64::*;
        const K128_1: i64 = 0x1_e88e_f372; // x^(1024+32) mod P (bit-reflected)
        const K128_2: i64 = 0x1_4a7f_e880; // x^(1024-32) mod P (bit-reflected)
        const K1: i64 = 0x1_5444_2bd4;     // x^(512+32)
        const K2: i64 = 0x1_c6e4_1596;     // x^(512-32)
        const K3: i64 = 0x1_7519_97d0;     // x^(128+32)
        const K4: i64 = 0x0_ccaa_009e;     // x^(128-32)
        const K5: i64 = 0x1_63cd_6124;     // x^64
        const P: i64 = 0x1_DB71_0641;
        const U: i64 = 0x1_F701_1641;
        #[inline(always)]
        unsafe fn get(d: &mut &[u8]) -> __m128i {
            let r = unsafe { _mm_loadu_si128(d.as_ptr() as *const __m128i) };
            *d = &d[16..];
            r
        }
        #[inline(always)]
        unsafe fn fold(a: __m128i, b: __m128i, k: __m128i) -> __m128i {
            unsafe { _mm_xor_si128(_mm_xor_si128(b, _mm_clmulepi64_si128(a, k, 0x00)), _mm_clmulepi64_si128(a, k, 0x11)) }
        }
        unsafe {
            let k12 = _mm_set_epi64x(K2, K1);
            let (mut x3, mut x2, mut x1, mut x0) = if data.len() >= 128 {
                let mut x7 = _mm_xor_si128(get(&mut data), _mm_cvtsi32_si128(c as i32));
                let mut x6 = get(&mut data);
                let mut x5 = get(&mut data);
                let mut x4 = get(&mut data);
                let mut x3 = get(&mut data);
                let mut x2 = get(&mut data);
                let mut x1 = get(&mut data);
                let mut x0 = get(&mut data);
                let k128 = _mm_set_epi64x(K128_2, K128_1);
                while data.len() >= 128 {
                    x7 = fold(x7, get(&mut data), k128);
                    x6 = fold(x6, get(&mut data), k128);
                    x5 = fold(x5, get(&mut data), k128);
                    x4 = fold(x4, get(&mut data), k128);
                    x3 = fold(x3, get(&mut data), k128);
                    x2 = fold(x2, get(&mut data), k128);
                    x1 = fold(x1, get(&mut data), k128);
                    x0 = fold(x0, get(&mut data), k128);
                }
                (fold(x7, x3, k12), fold(x6, x2, k12), fold(x5, x1, k12), fold(x4, x0, k12))
            } else {
                let x3 = _mm_xor_si128(get(&mut data), _mm_cvtsi32_si128(c as i32));
                let x2 = get(&mut data);
                let x1 = get(&mut data);
                let x0 = get(&mut data);
                (x3, x2, x1, x0)
            };
            while data.len() >= 64 {
                x3 = fold(x3, get(&mut data), k12);
                x2 = fold(x2, get(&mut data), k12);
                x1 = fold(x1, get(&mut data), k12);
                x0 = fold(x0, get(&mut data), k12);
            }
            let k34 = _mm_set_epi64x(K4, K3);
            let mut x = fold(x3, x2, k34);
            x = fold(x, x1, k34);
            x = fold(x, x0, k34);
            while data.len() >= 16 {
                x = fold(x, get(&mut data), k34);
            }
            // 128 -> 64 bits
            let lo32 = _mm_set_epi32(0, 0, 0, !0);
            let x = _mm_xor_si128(_mm_clmulepi64_si128(x, k34, 0x10), _mm_srli_si128(x, 8));
            let x = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(x, lo32), _mm_set_epi64x(0, K5), 0x00), _mm_srli_si128(x, 4));
            // Barrett reduction 64 -> 32 bits
            let pu = _mm_set_epi64x(U, P);
            let t1 = _mm_clmulepi64_si128(_mm_and_si128(x, lo32), pu, 0x10);
            let t2 = _mm_clmulepi64_si128(_mm_and_si128(t1, lo32), pu, 0x00);
            let r = _mm_extract_epi32(_mm_xor_si128(x, t2), 1) as u32;
            crc_sw(r, data)
        }
    }

    /// CRC-32 of A||B from crc(A), crc(B) and len(B) (zlib's crc32_combine: multiply by
    /// x^(8*len_b) in GF(2), by repeated squaring of the "one zero byte" operator).
    pub fn crc32_combine(crc_a: u32, crc_b: u32, len_b: u64) -> u32 {
        fn times(m: &[u32; 32], mut v: u32) -> u32 {
            let mut s = 0;
            let mut i = 0;
            while v != 0 {
                if v & 1 != 0 {
                    s ^= m[i];
                }
                v >>= 1;
                i += 1;
            }
            s
        }
        fn square(m: &[u32; 32]) -> [u32; 32] {
            let mut r = [0u32; 32];
            for (i, x) in r.iter_mut().enumerate() {
                *x = times(m, m[i]);
            }
            r
        }
        if len_b == 0 {
            return crc_a;
        }
        // operator for one zero bit
        let mut odd = [0u32; 32];
        odd[0] = 0xEDB8_8320;
        for (i, x) in odd.iter_mut().enumerate().skip(1) {
            *x = 1 << (i - 1);
        }
        let mut even = square(&odd); // 2 bits
        odd = square(&even); // 4 bits
        let mut c = crc_a;
        let mut len = len_b;
        loop {
            even = square(&odd);
            if len & 1 != 0 {
                c = times(&even, c);
            }
            len >>= 1;
            if len == 0 {
                break;
            }
            odd = square(&even);
            if len & 1 != 0 {
                c = times(&odd, c);
            }
            len >>= 1;
            if len == 0 {
                break;
            }
        }
        c ^ crc_b
    }

    /// CRC-32 computed over 4 MiB pieces in parallel (same value as `crc32`).
    pub fn crc32_par(data: &[u8], threads: usize) -> u32 {
        const PIECE: usize = 4 << 20;
        if data.len() <= PIECE || threads <= 1 {
            return crc32(data);
        }
        let pieces: Vec<&[u8]> = data.chunks(PIECE).collect();
        let crcs = crate::par::map(&pieces, threads, |p| crc32(p));
        let mut c = crcs[0];
        for (p, &x) in pieces.iter().zip(&crcs).skip(1) {
            c = crc32_combine(c, x, p.len() as u64);
        }
        c
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn crc_combine_matches() {
            let v: Vec<u8> = (0..20_000_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
            assert_eq!(crc32_par(&v, 8), crc32(&v));
            let (a, b) = v.split_at(12345);
            assert_eq!(crc32_combine(crc32(a), crc32(b), b.len() as u64), crc32(&v));
        }

        #[test]
        fn crc_hw_matches_table() {
            let v: Vec<u8> = (0..100_000u32).map(|i| (i.wrapping_mul(2654435761) >> 11) as u8).collect();
            for len in (0..300).chain([1000, 4095, 4096, 4097, 65_537, 100_000]) {
                assert_eq!(!crc_update(!0, &v[..len]), !crc_sw(!0, &v[..len]), "len {len}");
            }
        }

        #[test]
        fn crc_known() {
            assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        }

        #[test]
        fn high_entropy_matches_two_pass() {
            let mut x = 1u64;
            let rand: Vec<u8> = (0..100_000)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                })
                .collect();
            let mut mixed = rand.clone();
            mixed[60_000..].fill(0x41);
            for data in [&rand[..], &mixed[..], &b"aaaaabbbbbccccc"[..], &[]] {
                for &sample in &[1024usize, 32_768, 65_536, 1 << 20] {
                    for &thresh in &[0u32, 4000, 7900, 7990, 8000] {
                        let s = &data[..data.len().min(sample)];
                        let want = entropy_milli(s) > thresh && entropy_milli(data) > thresh;
                        assert_eq!(is_high_entropy(data, sample, thresh), want);
                    }
                }
            }
        }
    }
}
