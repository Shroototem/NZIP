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
