//! Minimal scoped thread pool helpers (std only).

use std::sync::Mutex;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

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

fn take() -> bool {
    let mut f = FREE.load(Ordering::Relaxed);
    while f > 0 {
        match FREE.compare_exchange_weak(f, f - 1, Ordering::Acquire, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(v) => f = v,
        }
    }
    false
}

fn give() {
    FREE.fetch_add(1, Ordering::Release);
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
    let mut spins = 0u32;
    while !take() {
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }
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
        if helper {
            // wait for a free core, unless the work is gone
            let mut spins = 0u32;
            while !take() {
                if next.load(Ordering::Relaxed) >= n {
                    return;
                }
                spins += 1;
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
            }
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

/// Helper threads that stay: `map` and `for_chunks` used to spawn their helpers on every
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
            drop(q);
            for _ in 0..spawn {
                let _ = std::thread::Builder::new().name("nz-pool".into()).spawn(worker);
            }
            CV.notify_all();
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
    let run = |helper: bool| {
        drain(&next, n, helper, |i| {
            **slots[i].lock().unwrap() = Some(f(&items[i]));
            fin.fetch_add(1, Ordering::Release);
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

/// Run `f(index, chunk)` over mutable chunks in parallel.
#[allow(dead_code)]
pub fn for_chunks<T: Send>(chunks: Vec<&mut [T]>, threads: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    with_token(|| {
        let work: Vec<Mutex<Option<&mut [T]>>> = chunks.into_iter().map(|c| Mutex::new(Some(c))).collect();
        let next = AtomicUsize::new(0);
        let n = work.len();
        let run = |helper: bool| drain(&next, n, helper, |i| f(i, work[i].lock().unwrap().take().unwrap()));
        let mut h = pool::Helpers::start(&run, threads.clamp(1, n.max(1)) - 1);
        run(false);
        h.join();
    })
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
    use std::collections::BTreeMap;
    use std::sync::mpsc;
    let workers = workers.max(1);
    let (job_tx, job_rx) = mpsc::channel::<(usize, J)>();
    let (res_tx, res_rx) = mpsc::channel::<(usize, R)>();
    let job_rx = Mutex::new(job_rx);
    give();
    let r = std::thread::scope(|s| {
        for _ in 0..workers {
            let res_tx = res_tx.clone();
            let (job_rx, work) = (&job_rx, &work);
            std::thread::Builder::new().name("nz-work".into()).spawn_scoped(s, move || {
                loop {
                    let job = job_rx.lock().unwrap().recv();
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
            }).expect("spawn");
        }
        drop(res_tx);
        let mut sent = 0usize;
        let mut out = 0usize;
        let mut parked: BTreeMap<usize, R> = BTreeMap::new();
        let mut eof = false;
        let res = (|| -> std::io::Result<()> {
            loop {
                while !eof && sent - out - parked.len() < workers && parked.len() < ahead {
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
                parked.insert(i, r);
                while let Some(r) = parked.remove(&out) {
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

/// Runs `f` (a wait: a lock, a GPU job) without this thread's CPU token, so another
/// thread can compute meanwhile; takes a token again before returning.
#[cfg(feature = "tune")]
#[allow(dead_code)] // for the GPU code (not wired in yet)
pub fn idle<R>(f: impl FnOnce() -> R) -> R {
    give();
    let r = f();
    let mut spins = 0u32;
    while !take() {
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }
    r
}
