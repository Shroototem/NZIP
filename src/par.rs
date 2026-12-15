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

