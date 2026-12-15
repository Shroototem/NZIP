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

/// Decode buffers: up to 256, of 64 KB or more.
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

/// A zero-filled buffer of `len` bytes.
pub fn zeroed(len: usize) -> Vec<u8> {
    let mut v = take(len);
    v.resize(len, 0);
    v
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
