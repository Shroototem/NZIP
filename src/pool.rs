//! Reused byte buffers for decoding. Every block used to get fresh memory and give it back
//! after: the kernel then zeroed and mapped new pages and unmapped old ones while all decode
//! threads waited on the same memory map, so more threads only meant more waiting.

use std::sync::{Arc, Mutex};

/// Buffers smaller than this are not worth keeping.
const MIN: usize = 64 << 10;
/// Most buffers kept.
const MAX: usize = 256;

static FREE: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for at least `cap` bytes (the smallest kept one that fits).
pub fn take(cap: usize) -> Vec<u8> {
    if cap >= MIN {
        let mut f = FREE.lock().unwrap();
        let best = f.iter().enumerate().filter(|(_, v)| v.capacity() >= cap).min_by_key(|(_, v)| v.capacity()).map(|(i, _)| i);
        if let Some(i) = best {
            let mut v = f.swap_remove(i);
            v.clear();
            return v;
        }
    }
    Vec::with_capacity(cap)
}

/// A zero-filled buffer of `len` bytes.
pub fn zeroed(len: usize) -> Vec<u8> {
    let mut v = take(len);
    v.resize(len, 0);
    v
}

/// Hands a buffer back for reuse.
pub fn give(v: Vec<u8>) {
    if v.capacity() >= MIN {
        let mut f = FREE.lock().unwrap();
        if f.len() < MAX {
            f.push(v);
        }
    }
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
