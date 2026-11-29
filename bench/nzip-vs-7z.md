# nzip vs 7-Zip LZMA2 Ultra

Max mode measured 2026-11-27 (commit 5e265a0), fast mode 2026-11-29 (working tree on top of
5e265a0, not committed yet).
7-Zip numbers are the fixed reference in [7z-ultra.md](7z-ultra.md) (7z was not re-run).

- Machine: AMD Ryzen 9 3900X (12 cores / 24 threads), files in page cache, output on tmpfs.
- nzip defaults: `--cpu 99`, `--gpu 99`, `--ram 99`, `--priority low`.
- Compress: `nzip -c [--fast] -f <folder> -o out.nz`, wall clock (fast: best of 3, max: 1 run).
- Decompress: `nzip -t out.nz` (test, no files written), the same as the reference `7z t`.
- Every archive was also extracted with `nzip -d` and compared with `diff -r`: all identical.
- Sizes vs 7z: negative = smaller than 7z (better).

## Max mode (default)

| Set | 7z bytes | nzip bytes | vs 7z | 7z compress | nzip compress | 7z decompress | nzip decompress |
|---|---:|---:|---:|---:|---:|---:|---:|
| obj | 72,980,940 | 60,667,441 | **-16.9%** | 41.24 s | **28.25 s** | 1.05 s | **1.03 s** |
| incr | 239,233,439 | 249,098,422 | +4.1% | 37.69 s | **28.25 s** | 2.61 s | **2.55 s** |
| exe | 156,142,573 | 154,052,740 | **-1.3%** | 46.31 s | **21.84 s** | **1.56 s** | 1.67 s |
| jar | 639,777,998 | 279,321,437 | **-56.3%** | 31.71 s | **27.85 s** | **3.76 s** | 3.78 s |

## Fast mode (`--fast`)

Updated 2026-11-29 (archive version 12; best of 3, every archive extracted and diffed).

| Set | 7z bytes | nzip bytes | vs 7z | 7z compress | nzip compress | 7z decompress | nzip decompress |
|---|---:|---:|---:|---:|---:|---:|---:|
| obj | 72,980,940 | 88,769,244 | +21.6% | 41.24 s | **0.58 s** (72x) | 1.05 s | **0.11 s** |
| incr | 239,233,439 | 366,097,814 | +53.0% | 37.69 s | **0.77 s** (49x) | 2.61 s | **0.20 s** |
| exe | 156,142,573 | 208,313,126 | +33.4% | 46.31 s | **0.78 s** (59x) | 1.56 s | **0.15 s** |
| jar | 639,777,998 | 504,347,996 | **-21.2%** | 31.71 s | **0.57 s** (56x) | 3.76 s | **0.16 s** |

### Fast mode 2026-11-29 vs 2026-11-27 (back to back, same machine state)

| Set | Size before | Size now | Change | Compress before | Compress now | Decompress before | Decompress now |
|---|---:|---:|---:|---:|---:|---:|---:|
| obj | 94,057,392 | 88,769,244 | **-5.6%** | 0.584 s | 0.575 s | 0.110 s | 0.111 s |
| incr | 372,774,609 | 366,097,814 | **-1.8%** | 0.903 s | **0.774 s** | 0.193 s | 0.201 s |
| exe | 214,664,240 | 208,313,126 | **-3.0%** | 0.814 s | **0.782 s** | 0.163 s | **0.148 s** |
| jar | 505,256,762 | 504,347,996 | -0.2% | 0.565 s | 0.570 s | 0.150 s | 0.155 s |
| world | 81,919,266 | 81,910,265 | -0.01% | 0.097 s | 0.093 s | 0.029 s | 0.030 s |
| Minecraft NBT (68 MB, raw chunks of `r.3.44.mca`) | 11,247,215 | 10,872,201 | **-3.3%** | 0.083 s | 0.085 s | | |

What changed:
- One Huffman token per match for (run bucket, length bucket, repeat index or new
  distance), so the coder sees how they go together; 13-bit codes; code-length tables
  with zero runs (most of the 1024 tokens are unused in a block).
- Hash table entries carry check bits next to the position: most wrong candidates are
  rejected without loading their bytes. The next position's slots are prefetched.
- Per-thread hash tables reused from block to block; bit writers without zero-filled
  buffers.
- With the time saved: a second lazy step for matches shorter than 16.
- Speed calibration: the first fast compression on a computer times 23 / 17 / 11 threads on
  generated data (about 1.6 s, once) and saves the fastest in `nzip.cfg` next to the
  program; `nzip --calibrate` measures again, `-T` / `--cpu` override it. Here: 23 threads
  (1018 MB/s vs 985 at 17, 802 at 11). Fast archives are byte-identical at any thread
  count (checked at 5, 12 and 23), so this only changes speed.

## Minecraft world sample (`data/bench/world`, no 7z reference)

The largest file of each type from the world folder, 83,376,780 bytes in 13 files:
region file `r.3.44.mca` (14 MB), `DistantHorizons.sqlite` (69 MB, its LOD data is
XZ-compressed inside the database), and the .dat, .dat_old, .json, .sc, .zip, .conf,
.txt, .lock, .bak, .gitignore and .gitattributes files.

| Mode | Before (9133381) | 2026-11-27 | 2026-11-29 | Compress | Decompress |
|---|---:|---:|---:|---:|---:|
| max | 81,409,141 | 78,517,783 | **78,489,704** (-3.6%) | 3.36 s | 0.57 s |
| fast | 81,919,266 | 81,919,266 | **81,910,265** | 0.09 s | 0.03 s |

On the region file alone, max mode now gives 10.23 MB instead of 12.90 MB. Its 1024
chunks are zlib streams, which rezip now finds and rebuilds bit for bit.

## Fast mode 2026-11-27 round vs commit 9133381

Same machine state, back to back (best of 3, output byte-identical):

| Set | Before | Now |
|---|---:|---:|
| obj | 0.668 s | **0.620 s** |
| incr | 0.970 s | 0.971 s |
| exe | 0.913 s | **0.887 s** |
| jar | 0.715 s | **0.653 s** |
| world | 0.112 s | 0.108 s |

## Changes in this round

- Rezip finds zlib streams (header 78 01/5E/9C/DA, Adler-32 trailer checked): Minecraft
  region chunks, PDF / git objects. Max mode only; in fast mode the rebuild costs far
  more than it gains (jar decode 0.63 s -> 10.5 s), so it stays a dev option (`NZ_FREZIP`).
- Compression reads each block on its own worker (no single reader thread), blocks are
  written on a writer thread, and more finished blocks may wait behind a slow one.
- Dedup: per-thread read buffers, four-lane gear hash, parallel index / segment building,
  faster chunk keys. Same chunks and archives as before.
- Huffman bit writer with fixed buffers and four literal writers in registers.
- `--priority low|idle|normal`, default `low` (Linux: nice 10 + I/O best effort 7;
  Windows: BELOW_NORMAL). Cost on an idle machine: fast 0-3%, max incr about 4%.

## Still behind 7z

- incr size: +4.1%.
- exe decompress: 1.67 s vs 1.56 s; jar decompress 3.78 s vs 3.76 s (within run-to-run
  noise; earlier runs gave 3.67-3.94 s).
