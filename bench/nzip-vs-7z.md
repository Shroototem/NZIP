# nzip vs 7-Zip LZMA2 Ultra

Max mode measured 2026-11-27 (commit 5e265a0), fast mode 2026-11-30 (working tree on top of
736d062, archive version 13, not committed yet).
7-Zip numbers are the fixed reference in [7z-ultra.md](7z-ultra.md) (7z was not re-run).

**2026-11-30: max mode was removed; fast mode is the only mode** (archive version 14, same
output as the fast numbers below, one header byte shorter). The max-mode tables below are
history. Release binary 1.58 MB -> 0.79 MB. Decoding now runs one block per thread with a
CPU token (the old 4x tokenless decode workers were a max-mode leftover): obj 0.130 ->
0.108 s, incr 0.228 -> 0.208 s, exe 0.189 -> 0.170 s, jar 0.191 -> 0.187 s.

- Machine: AMD Ryzen 9 3900X (12 cores / 24 threads), files in page cache, output on tmpfs.
- nzip defaults: `--cpu 99`, `--ram 99`, `--disk 99`, `--priority low` (`--disk` added 2026-11-30; earlier rows ran without it).
- Compress: `nzip a -f <folder> out.nz`, wall clock (fast: best of 3, max: 1 run).
- Decompress: `nzip t out.nz` (test, no files written), the same as the reference `7z t`.
- Every archive was also extracted with `nzip x` and compared with `diff -r`: all identical.
- Commands before 2026-12-02 were `-c`, `-t` and `-d` (now `a`, `t` and `x`); the sections
  below keep the names used at the time.
- Sizes vs 7z: negative = smaller than 7z (better).

## 2026-12-01 Adaptive sequence coding (archive version 18)

Matches are now range coded with adaptive probabilities (src/seqc.rs: LZMA-style length
and distance models; contexts = previous match kind, previous literal run, match position
mod 8 for lengths and mod 4 for the kind). Literals stay Huffman. The goal is now speed
equal to the drive first, then size: Magicraft sits on a SATA SSD (Samsung 870 EVO, btrfs
zstd), where reading it cold takes 2.32 s and a plain copy to the SSD plus `sync` 3.6-4.2 s.

| Magicraft | version 17 | version 18 |
|---|---|---|
| size | 644,569,059 | 628,483,984 (-2.5%) |
| vs 7z | +13.1% | +10.3% |
| compress, cold cache (median of 3) | 2.70 s | 2.70 s |
| extract to the SSD + `sync` (median of 3) | 3.73 s | 3.68 s |
| compress, warm (median of 5) | 1.58 s | 1.64 s |
| extract to tmpfs, warm | 0.854 s | 0.917 s |
| test `-t`, warm | 0.382 s | 0.58 s |

Lodestone (files in page cache, median of 5; every set smaller, all pass `-t`):

| Set | v17 size | v18 size | v17 s | v18 s |
|---|---|---|---|---|
| ar | 108,295,531 | 105,319,163 | 0.520 | 0.570 |
| exe | 198,482,241 | 197,352,097 | 0.700 | 0.800 |
| exebig | 237,471,825 | 235,567,717 | 0.770 | 0.900 |
| incr | 342,329,878 | 341,494,190 | 0.670 | 0.770 |
| jar | 479,044,830 | 479,039,933 | 0.530 | 0.550 |
| media | 743,791,761 | 743,735,099 | 0.690 | 0.670 |
| obj | 77,185,817 | 73,314,074 | 0.520 | 0.540 |
| rlib | 194,105,094 | 188,616,413 | 0.630 | 0.700 |
| rmeta | 272,413,962 | 267,480,452 | 0.690 | 0.770 |
| so | 177,905,294 | 174,702,923 | 0.620 | 0.690 |
| text | 27,951,794 | 27,633,444 | 0.260 | 0.300 |

Measured and dropped:
* LZMA-class size at this speed: an own LZMA1-format coder with an optimal parse reaches
  566-569 MB on Magicraft's stream but needs hundreds of times nzip's CPU; GPU hash-sort
  match finding (RTX 5060 Ti) spent more on candidate checks and transfers than nzip's
  whole run.
* Huge files last in the archive: compress -0.16 s, extract about +0.5 s.
* Smaller rounds (64 / 32 MB): no faster, 32 MB +2.5% size.
* Literal Huffman tables per section with a chosen context: -0.8%.
* DXT texture plane split (from the Texture2D records): DXT5 -3.5%, DXT1 -7%, RGBA32
  worse; about -1.1% overall, not done yet.
* Position context for distance slots / low bits, faster adaptation: larger.

## 2026-12-01 Unity bundles stored unpacked (archive version 17)

Magicraft (a Unity game folder, 2,331,137,712 bytes, 498 files; the user's own 7z Ultra
archive is the reference, 569,728,880 bytes). UnityFS bundles with LZ4 blocks are stored
unpacked (manifest kind 5) when every block packs back byte for byte with the LZ4 1.9
default encoder (checked at compress time); extraction rebuilds them. Unpacked bundle bytes
take part in dedup and LZ like any other data. Files without an extension (mostly bundles)
now sort after the others, so rebuilding them on extraction runs beside the big data files
instead of delaying them.

| Magicraft | before (b3274de) | now | 7z Ultra |
|---|---|---|---|
| size | 692,604,826 | 644,569,059 (-6.9%) | 569,728,880 |
| vs 7z | +21.6% | +13.1% | |
| compress (reported, median of 9) | 1.30 s | 1.39 s (+7%) | |
| compress, bundles left packed | 1.30 s | 1.25 s (-4%), 692.6 MB | |
| extract `-d` (median of 9) | 0.802 s | 0.825 s (+3%) | |
| test `-t` (median of 9) | 0.350 s | 0.351 s | |

Speed work in this round (output byte-identical everywhere):
- gear hash loop for dedup chunking: with the shift in a register the loop ran out of
  registers and kept one hash on the stack (store + load in its dependency chain every
  byte); a constant shift and the rare candidate path out of line: 1.8 -> 2.1 GB/s.
- `entropy_milli` counts into four tables (a run of one value no longer waits on its own
  count).
- the pack-back check no longer packs the block again: it runs the LZ4 coder's search and
  checks each sequence it would write against the block's next one (match bytes are equal
  by construction, so only the end of each match is checked). Same answer as packing again
  on all 5,136 real blocks: 1.28 -> 1.68 GB/s.
- lodestone sets: 2-6% faster compress, byte-identical.

The remaining +7% is work unpacked bundles bring (user CPU 22.7 -> 25.2 s with the same
build): the pack-back check, LZ4 decode, chunking and copying 484 MB more stream. LZ coding
itself barely grows (unpacked bundle bytes code fast). Tried without gain: waking token
waiters with a condvar instead of 200 us polls, more parallel page-cache reads (2/4/8),
token-free bundle unpacking, per-block BC texture transforms (-0.8% on resources.assets.resS
at best per 4 MB block, worse applied to the whole file), the Finder prefetch reuse.

Not closed: the remaining 75 MB to 7z is mostly the BC texture file (resources.assets.resS,
1.4 GB) and the programs, where LZMA's position-aware literal coding and BCJ2 win. Per-block
literal context modes were estimated at about 3% of literal bytes overall.

## 2026-12-01 writer queue counts held memory (extraction)

Counters in a recorded `-d` of the full lodestone archive (107.3 GB): the thread handing
decoded data to the writers waited for queue room 150 of 188 s while the 5 writers sat idle
388 thread-seconds. The queue cap (256 MB here) counted bytes copied from files already
written, which hold no memory, so a big file made of copies (debug .rlib files) filled the
queue for one writer. Copies now count a sixteenth against the cap; picking the least busy
writer still counts their full work.

Full lodestone `-d` to the SATA SSD (one recorded run each): 188.5 s -> 175.9 s (-6.7%,
610 MB/s). The .rlib stretch went from 38-68% disk busy to 90-96%. The 11 small sets have no
big files made of copies and are within noise. rlib, incr, exe, rmeta and obj were compared
with `diff -r`: identical.

Left: a stretch of small .o files copying from files whose writes are still queued on
another writer (about 20 s, disk 57-67% busy). Sending such files to their source's writer
was tried: exe -19% but obj +18%, rmeta +21% (files pile up on one writer); not kept.

## 2026-12-01 shared writeback budget (extraction)

A recorded `-d` of the full lodestone archive (185 s, 579 MB/s) had the SSD fully busy only
about 45 s of the time; elsewhere it sat 40-85% busy with only 3-6 requests queued. The 128 MB
writeback bound was split evenly over the writer threads (6 here), so one big file being
written alone had only about 21 MB on its way. Now the 128 MB is shared: a writer may go past
its share while all writers together stay under 128 MB (peak dirty + writeback 133-147 MB,
before 42-87 MB). `-d` to the SSD including the final `sync`, median of 3 vs c313eb3:
exebig 1.672 -> 1.412 s (-16%), obj 1.159 -> 0.989 (-15%), so 1.381 -> 1.289 (-7%),
text 1.227 -> 1.178 (-4%), rmeta 1.449 -> 1.389 (-4%), jar 2.158 -> 2.074 (-4%),
ar 1.583 -> 1.543 (-3%). exebig, obj, jar and text compared with `diff -r`: identical.

## 2026-12-01 round memory, overlapped planning, faster extraction to disk (archive version 16, format unchanged)

From one recorded run of the full ~100 GB lodestone folder (disk and CPU every 100 ms):
- every round is read once into memory (8 IO threads, no CPU tokens) and the block workers
  pack from that memory (no second read from the page cache); it is freed as soon as its
  last bytes are packed, held up to an eighth of the RAM budget;
- a loader thread reads, finds duplicates in and chunks the next round while the planner
  looks up and checks the current one;
- read-ahead takes 8 MB pieces in stream order and stays within the round being read until
  that round is in memory, then runs ahead (256 MB, doubling up to an eighth of the RAM
  budget while the loader still finds bytes missing although the read-ahead was waiting);
- the dedup lookup builds its keys and shards in one pass, and the folder scan is parallel;
- extraction: the bounded-writeback calls (`sync_file_range`) moved from the writer threads
  to one helper thread per writer. On btrfs with compression, starting writeback took as long
  as the write itself (exebig: 1.14 s of the writer's 1.79 s). Same bound: 128 MB on its way
  at most (peak dirty + writeback during exebig: 24 MB before, 39 MB now; 1.3 GB without
  bounded writeback).

Same or smaller output on every set (text -0.23%). Medians vs dc7d8d4 (version 16): cold = 3
interleaved runs with file pages evicted, warm = 5 interleaved runs, `-d` = 3 interleaved runs
extracting to the SATA SSD (btrfs zstd:3). All sets pass `-t`; obj, jar and exebig were also
compressed and extracted on the SSD and compared with `diff -r`.

| Set | Size before | Size now | Cold | Warm | `-d` to SSD before | `-d` now | `-d` change |
|---|---:|---:|---:|---:|---:|---:|---:|
| obj | 77,185,817 | 77,185,817 | -3.2% | -7.4% | 0.772 s | 0.697 s | -9.7% |
| jar | 479,051,580 | 479,044,830 | -5.3% | -5.3% | 2.070 s | 1.979 s | -4.4% |
| exe | 198,482,241 | 198,482,241 | +0.8% | +1.1% | 1.845 s | 1.458 s | -21.0% |
| text | 28,017,524 | 27,951,794 | -35.9% | -40.6% | 0.829 s | 0.662 s | -20.1% |
| exebig | 237,471,825 | 237,471,825 | -6.8% | -6.5% | 1.873 s | 1.188 s | -36.6% |
| media | 743,799,352 | 743,791,761 | -1.8% | -5.1% | 2.057 s | 1.996 s | -3.0% |
| so | 177,905,294 | 177,905,294 | -5.5% | -9.4% | 1.032 s | 0.914 s | -11.4% |
| incr | 342,329,878 | 342,329,878 | -5.1% | -1.2% | 2.041 s | 1.607 s | -21.3% |
| rlib | 194,105,094 | 194,105,094 | -4.6% | -4.4% | 1.004 s | 1.000 s | -0.4% |
| rmeta | 272,414,936 | 272,413,962 | -11.0% | -2.3% | 1.169 s | 1.114 s | -4.7% |
| ar | 108,295,531 | 108,295,531 | -8.3% | +0.5% | 1.493 s | 1.238 s | -17.1% |

jar, media and incr now keep the SATA SSD 100% busy while extracting (~520 MB/s written), so
they are at the disk's limit. `-t` (no files written) and `-d` to tmpfs did not change: the
decoder takes 0.05-0.21 s per set, so extracting to a real disk is all disk time.

## 2026-12-01 disk read-ahead and huge-file parts (archive version 16)

Every file byte was already read from disk once (the second read, by the block workers,
hits the page cache), but the disk sat idle while each round was planned. Now:
- a read-ahead thread asks the kernel (`posix_fadvise WILLNEED`, Linux) to load the next
  256 MB of files while the current round is planned. It needs no CPU token, so packing
  threads no longer hold disk reads back;
- files over 256 MB go into the stream in equal parts of at most 128 MB, one round each
  (manifest kind 3 with pieces ending early, then kind 4 = more pieces of that file), so
  packing starts long before such a file is read. Before, a 1.3 GB file was read and
  chunked whole before any block of it was packed.

Cold = file pages evicted first (`posix_fadvise DONTNEED`), read from the SATA SSD (btrfs
zstd:3). Median of 3 cold and 5 warm interleaved runs vs 7f76b33. Every set passes `-t`;
exebig, exe, media and a synthetic folder (a 300 MB file with repeats across its parts,
its duplicate, a second big file copying from it, small and empty files) were extracted
with `-d` and compared with `diff -r`.

| Set | Size before | Size now | Cold before | Cold now | Change | Warm change |
|---|---:|---:|---:|---:|---:|---:|
| obj | 77,185,817 | 77,185,817 | 0.834 s | 0.765 s | -8.3% | +1.9% |
| jar | 479,051,580 | 479,051,580 | 2.009 s | 1.946 s | -3.1% | 0.0% |
| exe | 198,559,960 | 198,482,241 | 1.076 s | 1.053 s | -2.1% | +2.2% |
| text | 28,017,524 | 28,017,524 | 0.622 s | 0.576 s | -7.4% | +5.2% |
| exebig | 237,471,284 | 237,471,825 | 1.393 s | 1.262 s | -9.4% | -7.4% |
| media | 743,799,279 | 743,799,352 | 2.150 s | 2.018 s | -6.1% | -1.5% |
| so | 178,064,993 | 177,905,294 | 1.052 s | 1.008 s | -4.2% | +0.3% |
| incr | 342,329,056 | 342,329,878 | 1.626 s | 1.626 s | 0.0% | -2.9% |
| rlib | 194,105,094 | 194,105,094 | 1.013 s | 1.006 s | -0.7% | -0.2% |
| rmeta | 272,414,936 | 272,414,936 | 1.314 s | 1.228 s | -6.5% | +1.3% |
| ar | 108,295,531 | 108,295,531 | 1.420 s | 1.422 s | +0.1% | +2.1% |

Smaller exe/so: ELF section cuts now follow the file size, not its size after dedup.
Warm changes under about 3% are within run-to-run noise.

## 2026-12-01 faster LZ coding (archive version 15, output byte-identical)

The parser now builds the literal streams and every symbol count as it emits each match,
so the coder's separate passes (literal split, symbol counting) are gone. The bit writer
stores 64 bits at a time with up to four codes per store, the Huffman tables are flat, and
length-limited code lengths are counted without walking the package tree. Every archive is
byte-identical to 0c0dda4. Median of 5 interleaved runs vs 0c0dda4; `-t` timings are
unchanged (the decoder was not touched).

| Set | Size | Compress before | Compress now | Change |
|---|---:|---:|---:|---:|
| obj | 77,185,817 | 0.632 s | 0.609 s | -3.5% |
| incr | 342,329,056 | 0.809 s | 0.765 s | -5.5% |
| exe | 198,559,960 | 0.795 s | 0.763 s | -4.0% |
| jar | 479,051,580 | 0.666 s | 0.612 s | -8.1% |
| ar | 108,295,531 | 0.568 s | 0.535 s | -5.8% |
| exebig | 237,471,284 | 0.973 s | 0.922 s | -5.2% |
| media | 743,799,279 | 0.930 s | 0.856 s | -7.9% |
| rlib | 194,105,094 | 0.699 s | 0.671 s | -4.0% |
| rmeta | 272,414,936 | 0.801 s | 0.757 s | -5.5% |
| so | 178,064,993 | 0.706 s | 0.689 s | -2.5% |
| text | 28,017,524 | 0.478 s | 0.473 s | -1.1% |

LZ CPU on exe went from 11.6 to about 10.3 CPU-s; what is left is mostly match finding,
which waits on memory.

## 2026-11-30 size round 5 (archive version 15, format unchanged)

Dedup no longer drops short copies of low-entropy bytes (the `worth` rule was made for
max mode's LZ, which coded zeros and padding almost for free; for the fast LZ any copy is
cheaper). Every confirmed copy is kept. Median of 9 interleaved compress runs vs 1f8158f;
every set extracted with `-d` and compared byte for byte (Linux, and text/so with the
Windows exe under Wine).

| Set | Before | Now | Size | Compress before | Compress now |
|---|---:|---:|---:|---:|---:|
| obj | 78,006,343 | 77,185,817 | -1.05% | 0.611 s | 0.597 s |
| incr | 342,700,844 | 342,329,056 | -0.11% | 0.759 s | 0.762 s |
| exe | 200,234,294 | 198,559,960 | -0.84% | 0.771 s | 0.750 s |
| jar | 480,124,578 | 479,051,580 | -0.22% | 0.604 s | 0.601 s |
| ar | 109,095,157 | 108,295,531 | -0.73% | 0.556 s | 0.543 s |
| exebig | 237,471,284 | 237,471,284 | 0.00% | 0.943 s | 0.948 s |
| media | 745,172,095 | 743,799,279 | -0.18% | 0.835 s | 0.836 s |
| rlib | 194,324,809 | 194,105,094 | -0.11% | 0.725 s | 0.711 s |
| rmeta | 273,183,258 | 272,414,936 | -0.28% | 0.808 s | 0.792 s |
| so | 180,732,782 | 178,064,993 | -1.48% | 0.741 s | 0.729 s |
| text | 28,577,783 | 28,017,524 | -1.96% | 0.498 s | 0.493 s |

Decode (`-t`) unchanged (obj 0.106 -> 0.099 s, text 0.047 -> 0.043 s, others equal).

Where the bytes go (fast LZ, stream sizes): Huffman is within 0.3-1.6% of the order-0
entropy of every stream, so ANS would gain under 1%. obj: first literal after a match
28%, tokens 23%, extra bits 14%. incr: raw literals 49% at 7.65 bits/byte. jar: 93% of
literals stored raw (deflated entries). zstd at the same 4 MB window only beats us on incr
with its optimal-parse levels (-16: 323.6 MB in 12 s, -19: 303.9 MB in 24 s; -9: 339.6 MB
in 2.9 s); a 64 MB window barely helps it (-0.15%), a 1 GB long-distance window -5.7%.

Measured and not taken (speed rule):
- 4-byte main hash: obj -0.55%, incr -1.15%, exe -1.23%, so -1.2%, rmeta -0.9% more,
  but +1-2.6% compress time on 7 of 11 sets.
- 2-way buckets, 2^18 hash or long table: -0.2..-1.9% for +5-13% time; same-memory 2-way
  or 4-way tables: incr/jar worse.
- Dedup chunks of 128 B average (NZ_CDC=7): -0.3..-4.1% for +8-20% time.
- Match worth weights / lazy thresholds: within +-0.3%.
- Keeping each round's file bytes in memory (read once for dedup, confirms and blocks):
  half the read volume but 10-15% slower (the extra 1 GB copy evicts the LZ workers' data
  from cache). Confirming the next round while chunking the next, batching confirm reads
  into spans, splitting long copies across threads, caching slot hashes: none faster.

## 2026-11-30 extraction speed, round 2 (archive version 15, same archives)

Fresh folder on btrfs (zstd:3) under the project, `sync` before each run, best of 5,
24 threads. "before" = commit b4e8d1d. Every set extracted and diffed (all 11 lodestone
sets, plus the Windows build under Wine).

| Data | `-d` before | `-d` now | `-t` before | `-t` now | peak RAM before | peak RAM now |
|---|---:|---:|---:|---:|---:|---:|
| obj (960 files) | 0.283 s | 0.221 s | 0.112 s | 0.106 s | 797 MB | 529 MB |
| incr (120 files) | 0.364 s | 0.290 s | 0.221 s | 0.199 s | 1004 MB | 597 MB |
| exe (8 files) | 0.365 s | 0.295 s | 0.178 s | 0.163 s | 943 MB | 493 MB |
| jar (1,046 files) | 0.352 s | 0.247 s | 0.194 s | 0.138 s | 755 MB | 526 MB |
| text (14,184 files, 7,397 folders) | 0.391 s | 0.349 s | 0.049 s | 0.043 s | 240 MB | 239 MB |
| ar / exebig / media | 0.278 / 0.396 / 0.403 s | 0.232 / 0.337 / 0.297 s | | | | |
| rlib / rmeta / so | 0.333 / 0.358 / 0.306 s | 0.248 / 0.268 / 0.237 s | | | | |
| single 1.37 GB file | 0.34 s | 0.32 s | | | | |

With `-m 300M` peaks are now 199-271 MB (jar was 370 MB, over the budget).

Where the time went, and the fix:
* All writers shared one queue, so consecutive 1 MB writes of one file landed on different
  threads, and the kernel lets only one write into a file at a time: the main thread waited
  on the writers 50-85% of the run. Now each file goes to one writer (the least busy when
  the file starts) and up to 256 MB of writes may be queued, so several files are written
  at once while later blocks decode. exe 0.37 -> 0.28 s alone.
* Writers copied each write's pieces (dedup copies ~256 B-4 KB) into one buffer before
  writing; they now hand the pieces to the kernel as one `pwritev` (Linux).
* Decoding used fresh memory for every block (output, literal buffers, input), so threads
  queued on page faults and unmaps: jar `-t` took 0.19 s with 4 threads or 23. Blocks and
  decoder buffers now come from a pool (src/pool.rs) and go back when written; each
  worker reads payloads into its own reused buffer.
* Incompressible blocks (raw literals) were copied twice in the decoder; literals are now
  copied straight from the input. jar `-t` 0.19 -> 0.14 s.
* The unpack window held the whole output (a quarter of the RAM budget, up to 4 GB). It
  is now at most 256 MB and recycled; copies older than it are read back from the earlier
  files by the writer threads (page cache), never by the main thread.

Floors measured here: writing obj's files from memory (Python, 5 threads) 0.11 s on tmpfs,
~0.17 s on btrfs; one file is written at ~4.3 GB/s (kernel takes one write per file at a
time); just creating text's 14,184 empty files and 7,397 folders takes 0.45 s in Python
(btrfs, ~22 µs per file at any thread count), so text is bound by file creation.
Tried and not kept: more writers (5 is best), 256 KB / 4 MB writes (same), a 64 MB window
(more read-backs, exe 0.36 s).

## 2026-11-30 extraction speed (archive version 15, same archives)

`-d` writes a fresh folder on btrfs (zstd:3) under the project; `-t` only decodes (no
files). Best of 3 (old `-d`: 1 run), 24 threads. Archives and sizes are unchanged.

| Data | old `-d` | new `-d` | speedup | `-t` (decode only) |
|---|---:|---:|---:|---:|
| obj (960 files) | 9.82 s | 0.27 s | 36x | 0.11 s |
| incr (120 files) | 2.35 s | 0.35 s | 6.7x | 0.21 s |
| exe (8 files) | 8.28 s | 0.40 s | 21x | 0.18 s |
| jar (1,046 files) | 3.81 s | 0.35 s | 11x | 0.19 s |
| text (14,184 files, 7,397 folders) | 6.79 s | 0.37 s | 18x | 0.05 s |
| enwik9 (single file) | 1.18 s | 0.30 s | 3.9x | 0.21 s |

Over an existing folder (`-f`): obj 1.24 -> 0.32 s, exe 1.03 -> 0.36 s, jar 2.2 -> 0.55 s.
Writing the same 1 GB of files straight from memory (Python, 6 threads) takes ~0.17 s
here, so `-d` is now close to the file system.

What was slow, and the fix:
* Repeated pieces (~256 B each) were each rebuilt with open + seek + read of the earlier
  file on one thread. Now copies point into the decoded blocks still in memory (a window
  of the latest output, a quarter of the RAM budget, counted against it); only copies
  older than the window read the file back.
* All file bytes went through one thread. Now writer threads gather each file's pieces
  and write them with positioned writes; they also create the files and folders.
* Duplicate files used `fs::copy` on files whose data was still in flight (forced
  writeback); now they are copies from memory like any other piece.
* Renaming onto an existing file makes btrfs/ext4 flush the new file to disk; the old file
  is now removed first. The single-file output was also `fsync`ed; it is not any more
  (folders never were).
* Workers read their own blocks from the archive (the main thread only walks headers).

## 2026-11-30 round 4 (archive version 15, current)

Dedup keeps near copies too (the fast LZ only sees its own 4 MB block); run / length
overflow codes lengths 15..127 exactly; token tables also by the previous literal run (24
tables, codes up to 12 bits so they stay in cache); later delta literals with 4 tables by
the previous one; package-merge length limiting; unchecked reads in the parser. Best of 2-3,
every archive extracted and diffed.

| Set | 7z bytes | nzip bytes | vs 7z | 7z compress | nzip compress | 7z decompress | nzip decompress |
|---|---:|---:|---:|---:|---:|---:|---:|
| obj | 72,980,940 | 78,006,343 | +6.9% | 41.24 s | **0.65 s** | 1.05 s | **0.11 s** |
| incr | 239,233,439 | 342,700,844 | +43.2% | 37.69 s | **0.81 s** | 2.61 s | **0.21 s** |
| exe | 156,142,573 | 200,234,294 | +28.2% | 46.31 s | **0.82 s** | 1.56 s | **0.18 s** |
| jar | 639,777,998 | 480,124,578 | **-25.0%** | 31.71 s | **0.67 s** | 3.76 s | **0.19 s** |

Against version 14 (same machine, back to back): obj -3.1%, incr -1.9%, exe -0.7%, jar
-2.6%, ar -1.9%, exebig -0.7%, media -1.6%, rlib -1.3%, rmeta -2.0%, so -2.9%, silesia
-0.6%; text +0.07%, enwik8 +0.01%, world +0.01%. Compress time the same; decode the same
within noise (exe up to ~5%).

Measured and not taken: far matches across blocks (incr -5.6% estimated, others < 0.5%,
needs a format change and ~10% more compress CPU); 8 MB blocks + bigger hash (incr -2.2%,
+5-11% time); bigger long-match table / more inserts (-0.3..0.7% for +2-5% CPU); contexts
for new distances (< 0.1%); 256 KB entropy sample (media slower).

## Max mode (removed; history)

| Set | 7z bytes | nzip bytes | vs 7z | 7z compress | nzip compress | 7z decompress | nzip decompress |
|---|---:|---:|---:|---:|---:|---:|---:|
| obj | 72,980,940 | 60,667,441 | **-16.9%** | 41.24 s | **28.25 s** | 1.05 s | **1.03 s** |
| incr | 239,233,439 | 249,098,422 | +4.1% | 37.69 s | **28.25 s** | 2.61 s | **2.55 s** |
| exe | 156,142,573 | 154,052,740 | **-1.3%** | 46.31 s | **21.84 s** | **1.56 s** | 1.67 s |
| jar | 639,777,998 | 279,321,437 | **-56.3%** | 31.71 s | **27.85 s** | **3.76 s** | 3.78 s |

## Fast mode (`--fast`)

Updated 2026-11-30 (archive version 13; best of 3, every archive extracted and diffed).

| Set | 7z bytes | nzip bytes | vs 7z | 7z compress | nzip compress | 7z decompress | nzip decompress |
|---|---:|---:|---:|---:|---:|---:|---:|
| obj | 72,980,940 | 80,522,639 | +10.3% | 41.24 s | **0.64 s** (65x) | 1.05 s | **0.13 s** |
| incr | 239,233,439 | 349,400,544 | +46.0% | 37.69 s | **0.81 s** (46x) | 2.61 s | **0.23 s** |
| exe | 156,142,573 | 201,691,188 | +29.2% | 46.31 s | **0.84 s** (55x) | 1.56 s | **0.18 s** |
| jar | 639,777,998 | 493,067,655 | **-22.9%** | 31.71 s | **0.67 s** (47x) | 3.76 s | **0.19 s** |

### Fast mode 2026-11-30 vs commit 736d062 (back to back, machine in use, best of 3)

| Set | Size before | Size now | Change | Compress before | Compress now | Decompress before | Decompress now |
|---|---:|---:|---:|---:|---:|---:|---:|
| obj | 88,769,244 | 80,522,639 | **-9.3%** | 0.597 s | 0.636 s | 0.123 s | 0.129 s |
| incr | 366,097,814 | 349,400,544 | **-4.6%** | 0.801 s | 0.813 s | 0.217 s | 0.226 s |
| exe | 208,313,126 | 201,691,188 | **-3.2%** | 0.837 s | 0.835 s | 0.165 s | 0.182 s |
| jar | 504,347,996 | 493,067,655 | **-2.2%** | 0.655 s | 0.669 s | 0.175 s | 0.187 s |
| world | 81,910,265 | 81,028,600 | **-1.1%** | 0.104 s | 0.124 s | 0.035 s | 0.041 s |
| Minecraft NBT (68 MB) | 10,872,201 | 10,416,338 | **-4.2%** | | | | |

Interleaved A/B runs: incr, exe and jar compress at the same speed; obj about 5% slower,
world about 0.02 s slower.

What changed:
- Folder packing streams: files are planned (duplicates, repeated pieces) in rounds while
  earlier rounds compress, so compression starts after the first round instead of after a
  full read of the folder. Each round's file list is a side record in the archive.
- The first 8 literals after a match are coded as their difference from the byte at the
  match's distance (matched data often differs by a small step in a counter or field):
  the first one and the next seven each get their own Huffman table. obj -5.8%.
- 8 token tables, picked by the previous match (length class, new or repeated distance).
- 8 literal tables, picked by the top 3 bits of the previous literal (each of the four
  literal streams now codes a contiguous quarter, so the decoder keeps its four chains).
- Distance slots: two per octave; 3 distance tables by match length.
- Blocks that look random (deflated jar entries, XZ blobs) were stored as-is; now a cheap
  scan finds long repeats in them (anchors at bytes below 8, SIMD scan, prefetched table
  lookups): the same zip entry in two jars no longer costs twice. jar -1.7%, world -1%.
- Skip step for match-less data grows more slowly (incr -0.7%, jar -0.4%).

Tried and dropped: x86 call filter in fast mode (0.3-3% worse, rarely detected);
16 literal tables (mixed, twice the decoder tables); 8 MB / 6 MB blocks (jar alignment
luck, slower); larger hash table (incr -1.4% but 5-14% slower).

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

## Minecraft world sample (`data/bench/world`, no 7z reference)

The largest file of each type from the world folder, 83,376,780 bytes in 13 files:
region file `r.3.44.mca` (14 MB), `DistantHorizons.sqlite` (69 MB, its LOD data is
XZ-compressed inside the database), and the .dat, .dat_old, .json, .sc, .zip, .conf,
.txt, .lock, .bak, .gitignore and .gitattributes files.

| Mode | Before (9133381) | 2026-11-27 | 2026-11-29 | Compress | Decompress |
|---|---:|---:|---:|---:|---:|
| max | 81,409,141 | 78,517,783 | **78,489,704** (-3.6%) | 3.36 s | 0.57 s |
| fast | 81,919,266 | 81,919,266 | **81,910,265** | 0.09 s | 0.03 s |

2026-11-30: fast 81,028,600 (0.12 s / 0.04 s); max 78,540,334 (+0.06%, blocks cut at
other offsets now that the file list is no longer at the start of the stream).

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
