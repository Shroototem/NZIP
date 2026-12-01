# nzip

A fast lossless compressor in pure Rust for Linux and Windows. It uses every CPU core and
stays inside a memory budget, so it also runs on low-RAM machines and on inputs of any
size (files or folders, 100 GB+).

```
nzip -c [options] <file|folder> [-o out.nz]   compress
nzip -d [options] <archive.nz> [-o out]       decompress (file or folder)
nzip -t <archive.nz>                          test integrity
nzip --info                                   show detected hardware
```

| Option | Meaning |
|---|---|
| `--cpu PCT` | share of logical CPUs to use (default 99) |
| `-T N` | exact thread count (overrides `--cpu`) |
| `--priority P` | `low` (default), `idle` or `normal`: how much nzip yields to other programs |
| `--ram PCT` | share of free RAM to use (default 99) |
| `-m SIZE` | exact memory budget, e.g. `8G` (overrides `--ram`) |
| `--disk PCT` | share of the output disk's busy time to use (default 99): writes pause while the disk is busier (for at most 100 − PCT % of the time), and on Linux written data goes to the disk in a steady stream instead of piling up in RAM, so the desktop does not stutter |
| `-b SIZE` | block size (default 4M) |
| `-p` | progress bar |
| `-f`, `-v` | overwrite output, verbose (per-block info, peak RAM) |

## How it works

```
folder ─► plan (duplicates, repeated pieces) ─► 4 MB blocks ─► LZ + Huffman ─► archive
```

1. **Planning.** Folders are ordered by extension and file name and planned in rounds
   while earlier rounds compress, so compression starts right away. Identical files are
   stored once, and pieces of files that repeat earlier content anywhere in the folder
   (rebuilt programs, copies of a library) are stored as copies (content-defined chunks,
   confirmed byte by byte, near or far) and rebuilt from the files already unpacked.
   Blocks are filled with whole files and cut where the file type changes.
2. **LZ.** Each 4 MB block is parsed by a hash-chain-free match finder (5- and 8-byte
   hashes with check bits, three repeat distances, two lazy steps) on its own core.
3. **Coding.** Matches are joint Huffman tokens (literal run, length, distance kind) with
   tables picked by the previous match and its literal run; literals use tables picked by
   the previous byte, and the first literals after a match are coded as differences from
   the byte the match pointed at. Four literal streams decode side by side.
4. **Random-looking data** (JPEG, MP4, deflated zip entries) is scanned only for long
   repeats (the same zip entry in two jars) and otherwise stored at memcpy speed.

## Correct on every machine

* Output depends only on the data and the options, never on the thread count or timing.
* Every block carries a CRC-32; a corrupt archive is reported, never unpacked silently.
* About 3x the block size of RAM per block in flight; with less RAM fewer blocks run at
  once and the bytes are the same.
* Unpacking keeps the latest output in memory (up to 256 MB, recycled) so repeated pieces
  are copied from memory; older ones are read back from the files already written. Each
  file goes to one writer thread, so several files are created and written at once.

## Results (Ryzen 9 3900X, 24 threads; every archive extracted and compared)

Compared with 7-Zip 26.06 LZMA2 Ultra (`-mx=9`, all threads; reference numbers are kept
in [bench/7z-ultra.md](bench/7z-ultra.md)), on ~1 GB samples of a Rust build tree:

| Data | 7-Zip LZMA2 Ultra | nzip | Size vs 7-Zip |
|---|---:|---:|---:|
| obj (object files) | 72,980,940 · 41.2 s · 1.05 s | 78,006,343 · 0.65 s · 0.11 s | +6.9% |
| incr (incremental caches) | 239,233,439 · 37.7 s · 2.61 s | 342,700,844 · 0.81 s · 0.20 s | +43.2% |
| exe (executables) | 156,142,573 · 46.3 s · 1.56 s | 200,234,294 · 0.82 s · 0.16 s | +28.2% |
| jar (Java archives) | 639,777,998 · 31.7 s · 3.76 s | 480,124,578 · 0.67 s · 0.14 s | **−25.0%** |

Columns: size in bytes · compress time · decompress time (`-t`, decode only). Extracting
to disk (`-d`) takes 0.22-0.30 s for these sets, close to the ~0.17 s the kernel needs just
to take 1 GB of new file data. Details in [bench/nzip-vs-7z.md](bench/nzip-vs-7z.md).

## Building

```
cargo build --release                                       # Linux release: target/release/nzip
cargo build --release --features tune --target-dir target/tune  # Linux dev build: NZ_* tuning switches, --bench, profiler, GPU code
scripts/build-windows.sh                                    # Windows: target/windows/x86_64-pc-windows-gnullvm/release/nzip.exe
scripts/build-ptx.sh                                        # only after editing gpu/sa.cu (needs nvcc)
cargo test --release                                        # unit tests
```

No dependencies beyond the Rust standard library. nzip runs on the CPU only; the old GPU
code (CUDA driver loaded at run time, kernels in `gpu/sa.cu`) is built in dev builds only
and is not used.
