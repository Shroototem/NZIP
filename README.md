# nzip

A fast lossless compressor in pure Rust for Linux and Windows. It uses every CPU core and
stays inside a memory budget, so it also runs on low-RAM machines and on inputs of any
size (files or folders, 100 GB+).

```
nzip <file|folder> [out.nz]             compress it (default output: <input>.nz)
nzip <archive.nz>                       open it in a window
nzip <archive.nz> <out>                 extract it
nzip                                    open the window
```

nzip sees by itself whether it was given an archive (by its content, not its name). To say
what to do instead, for example to test an archive or in a script:

```
nzip a [flags] <file|folder> [out.nz]   archive (default output: <input>.nz)
nzip x [flags] <archive.nz> [out]       extract a file or folder
nzip l [flags] <archive.nz>             list what the archive holds
nzip t [flags] <archive.nz>             test integrity
nzip info                               show detected hardware
nzip --version                          show the version
```

For example `nzip a -pf "folder/file.txt" ~/path/file.nz`. Flags go anywhere after the
command and single-letter flags combine (`-pf` is `-p -f`); the output path can be given
as the second path or with `-o PATH`, and paths after `--` are never read as flags.

The window (`nzip`, or `nzip <archive.nz>`, also when a file manager opens one with nzip)
works the same way: drop or open anything, and an archive is shown while any other file or
folder is compressed, beside it. Look through an archive's folders and drag files and folders
out, onto a folder or the desktop, to extract them there; or use the buttons, with progress
and a Stop button. It uses the system's own
controls (GTK 3 on Linux), loaded only then; without a desktop, nzip is the command-line
program alone.

To get only some of an archived folder, name the files or folders with `-i`, as `nzip l`
shows them:

```
nzip l backup.nz                                 everything in it: size and path
nzip l backup.nz -i photos/2024                  only that folder
nzip x backup.nz -i photos/2024/cat.jpg          that file, as cat.jpg beside the archive
nzip x backup.nz -i photos/2024 -o ~/old         that folder, as ~/old
nzip x backup.nz some -i notes.txt -i photos     both, with their paths, in the folder some
```

Listing reads only the index, and extracting unpacks only the blocks that hold the chosen
files, so a file comes out of an archive of tens of gigabytes in a second or two.

| Flag | Meaning |
|---|---|
| `-p`, `--progress` | progress bar with speed, ETA and the compression ratio so far |
| `-f`, `--force` | overwrite existing output |
| `-v`, `--verbose` | per-block sizes, peak RAM |
| `-o PATH` | output path |
| `-i PATH`, `--include PATH` | with `x` and `l`: only this file or folder of the archive (can be repeated) |
| `-T N` | exact thread count (overrides `--cpu`) |
| `--cpu PCT` | share of logical CPUs to use (default 99) |
| `--priority P` | `low` (default), `idle` or `normal`: how much nzip yields to other programs |
| `--ram PCT` | share of free RAM to use (default 99) |
| `--disk PCT` | share of the output disk's busy time to use (default 99): writes pause while the disk is busier (for at most 100 − PCT % of the time), and on Linux written data goes to the disk in a steady stream instead of piling up in RAM, so the desktop does not stutter |

Long options also take `--name=VALUE`.

## How it works

```
folder ─► plan (duplicates, repeated pieces) ─► 4 MB blocks ─► LZ + rANS / range coder ─► archive
```

1. **Planning.** Folders are ordered by extension and file name and planned in rounds
   while earlier rounds compress, so compression starts right away. Identical files are
   stored once, and pieces of files that repeat earlier content anywhere in the folder
   (rebuilt programs, copies of a library) are stored as copies (content-defined chunks,
   confirmed byte by byte, near or far) and rebuilt from the files already unpacked.
   Blocks are filled with whole files and cut where the file type changes.
2. **LZ.** Each 4 MB block is parsed by a hash-chain-free match finder (4- and 8-byte
   hashes with check bits, four repeat distances, two lazy steps) on its own core. A block
   that lines up with an earlier stretch of the data may copy from it too, and program
   code (x86, ARM64) gets its jump addresses made absolute where that helps.
3. **Coding.** Matches (literal run, repeat or new distance, length) are coded bit by bit
   with a range coder whose probabilities adapt as the block goes, in contexts of the
   previous match, its literal run and the position in the data (fixed-size records line
   up); literals use rANS with contexts picked per segment (the previous byte, the position,
   or the difference from the byte the last match pointed at).
4. **Random-looking data** (JPEG, MP4, deflated zip entries) is scanned only for long
   repeats (the same zip entry in two jars) and otherwise stored at memcpy speed.

## Correct on every machine

* Output depends only on the data, never on the thread count or timing.
* Files and folders get back all their permission bits, whatever the umask (Linux, macOS;
  dates, owners and symbolic links are not kept; nzip says how many links it left out).
* Files and folders you have no permission to read are left out with a warning that names
  them, and nzip then ends with exit code 2 instead of 0.
* A file or folder whose name is not valid Unicode text stops the archiving with an error
  that names it, rather than coming back under another name.
* Every block carries a CRC-32, and so does the archive's header (archives made before
  2026-12-22 have none for the header); a corrupt archive is reported, never unpacked
  silently.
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

Columns: size in bytes · compress time · decompress time (`nzip t`, decode only). Extracting
to disk (`nzip x`) takes 0.22-0.30 s for these sets, close to the ~0.17 s the kernel needs just
to take 1 GB of new file data. Details in [bench/nzip-vs-7z.md](bench/nzip-vs-7z.md).

## Building

```
cargo build --release                                       # Linux release: target/release/nzip
cargo build --release --features tune --target-dir target/tune  # Linux dev build: NZ_* tuning switches, --bench, profiler
scripts/build-windows.sh                                    # Windows: target/windows/x86_64-pc-windows-gnullvm/release/nzip.exe
cargo test --release                                        # unit tests, and tests of the whole program
```

The Linux release needs glibc 2.36 (2022) or newer; without `.cargo/config.toml` it is 26 KB
bigger and runs on older systems too. No dependencies beyond the Rust standard library. nzip runs on the CPU only.

## Opening archives with a double-click

* **Linux:** `scripts/install-linux.sh` copies the built program to `~/.local/bin` and makes
  file managers open `.nz` archives with it.
* **Windows:** put `scripts/install-windows.cmd` beside `nzip.exe` and double-click it.

Both are for your user only and need no administrator; `scripts/install-linux.sh --remove`
and `install-windows.cmd remove` undo them.

## License

[Apache-2.0](LICENSE)
