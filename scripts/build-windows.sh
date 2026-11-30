#!/usr/bin/env bash
# Cross-build nzip.exe for Windows x86-64 from Linux.
# Output: target/windows/x86_64-pc-windows-gnullvm/release/nzip.exe (pure Rust, no DLLs).
# Needs the llvm-mingw toolchain and the official Rust Windows std in .sandbox/win.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
L=$(ls -d "$ROOT"/.sandbox/win/llvm-mingw-*-x86_64 | head -1)
RUST="$ROOT/.sandbox/win/rust"
T=x86_64-pc-windows-gnullvm
export PATH="$L/bin:$PATH"
export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang
export RUSTC="$RUST/bin/rustc"
export CARGO_TARGET_DIR="$ROOT/target/windows"
"$RUST/bin/cargo" build --release --target "$T"
EXE="$CARGO_TARGET_DIR/$T/release/nzip.exe"
echo "built ${EXE#"$ROOT"/}"
echo "imports: $(x86_64-w64-mingw32-objdump -p "$EXE" | sed -n 's/^\s*DLL Name: //p' | sort -u | tr '\n' ' ')"
