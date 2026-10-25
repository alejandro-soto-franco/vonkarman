#!/usr/bin/env bash
# Compile the vonkarman GPU kernels to PTX with the cuda-oxide codegen backend
# and refresh the checked-in copy used by the library at runtime.
#
# Prerequisites:
#   - the codegen backend .so for the cuda-rust rev in Cargo.toml (a STALE
#     cache emits no fma.rn.f64). `cargo oxide build` in this directory builds
#     it into ~/.cargo/cuda-oxide/librustc_codegen_cuda.so.
#   - cargo-oxide on PATH and a CUDA toolkit at $CUDA_TOOLKIT_PATH (build only).
#
# Usage:  ./build-ptx.sh, or CUDA_OXIDE_BACKEND=/path/to/librustc_codegen_cuda.so ./build-ptx.sh
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
backend="${CUDA_OXIDE_BACKEND:-$HOME/.cargo/cuda-oxide/librustc_codegen_cuda.so}"

if [[ ! -f "$backend" ]]; then
  echo "error: codegen backend not found at $backend" >&2
  echo "run cargo oxide build here first, or set CUDA_OXIDE_BACKEND" >&2
  exit 1
fi

export CUDA_OXIDE_BACKEND="$backend"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/home/cargo-targets/vk-kernels}"

echo "building kernels with backend: $backend"
( cd "$here" && cargo oxide build )

ptx="$here/vonkarman_kernels.ptx"
fma="$(grep -c 'fma.rn.f64' "$ptx" || true)"
echo "emitted $ptx (fma.rn.f64 count: $fma)"
if [[ "$fma" -eq 0 ]]; then
  echo "warning: no fma.rn.f64 in PTX; backend is likely STALE (un-fused)" >&2
fi

dest="$here/../src/ptx/vonkarman_kernels.ptx"
cp "$ptx" "$dest"
echo "refreshed checked-in PTX: $dest"
