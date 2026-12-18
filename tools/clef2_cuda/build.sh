#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?Supply a path for libclef_cuda.so}
[[ $out = /* ]] || { echo "Supply an absolute output path" >&2; exit 2; }
"${NVCC:-nvcc}" -gencode=arch=compute_121a,code=sm_121a -std=c++17 -O3 -Xcompiler=-fPIC --shared --cudart=shared \
  clef_cuda.cu -lcublas -lcublasLt -o "$out"
sha256sum "$out"
