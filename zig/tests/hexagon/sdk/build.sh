#!/bin/sh
set -eu

: "${HEXAGON_SDK_ROOT:?Set the Hexagon SDK directory}"
: "${HEXAGON_CC:?Set the path to hexagon-clang}"
: "${ARM_CC:?Set the path to the AArch64 Linux C compiler}"

provider=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
kernel="$provider/../../../kernels/hexagon"
out=${OUT_DIR:-"$provider/../../../../zig-out/hexagon-sdk"}
sdk=$(CDPATH= cd -- "$HEXAGON_SDK_ROOT" && pwd)
include="$sdk/incs"
fastrpc=${FASTRPC_LIB_DIR:-"$sdk/ipc/fastrpc/remote/ship/UbuntuARM_aarch64/vers_libs"}
mkdir -p "$out"
out=$(CDPATH= cd -- "$out" && pwd)
fastrpc=$(CDPATH= cd -- "$fastrpc" && pwd)
gen=$(mktemp -d)
trap 'rm -rf -- "$gen"' EXIT
cd "$gen"

"$sdk/ipc/fastrpc/qaic/bin/qaic" -I "$include" "$provider/tf_scale_contract_rpc.idl"

"$ARM_CC" -O2 -Wall -Wextra -Werror -fPIC -I"$kernel" -I. -I"$include" -I"$include/stddef" \
    -c "$provider/arm.c" -o arm.o
"$ARM_CC" -O2 -fPIC -I. -I"$include" -I"$include/stddef" \
    -c "tf_scale_contract_rpc_stub.c" -o stub.o
"$ARM_CC" -shared -Wl,-soname,libtf-scale-transport.so arm.o stub.o \
    -L"$fastrpc" -lcdsprpc -o libtf-scale-transport.so

"$HEXAGON_CC" -mv75 -O3 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -fno-unroll-loops -mllvm -disable-loop-unrolling-pass -mllvm -enable-machine-unroller=0 \
    -Wall -Wextra -Werror -c "$kernel/scale_kernel.c" -o kernel.o
rms_runtime=$("$HEXAGON_CC" -mv75 -G0 -fPIC -print-file-name=libgcc.a)
"$HEXAGON_CC" -mv75 -O3 -fPIC -fno-fast-math -ffp-contract=off -fno-math-errno \
    -Wall -Wextra -Werror -c "$kernel/rms_kernel.c" -o rms_kernel.o
"$HEXAGON_CC" -mv75 -O3 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -Wall -Wextra -Werror -c "$kernel/qproj_kernel.c" -o qproj_kernel.o
"$HEXAGON_CC" -mv75 -O3 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -Wall -Wextra -Werror -c "$kernel/qk_rope_kernel.c" -o qk_rope_kernel.o
"$HEXAGON_CC" -mv75 -O2 -fPIC -Wall -Wextra -Werror -I"$kernel" -c "$provider/kv_cache.c" -o kv_cache.o
"$HEXAGON_CC" -mv75 -O3 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -Wall -Wextra -Werror -c "$kernel/exp32_kernel.c" -o exp32_kernel.o
"$HEXAGON_CC" -mv75 -O3 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -Wall -Wextra -Werror -c "$kernel/swiglu_kernel.c" -o swiglu_kernel.o
"$HEXAGON_CC" -mv75 -O3 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -Wall -Wextra -Werror -c "$kernel/gqa_attn_kernel.c" -o gqa_attn_kernel.o
"$HEXAGON_CC" -mv75 -O2 -fPIC -Wall -Wextra -Werror -I"$kernel" -c "$provider/block_ops.c" -o block_ops.o
"$HEXAGON_CC" -mv75 -O2 -fPIC -Wall -Wextra -Werror \
    -I"$kernel" -I. -I"$include" -I"$include/stddef" \
    -c "$provider/contract_call.c" -o contract_call.o
"$HEXAGON_CC" -mv75 -O2 -fPIC -Wall -Wextra -Werror -I"$kernel" -I. -I"$include" -I"$include/stddef" \
    -I"$sdk/rtos/qurt/computev75/include" -I"$sdk/rtos/qurt/computev75/include/qurt" \
    -c "$provider/dsp.c" -o dsp.o
"$HEXAGON_CC" -mv75 -O2 -fPIC -I. -I"$include" -I"$include/stddef" \
    -c "tf_scale_contract_rpc_skel.c" -o skel.o
"$HEXAGON_CC" -mv75 -fPIC -shared -nostdlib -o libtf_scale_contract_rpc_skel.so \
    dsp.o contract_call.o kernel.o rms_kernel.o qproj_kernel.o qk_rope_kernel.o kv_cache.o \
    exp32_kernel.o swiglu_kernel.o gqa_attn_kernel.o block_ops.o skel.o "$rms_runtime" -lc

cp libtf-scale-transport.so libtf_scale_contract_rpc_skel.so "$out/"
