# Hexagon scale contract provider

Build the two test libraries with Qualcomm Hexagon SDK 6.7, Hexagon Tools
21.0.04, and an AArch64 Linux C compiler. From the repository root, run:

```sh
export HEXAGON_SDK_ROOT=/path/to/hexagon-sdk
export HEXAGON_CC=/path/to/hexagon-clang
export ARM_CC=aarch64-linux-gnu-gcc
sh zig/tests/hexagon/sdk/build.sh
zig build hexagon-kernel-contract -Dtarget=aarch64-linux-gnu
```

The provider build uses QAIC from the local SDK. QAIC generates the stub
and skeleton source in a temporary directory. The build puts the ARM
library and the V75 DSP skeleton in `zig-out/hexagon-sdk`. Set `OUT_DIR`
to use a different output directory. Set `FASTRPC_LIB_DIR` if the SDK
stores its versioned AArch64 `libcdsprpc.so` link file elsewhere.

Copy the two libraries and `zig-out/bin/tf-hexagon-contract` into a
directory on a VENTUNO Q with its standard CDSP runtime. From that
directory on the board, run:

```sh
export ADSP_LIBRARY_PATH="$PWD;/usr/lib/rfsa/adsp;/usr/lib/rfsa/cdsp;"
./tf-hexagon-contract ./libtf-scale-transport.so
```

The ARM library uses the installed `libcdsprpc.so.1` and opens the
unprivileged FastRPC process domain on CDSP. Each DSP request has its own
guarded buffers. The shared contract runner checks the two scale kernels
and three faults planted by the test provider. A successful run exits
with status zero and prints the gate summary.

To check the main and per-layer embedding tables of a real Gemma 4 E4B
text GGUF, pass decimal token IDs in dispatch order. For example:

```sh
./tf-hexagon-contract ./libtf-scale-transport.so --embedding-rows model.gguf 2 236770
./tf-hexagon-contract ./libtf-scale-transport.so --embedding-rows model.gguf 236770
```

The host checks the same layout as `tensorfold info --hexagon` and decodes
only the selected Q6_K rows. Each line reports SHA-256 of the decoded and
scaled little-endian FP32 words in token order. The two DSP variants must
match each other and the independently rounded FP32 product at every word.
The main scale is sqrt(2560) rounded to BF16 and widened to FP32 (50.5).
The per-layer scale is sqrt(256) (16).
The first command checks the two prefill rows together. The second checks
one forced decode row. This diagnostic ends at the embedding scale.
