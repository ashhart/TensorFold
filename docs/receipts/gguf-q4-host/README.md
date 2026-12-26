# GGUF Q4_0 host preparation on GB10

The Qwen3.5 host adapter prepared the same [Qwen3.5-9B Q4_0 checkpoint](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_0.gguf) in 63.6–67.7% less time with the vectorized writer. The comparison covers CPU preparation through the first touch of borrowed weights. The server at this revision [refuses GGUF](../../../zig/src/server/hub.zig), so these measurements exclude GPU upload, serving, prompt processing and decoding.

| System | Linux page cache | Generic | Vectorized | Time saved | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| DGX Spark | Cold | 10.193 s | 3.547 s | 65.2% | 2.87× |
| DGX Spark | Warm | 9.759 s | 3.183 s | 67.4% | 3.07× |
| ASUS GX10 | Cold | 10.419 s | 3.791 s | 63.6% | 2.75× |
| ASUS GX10 | Warm | 9.742 s | 3.145 s | 67.7% | 3.10× |

The [64 measured loads](gb10.csv) give eight observations per cell. Times are medians. Speedup divides the generic median by the vectorized median. The vectorized path won all 32 adjacent pairs. The input includes 173 Q4_0 matrices out of 427 tensors, covering 76.8% of tensor bytes. The remaining Q4_1, Q8_0, Q5_K, Q6_K and FP32 tensors went through the same adapter. Other quantization mixes can give different results.

## Setup

- Both NVIDIA GB10 systems ran Linux AArch64 7.0.0-1027-nvidia with 128 GB unified memory and Zig 0.17.0, `-O ReleaseFast -mcpu=native -lc`. Each process used one Cortex-X925 core, logical CPU 7. Storage was local NVMe.
- The baseline used `633737fdeb6610f322ba27982bb7b808fa0cd570`. Its loader sources match main `91d4be1f5e1aebbf1f45f8963fc53bb82fff197e`. The candidate used `26f2c4c79b15013cf7e97352a1052656f8841a1e`. Both binaries compiled the same [driver](../../../tools/gguf_q4_repack/load.zig). Only [gguf_repack_blocks.zig](../../../zig/src/core/gguf_repack_blocks.zig) differed. The replay driver adds a short-file check before mapping. The measured writer is unchanged.
- After rebasing onto `dade866e0b9bea1d99b1bb1906581e3a03db6014`, commits `57bacc747b50c2efaf2bfe4a786e1b5b9ba3072c` and `f7c4241a40d31421697ed258f48d296651724a48` contain the corresponding scalar and vectorized sources. The benchmark inputs in the loader source tree are byte-identical across the rebase.
- The model file has 5,379,417,312 bytes and SHA-256 `17670346b4260ddcb0173965145155885024f3c9a4a24389a3370751edbcde24`. The 7,280,838,656 bytes of prepared payload, with tensor names, types and length framing, produced SHA-256 `9fd8d284a6f078c9240cb05d8401fdfbef540071cb5ce96599db83f830634659` on every run.
- After one unscored load per binary, four rounds per cache condition alternated ABBA and BAAB, reversing the starting order across systems. Each load ran in a new process. Cold runs used file-specific `POSIX_FADV_DONTNEED`. `mincore` confirmed zero resident pages before cold runs and full residency before warm runs. This leaves device caches alone.
- The three nanosecond columns share a start immediately before file open. They end after mapping, after [Adapter.open](../../../zig/src/families/qwen27/gguf.zig) and after touching borrowed dense pages and checking file length. The table uses `ready_ns`. The digest runs after timing. Resource counters cover the full child process. The CSV replaces hostnames with system classes and omits wall-clock start dates.

## Verify the saved data

From the repository root with Python 3.11 or newer, check both systems, the order, cache state, dimensions and digests and recompute the table. The verifier tests run without the checkpoint.

```sh
python3 tools/gguf_q4_repack/loads.py verify --both docs/receipts/gguf-q4-host/gb10.csv
python3 tools/gguf_q4_repack/test_loads.py
```

## Repeat on Linux

Use a private, owner-controlled copy of the linked model on local NVMe. Set `MODEL` to its absolute path. The runner evicts pages of this file, so avoid a file used by a running service. Use a checkout with the pinned main commit available. Set `machine=gx10` on the second system to reverse the schedule. Select a performance core with `--cpu` if needed.

```bash
set -euo pipefail
repo=$PWD
tools=$repo/tools/gguf_q4_repack
work=$(mktemp -d)
machine=spark
base=91d4be1f5e1aebbf1f45f8963fc53bb82fff197e
git archive "$base" zig/src/core zig/src/families/qwen27 zig/qwen27_gguf_core.zig | tar -xf - -C "$work"
cd "$work"
bash "$tools/build_load.sh" base-load
cp "$repo/zig/src/core/gguf_repack_blocks.zig" zig/src/core/
bash "$tools/build_load.sh" simd-load
for side in simd base; do
    taskset -c 7 "./$side-load" "$MODEL"
done
python3 "$tools/loads.py" run "$machine" "$MODEL" --cpu 7 > runs.csv
python3 "$tools/loads.py" verify runs.csv
```
