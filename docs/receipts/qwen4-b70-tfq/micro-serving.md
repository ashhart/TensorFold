# Qwen4 TFQ Micro 2.00 on Intel Arc Pro B70

Checkpoint `TensorFold/Qwen4-35B-A3B-TFQ-Micro-2.00bpw@4af0201b33ef8c7b49cba7675bf9d240553a2b5f`. The native Level Zero server reads the 40 pinned MoE sidecars.
Whole routed experts are divided among the ranks. The native GPU implementation and independent
Vulkan implementation both read the original packed weights and calibration from this checkpoint.

The Vulkan release at `2a55485618e2` accepts rate codes 7–12. The independent comparison build
adds codes 3–6 from the shared format specification, including projections with zero fine bits.
The Vulkan device probe compared all ten rates, both supported input/output combinations and
both calibration controls against its CPU reference. All 20 positive cases passed. The reference
also reproduced the six original Ultra release fixtures on this B70.
[Reference changes](https://github.com/supernovae/TensorFold/commit/f39284611b1caa954f9347232f998732ba648241) · [Rebuild the Vulkan shaders and capture greedy IDs](https://github.com/supernovae/TensorFold/blob/850b8ce0f14e6ae980f9f81336246ed3435f7940/docs/recipes/qwen4-vulkan-tfq-reference.md)

The native packed projection comparison reported `Micro-2.00: 33 matrices, 30720 f32 outputs bit-exact, all A8 bytes and scales exact, activation/SU/SV controls detected; rate_x2 3 4 5 6 7 9`. The checkpoint inspection command accepted
the intact release. A private copy of layer zero with the same 256,557,056-byte size
and one flipped payload bit was refused with `UnsupportedQwen4TfqPack`.
On the served pack, all 33 stream results matched the independent token IDs. Each rank count
ran one sample per workload, using the 512-token capacity, four slots, a 3 GiB prefix cache
and 64-row chunks. Each repeated completion reused all but its last input token. The short release
chat generated eight tokens and the five 327–329-token completions generated 16. Four-stream
steady throughput covers the common decoding interval for all four requests.

| TP | Cold TTFT (s) | Resumed TTFT (s) | Resumed solo (tok/s) | Four aggregate (tok/s) | Four steady (tok/s) | GiB/card |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.088 | 0.304 | 19.44 | 45.50 | 53.46 | 13.01 |
| 2 | 1.879 | 0.053 | 19.63 | 44.18 | 55.08 | 8.71 |
| 4 | 1.774 | 0.053 | 19.64 | 38.36 | 53.13 | 6.56 |

The dense projections and Engram shards are the same checkpoint files across the five packs.
For this rank placement the selected dense matrices and vocabulary head alone account for
4.04/3.53/3.27 GB per rank per solo token on TP1/2/4. At the rated 608 GB/s per card those
reads take at least 6.64/5.80/5.39 ms if they stream from device memory once. This partial
traffic estimate excludes the packed experts, attention state, transfers and launch time.
The same machine previously measured 599.86, 600.21, 600.41 and 600.48 GB/s per card on
a checksummed 512 MiB device read with 256 workgroups. The corresponding partial floors
at 600 GB/s are 6.73, 5.88 and 5.45 ms. These times describe selected weight reads only.
[Tensor inventory and calculation](README.md#bandwidth-estimate-for-solo-decode)

Start a fresh server for each rank count using the build and serve instructions in the
[Ultra receipt](README.md). Run the client against the exact corresponding fixture.

```sh
python3 tools/bench_qwen4_tfq_ultra.py http://127.0.0.1:8080 b70-micro \
    --fixture docs/receipts/qwen4-b70-tfq/micro-vulkan-greedy.json --output micro-result.json
```

[Vulkan token IDs](micro-vulkan-greedy.json) · [One card](micro-tp1.json) · [Two cards](micro-tp2.json) · [Four cards](micro-tp4.json)

## Extended TP4 benchmarks

The repository clients requested up to 256 generated tokens at temperature zero, three repetitions, four slots and a 4,096-token context. The independent solo comparisons matched all 30 shared or single-stream replies.

| Workload | Solo median decode (tok/s) | Four-request aggregate (tok/s) | Steady overlap (tok/s) |
|---|---:|---:|---:|
| code | 19.68 | 59.70 | 61.70 |
| chat | 19.83 | 60.40 | 62.20 |

The standard clients ran the combined five-pack native binary at `d491e54b4f7aac14b75e118ddf0fb4d87357759c`. Its release chat returned the independently recorded token IDs. [Combined build check](micro-combined-build-smoke.json)

[Standard decode](micro-tp4-standard-decode.json) · [Standard concurrency](micro-tp4-standard-concurrent.json)

Fresh KV, disabled prefix cache, one request slot, a 65,536-token context and 16 generated tokens. Effective input rate includes time to the first generated token.

| Input tokens | Cold TTFT (s) | Effective input (tok/s) | Decode (tok/s) |
|---:|---:|---:|---:|
| 2,048 | 11.30 | 181.3 | 18.16 |
| 8,192 | 45.89 | 178.5 | 18.48 |
| 32,768 | 189.27 | 173.1 | 18.41 |
| 65,504 | 368.26 | 177.9 | 18.12 |

[Raw context results](micro-tp4-cold-context.json)
